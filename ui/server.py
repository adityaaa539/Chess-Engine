import os
import sys
import yaml
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# Add project root to sys.path to allow imports to work when run from any directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess.board import chess, ChessBoard
from chess.encoder import BoardEncoder
from chess.rules import get_legal_move_mask, encode_move
from network.model import ChessNet
from mcts.search import NeuralMCTSSearch
from mcts.tree_visualizer import export_tree_to_json

app = FastAPI(title="Mini AlphaZero Chess API", version="1.0.0")

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold model and configurations
model = None
device = "cpu"
config = {}
checkpoint_info = {
    "loaded": False,
    "checkpoint_path": None,
    "iteration": None,
    "global_step": None,
}
last_search_tree = {}


class MoveRequest(BaseModel):
    fen: str
    history: list[str] = []


class AnalyzeRequest(BaseModel):
    fen: str


@app.on_event("startup")
def startup_event():
    """Loads config, initializes the neural network and loads the latest checkpoint."""
    global model, device, config, checkpoint_info

    # 1. Detect device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[Startup] Active device: {device}")

    # 2. Load config.yaml
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml"
    )
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            try:
                config = yaml.safe_load(f)
            except Exception as e:
                print(f"[Error] Failed to read {config_path}: {e}. Using empty config.")
    else:
        print(f"[Warning] config.yaml not found at {config_path}. Using defaults.")

    model_config = config.get("model", {})
    conv_filters = model_config.get("conv_filters", 128)
    residual_blocks = model_config.get("residual_blocks", 8)

    # 3. Instantiate model
    print(
        f"[Startup] Initializing ChessNet (filters={conv_filters}, blocks={residual_blocks})..."
    )
    model = ChessNet(conv_filters=conv_filters, residual_blocks=residual_blocks)
    model.to(device)
    model.eval()

    # 4. Load latest checkpoint
    checkpoint_dir = config.get("training", {}).get("checkpoint_dir", "./checkpoints")
    latest_checkpoint_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        checkpoint_dir,
        "latest_checkpoint.pt",
    )

    if os.path.exists(latest_checkpoint_path):
        print(
            f"[Startup] Found latest checkpoint at {latest_checkpoint_path}. Loading..."
        )
        try:
            checkpoint = torch.load(latest_checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            checkpoint_info = {
                "loaded": True,
                "checkpoint_path": latest_checkpoint_path,
                "iteration": checkpoint.get("iteration"),
                "global_step": checkpoint.get("global_step"),
            }
            print(
                f"[Startup] Loaded checkpoint successfully. Iteration={checkpoint_info['iteration']}, Global Step={checkpoint_info['global_step']}"
            )
        except Exception as e:
            print(
                f"[Error] Failed to load checkpoint: {e}. Running with uninitialized weights."
            )
    else:
        print(
            f"[Warning] Checkpoint file not found at {latest_checkpoint_path}. Running with uninitialized weights."
        )


@app.get("/")
def read_root():
    """Serves the main Chess play interface."""
    html_path = os.path.join(os.path.dirname(__file__), "chess_ui.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="chess_ui.html not found")
    return FileResponse(html_path)


@app.get("/tree_viz")
def read_tree_viz():
    """Serves the MCTS search tree D3 collapsible visualization."""
    html_path = os.path.join(os.path.dirname(__file__), "tree_viz.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="tree_viz.html not found")
    return FileResponse(html_path)


@app.get("/tree")
def get_tree():
    """Returns the MCTS search tree of the last evaluation."""
    global last_search_tree
    return JSONResponse(content=last_search_tree)


@app.get("/health")
def health():
    """Returns model information and loaded checkpoint status."""
    global device, checkpoint_info, config
    return {
        "status": "healthy",
        "device": device,
        "model_config": config.get("model", {}),
        "checkpoint": checkpoint_info,
    }


def perform_mcts_search(
    fen: str, history: list[str]
) -> tuple[ChessBoard, float, list[dict], dict]:
    """Helper to reconstruct the board state and execute MCTS search."""
    global model, last_search_tree

    # Reconstruct board state
    # We start from the base board and push history to keep repetition counters accurate
    board = ChessBoard()
    for move_str in history:
        try:
            board.board.push_uci(move_str)
        except Exception:
            pass

    # Fallback/override to FEN if it doesn't match or history is empty
    if board.board.fen() != fen:
        try:
            board = ChessBoard(fen)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid FEN string: {e}")

    # Initialize search (Neural MCTS guided by model)
    num_simulations = config.get("mcts", {}).get("num_simulations", 100)
    search_engine = NeuralMCTSSearch(
        network=model,
        num_simulations=num_simulations,
        c_puct=1.5,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.0,  # disable noise during evaluation to be deterministic
    )

    # Perform MCTS search
    visit_counts = search_engine.search(board)
    root = search_engine.last_root

    # Get evaluation from White's perspective
    encoded_state = BoardEncoder.encode(board.board)
    legal_mask = get_legal_move_mask(board.board)
    _, value = model.forward_with_mask(encoded_state, legal_mask)
    white_value = value if board.board.turn == chess.WHITE else -value

    # Extract top 5 moves sorted by visit count
    top_moves = []
    if root and root.children:
        sorted_children = sorted(
            root.children.items(), key=lambda x: x[1].N, reverse=True
        )
        for move, child in sorted_children:
            try:
                san = board.board.san(move)
            except Exception:
                san = move.uci()
            top_moves.append(
                {
                    "move": move.uci(),
                    "san": san,
                    "visits": child.N,
                    "q": float(child.Q),
                    "q_root": float(
                        child.Q
                        if child.state.board.turn == root.state.board.turn
                        else -child.Q
                    ),
                }
            )

    # Cap at top 5 moves for statistics panel
    top_5_moves = top_moves[:5]

    # Save the tree representation (up to 3 levels)
    last_search_tree = export_tree_to_json(root, max_depth=3)

    return board, white_value, top_5_moves, last_search_tree


@app.post("/move")
def make_move(req: MoveRequest):
    """Processes FEN and move history, runs MCTS search, and returns the best move."""
    board, white_value, top_5_moves, tree = perform_mcts_search(req.fen, req.history)

    if not top_5_moves:
        raise HTTPException(
            status_code=400, detail="No legal moves available from the current position"
        )

    # The best move is the one with the highest MCTS visit count
    best_move_uci = top_5_moves[0]["move"]

    return {
        "ai_move": best_move_uci,
        "value": white_value,
        "top_moves": top_5_moves,
        "tree": tree,
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    """Analyzes a position using MCTS without selecting a move."""
    board, white_value, top_5_moves, tree = perform_mcts_search(req.fen, [])

    return {
        "value": white_value,
        "top_moves": top_5_moves,
        "tree": tree,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
