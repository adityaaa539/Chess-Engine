import numpy as np
from chess.board import ChessBoard, chess
from chess.encoder import BoardEncoder
from chess.rules import encode_move, get_legal_move_mask
from mcts.search import NeuralMCTSSearch


class SelfPlayGame:
    """
    Executes a single game of chess playing against itself using Neural MCTS.
    Generates training trajectories of (state, policy_probs, value_outcome) for neural network training.
    """

    def __init__(self, network, num_simulations: int = 100, temp_threshold: int = 30):
        """
        Initializes the self-play game generator.

        Args:
            network: The neural network model used to guide MCTS search.
            num_simulations (int): Number of simulations to run per move. Defaults to 100.
            temp_threshold (int): Temperature move threshold. Proportional sampling of moves
                                  is used for moves < temp_threshold, and deterministic/exploitation
                                  sampling is used for moves >= temp_threshold.
        """
        self.network = network
        self.num_simulations = num_simulations
        self.temp_threshold = temp_threshold

    def play(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        """
        Simulates a full game of chess self-play.

        Returns:
            list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]: A list of tuples containing:
                - board_tensor: (19, 8, 8) encoded board state from the active player's perspective.
                - policy_target: (1858,) target policy probability distribution over all legal moves.
                - legal_mask: (1858,) boolean mask indicating legal moves.
                - value_target: float value outcome in range [-1.0, 1.0] from the active player's perspective.
        """
        board = ChessBoard()
        stored_examples = []
        move_count = 0

        search_obj = NeuralMCTSSearch(
            network=self.network, num_simulations=self.num_simulations
        )

        while not board.is_terminal():
            # 1. Run MCTS search from current board position
            visit_counts = search_obj.search(board)

            # 2. Determine temperature based on move step threshold
            temp = 1.0 if move_count < self.temp_threshold else 0.0

            # 3. Get move probabilities from the visit counts
            probs_dict = search_obj.get_move_probs(search_obj.last_root, temp)

            # Encode the current board state from the active player's perspective
            encoded_board = BoardEncoder.encode(board.board)

            # Construct the policy target vector over all 1858 moves
            policy_target = np.zeros(1858, dtype=np.float32)
            for move, prob in probs_dict.items():
                idx = encode_move(move, board.board)
                policy_target[idx] = prob

            # Store the current transition with the legal move mask
            legal_mask = get_legal_move_mask(board.board)
            stored_examples.append((encoded_board, policy_target, legal_mask, None))

            # 4. Select move based on move count threshold
            moves = list(probs_dict.keys())
            if not moves:
                break

            if move_count < self.temp_threshold:
                # Sample move proportionally to visit count probabilities (exploration)
                probs = [float(probs_dict[m]) for m in moves]
                probs_sum = sum(probs)
                if probs_sum > 0:
                    probs = [p / probs_sum for p in probs]
                else:
                    probs = [1.0 / len(moves)] * len(moves)

                # NumPy choice requires a clean 1D list of indices/objects
                move_idx = np.random.choice(len(moves), p=probs)
                move = moves[move_idx]
            else:
                # Select move with the highest visit count (exploitation)
                move = max(probs_dict.keys(), key=lambda m: probs_dict[m])

            # 5. Make the move on the board
            board.make_move(move)
            move_count += 1
            if move_count % 10 == 0:
                print(
                    f"    [Move {move_count}] played {move.uci()}. Legal moves: {len(board.get_legal_moves())}",
                    flush=True,
                )

        # 6. Game has ended. Assign outcome z to all stored positions.
        outcome = board.get_outcome()

        # In a zero-sum game, a positive outcome for one player is a negative outcome for the opponent.
        # Since the players alternate turns at each move, the value of the outcome must alternate sign
        # at each step as we trace back chronological moves in the game.
        # The player to move in the terminal state is the opponent of the player who made the last move.
        # Therefore, the value for the last state (stored_examples[-1]) is -outcome.
        z = -outcome
        game_data = []
        for encoded, policy_target, legal_mask, _ in reversed(stored_examples):
            game_data.append((encoded, policy_target, legal_mask, float(z)))
            z = -z

        # Reverse back to keep chronological order
        game_data.reverse()
        return game_data
