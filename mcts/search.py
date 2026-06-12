import math
import random
import numpy as np
from chess.board import chess, ChessBoard
from chess.encoder import BoardEncoder
from chess.rules import encode_move, get_legal_move_mask
from mcts.node import MCTSNode


class MCTSSearch:
    """
    Executes the Monte Carlo Tree Search (MCTS) algorithm on a ChessBoard.
    """

    def __init__(
        self, num_simulations: int = 800, c_puct: float = 1.414, debug: bool = False
    ):
        """
        Initializes the search engine.

        Args:
            num_simulations (int): Number of search simulations to run. Defaults to 800.
            c_puct (float): Exploration constant for UCT. Defaults to 1.414.
            debug (bool): Enable debug logging. Defaults to False.
        """
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.debug = debug

    def search(self, root_state: ChessBoard) -> chess.Move:
        """
        Executes MCTS from the root state and returns the best move.

        Args:
            root_state (ChessBoard): The current board state to search from.

        Returns:
            chess.Move: The best move selected by MCTS.
        """
        # Create a new root node for the search.
        # The root has no parent and no move leading to it.
        root = MCTSNode(state=root_state.clone(), parent=None, move=None)

        for _ in range(self.num_simulations):
            node = root

            # 1. SELECTION
            # Walk down the tree using the UCT formula until we reach a leaf node or terminal node.
            # CRITICAL perspective check: since n.Q is from the child's perspective (the opponent),
            # the parent player (at 'node') wants to maximize their own value, which is -n.Q.
            while not node.is_leaf() and not node.is_terminal():
                node = max(
                    node.children.values(),
                    key=lambda n: -n.Q
                    + self.c_puct * math.sqrt(math.log(node.N + 1) / (1 + n.N)),
                )

            # 2. EXPANSION
            # If the leaf node is not terminal, expand it by creating child nodes.
            # CRITICAL: During expansion, each promotion type (Q, R, B, N) is treated as a
            # SEPARATE child node (4 separate nodes for promotions — network learns queen is best).
            # This is naturally handled because get_legal_moves() returns them as separate Move objects.
            if not node.is_terminal():
                legal_moves = node.state.get_legal_moves()
                if legal_moves:
                    # Debug print (debug mode only) if any castling moves are in the legal move list
                    if self.debug:
                        for m in legal_moves:
                            if node.state.board.is_castling(m):
                                print(
                                    f"[DEBUG] Castling move {m.uci()} considered as candidate move."
                                )
                    priors = {m: 1.0 / len(legal_moves) for m in legal_moves}
                    node.expand(priors)

                # 3. ROLLOUT
                # Simulate a random playout from the leaf node's state until the game is over.
                v = self._run_rollout(node.state)
            else:
                # If terminal, get the outcome directly
                v = node.state.get_outcome()

            # 4. BACKPROPAGATION
            # Propagate the simulation result back to the root, flipping signs at each level.
            self._backpropagate(node, v)

        # Selection of the best move:
        # We choose the move leading to the child with the highest visit count (N).
        if not root.children:
            # Fallback if no children exist (e.g., terminal or no legal moves)
            legal_moves = root_state.get_legal_moves()
            return legal_moves[0] if legal_moves else None

        best_move = max(root.children.keys(), key=lambda m: root.children[m].N)
        return best_move

    def _run_rollout(self, state: ChessBoard) -> float:
        """
        Performs a rollout (simulation) using random moves up to 30 moves,
        then evaluates the board state using a material heuristic.

        Args:
            state (ChessBoard): The state to start the rollout from.

        Returns:
            float: Game outcome or heuristic evaluation from the perspective of the player
                   to move in the input state.
        """
        # Save the active player's turn to evaluate outcome from their perspective
        player_to_move = state.board.turn

        current_state = state.clone()
        max_moves = 30  # Keep rollouts short and fast
        moves_made = 0

        while not current_state.is_terminal() and moves_made < max_moves:
            legal_moves = current_state.get_legal_moves()
            if not legal_moves:
                break
            move = random.choice(legal_moves)
            current_state.make_move(move)
            moves_made += 1

        if current_state.is_terminal():
            outcome = current_state.board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                return 0.0
            return 1.0 if outcome.winner == player_to_move else -1.0

        # Heuristic evaluation based on material balance
        piece_values = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.0,
            chess.BISHOP: 3.0,
            chess.ROOK: 5.0,
            chess.QUEEN: 9.0,
            chess.KING: 0.0,
        }

        score = 0.0
        for square in chess.SQUARES:
            piece = current_state.board.piece_at(square)
            if piece is not None:
                val = piece_values[piece.piece_type]
                if piece.color == chess.WHITE:
                    score += val
                else:
                    score -= val

        # Normalize score using tanh, mapped to player_to_move perspective
        perspective = 1.0 if player_to_move == chess.WHITE else -1.0
        return math.tanh(score / 10.0) * perspective

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        """
        Walks back up the tree to the root, updating visit counts and values.

        CRITICAL sign flip comment:
        In chess, a zero-sum game, players alternate turns at each level of the search tree.
        Therefore, an outcome that is positive (+1.0) for the active player at node X is
        negative (-1.0) for the opponent who made the move leading to X (node X's parent).
        As we climb back up, we must alternate/flip the sign of the value at each parent level
        so that each node's W and Q represent statistics from that node's active player's perspective.
        """
        curr_node = node
        val = value
        while curr_node is not None:
            curr_node.N += 1
            curr_node.W += val
            val = -val
            curr_node = curr_node.parent

    def get_move_probs(
        self, root: MCTSNode, temperature: float = 1.0
    ) -> dict[chess.Move, float]:
        """
        Calculates the move probability distribution based on node visit counts.

        Args:
            root (MCTSNode): The root node.
            temperature (float): Controls exploration/exploitation. Defaults to 1.0.

        Returns:
            dict[chess.Move, float]: Dict mapping moves to their probabilities.
        """
        if not root.children:
            return {}

        moves = list(root.children.keys())
        visits = [root.children[m].N for m in moves]

        if temperature == 0.0:
            # Max visits gets 1.0 prob, others get 0.0
            max_idx = visits.index(max(visits))
            probs = [0.0] * len(moves)
            probs[max_idx] = 1.0
        else:
            # Proportional to N^(1/temperature)
            try:
                power_visits = [v ** (1.0 / temperature) for v in visits]
                sum_power = sum(power_visits)
                if sum_power > 0:
                    probs = [pv / sum_power for pv in power_visits]
                else:
                    probs = [1.0 / len(moves)] * len(moves)
            except ZeroDivisionError:
                # Fallback in case of division by zero (should not happen with temperature > 0)
                max_idx = visits.index(max(visits))
                probs = [0.0] * len(moves)
                probs[max_idx] = 1.0

        return {moves[i]: probs[i] for i in range(len(moves))}


class NeuralMCTSSearch:
    """
    Executes the AlphaZero Monte Carlo Tree Search (MCTS) algorithm guided by a neural network.
    """

    def __init__(
        self,
        network,
        num_simulations: int = 800,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
    ):
        """
        Initializes the neural network guided search engine.

        Args:
            network: The neural network model (e.g., ChessNet).
            num_simulations (int): Number of simulations to run. Defaults to 800.
            c_puct (float): PUCT exploration parameter. Defaults to 1.5.
            dirichlet_alpha (float): Dirichlet noise alpha parameter. Defaults to 0.3.
            dirichlet_epsilon (float): Dirichlet noise weight epsilon. Defaults to 0.25.
        """
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon

    def search(self, root_state: ChessBoard) -> dict[chess.Move, int]:
        """
        Executes MCTS guided by the neural network and returns the visit counts.

        Args:
            root_state (ChessBoard): The current board state to search from.

        Returns:
            dict[chess.Move, int]: Dictionary mapping moves to visit counts.
        """
        # Create a new root node for the search
        root = MCTSNode(state=root_state.clone(), parent=None, move=None)

        # 0. EXPAND ROOT IMMEDIATELY using neural network evaluation and Dirichlet noise
        if not root.is_terminal():
            encoded_state = BoardEncoder.encode(root.state.board)
            legal_mask = get_legal_move_mask(root.state.board)
            policy_probs, value = self.network.forward_with_mask(
                encoded_state, legal_mask
            )

            legal_moves = root.state.get_legal_moves()
            if legal_moves:
                noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_moves))
                priors = {}
                for i, move in enumerate(legal_moves):
                    idx = encode_move(move, root.state.board)
                    p_orig = float(policy_probs[idx])
                    priors[move] = (
                        1 - self.dirichlet_epsilon
                    ) * p_orig + self.dirichlet_epsilon * noise[i]
                root.expand(priors)

        for _ in range(self.num_simulations):
            node = root

            # 1. SELECTION
            # Walk tree using PUCT until leaf
            while not node.is_leaf() and not node.is_terminal():
                node = max(node.children.values(), key=lambda n: n.PUCT(self.c_puct))

            # 2. EXPANSION + EVALUATION
            if not node.is_terminal():
                encoded_state = BoardEncoder.encode(node.state.board)
                legal_mask = get_legal_move_mask(node.state.board)
                policy_probs, v = self.network.forward_with_mask(
                    encoded_state, legal_mask
                )

                # Expand leaf node using policy probs as priors for new children
                legal_moves = node.state.get_legal_moves()
                priors = {}
                for move in legal_moves:
                    idx = encode_move(move, node.state.board)
                    priors[move] = float(policy_probs[idx])
                node.expand(priors)
            else:
                # Use actual game outcome as value
                v = node.state.get_outcome()

            # 3. BACKPROPAGATION
            # Alternate sign up the tree (zero-sum game perspective)
            self._backpropagate(node, v)

        self.last_root = root
        return {move: child.N for move, child in root.children.items()}

    def _backpropagate(self, node: MCTSNode, value: float) -> None:
        """
        Walks back up the tree to the root, updating visit counts and values.
        """
        curr_node = node
        val = value
        while curr_node is not None:
            curr_node.N += 1
            curr_node.W += val
            val = -val
            curr_node = curr_node.parent

    def get_move_probs(
        self, root: MCTSNode, temperature: float = 1.0
    ) -> dict[chess.Move, float]:
        """
        Calculates the move probability distribution based on node visit counts.

        Args:
            root (MCTSNode): The root node.
            temperature (float): Controls exploration/exploitation. Defaults to 1.0.

        Returns:
            dict[chess.Move, float]: Dict mapping moves to their probabilities.
        """
        if not root.children:
            return {}

        moves = list(root.children.keys())
        visits = [root.children[m].N for m in moves]

        if temperature == 0.0:
            # Max visits gets 1.0 prob, others get 0.0
            max_idx = visits.index(max(visits))
            probs = [0.0] * len(moves)
            probs[max_idx] = 1.0
        else:
            # Proportional to N^(1/temperature)
            try:
                power_visits = [v ** (1.0 / temperature) for v in visits]
                sum_power = sum(power_visits)
                if sum_power > 0:
                    probs = [pv / sum_power for pv in power_visits]
                else:
                    probs = [1.0 / len(moves)] * len(moves)
            except ZeroDivisionError:
                # Fallback in case of division by zero
                max_idx = visits.index(max(visits))
                probs = [0.0] * len(moves)
                probs[max_idx] = 1.0

        return {moves[i]: probs[i] for i in range(len(moves))}
