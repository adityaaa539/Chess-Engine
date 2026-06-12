import math
from chess.board import chess, ChessBoard


class MCTSNode:
    """
    Represents a node in the Monte Carlo Tree Search (MCTS) tree.

    Each node stores the board state, parent/children pointers, move that led to this node,
    and search statistics (visit count N, total value W, prior probability P).
    """

    def __init__(
        self,
        state: ChessBoard,
        parent: "MCTSNode" = None,
        move: chess.Move = None,
        P: float = 0.0,
    ):
        """
        Initializes an MCTS node.

        Args:
            state (ChessBoard): The chess board state for this node.
            parent (MCTSNode, optional): Parent node. Defaults to None.
            move (chess.Move, optional): The move that led to this state. Defaults to None.
            P (float): Prior probability of choosing this move. Defaults to 0.0.
        """
        self.state = state
        self.parent = parent
        self.move = move

        # Children dictionary mapping chess.Move -> MCTSNode
        self.children = {}

        # MCTS Statistics
        self.N = 0  # Visit count
        self.W = 0.0  # Total value (sum of values backpropagated through this node)
        self.P = P  # Prior probability

    @property
    def Q(self) -> float:
        """
        Returns the mean action value (Q value).

        In chess/zero-sum game MCTS, Q is from the perspective of the player to move at this node.
        """
        if self.N > 0:
            return self.W / self.N
        return 0.0

    def PUCT(self, c: float = 1.5) -> float:
        """
        Computes the Predictor Upper Confidence Bound for Trees (PUCT) value of this node.

        PUCT = Q(s,a) + c * P(s,a) * sqrt(N_parent) / (1 + N_child)

        UCT vs PUCT and the importance of Priors:
        - Classic UCT (Upper Confidence bound applied to Trees) balances exploration and exploitation
          solely based on search statistics (visitation count). It treats all unexplored moves equally
          by adding an exploration term proportional to sqrt(log(N_parent) / (1 + N_child)).
        - PUCT (Predictor UCT) scales the exploration term by the policy prior probability P(s,a)
          predicted by the neural network. This incorporates domain knowledge from the network's policy
          head right from the start of MCTS.
        - Why Priors Matter: Chess has a massive branching factor (typically ~35-40 legal moves). Exploring
          all of them randomly is extremely inefficient. Priors focus the search immediately on the most
          promising moves (according to the network's training), drastically reducing the effective branching
          factor and allowing the tree search to go much deeper on sensible variations, while still leaving
          a small exploration probability for lower-prior moves as N_parent grows.

        Args:
            c (float): Exploration constant (c_puct). Defaults to 1.5.

        Returns:
            float: The PUCT score.
        """
        if self.parent is None:
            return self.Q

        # PUCT formula: Q(s,a) + c * P(s,a) * sqrt(N_parent) / (1 + N_child)
        # In a zero-sum game, Q(s,a) = -self.Q (value from the parent's perspective)
        exploration = c * self.P * math.sqrt(self.parent.N) / (1 + self.N)
        return -self.Q + exploration

    def is_leaf(self) -> bool:
        """
        Checks if the node is a leaf (has no expanded children).
        """
        return len(self.children) == 0

    def is_terminal(self) -> bool:
        """
        Checks if the node represents a terminal state (game over).
        """
        return self.state.is_terminal()

    def expand(self, priors: dict[chess.Move, float]) -> None:
        """
        Expands the node by creating child nodes for all legal moves.

        CRITICAL perspective note:
        In a zero-sum game like chess, the players alternate turns.
        A state's value must flip sign at each tree level because a positive outcome
        for the player making the move is a negative outcome for the opponent.
        When we create children, each child represents the opponent's turn.

        Args:
            priors (dict[chess.Move, float]): A dictionary mapping legal moves to prior probabilities.
        """
        for move in self.state.get_legal_moves():
            if move not in self.children:
                # If a move is not found in priors, default to 0.0
                prior_prob = priors.get(move, 0.0)

                # Clone the current board state and apply the move to get the child's state
                child_state = self.state.clone()
                child_state.make_move(move)

                self.children[move] = MCTSNode(
                    state=child_state, parent=self, move=move, P=prior_prob
                )
