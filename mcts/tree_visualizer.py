from chess.board import chess
from mcts.node import MCTSNode


def export_tree_to_json(root: MCTSNode, max_depth: int = 3) -> dict:
    """
    Exports the MCTS search tree starting from the root node to a dictionary
    structure up to a specified depth, sorted by visit count.

    Args:
        root (MCTSNode): The root node of the MCTS search tree.
        max_depth (int): The maximum depth to traverse. Defaults to 3.

    Returns:
        dict: The tree structured as a dictionary.
    """
    if root is None:
        return {}

    root_turn = root.state.board.turn

    def node_to_dict(node: MCTSNode, current_depth: int) -> dict:
        # Determine Q-value from the root player's perspective.
        # node.Q is from the perspective of the player to move at that node.
        # If the player to move at this node is the same as the root player, Q_root = node.Q.
        # Otherwise, Q_root = -node.Q.
        if node.state.board.turn == root_turn:
            q_root = node.Q
        else:
            q_root = -node.Q

        res = {
            "move": node.move.uci() if node.move else "Root",
            "visits": node.N,
            "Q": float(node.Q),
            "q_root": float(q_root),
            "turn": "white" if node.state.board.turn == chess.WHITE else "black",
            "children": [],
        }

        if current_depth < max_depth:
            # Sort children by visit count descending, only include visited children (N > 0)
            sorted_children = sorted(
                [c for c in node.children.values() if c.N > 0],
                key=lambda x: x.N,
                reverse=True,
            )
            for child in sorted_children:
                res["children"].append(node_to_dict(child, current_depth + 1))

        return res

    return node_to_dict(root, 0)
