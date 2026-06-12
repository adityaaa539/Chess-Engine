from tqdm import tqdm
from self_play.game import SelfPlayGame


def generate_games(
    network,
    num_games: int,
    num_simulations: int,
    replay_buffer=None,
    replay_buffer_path: str = None,
    completed_offset: int = 0,
    iteration: int = 0,
    total_target: int = None,
) -> list[list]:
    """
    Generates self-play games guided by a neural network and optionally saves them to a replay buffer.

    Args:
        network: The neural network model used to guide MCTS search.
        num_games (int): Number of self-play games to generate in this call.
        num_simulations (int): Number of MCTS simulations per move.
        replay_buffer (ReplayBuffer, optional): Replay buffer to add game states to.
        replay_buffer_path (str, optional): Path to save replay buffer after each game.
        completed_offset (int): Number of games already completed from a previous interrupted run.
        iteration (int): Current training iteration number (for status tracking).
        total_target (int, optional): Total games target for this iteration (for status display).

    Returns:
        list[list]: A list of completed self-play game transitions.
    """
    if total_target is None:
        total_target = num_games + completed_offset

    all_games = []

    # Progress bar using tqdm, showing cumulative progress
    for idx in range(num_games):
        game_num = completed_offset + idx + 1
        print(
            f"\n--- Starting Self-Play Game {game_num}/{total_target} ---", flush=True
        )
        game = SelfPlayGame(network, num_simulations=num_simulations)
        game_data = game.play()
        all_games.append(game_data)
        print(
            f"--- Completed Self-Play Game {game_num}/{total_target} ({len(game_data)} positions) ---",
            flush=True,
        )

        if replay_buffer is not None:
            replay_buffer.add_game(game_data)
            # Save replay buffer after each game to prevent data loss
            if replay_buffer_path is not None:
                try:
                    replay_buffer.save(replay_buffer_path)
                except Exception as e:
                    print(f"[Warning] Failed to save replay buffer: {e}", flush=True)

        # Write progress to log file with iteration tracking
        import os, json

        os.makedirs("logs", exist_ok=True)
        try:
            with open("logs/self_play_status.json", "w") as sf:
                json.dump(
                    {
                        "iteration": iteration,
                        "completed_games": completed_offset + len(all_games),
                        "total_games": total_target,
                        "latest_game_positions": len(game_data),
                    },
                    sf,
                )
        except Exception as e:
            print(f"[Warning] Failed to write self-play status: {e}", flush=True)

    return all_games
