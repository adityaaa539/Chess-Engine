import os
import sys
import json
import yaml
import torch
import numpy as np
from chess.board import ChessBoard
from network.model import ChessNet
from network.train import Trainer
from network.scheduler import get_lr_scheduler
from network.loss_plotter import plot_losses
from self_play.replay_buffer import ReplayBuffer
from self_play.worker import generate_games


def main():
    print("====================================================")
    # Check device availability
    if torch.cuda.is_available():
        device = "cuda"
        print("Device detected: CUDA (GPU)")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("Device detected: MPS (Apple Silicon GPU)")
    else:
        device = "cpu"
        print("Device detected: CPU")
    print("====================================================\n")

    # 1. Load config.yaml with defaults
    config_path = "config.yaml"
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            try:
                config = yaml.safe_load(f)
            except Exception as e:
                print(f"[Error] Failed to read {config_path}: {e}. Using defaults.")

    # Extract parameters
    mcts_num_sims = config.get("mcts", {}).get("num_simulations", 100)

    train_config = config.get("training", {})
    self_play_games_per_iter = train_config.get("self_play_games_per_iter", 25)
    training_steps_per_iter = train_config.get("training_steps_per_iter", 500)
    batch_size = train_config.get("batch_size", 256)
    checkpoint_interval = train_config.get("checkpoint_interval", 5)
    max_replay_buffer = train_config.get("max_replay_buffer", 100000)
    checkpoint_dir = train_config.get("checkpoint_dir", "./checkpoints")
    log_dir = train_config.get("log_dir", "./logs")

    # Model config
    model_config = config.get("model", {})
    conv_filters = model_config.get("conv_filters", 256)
    residual_blocks = model_config.get("residual_blocks", 19)
    learning_rate = model_config.get(
        "learning_rate", 0.01
    )  # alpha base lr typically 0.01
    weight_decay = model_config.get("weight_decay", 0.0001)

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 2. Instantiate Model, Replay Buffer, and Optimizer
    print(
        f"Initializing ChessNet (filters={conv_filters}, blocks={residual_blocks})..."
    )
    model = ChessNet(conv_filters=conv_filters, residual_blocks=residual_blocks).to(
        device
    )

    # Initialize replay buffer
    replay_buffer = ReplayBuffer(max_size=max_replay_buffer)

    # Standard SGD with Momentum is commonly used for AlphaZero style networks
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay
    )

    scheduler = get_lr_scheduler(optimizer)
    trainer = Trainer(model=model, optimizer=optimizer, device=device, log_dir=log_dir)

    # 3. Check for checkpoints to resume from
    start_iter = 1
    latest_checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    replay_buffer_path = os.path.join(checkpoint_dir, "replay_buffer.pkl")

    if os.path.exists(latest_checkpoint_path):
        print(f"Found existing checkpoint at {latest_checkpoint_path}. Resuming...")
        try:
            checkpoint = torch.load(latest_checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            trainer.global_step = checkpoint["global_step"]
            start_iter = checkpoint["iteration"] + 1
            print(
                f"Resumed successfully. Starting from iteration {start_iter} (global step {trainer.global_step})."
            )
        except Exception as e:
            print(f"[Error] Failed to load checkpoint: {e}. Starting from scratch.")

    if os.path.exists(replay_buffer_path):
        print(f"Loading replay buffer from {replay_buffer_path}...")
        try:
            replay_buffer.load(replay_buffer_path)
            print(f"Loaded replay buffer containing {len(replay_buffer)} positions.")
        except Exception as e:
            print(f"[Error] Failed to load replay buffer: {e}.")

    # Function to save checkpoints
    def save_checkpoint(iteration):
        print(f"\n[Saving Checkpoint] Iteration {iteration}...")
        ckpt = {
            "iteration": iteration,
            "global_step": trainer.global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        # Save iteration specific checkpoint
        torch.save(
            ckpt, os.path.join(checkpoint_dir, f"checkpoint_iter_{iteration}.pt")
        )
        # Save latest checkpoint link
        torch.save(ckpt, latest_checkpoint_path)
        # Save replay buffer
        replay_buffer.save(replay_buffer_path)
        print("Checkpoint and Replay Buffer saved successfully.")

    # 4. Training Loop
    iteration = start_iter
    try:
        while True:
            print(f"\n" + "=" * 50)
            print(f" ITERATION {iteration}")
            print(f"=" * 50)

            # Step 1: Self-play data collection
            # Check for partial self-play progress from a previous interrupted run
            completed_offset = 0
            remaining_games = self_play_games_per_iter
            status_path = os.path.join(log_dir, "self_play_status.json")
            if os.path.exists(status_path):
                try:
                    with open(status_path, "r") as sf:
                        sp_status = json.load(sf)
                    if sp_status.get("iteration") == iteration and sp_status.get(
                        "completed_games", 0
                    ) < sp_status.get("total_games", 0):
                        completed_offset = sp_status["completed_games"]
                        remaining_games = self_play_games_per_iter - completed_offset
                        print(
                            f"\n[1/3] Resuming self-play: {completed_offset}/{self_play_games_per_iter} games already done. Generating {remaining_games} more (MCTS sims={mcts_num_sims})..."
                        )
                except Exception as e:
                    print(f"[Warning] Failed to load self-play status file: {e}")

            if completed_offset == 0:
                print(
                    f"\n[1/3] Generating {self_play_games_per_iter} self-play games (MCTS simulations={mcts_num_sims})..."
                )

            # We put model in eval mode during self play
            model.eval()
            if remaining_games > 0:
                generate_games(
                    network=model,
                    num_games=remaining_games,
                    num_simulations=mcts_num_sims,
                    replay_buffer=replay_buffer,
                    replay_buffer_path=replay_buffer_path,
                    completed_offset=completed_offset,
                    iteration=iteration,
                    total_target=self_play_games_per_iter,
                )
            else:
                print("All self-play games for this iteration already completed.")
            print(
                f"Self-play generation complete. Replay buffer now has {len(replay_buffer)} positions."
            )

            # Monitor VRAM (RTX 3050 4GB Laptop Guard)
            if device == "cuda":
                vram_used = torch.cuda.memory_allocated() / 1e9
                vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"VRAM: {vram_used:.1f}GB / {vram_total:.1f}GB")
                if vram_used > 3.5:
                    print("[Warning] VRAM near limit — clearing cache")
                    torch.cuda.empty_cache()

            # Clear cache between self-play phase and training phase to prevent VRAM fragmentation
            if device == "cuda":
                torch.cuda.empty_cache()

            # Step 2: Model Training
            print(
                f"\n[2/3] Training for {training_steps_per_iter} steps (batch_size={batch_size})..."
            )
            epoch_metrics = trainer.train_epoch(
                replay_buffer=replay_buffer,
                batch_size=batch_size,
                steps=training_steps_per_iter,
                scheduler=scheduler,
            )

            print(f"\n[Iteration {iteration} Metrics]")
            print(f"  Total Loss:  {epoch_metrics['total_loss']:.4f}")
            print(f"  Value Loss:  {epoch_metrics['value_loss']:.4f}")
            print(f"  Policy Loss: {epoch_metrics['policy_loss']:.4f}")
            print(f"  Current Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

            # Write iteration status to log file
            try:
                with open(os.path.join(log_dir, "iteration_status.json"), "w") as sf:
                    json.dump(
                        {
                            "iteration": iteration,
                            "total_loss": float(epoch_metrics["total_loss"]),
                            "value_loss": float(epoch_metrics["value_loss"]),
                            "policy_loss": float(epoch_metrics["policy_loss"]),
                            "learning_rate": float(scheduler.get_last_lr()[0]),
                        },
                        sf,
                    )
            except Exception as e:
                print(f"[Warning] Failed to write iteration status: {e}", flush=True)

            # Step 3: Plotting and checkpoints
            print(f"\n[3/3] Generating loss plots...")
            plot_losses(
                csv_path=trainer.csv_path,
                output_path=os.path.join(log_dir, "loss_plot.png"),
            )

            # Always save checkpoint after every iteration
            save_checkpoint(iteration)

            if iteration % checkpoint_interval == 0:
                # Thermal cooldown to prevent thermal throttling
                import time

                print("Cooling down for 60 seconds...")
                for i in range(60, 0, -1):
                    print(f"\r  Resuming in {i}s...", end="", flush=True)
                    time.sleep(1)
                print()

            # Colab disconnect guard: copy checkpoints every 5 iterations if Drive is mounted
            if iteration % 5 == 0:
                drive_path = "/content/drive/MyDrive/mini-alphazero/checkpoints/"
                if os.path.exists(drive_path):
                    try:
                        import shutil

                        shutil.copytree(checkpoint_dir, drive_path, dirs_exist_ok=True)
                        print(f"Backed up checkpoints to Google Drive: {drive_path}")
                    except Exception as e:
                        print(
                            f"[Warning] Failed to back up checkpoints to Google Drive: {e}"
                        )

            if iteration == 5:
                print("\nReached target iteration 5. Stopping training gracefully.")
                break
            iteration += 1

    except KeyboardInterrupt:
        print("\n\n[Warning] Training interrupted by user (KeyboardInterrupt).")
        save_checkpoint(iteration)
        print("Exiting training process gracefully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
