import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_losses(csv_path: str, output_path: str = "loss_plot.png") -> None:
    """
    Reads loss metrics from a CSV file and plots the value, policy, and total loss curves.

    Args:
        csv_path (str): Path to the loss_history.csv file.
        output_path (str): Path to save the output loss plot PNG file. Defaults to "loss_plot.png".
    """
    if not os.path.exists(csv_path):
        print(
            f"[Warning] Loss history file not found at {csv_path}. Skipping plot generation."
        )
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[Error] Failed to read CSV file {csv_path}: {e}")
        return

    if df.empty:
        print(
            f"[Warning] Loss history file {csv_path} is empty. Skipping plot generation."
        )
        return

    # Use a clean, modern style
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    plt.figure(figsize=(12, 6))

    # Plot curves
    plt.plot(
        df["step"],
        df["policy_loss"],
        label="Policy Loss (Masked CE)",
        color="#1f77b4",
        linewidth=1.5,
    )
    plt.plot(
        df["step"],
        df["value_loss"],
        label="Value Loss (MSE)",
        color="#ff7f0e",
        linewidth=1.5,
    )
    plt.plot(
        df["step"],
        df["total_loss"],
        label="Total Loss",
        color="#2ca02c",
        linewidth=2.0,
        linestyle="--",
    )

    # Titles and formatting
    plt.title(
        "AlphaZero Training Progress — Losses over Steps",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Loss Value", fontsize=12)
    plt.legend(fontsize=10, loc="upper right", frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()

    # Ensure parent folders exist
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Successfully generated loss plot at {output_path}")
