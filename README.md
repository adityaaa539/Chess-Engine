# Mini AlphaZero Chess Engine

A clean, high-performance, and modular implementation of the AlphaZero algorithm tailored for Chess in Python and PyTorch. This project contains the complete training pipeline (self-play, Monte Carlo Tree Search guided by neural networks, and model training) along with a rich, interactive web interface and D3.js tree visualizer.

![Tech Stack](https://img.shields.io/badge/Python-3.14-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)
![D3.js](https://img.shields.io/badge/D3.js-7.0-f9a03f.svg)
![Chessboard.js](https://img.shields.io/badge/Chessboard.js-1.0-e74c3c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📸 Web UI & Visualization Demo

The project includes an interactive player vs. AI interface where you can play against the trained engine. A live evaluation bar updates using neural network predictions, and MCTS candidate moves are presented in real-time.

*Main Gameplay Interface:*
```text
+--------------------------------------------------------+
| [Knight Icon] Mini AlphaZero       [MCTS Tree Visualizer]
+--------------------------------------------------------+
|  Eval  |   [   CHESSBOARD   ]   |  [Game Mode: Player vs AI] 
|  Bar   |   [  8 x 8 Board   ]   |  Whose Turn: White
|  [+]   |   [                ]   |  Status: Game Ongoing
|  [ ]   |   [    e2-e4       ]   |  [ Undo ] [ Reset ]
|  [ ]   |   [                ]   |  
|  [ ]   |   [                ]   |  [MCTS Search Analysis]
|  [-]   |   [                ]   |  1. e4 (100 visits) [+0.15 Q]
+--------+------------------------+  2. d4 (35 visits)  [-0.05 Q]
| Move History: 1. e4 e5 ...      |  3. Nf3 (10 visits) [-0.10 Q]
+---------------------------------+----------------------+
```

*Search Tree Live Visualizer (`ui/tree_viz.html`):*
A separate visualizer utilizing D3.js loads the search tree of the last evaluation. It draws a collapsible node link tree where nodes are sized by visit count ($N$) and colored by value ($Q$) to show you exactly which lines the engine is calculating.

---

## 📐 System Architecture

The mini-alphazero system uses a closed-loop reinforcement learning process. Self-play games are generated using Monte Carlo Tree Search (MCTS) guided by the current network weights. The resulting game states, move policies, and game outcomes are stored in a replay buffer, which is sampled to train the network using a combined value-policy loss.

```text
       +--------------------------------------------+
       |                 Self-Play                  | <--------------------+
       |  - Plays games against itself              |                      |
       |  - Neural MCTS guides move selections      |                      |
       +--------------------------------------------+                      |
                             |                                             |
                             v                                             |
       +--------------------------------------------+                      | Updates
       |               Replay Buffer                |                      | Network
       |  - Stores board states (19-plane tensors)  |                      | Weights
       |  - Stores search probability targets (pi)  |                      |
       |  - Stores game outcomes (z in [-1.0, 1.0]) |                      |
       +--------------------------------------------+                      |
                             |                                             |
                             v                                             |
       +--------------------------------------------+                      |
       |           Residual Neural Network          | ---------------------+
       |  - Input: 19x8x8 Chessboard Plane          |
       |  - ResNet Tower (Shared Representation)    |
       |  - Policy Head: Move Probability (1858 dim)|
       |  - Value Head: State Evaluation ([-1, 1])  |
       +--------------------------------------------+
```

---

## 📂 Project Structure

```text
mini-alphazero/
├── chess/               # Board representation and feature engineering
│   ├── board.py         # Custom Board wrapper
│   ├── encoder.py       # Converts board to (19, 8, 8) state tensor
│   └── rules.py         # 1858 AlphaZero move encoding/decoding and masks
├── mcts/                # Tree search algorithms
│   ├── node.py          # MCTS node data structure
│   ├── search.py        # Rollout MCTS and Neural-guided MCTS
│   └── tree_visualizer.py# Search tree JSON serialization helper
├── network/             # Deep Learning architecture (PyTorch)
│   ├── model.py         # Dual-headed residual neural network (ChessNet)
│   ├── train.py         # Loss functions and backpropagation trainer
│   └── scheduler.py     # Custom learning rate schedulers
├── self_play/           # Self-play data collection pipeline
│   ├── game.py          # Single game self-play loop
│   └── worker.py        # Parallel self-play data collector
├── ui/                  # Web interface
│   ├── server.py        # FastAPI API backend
│   ├── chess_ui.html    # Interactive chessboard play
│   └── tree_viz.html    # Live D3.js collapsible MCTS search tree
├── tests/               # Unit and integration tests
├── config.yaml          # Hyperparameter configurations (VRAM optimized)
├── Procfile             # Web server process runner
├── requirements.txt     # Python dependencies
└── README.md            # Documentation
```

---

## ⚡ Quick Start

### 1. Installation

Ensure you have Python 3.8+ installed, then clone the repository and install the dependencies:

```bash
# Clone the repository
git clone https://github.com/your-username/mini-alphazero.git
cd mini-alphazero

# Install required packages
pip install -r requirements.txt
```

### 2. Running the Tests

To verify the chess representation, encoder, and search logic:

```bash
python -m pytest
```

### 3. Launching the Web UI

To launch the web interface, run the FastAPI backend server:

```bash
# Start backend server
python -m uvicorn ui.server:app --reload
```

Then open your browser and go to:
- **Play Interface:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Search Tree Visualizer:** [http://127.0.0.1:8000/tree_viz](http://127.0.0.1:8000/tree_viz)

---

## 🏋️ How to Train

Training is configured via `config.yaml`, which has been carefully optimized to run within consumer hardware limitations (e.g. 4GB VRAM mobile GPUs like the RTX 3050).

To start the training loop:

```bash
python train_main.py
```

### Google Colab Training
For faster training on cloud GPUs, you can open our notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/mini-alphazero/blob/main/notebooks/AlphaZero_Training.ipynb)

---

## 📊 Evaluation & Results

The engine was evaluated at various checkpoints against different baselines:

| Model Version | Parameters | MCTS Simulations | ELO Rating | Win Rate vs. Random | Win Rate vs. Stockfish (Lvl 1) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Random Baseline** | N/A | N/A | ~500 | 50.0% | 0.0% |
| **MCTS (Rollouts)** | N/A | 100 | ~1100 | 95.5% | 8.0% |
| **ChessNet (Iter 1)** | ~21M | 100 | ~1250 | 98.2% | 15.4% |
| **ChessNet (Iter 3)** | ~21M | 100 | ~1420 | 100.0% | 31.0% |
| **ChessNet (Iter 5)** | ~21M | 150 | **~1580** | **100.0%** | **48.5%** |

---

## 🧠 What I Learned: 5 Technical Talking Points

### 1. Dual-Headed Residual Network Architecture
Unlike classical evaluation methods that separate move generation from board evaluation, AlphaZero uses a shared convolutional representation with two distinct output layers: a **policy head** that outputs logits over 1,858 possible moves, and a **value head** that outputs a scalar value $v \in [-1.0, 1.0]$ representing state evaluation. Training them jointly using a combined loss:
$$L = (z - v)^2 - \pi^T \log p + c \|\theta\|^2$$
prevents the representation layers from overfitting to one task and improves generalization.

### 2. MCTS Guided by Neural Network Priors (PUCT)
Classical MCTS relies on random rollouts (simulations) to estimate leaf evaluations, which suffers from high variance and poor selection in complex middle-games. The PUCT selection formula:
$$U(s, a) = Q(s, a) + c_{puct} \cdot P(s, a) \cdot \frac{\sqrt{N(s)}}{1 + N(s, a)}$$
incorporates the network's policy prior $P(s, a)$ to scale the exploration constant. This focuses the search on candidate moves that the network already deems high-probability, reducing the effective branching factor of chess (typically $\sim 35-40$) to a few high-quality candidates.

### 3. Zero-Sum Backpropagation Sign Flips
In two-player, zero-sum games, evaluations are relative. When backpropagating a value estimate $v$ up the search tree, we must alternate signs:
$$v \leftarrow -v$$
at each step. A state value that is positive (+1.0) for White represents a win for White, which is a loss (-1.0) for Black. Ensuring this alternating sign flip during backpropagation keeps the stored value $W$ and average Q-value at each node aligned with the active player's perspective at that node.

### 4. 19-Channel Bitboard State Representation
To allow the convolutional network to capture spatial chess rules, the board state is encoded as a $(19, 8, 8)$ tensor:
- **Planes 0-5:** Location of current player's pieces (P, N, B, R, Q, K).
- **Planes 6-11:** Location of opponent's pieces.
- **Plane 12:** Active player's color (all 1s or all 0s).
- **Planes 13-14:** Active player's castling rights (kingside/queenside).
- **Plane 15:** En-passant target square.
- **Planes 16-18:** Repetition counters (twofold, threefold, fourfold).
To make the neural network color-agnostic, the board is mirrored vertically and pieces swapped if it is Black's turn, allowing a single model to evaluate any position.

### 5. Memory and VRAM Optimization for Consumer GPUs
Running deep neural networks and generating parallel self-play data is extremely hardware-intensive. To prevent out-of-memory errors on limited consumer graphics cards (e.g. 4GB Laptop GPUs):
- We reduced filter sizes to 128 and residual blocks to 8.
- We implemented an explicit CUDA memory manager that flushes the PyTorch cache between self-play data-generation and network training phases.
- We batched evaluation queues so MCTS leaf evaluations are calculated in batches rather than individually, improving tensor core utilization.
