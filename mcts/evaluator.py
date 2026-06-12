import threading
import time
import numpy as np
from chess.board import ChessBoard
from chess.encoder import BoardEncoder
from chess.rules import get_legal_move_mask


class BatchEvaluator:
    """
    A batch evaluator that queues multiple chess board positions and evaluates them
    together in a batch using the neural network to optimize GPU/CPU utilization.
    """

    def __init__(self, network, batch_size: int = 8, timeout_ms: float = 5.0):
        self.network = network
        self.batch_size = batch_size
        self.timeout_ms = timeout_ms / 1000.0  # Convert to seconds

        self.queue = []
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

        self.worker_thread = None
        self.running = False

    def start(self):
        """Starts the background batching worker thread."""
        with self.lock:
            if not self.running:
                self.running = True
                self.worker_thread = threading.Thread(
                    target=self._worker_loop, daemon=True
                )
                self.worker_thread.start()

    def stop(self):
        """Stops the background batching worker thread."""
        with self.lock:
            if self.running:
                self.running = False
                self.condition.notify_all()
        if self.worker_thread:
            self.worker_thread.join()
            self.worker_thread = None

    def evaluate(self, board: ChessBoard) -> tuple[np.ndarray, float]:
        """
        Queues a position for evaluation, waits for the batch to be processed,
        and returns the policy probabilities and value.

        Args:
            board (ChessBoard): The board position to evaluate.

        Returns:
            tuple[np.ndarray, float]: Policy probabilities (1858,) and scalar Value.
        """
        if not self.running:
            self.start()

        my_event = threading.Event()
        result_holder = {}

        # Handle encoding internally
        encoded_state = BoardEncoder.encode(board.board)
        legal_mask = get_legal_move_mask(board.board)

        with self.lock:
            self.queue.append(
                {
                    "encoded": encoded_state,
                    "mask": legal_mask,
                    "event": my_event,
                    "result": result_holder,
                }
            )
            # Notify the worker thread that a new item is available
            self.condition.notify_all()

        # Wait for the worker thread to process the batch and set the event
        my_event.wait()

        return result_holder["policy_probs"], result_holder["value"]

    def _worker_loop(self):
        while True:
            batch_to_process = []
            with self.lock:
                # Wait until there are items in the queue
                while self.running and len(self.queue) == 0:
                    self.condition.wait()

                if not self.running and len(self.queue) == 0:
                    break

                # We have at least one item. Now wait up to timeout_ms to see if more arrive
                start_time = time.time()
                while (
                    len(self.queue) < self.batch_size
                    and (time.time() - start_time) < self.timeout_ms
                ):
                    remaining = self.timeout_ms - (time.time() - start_time)
                    if remaining <= 0:
                        break
                    self.condition.wait(timeout=remaining)
                    if not self.running:
                        break

                size = min(len(self.queue), self.batch_size)
                if size > 0:
                    batch_to_process = self.queue[:size]
                    self.queue = self.queue[size:]

            if batch_to_process:
                self._process_batch(batch_to_process)

            if not self.running:
                # Process any leftover items before exiting
                with self.lock:
                    if len(self.queue) == 0:
                        break

    def _process_batch(self, batch):
        # Extract encoded arrays and masks
        encoded_batch = np.stack([item["encoded"] for item in batch])
        legal_masks = [item["mask"] for item in batch]

        # Evaluate the entire batch together
        policy_probs_batch, values_batch = self.network.forward_batch(
            encoded_batch, legal_masks
        )

        # Distribute results back to the waiting threads
        for i, item in enumerate(batch):
            item["result"]["policy_probs"] = policy_probs_batch[i]
            item["result"]["value"] = float(values_batch[i])
            item["event"].set()
