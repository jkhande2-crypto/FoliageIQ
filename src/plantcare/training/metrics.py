"""Per-epoch loss/accuracy accumulation, shared by train and eval loops."""

from dataclasses import dataclass


@dataclass
class EpochMetrics:
    loss_sum: float = 0.0
    correct: int = 0
    total: int = 0

    def update(self, loss: float, correct: int, batch_size: int) -> None:
        self.loss_sum += loss * batch_size
        self.correct += correct
        self.total += batch_size

    @property
    def avg_loss(self) -> float:
        return self.loss_sum / self.total if self.total else 0.0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0
