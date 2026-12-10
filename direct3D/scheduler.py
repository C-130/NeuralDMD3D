import jax
import jax.numpy as jnp
from typing import Any

class PlateauScheduler:
    """
    Reduce-on-plateau scheduler compatible with Optax.

    Usage:
        sched = PlateauScheduler(initial_lr=1e-3)
        lr = sched.step(val_loss)
    """

    def __init__(self, *, initial_lr: float, factor: float = 0.5,
                 patience: int = 2000, min_lr: float = 1e-8):
        self.lr = initial_lr
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.best = jnp.inf
        self.tick = 0

    def step(self, current_loss: float) -> float:
        if current_loss < self.best:
            self.best = current_loss
            self.tick = 0
        else:
            self.tick += 1
        if self.tick >= self.patience:
            new_lr = max(self.lr * self.factor, self.min_lr)
            if new_lr < self.lr:
                print(f"[Plateau] lr: {self.lr:.2e} → {new_lr:.2e}", flush=True)
                self.lr = new_lr
            self.tick = 0
        return self.lr

    def get_lr(self) -> float:
        return self.lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "factor": self.factor,
            "patience": self.patience,
            "min_lr": self.min_lr,
            "best": self.best,
            "tick": self.tick,
        }

    @classmethod
    def load_state_dict(cls, state_dict: dict[str, Any]) -> "PlateauScheduler":
        scheduler = cls(initial_lr=state_dict["lr"])
        scheduler.factor = state_dict["factor"]
        scheduler.patience = state_dict["patience"]
        scheduler.min_lr = state_dict["min_lr"]
        scheduler.best = state_dict["best"]
        scheduler.tick = state_dict["tick"]
        return scheduler
