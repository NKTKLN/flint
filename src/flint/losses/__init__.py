"""Loss functions bundled with the trainer settings they require."""

from flint.losses.token import LossBundle, make_token_loss

__all__ = [
    "LossBundle",
    "make_token_loss",
]
