"""Trainer variants that change how the loop reads a batch or calls the model."""

from flint.engine.trainers.teacher_forcing import (
    TeacherForcingParts,
    TeacherForcingTrainer,
)

__all__ = ["TeacherForcingParts", "TeacherForcingTrainer"]
