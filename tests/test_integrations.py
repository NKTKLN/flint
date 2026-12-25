from pathlib import Path

import matplotlib.pyplot as plt
import torch

from flint.viz import plot_attention_matrix, plot_confusion_matrix


def test_matrix_plots(tmp_path: Path) -> None:
    confusion = tmp_path / "confusion.png"
    attention = tmp_path / "attention.png"
    try:
        plot_confusion_matrix(
            torch.tensor([0, 1, 0]), torch.tensor([0, 1, 1]), str(confusion), False
        )
        plot_attention_matrix(
            ["a", "b"], ["x"], torch.tensor([[0.25, 0.75]]), attention, False
        )
        for path in (attention, confusion):
            assert path.read_bytes().startswith(b"\x89PNG")
    finally:
        plt.close("all")
