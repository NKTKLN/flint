import importlib
from pathlib import Path

import pytest

from flint.viz import plot_training_history


@pytest.mark.parametrize(
    "name",
    [
        "flint",
        "flint.data",
        "flint.distributed",
        "flint.metrics",
        "flint.losses",
        "flint.utils",
        "flint.viz",
    ],
)
def test_exports(name: str) -> None:
    module = importlib.import_module(name)
    for symbol in module.__all__:
        assert hasattr(module, symbol), symbol


def test_loss_plot(tmp_path: Path) -> None:

    output = tmp_path / "loss.png"
    plot_training_history([1.0, 0.5], [1.1, 0.6], filename=output, show_fig=False)
    assert output.read_bytes().startswith(b"\x89PNG")
