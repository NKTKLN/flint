from pathlib import Path
from unittest.mock import Mock

import matplotlib.pyplot as plt
import pytest
import torch

from flint.utils import notify
from flint.viz import plot_attention_matrix, plot_confusion_matrix


def test_telegram_request(monkeypatch: pytest.MonkeyPatch) -> None:
    post = Mock()
    monkeypatch.setattr(notify.requests, "post", post)
    monkeypatch.setattr(notify, "load_dotenv", lambda: False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    monkeypatch.delenv("TELEGRAM_PROXY", raising=False)

    notify.tg_notify("done", timeout=5, strict=True)

    post.assert_called_once_with(
        "https://api.telegram.org/bottest/sendMessage",
        json={"chat_id": "123", "text": "done"},
        timeout=5,
        proxies=None,
    )
    post.return_value.raise_for_status.assert_called_once_with()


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
