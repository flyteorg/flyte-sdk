import io

from rich.console import Console

from flyte import _status
from flyte._status import status


def _emit_rich(monkeypatch, message: str) -> str:
    buf = io.StringIO()
    monkeypatch.setattr(
        "rich.console.Console",
        lambda **_: Console(file=buf, width=300, force_terminal=True, legacy_windows=False),
    )
    monkeypatch.setattr(_status, "get_output_mode", lambda: "rich")
    status.step(message)
    return buf.getvalue()


def test_rich_status_keeps_bracketed_text(monkeypatch):
    out = _emit_rich(monkeypatch, "Installing flyte[pandas] from [/data/wheels]")
    assert "Installing flyte[pandas] from [/data/wheels]" in out


def test_rich_status_still_links_urls(monkeypatch):
    out = _emit_rich(monkeypatch, "Started build at: https://example.com/runs/r1")
    assert "https://example.com/runs/r1" in out
    assert "\x1b]8;" in out  # OSC 8 hyperlink
