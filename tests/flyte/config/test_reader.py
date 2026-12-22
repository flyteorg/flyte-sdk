import io
import logging
import pathlib

import pytest
from rich.console import Console
from rich.logging import RichHandler

from flyte._logging import logger
from flyte.config._config import LocalConfig, PlatformConfig
from flyte.config._reader import read_file_if_exists


@pytest.mark.parametrize(
    ("value", "expected"), [("false", False), ("False", False), ("0", False), ("true", True), ("1", True)]
)
def test_bool_config_env_vars_are_parsed(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    """An env var is always a string, so `FLYTE_ADMIN_INSECURE=false` must not be truthy."""
    for name in ("FLYTE_ADMIN_INSECURE", "FLYTE_ADMIN_INSECURESKIPVERIFY", "FLYTE_LOCAL_PERSISTENCE"):
        monkeypatch.setenv(name, value)

    platform = PlatformConfig.auto(None)
    local = LocalConfig.auto(None)

    assert platform.insecure is expected
    assert platform.insecure_skip_verify is expected
    assert local.persistence is expected


def test_read_file_if_exists_debug_log_renders_under_rich_markup(tmp_path: pathlib.Path) -> None:
    """Regression: the debug log embeds the file path inside square brackets. Under
    rich>=15 the markup parser strictly rejects `[/path]` as a closing tag with no
    matching opener, raising MarkupError and crashing the caller. The call site
    must escape the surrounding brackets so the message renders cleanly when a
    RichHandler with markup=True is installed (matches flyte._logging setup).
    """
    buf = io.StringIO()
    handler = RichHandler(
        console=Console(file=buf, force_terminal=False, width=400, color_system=None),
        markup=True,
        show_time=False,
        show_path=False,
        show_level=False,
    )
    prior_level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        target = tmp_path / "secret"
        target.write_text("dummy")

        # Would raise rich.errors.MarkupError if the path's leading `/` made
        # the bracketed segment look like a closing tag.
        assert read_file_if_exists(str(target)) == "dummy"

        output = buf.getvalue()
        assert f"[{target}]" in output
    finally:
        logger.removeHandler(handler)
        logger.setLevel(prior_level)
