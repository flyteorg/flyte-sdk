"""Unit tests for FlyteModelLoader in the sglang-fserve shim.

The shim imports torch and sglang at module scope and neither is installed in the test
environment, so both are replaced with stubs in ``sys.modules`` before the shim is imported.
The Flyte loader module is stubbed as well: it imports torch for its dtype table, and these
tests only need a ``SafeTensorsStreamer`` they can control.
"""

import importlib
import sys
import types
from unittest import mock

import pytest

SHIM_MODULE = "flyteplugins.sglang._model_loader.shim"
DEFAULT_WEIGHTS = [("model.embed_tokens.weight", "t0"), ("model.norm.weight", "t1")]


class _FakeDefaultModelLoader:
    def _get_weights_iterator(self, source):
        return iter(DEFAULT_WEIGHTS)


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


@pytest.fixture
def shim(monkeypatch):
    from flyteplugins.sglang._constants import SGLANG_MIN_VERSION_STR

    stubs = {
        "torch": mock.MagicMock(),
        "sglang": _module("sglang", __version__=SGLANG_MIN_VERSION_STR),
        "sglang.srt": _module("sglang.srt"),
        "sglang.srt.model_loader": _module("sglang.srt.model_loader"),
        "sglang.srt.model_loader.loader": _module(
            "sglang.srt.model_loader.loader", DefaultModelLoader=_FakeDefaultModelLoader
        ),
        "sglang.srt.configs": _module("sglang.srt.configs"),
        "sglang.srt.configs.device_config": _module("sglang.srt.configs.device_config", DeviceConfig=object),
        "sglang.srt.configs.model_config": _module("sglang.srt.configs.model_config", ModelConfig=object),
        "sglang.srt.server_args": _module("sglang.srt.server_args", prepare_server_args=mock.Mock()),
        "sglang.srt.utils": _module("sglang.srt.utils", kill_process_tree=mock.Mock()),
        "sglang.srt.server": _module("sglang.srt.server", launch_server=mock.Mock()),
        "flyte.app.extras._model_loader.loader": _module(
            "flyte.app.extras._model_loader.loader",
            SAFETENSORS_SHARDED_PATTERN="model-rank-{rank}-part-*.safetensors",
            SafeTensorsStreamer=mock.Mock(),
            prefetch=mock.AsyncMock(),
        ),
    }
    # Attribute access (``sglang.srt.model_loader.loader.X``) walks the parents, not sys.modules.
    stubs["sglang"].srt = stubs["sglang.srt"]
    stubs["sglang.srt"].model_loader = stubs["sglang.srt.model_loader"]
    stubs["sglang.srt.model_loader"].loader = stubs["sglang.srt.model_loader.loader"]

    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, SHIM_MODULE, raising=False)

    yield importlib.import_module(SHIM_MODULE)

    sys.modules.pop(SHIM_MODULE, None)


def test_falls_back_to_default_weights_when_streamer_is_unavailable(shim, monkeypatch):
    """A ``return`` in place of ``yield from`` here silently hands SGLang zero weights."""
    monkeypatch.setattr(shim, "SafeTensorsStreamer", mock.Mock(side_effect=ValueError("no streamer")))
    source = types.SimpleNamespace(prefix="")

    weights = list(shim.FlyteModelLoader()._get_weights_iterator(source))

    assert weights == DEFAULT_WEIGHTS


def test_streams_weights_with_source_prefix(shim, monkeypatch):
    streamer = mock.Mock()
    streamer.get_tensors.return_value = iter([("layer.weight", "t0"), ("layer.bias", "t1")])
    monkeypatch.setattr(shim, "SafeTensorsStreamer", mock.Mock(return_value=streamer))
    source = types.SimpleNamespace(prefix="model.")

    weights = list(shim.FlyteModelLoader()._get_weights_iterator(source))

    assert weights == [("model.layer.weight", "t0"), ("model.layer.bias", "t1")]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], 1),
        (["--model-path", "/m", "--tp-size", "4"], 4),
        (["--tensor-parallel-size=8", "--port", "8080"], 8),
        (["--tp-size", "2", "--dp-size", "4"], 2),
    ],
)
def test_tensor_parallel_size_from_server_args(shim, argv, expected):
    assert shim._tensor_parallel_size(argv) == expected


@pytest.fixture
def launch(shim, monkeypatch):
    """Run the shim's main() with streaming on and the remote checkpoint present."""
    monkeypatch.setattr(shim, "REMOTE_MODEL_PATH", "s3://bucket/model")
    monkeypatch.setattr(shim, "STREAM_SAFETENSORS", True)
    monkeypatch.setenv("FLYTE_MODEL_LOADER_STREAM_SAFETENSORS", "true")
    monkeypatch.setattr("flyte.storage.exists", mock.AsyncMock(return_value=True))
    shim.sglang.srt.model_loader.loader.DefaultModelLoader = shim.FlyteModelLoader

    def run(argv, has_shards):
        monkeypatch.setattr(sys, "argv", ["sglang-fserve", *argv])
        monkeypatch.setattr(shim, "_has_rank_shards", mock.AsyncMock(return_value=has_shards))
        shim.main()
        return shim.prefetch.await_args.kwargs["exclude_safetensors"]

    return run


def test_unsharded_checkpoint_with_tp_is_downloaded_once(shim, launch):
    """Streaming with TP needs per-rank files. Without them the whole checkpoint is downloaded
    and SGLang's own loader reads it, in this process and in the spawned rank processes."""
    import os

    assert launch(["--tp-size", "8"], has_shards=False) is False
    assert os.environ["FLYTE_MODEL_LOADER_STREAM_SAFETENSORS"] == "false"
    assert shim.sglang.srt.model_loader.loader.DefaultModelLoader is _FakeDefaultModelLoader


def test_sharded_checkpoint_with_tp_still_streams(shim, launch):
    import os

    assert launch(["--tp-size", "8"], has_shards=True) is True
    assert os.environ["FLYTE_MODEL_LOADER_STREAM_SAFETENSORS"] == "true"
    assert shim.sglang.srt.model_loader.loader.DefaultModelLoader is shim.FlyteModelLoader


def test_single_gpu_streams_without_checking_for_shards(shim, launch):
    assert launch([], has_shards=False) is True
    shim._has_rank_shards.assert_not_awaited()
