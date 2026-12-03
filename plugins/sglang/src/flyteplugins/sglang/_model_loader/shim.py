import argparse
import logging
import os
import sys
from typing import Generator

import torch
from flyte.app.extras._model_loader.config import (
    LOCAL_MODEL_PATH,
    REMOTE_MODEL_PATH,
    STREAM_SAFETENSORS,
)
from flyte.app.extras._model_loader.loader import SAFETENSORS_SHARDED_PATTERN, SafeTensorsStreamer, prefetch

from flyteplugins.sglang._constants import SGLANG_MIN_VERSION, SGLANG_MIN_VERSION_STR

try:
    import sglang
except ImportError:
    raise ImportError(
        f"sglang is not installed. Please install 'sglang>={SGLANG_MIN_VERSION_STR}', to use the model loader."
    )

if tuple([int(part) for part in sglang.__version__.split(".") if part.isdigit()]) < SGLANG_MIN_VERSION:
    raise ImportError(
        f"sglang version >={SGLANG_MIN_VERSION_STR} required, but found {sglang.__version__}. Please upgrade sglang."
    )

import sglang.srt.model_loader.loader
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import kill_process_tree

try:
    from sglang.srt.server import launch_server
except (ModuleNotFoundError, AttributeError, ImportError):
    try:
        from sglang.launch_server import launch_server
    except (ModuleNotFoundError, AttributeError, ImportError):
        from sglang.launch_server import run_server as launch_server


logger = logging.getLogger(__name__)

_OrigDefaultModelLoader = sglang.srt.model_loader.loader.DefaultModelLoader


class FlyteModelLoader(_OrigDefaultModelLoader):
    """Custom model loader for streaming model weights from object storage."""

    def _get_weights_iterator(self, source) -> Generator[tuple[str, torch.Tensor], None, None]:
        # Try to load weights using the Flyte SafeTensorsStreamer. Fallback to the default loader otherwise.
        try:
            streamer = SafeTensorsStreamer(REMOTE_MODEL_PATH, LOCAL_MODEL_PATH)
        except ValueError:
            yield from super()._get_weights_iterator(source)
        else:
            for name, tensor in streamer.get_tensors():
                yield source.prefix + name, tensor

    def download_model(self, model_config: ModelConfig) -> None:
        # This model loader supports streaming only
        pass

    def _load_sharded_model(self, *, model_config: ModelConfig, device_config: DeviceConfig) -> torch.nn.Module:
        # Forked from: https://github.com/sgl-project/sglang/blob/1c4e0d2445311f2e635e9dab5a660d982731ad20/python/sglang/srt/model_loader/loader.py#L564
        from sglang.srt.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            model_parallel_is_initialized,
        )
        from sglang.srt.model_loader.loader import (
            ShardedStateLoader,
            _initialize_model,
        )
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        # Sanity checks
        if model_parallel_is_initialized():
            tensor_parallel_size = get_tensor_model_parallel_world_size()
            rank = get_tensor_model_parallel_rank()
        else:
            tensor_parallel_size = 1
            rank = 0
        if rank >= tensor_parallel_size:
            raise ValueError(f"Invalid rank {rank} for tensor parallel size {tensor_parallel_size}")
        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(model_config, self.load_config)
                for _, module in model.named_modules():
                    quant_method = getattr(module, "quant_method", None)
                    if quant_method is not None:
                        quant_method.process_weights_after_loading(module)
            state_dict = ShardedStateLoader._filter_subtensors(model.state_dict())
            streamer = SafeTensorsStreamer(
                REMOTE_MODEL_PATH,
                LOCAL_MODEL_PATH,
                rank=rank,
                tensor_parallel_size=tensor_parallel_size,
            )
            for name, tensor in streamer.get_tensors():
                # If loading with LoRA enabled, additional padding may
                # be added to certain parameters. We only load into a
                # narrowed view of the parameter data.
                param_data = state_dict[name].data
                param_shape = state_dict[name].shape
                for dim, size in enumerate(tensor.shape):
                    if size < param_shape[dim]:
                        param_data = param_data.narrow(dim, 0, size)
                if tensor.shape != param_shape:
                    logger.warning(
                        "loading tensor of shape %s into parameter '%s' of shape %s",
                        tensor.shape,
                        name,
                        param_shape,
                    )
                param_data.copy_(tensor)
                state_dict.pop(name)
            if state_dict:
                raise ValueError(f"Missing keys {tuple(state_dict)} in loaded state!")
        return model.eval()

    def load_model(self, *, model_config: ModelConfig, device_config: DeviceConfig) -> torch.nn.Module:
        from sglang.srt.distributed import get_tensor_model_parallel_world_size

        logger.info("Loading model with FlyteModelLoader")
        if get_tensor_model_parallel_world_size() > 1:
            return self._load_sharded_model(model_config=model_config, device_config=device_config)
        else:
            return super().load_model(model_config=model_config, device_config=device_config)


# Monkeypatch the default model loader when streaming is enabled
if REMOTE_MODEL_PATH and STREAM_SAFETENSORS:
    sglang.srt.model_loader.loader.DefaultModelLoader = FlyteModelLoader


async def _get_model_files(stream_safetensors: bool = STREAM_SAFETENSORS):
    import flyte.storage as storage

    if not await storage.exists(REMOTE_MODEL_PATH):
        raise FileNotFoundError(f"Model path not found: {REMOTE_MODEL_PATH}")

    await prefetch(
        REMOTE_MODEL_PATH,
        LOCAL_MODEL_PATH,
        exclude_safetensors=stream_safetensors,
    )


def _tensor_parallel_size(argv: list[str]) -> int:
    """The tensor-parallel size the server args ask for, read without building SGLang's ServerArgs.

    ``prepare_server_args`` can read the model's config from ``--model-path``, which isn't on
    disk until the download it decides on has run.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--tp-size", "--tensor-parallel-size", dest="tp_size", type=int, default=1)
    args, _ = parser.parse_known_args(argv)
    return args.tp_size


async def _has_rank_shards(tensor_parallel_size: int) -> bool:
    """Whether the remote checkpoint is pre-sharded per rank, which streaming with TP needs."""
    streamer = SafeTensorsStreamer(
        REMOTE_MODEL_PATH, LOCAL_MODEL_PATH, rank=0, tensor_parallel_size=tensor_parallel_size
    )
    try:
        await streamer._list_safetensors_files_with_pattern(SAFETENSORS_SHARDED_PATTERN.format(rank=0))
    except ValueError:
        return False
    return True


def _stop_streaming() -> None:
    """Load the weights from local files with SGLang's own loader, here and in the rank processes.

    The rank processes are spawned and import this module again, so the environment variable,
    read at import, keeps them from installing the streaming loader.
    """
    os.environ["FLYTE_MODEL_LOADER_STREAM_SAFETENSORS"] = "false"
    sglang.srt.model_loader.loader.DefaultModelLoader = _OrigDefaultModelLoader


def main():
    import asyncio

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info(f"REMOTE_MODEL_PATH: {REMOTE_MODEL_PATH}")
    logger.info(f"LOCAL_MODEL_PATH: {LOCAL_MODEL_PATH}")
    logger.info(f"STREAM_SAFETENSORS: {STREAM_SAFETENSORS}")

    # Prefetch the model
    if REMOTE_MODEL_PATH:
        stream_safetensors = STREAM_SAFETENSORS
        tensor_parallel_size = _tensor_parallel_size(sys.argv[1:])
        if stream_safetensors and tensor_parallel_size > 1 and not asyncio.run(_has_rank_shards(tensor_parallel_size)):
            # Streaming with TP reads each rank's own pre-sharded files, and this checkpoint has
            # none. Download it once instead, and let every rank load its shard from local files.
            logger.warning(
                f"{REMOTE_MODEL_PATH} is not sharded per rank, which streaming with tensor parallel "
                f"size {tensor_parallel_size} needs. Downloading the whole checkpoint to {LOCAL_MODEL_PATH} "
                "instead, so that directory needs room for all of it. Prefetch with a shard_config to stream."
            )
            stream_safetensors = False
            _stop_streaming()
        logger.info("Prefetching model files...")
        asyncio.run(_get_model_files(stream_safetensors))

    server_args = prepare_server_args(sys.argv[1:])
    try:
        launch_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
