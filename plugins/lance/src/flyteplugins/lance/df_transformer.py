import functools
import typing
from pathlib import Path

import flyte.storage as storage
from flyte._utils import lazy_module
from flyte.io._dataframe.dataframe import DataFrame
from flyte.io.extend import (
    DataFrameDecoder,
    DataFrameEncoder,
    DataFrameTransformerEngine,
)
from flyteidl2.core import literals_pb2, types_pb2

if typing.TYPE_CHECKING:
    import pyarrow as pa

    import lance
else:
    lance = lazy_module("lance")
    pa = lazy_module("pyarrow")

# Format string registered with the DataFrame type system. A DataFrame with this
# format is backed by a Lance dataset directory on (possibly remote) storage.
LANCE = "lance"


def _resolve_write_uri(dataframe: DataFrame) -> str:
    """Pick the URI to write to: an explicit one on the DataFrame, or a fresh
    Flyte-managed path from the task's raw-data prefix (local temp or blob store)."""
    if dataframe.uri:
        return typing.cast(str, dataframe.uri)

    from flyte._context import internal_ctx

    return str(internal_ctx().raw_data.get_random_remote_path())


async def _storage_options_for(uri: str) -> typing.Optional[typing.Dict[str, str]]:
    """Flyte's storage settings for a URI, or None if there are none, as for a local path."""
    return (await storage.get_storage_options(uri)).options or None


class LanceToLanceDatasetDecodingHandler(DataFrameDecoder):
    """Decode a "lance" DataFrame into a live lance.LanceDataset handle.

    This is the streaming path: the dataset is opened lazily (manifest only) and
    the caller streams from it via scanner()/take()/to_batches(). Column subsetting
    is intentionally left to the caller's scanner(columns=...), which is more
    flexible for streaming than eagerly subsetting here.
    """

    def __init__(self):
        super().__init__(lance.LanceDataset, None, LANCE)

    async def decode(
        self,
        flyte_value: literals_pb2.StructuredDataset,
        current_task_metadata: literals_pb2.StructuredDatasetMetadata,
    ) -> "lance.LanceDataset":
        uri = flyte_value.uri
        return lance.dataset(uri, storage_options=await _storage_options_for(uri))


class LanceDatasetToLanceEncodingHandler(DataFrameEncoder):
    """Encode a lance.LanceDataset by copying it into Flyte-managed storage.

    The source dataset is streamed fragment-by-fragment via its RecordBatchReader,
    so this does not materialize the whole dataset in memory.
    """

    def __init__(self):
        super().__init__(lance.LanceDataset, None, LANCE)

    async def encode(
        self,
        dataframe: DataFrame,
        structured_dataset_type: types_pb2.StructuredDatasetType,
    ) -> literals_pb2.StructuredDataset:
        uri = _resolve_write_uri(dataframe)
        if not storage.is_remote(uri):
            Path(uri).parent.mkdir(parents=True, exist_ok=True)

        source = typing.cast("lance.LanceDataset", dataframe.val)
        reader = source.scanner().to_reader()
        lance.write_dataset(reader, uri, storage_options=await _storage_options_for(uri))

        structured_dataset_type.format = LANCE
        return literals_pb2.StructuredDataset(
            uri=uri,
            metadata=literals_pb2.StructuredDatasetMetadata(structured_dataset_type=structured_dataset_type),
        )


class ArrowToLanceEncodingHandler(DataFrameEncoder):
    """Encode an in-memory pyarrow.Table as a Lance dataset.

    Not registered as the default for pyarrow.Table (that stays Parquet); opt in
    with an explicit "lance" format, e.g. Annotated[DataFrame, "lance"].
    """

    def __init__(self):
        super().__init__(pa.Table, None, LANCE)

    async def encode(
        self,
        dataframe: DataFrame,
        structured_dataset_type: types_pb2.StructuredDatasetType,
    ) -> literals_pb2.StructuredDataset:
        uri = _resolve_write_uri(dataframe)
        if not storage.is_remote(uri):
            Path(uri).parent.mkdir(parents=True, exist_ok=True)

        table = typing.cast("pa.Table", dataframe.val)
        lance.write_dataset(table, uri, storage_options=await _storage_options_for(uri))

        structured_dataset_type.format = LANCE
        return literals_pb2.StructuredDataset(
            uri=uri,
            metadata=literals_pb2.StructuredDatasetMetadata(structured_dataset_type=structured_dataset_type),
        )


class LanceToArrowDecodingHandler(DataFrameDecoder):
    """Decode a "lance" DataFrame eagerly into a pyarrow.Table.

    This materializes the whole dataset in memory. For large or multimodal datasets
    (e.g. image bytes) decode to lance.LanceDataset and stream instead.
    """

    def __init__(self):
        super().__init__(pa.Table, None, LANCE)

    async def decode(
        self,
        flyte_value: literals_pb2.StructuredDataset,
        current_task_metadata: literals_pb2.StructuredDatasetMetadata,
    ) -> "pa.Table":
        uri = flyte_value.uri
        columns = None
        if current_task_metadata.structured_dataset_type and current_task_metadata.structured_dataset_type.columns:
            columns = [c.name for c in current_task_metadata.structured_dataset_type.columns]
        return lance.dataset(uri, storage_options=await _storage_options_for(uri)).to_table(columns=columns)


@functools.lru_cache(maxsize=None)
def register_lance_df_transformers():
    """Register Lance DataFrame encoders and decoders with the DataFrameTransformerEngine.

    This function is called automatically via the flyte.plugins.types entry point
    when flyte.init() is called with load_plugin_type_transformers=True (the default).
    """
    DataFrameTransformerEngine.register(LanceDatasetToLanceEncodingHandler(), default_format_for_type=True)
    DataFrameTransformerEngine.register(LanceToLanceDatasetDecodingHandler(), default_format_for_type=True)
    DataFrameTransformerEngine.register(ArrowToLanceEncodingHandler())
    DataFrameTransformerEngine.register(LanceToArrowDecodingHandler())


# Also register at module import time for backwards compatibility
register_lance_df_transformers()
