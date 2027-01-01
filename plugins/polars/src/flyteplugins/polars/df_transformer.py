import functools
import os
import typing
from pathlib import Path

import flyte.storage as storage
from flyte import system_logger as logger
from flyte._utils import lazy_module
from flyte.io._dataframe.dataframe import PARQUET, DataFrame
from flyte.io.extend import (
    DataFrameDecoder,
    DataFrameEncoder,
    DataFrameTransformerEngine,
)
from flyteidl2.core import literals_pb2, types_pb2

if typing.TYPE_CHECKING:
    import polars as pl
else:
    pl = lazy_module("polars")


class PolarsToParquetEncodingHandler(DataFrameEncoder):
    def __init__(self):
        super().__init__(pl.DataFrame, None, PARQUET)

    async def encode(
        self,
        dataframe: DataFrame,
        structured_dataset_type: types_pb2.StructuredDatasetType,
    ) -> literals_pb2.StructuredDataset:
        if not dataframe.uri:
            from flyte._context import internal_ctx

            ctx = internal_ctx()
            uri = str(ctx.raw_data.get_random_remote_path())
        else:
            uri = typing.cast(str, dataframe.uri)

        if not storage.is_remote(uri):
            Path(uri).mkdir(parents=True, exist_ok=True)
        path = os.path.join(uri, f"{0:05}")
        df = typing.cast(pl.DataFrame, dataframe.val)

        storage_options = (await storage.get_storage_options(path)).options
        df.write_parquet(path, storage_options=storage_options or None)

        structured_dataset_type.format = PARQUET
        return literals_pb2.StructuredDataset(
            uri=uri, metadata=literals_pb2.StructuredDatasetMetadata(structured_dataset_type=structured_dataset_type)
        )


class ParquetToPolarsDecodingHandler(DataFrameDecoder):
    def __init__(self):
        super().__init__(pl.DataFrame, None, PARQUET)

    async def decode(
        self,
        flyte_value: literals_pb2.StructuredDataset,
        current_task_metadata: literals_pb2.StructuredDatasetMetadata,
    ) -> "pl.DataFrame":
        uri = flyte_value.uri
        columns = None
        if current_task_metadata.structured_dataset_type and current_task_metadata.structured_dataset_type.columns:
            columns = [c.name for c in current_task_metadata.structured_dataset_type.columns]

        parquet_path = os.path.join(uri, f"{0:05}")
        storage_options = (await storage.get_storage_options(parquet_path)).options
        try:
            return pl.read_parquet(parquet_path, columns=columns, storage_options=storage_options or None)
        except Exception as exc:
            if exc.__class__.__name__ == "NoCredentialsError":
                logger.debug("S3 source detected, attempting anonymous S3 access")
                storage_options = {**storage_options, "skip_signature": "true"}
                return pl.read_parquet(parquet_path, columns=columns, storage_options=storage_options or None)
            else:
                raise


class PolarsLazyFrameToParquetEncodingHandler(DataFrameEncoder):
    def __init__(self):
        super().__init__(pl.LazyFrame, None, PARQUET)

    async def encode(
        self,
        dataframe: DataFrame,
        structured_dataset_type: types_pb2.StructuredDatasetType,
    ) -> literals_pb2.StructuredDataset:
        if not dataframe.uri:
            from flyte._context import internal_ctx

            ctx = internal_ctx()
            uri = str(ctx.raw_data.get_random_remote_path())
        else:
            uri = typing.cast(str, dataframe.uri)

        if not storage.is_remote(uri):
            Path(uri).mkdir(parents=True, exist_ok=True)
        path = os.path.join(uri, f"{0:05}.parquet")
        lazy_df = typing.cast(pl.LazyFrame, dataframe.val)

        # Use sink_parquet for efficient lazy writing
        storage_options = (await storage.get_storage_options(path)).options

        # TODO: support partitioning, which will entail user-defined behavior
        lazy_df.sink_parquet(path, storage_options=storage_options or None)

        structured_dataset_type.format = PARQUET
        return literals_pb2.StructuredDataset(
            uri=uri, metadata=literals_pb2.StructuredDatasetMetadata(structured_dataset_type=structured_dataset_type)
        )


class ParquetToPolarsLazyFrameDecodingHandler(DataFrameDecoder):
    def __init__(self):
        super().__init__(pl.LazyFrame, None, PARQUET)

    async def decode(
        self,
        flyte_value: literals_pb2.StructuredDataset,
        current_task_metadata: literals_pb2.StructuredDatasetMetadata,
    ) -> "pl.LazyFrame":
        uri = flyte_value.uri
        columns = None
        if current_task_metadata.structured_dataset_type and current_task_metadata.structured_dataset_type.columns:
            columns = [c.name for c in current_task_metadata.structured_dataset_type.columns]

        parquet_path = os.path.join(uri, f"{0:05}.parquet")

        storage_options = (await storage.get_storage_options(parquet_path)).options
        try:
            # TODO: support partitioning, which will entail user-defined behavior
            lf = pl.scan_parquet(parquet_path, storage_options=storage_options or None)
            if columns:
                lf = lf.select(*columns)
            return lf
        except Exception as exc:
            if exc.__class__.__name__ == "NoCredentialsError":
                logger.debug("S3 source detected, attempting anonymous S3 access")
                storage_options = {**storage_options, "skip_signature": "true"}
                lf = pl.scan_parquet(parquet_path, storage_options=storage_options or None)
                if columns:
                    lf = lf.select(*columns)
                return lf
            else:
                raise


@functools.lru_cache(maxsize=None)
def register_polars_df_transformers():
    """Register Polars DataFrame encoders and decoders with the DataFrameTransformerEngine.

    This function is called automatically via the flyte.plugins.types entry point
    when flyte.init() is called with load_plugin_type_transformers=True (the default).
    """
    DataFrameTransformerEngine.register(PolarsToParquetEncodingHandler(), default_format_for_type=True)
    DataFrameTransformerEngine.register(ParquetToPolarsDecodingHandler(), default_format_for_type=True)
    DataFrameTransformerEngine.register(PolarsLazyFrameToParquetEncodingHandler(), default_format_for_type=True)
    DataFrameTransformerEngine.register(ParquetToPolarsLazyFrameDecodingHandler(), default_format_for_type=True)


# Also register at module import time for backwards compatibility
register_polars_df_transformers()
