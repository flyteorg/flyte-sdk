import os
import typing
from collections import OrderedDict
from unittest.mock import MagicMock, patch

import flyte
import pytest
from flyte.io._dataframe import DataFrame
from flyte.io._dataframe.dataframe import PARQUET, DataFrameTransformerEngine
from flyte.io.extend import DataFrameEncoder
from flyte.storage import S3
from flyte.types import TypeEngine
from flyteidl2.core import literals_pb2, types_pb2

# Import polars handlers to register them
import flyteplugins.polars.df_transformer  # noqa: F401
from flyteplugins.polars.df_transformer import (
    ParquetToPolarsDecodingHandler,
    ParquetToPolarsLazyFrameDecodingHandler,
    PolarsLazyFrameToParquetEncodingHandler,
    PolarsToParquetEncodingHandler,
)

pl = pytest.importorskip("polars")

# Sample data for testing
TEST_DATA = {"name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35], "city": ["NYC", "SF", "LA"]}


@pytest.fixture
def sample_dataframe():
    """Create a sample polars DataFrame for testing."""
    return pl.DataFrame(TEST_DATA)


@pytest.fixture
def sample_lazyframe():
    """Create a sample polars LazyFrame for testing."""
    return pl.LazyFrame(TEST_DATA)


def test_types_polars_dataframe():
    """Test that polars DataFrame types are recognized."""
    pt = pl.DataFrame
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None
    # Note: format is empty string when no annotation is specified
    # The PARQUET format is set as the default during encoding
    assert lt.structured_dataset_type.format == ""
    assert lt.structured_dataset_type.columns == []


def test_types_polars_lazyframe():
    """Test that polars LazyFrame types are recognized."""
    pt = pl.LazyFrame
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None
    # Note: format is empty string when no annotation is specified
    # The PARQUET format is set as the default during encoding
    assert lt.structured_dataset_type.format == ""
    assert lt.structured_dataset_type.columns == []


def test_annotate_extraction_dataframe():
    """Test annotation extraction for polars DataFrame."""
    from flyte.io._dataframe.dataframe import extract_cols_and_format

    xyz = typing.Annotated[pl.DataFrame, "myformat"]
    a, b, c, d, e = extract_cols_and_format(xyz)
    assert a is pl.DataFrame
    assert b is None
    assert c == "myformat"
    assert d is None
    assert e is None

    # Without annotation, extract_cols_and_format returns empty string
    a, b, c, d, e = extract_cols_and_format(pl.DataFrame)
    assert a is pl.DataFrame
    assert b is None
    assert c == ""  # No format annotation
    assert d is None
    assert e is None


def test_annotate_extraction_lazyframe():
    """Test annotation extraction for polars LazyFrame."""
    from flyte.io._dataframe.dataframe import extract_cols_and_format

    xyz = typing.Annotated[pl.LazyFrame, "myformat"]
    a, b, c, d, e = extract_cols_and_format(xyz)
    assert a is pl.LazyFrame
    assert b is None
    assert c == "myformat"
    assert d is None
    assert e is None

    # Without annotation, extract_cols_and_format returns empty string
    a, b, c, d, e = extract_cols_and_format(pl.LazyFrame)
    assert a is pl.LazyFrame
    assert b is None
    assert c == ""  # No format annotation
    assert d is None
    assert e is None


def test_retrieving_encoder():
    """Test that encoders can be retrieved for polars types."""
    assert DataFrameTransformerEngine.get_encoder(pl.DataFrame, "file", PARQUET) is not None
    assert DataFrameTransformerEngine.get_encoder(pl.LazyFrame, "file", PARQUET) is not None

    # Asking for a generic means you're okay with any one registered for that
    # type assuming there's just one.
    assert DataFrameTransformerEngine.get_encoder(pl.DataFrame, "file", "") is DataFrameTransformerEngine.get_encoder(
        pl.DataFrame, "file", PARQUET
    )
    assert DataFrameTransformerEngine.get_encoder(pl.LazyFrame, "file", "") is DataFrameTransformerEngine.get_encoder(
        pl.LazyFrame, "file", PARQUET
    )


@pytest.mark.asyncio
async def test_to_literal_dataframe(ctx_with_test_raw_data_path, sample_dataframe):
    """Test encoding polars DataFrame to literal."""
    lt = TypeEngine.to_literal_type(pl.DataFrame)

    fdt = DataFrameTransformerEngine()

    lit = await fdt.to_literal(sample_dataframe, python_type=pl.DataFrame, expected=lt)
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == PARQUET
    assert lit.scalar.structured_dataset.uri is not None
    assert os.path.exists(os.path.join(lit.scalar.structured_dataset.uri, "00000"))
    assert not os.path.exists(os.path.join(lit.scalar.structured_dataset.uri, "00000.parquet"))

    # Test that we can decode it back
    restored_df = await fdt.to_python_value(lit, expected_python_type=pl.DataFrame)
    assert isinstance(restored_df, pl.DataFrame)
    assert restored_df.shape == sample_dataframe.shape
    assert restored_df.columns == sample_dataframe.columns


@pytest.mark.asyncio
async def test_to_literal_lazyframe(ctx_with_test_raw_data_path, sample_lazyframe):
    """Test encoding polars LazyFrame to literal."""
    lt = TypeEngine.to_literal_type(pl.LazyFrame)

    fdt = DataFrameTransformerEngine()

    lit = await fdt.to_literal(sample_lazyframe, python_type=pl.LazyFrame, expected=lt)
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == PARQUET
    assert lit.scalar.structured_dataset.uri is not None

    # Test that we can decode it back
    restored_lazy = await fdt.to_python_value(lit, expected_python_type=pl.LazyFrame)
    assert isinstance(restored_lazy, pl.LazyFrame)
    # Collect to compare
    restored_df = restored_lazy.collect()
    original_df = sample_lazyframe.collect()
    assert restored_df.shape == original_df.shape
    assert restored_df.columns == original_df.columns


@pytest.mark.asyncio
async def test_dataframe_roundtrip(ctx_with_test_raw_data_path, sample_dataframe):
    """Test roundtrip encoding/decoding of polars DataFrame."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.DataFrame)

    # Encode
    lit = await fdt.to_literal(sample_dataframe, python_type=pl.DataFrame, expected=lt)

    # Decode
    restored_df = await fdt.to_python_value(lit, expected_python_type=pl.DataFrame)

    # Compare
    assert restored_df.shape == sample_dataframe.shape
    assert restored_df.columns == sample_dataframe.columns
    # Compare data
    for col in sample_dataframe.columns:
        assert restored_df[col].to_list() == sample_dataframe[col].to_list()


@pytest.mark.asyncio
async def test_lazyframe_roundtrip(ctx_with_test_raw_data_path, sample_lazyframe):
    """Test roundtrip encoding/decoding of polars LazyFrame."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.LazyFrame)

    # Encode (lazy frame will be collected)
    lit = await fdt.to_literal(sample_lazyframe, python_type=pl.LazyFrame, expected=lt)

    # Decode back as lazy frame
    restored_lazy = await fdt.to_python_value(lit, expected_python_type=pl.LazyFrame)

    # Collect and compare
    restored_df = restored_lazy.collect()
    original_df = sample_lazyframe.collect()

    assert restored_df.shape == original_df.shape
    assert restored_df.columns == original_df.columns
    # Compare data
    for col in original_df.columns:
        assert restored_df[col].to_list() == original_df[col].to_list()


@pytest.mark.asyncio
async def test_dataframe_through_flyte_dataframe(ctx_with_test_raw_data_path, sample_dataframe):
    """Test using polars DataFrame through Flyte DataFrame wrapper."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.DataFrame)

    # Create Flyte DataFrame from polars DataFrame
    fdf = DataFrame.from_df(val=sample_dataframe)

    # Encode
    lit = await fdt.to_literal(fdf, python_type=pl.DataFrame, expected=lt)
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == PARQUET

    # Decode back
    restored_df = await fdt.to_python_value(lit, expected_python_type=pl.DataFrame)
    assert isinstance(restored_df, pl.DataFrame)
    assert restored_df.shape == sample_dataframe.shape


@pytest.mark.asyncio
async def test_raw_dataframe_io(ctx_with_test_raw_data_path, sample_dataframe):
    """Test using raw polars DataFrame as task input/output."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-polars-df")

    @env.task
    async def process_dataframe(df: pl.DataFrame) -> pl.DataFrame:
        # Simple transformation
        return df.with_columns((pl.col("age") + 1).alias("age_plus_one"))

    run = flyte.with_runcontext("local").run(process_dataframe, sample_dataframe)
    result = run.outputs()[0]
    assert isinstance(result, pl.DataFrame)
    assert "age_plus_one" in result.columns
    assert result.shape[0] == sample_dataframe.shape[0]


@pytest.mark.asyncio
async def test_raw_lazyframe_io(ctx_with_test_raw_data_path, sample_lazyframe):
    """Test using raw polars LazyFrame as task input/output."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-polars-lazy")

    @env.task
    async def process_lazyframe(lf: pl.LazyFrame) -> pl.LazyFrame:
        # Simple transformation - lazy evaluation
        return lf.with_columns((pl.col("age") + 1).alias("age_plus_one"))

    run = flyte.with_runcontext("local").run(process_lazyframe, sample_lazyframe)
    result = run.outputs()[0]
    assert isinstance(result, pl.LazyFrame)
    # Collect to check
    collected = result.collect()
    assert "age_plus_one" in collected.columns
    assert collected.shape[0] == sample_lazyframe.collect().shape[0]


# ============================================================================
# Tests for the storage options given to Polars
# ============================================================================

S3_CONFIG = S3(
    endpoint="http://localhost:9000",
    access_key_id="key",
    secret_access_key="secret",
    session_token="token",
    region="us-west-2",
    addressing_style="virtual",
)
S3_OPTIONS = {
    "endpoint": "http://localhost:9000",
    "access_key_id": "key",
    "secret_access_key": "secret",
    "session_token": "token",
    "region": "us-west-2",
    "virtual_hosted_style_request": "true",
    "allow_http": "true",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("config, options", [(S3_CONFIG, S3_OPTIONS), (S3(), {"allow_http": "true"})])
@pytest.mark.parametrize(
    "handler, function",
    [
        (PolarsToParquetEncodingHandler, "polars.DataFrame.write_parquet"),
        (PolarsLazyFrameToParquetEncodingHandler, "polars.LazyFrame.sink_parquet"),
        (ParquetToPolarsDecodingHandler, "polars.read_parquet"),
        (ParquetToPolarsLazyFrameDecodingHandler, "polars.scan_parquet"),
    ],
)
async def test_handlers_use_flyte_storage_options(handler, function, config, options):
    with patch("flyte.storage._storage.get_storage", return_value=config), patch(function) as polars_io:
        await _run_handler(handler())

    assert polars_io.call_args.kwargs["storage_options"] == options


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler, function",
    [
        (ParquetToPolarsDecodingHandler, "polars.read_parquet"),
        (ParquetToPolarsLazyFrameDecodingHandler, "polars.scan_parquet"),
    ],
)
async def test_decoders_retry_anonymously_without_credentials(handler, function):
    no_credentials = type("NoCredentialsError", (Exception,), {})()
    with (
        patch("flyte.storage._storage.get_storage", return_value=S3(region="us-west-2")),
        patch(function, side_effect=[no_credentials, MagicMock()]) as polars_io,
    ):
        await _run_handler(handler())

    assert [call.kwargs["storage_options"] for call in polars_io.call_args_list] == [
        {"region": "us-west-2", "allow_http": "true"},
        {"region": "us-west-2", "allow_http": "true", "skip_signature": "true"},
    ]


async def _run_handler(handler):
    """Encode to, or decode from, an S3 path."""
    uri = "s3://bucket/data"
    sd_type = types_pb2.StructuredDatasetType(format=PARQUET)
    if isinstance(handler, DataFrameEncoder):
        value = handler.python_type({"a": [1]})
        return await handler.encode(DataFrame.from_df(value, uri=uri), sd_type)
    metadata = literals_pb2.StructuredDatasetMetadata(structured_dataset_type=sd_type)
    return await handler.decode(literals_pb2.StructuredDataset(uri=uri, metadata=metadata), metadata)


# ============================================================================
# Tests for handler registration and properties
# ============================================================================


def test_handler_properties():
    """Test that handler properties are correctly set."""
    encoder = PolarsToParquetEncodingHandler()
    assert encoder.python_type is pl.DataFrame
    assert encoder.protocol is None
    assert encoder.supported_format == PARQUET

    decoder = ParquetToPolarsDecodingHandler()
    assert decoder.python_type is pl.DataFrame
    assert decoder.protocol is None
    assert decoder.supported_format == PARQUET


def test_lazyframe_handler_properties():
    """Test that LazyFrame handler properties are correctly set."""
    encoder = PolarsLazyFrameToParquetEncodingHandler()
    assert encoder.python_type is pl.LazyFrame
    assert encoder.protocol is None
    assert encoder.supported_format == PARQUET

    decoder = ParquetToPolarsLazyFrameDecodingHandler()
    assert decoder.python_type is pl.LazyFrame
    assert decoder.protocol is None
    assert decoder.supported_format == PARQUET


def test_decoder_registered():
    """Test that decoder can be retrieved for polars types."""
    assert DataFrameTransformerEngine.get_decoder(pl.DataFrame, "file", PARQUET) is not None
    assert DataFrameTransformerEngine.get_decoder(pl.LazyFrame, "file", PARQUET) is not None


# ============================================================================
# Tests for annotated types with columns
# ============================================================================


def test_types_polars_dataframe_with_columns():
    """Test that polars DataFrame with column annotations is recognized."""
    my_cols = OrderedDict(name=str, age=int, city=str)
    pt = typing.Annotated[pl.DataFrame, my_cols]
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None
    assert len(lt.structured_dataset_type.columns) == 3
    assert lt.structured_dataset_type.columns[0].name == "name"
    assert lt.structured_dataset_type.columns[1].name == "age"
    assert lt.structured_dataset_type.columns[2].name == "city"


def test_types_polars_dataframe_with_format():
    """Test that polars DataFrame with format annotation is recognized."""
    pt = typing.Annotated[pl.DataFrame, PARQUET]
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None
    assert lt.structured_dataset_type.format == PARQUET


def test_types_polars_dataframe_with_columns_and_format():
    """Test that polars DataFrame with both columns and format is recognized."""
    my_cols = OrderedDict(name=str, age=int)
    pt = typing.Annotated[pl.DataFrame, my_cols, PARQUET]
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None
    assert len(lt.structured_dataset_type.columns) == 2
    assert lt.structured_dataset_type.format == PARQUET


# ============================================================================
# Tests for column subsetting during decode
# ============================================================================


@pytest.mark.asyncio
async def test_dataframe_column_subsetting(ctx_with_test_raw_data_path, sample_dataframe):
    """Test that decoding with column annotations subsets the data."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.DataFrame)

    # Encode the full dataframe
    lit = await fdt.to_literal(sample_dataframe, python_type=pl.DataFrame, expected=lt)

    # Decode with column subset annotation
    my_cols = OrderedDict(name=str, age=int)
    annotated_type = typing.Annotated[pl.DataFrame, my_cols]
    restored_df = await fdt.to_python_value(lit, expected_python_type=annotated_type)

    # Should only have the requested columns
    assert isinstance(restored_df, pl.DataFrame)
    assert set(restored_df.columns) == {"name", "age"}


# ============================================================================
# Tests for DataFrame wrapper usage
# ============================================================================


@pytest.mark.asyncio
async def test_flyte_dataframe_open_method(ctx_with_test_raw_data_path, sample_dataframe):
    """Test using DataFrame.open() method with polars."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(DataFrame)

    # Wrap in Flyte DataFrame and encode
    fdf = DataFrame.from_df(val=sample_dataframe)
    lit = await fdt.to_literal(fdf, python_type=DataFrame, expected=lt)

    # Decode as Flyte DataFrame
    restored_fdf = await fdt.to_python_value(lit, expected_python_type=DataFrame)
    assert isinstance(restored_fdf, DataFrame)

    # Use open() method to get polars DataFrame
    polars_df = await restored_fdf.open(pl.DataFrame).all()
    assert isinstance(polars_df, pl.DataFrame)
    assert polars_df.shape == sample_dataframe.shape


# ============================================================================
# Tests for various data types
# ============================================================================


@pytest.fixture
def sample_dataframe_with_various_types():
    """Create a sample polars DataFrame with various data types."""
    import datetime

    return pl.DataFrame(
        {
            "int_col": [1, 2, 3],
            "float_col": [1.1, 2.2, 3.3],
            "str_col": ["a", "b", "c"],
            "bool_col": [True, False, True],
            "date_col": [datetime.date(2023, 1, 1), datetime.date(2023, 1, 2), datetime.date(2023, 1, 3)],
            "list_col": [[1, 2], [3, 4], [5, 6]],
        }
    )


@pytest.mark.asyncio
async def test_dataframe_with_various_types(ctx_with_test_raw_data_path, sample_dataframe_with_various_types):
    """Test roundtrip with various data types."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.DataFrame)

    # Encode
    lit = await fdt.to_literal(sample_dataframe_with_various_types, python_type=pl.DataFrame, expected=lt)

    # Decode
    restored_df = await fdt.to_python_value(lit, expected_python_type=pl.DataFrame)

    # Compare
    assert restored_df.shape == sample_dataframe_with_various_types.shape
    assert restored_df.columns == sample_dataframe_with_various_types.columns
    # Verify data integrity for simple columns
    assert restored_df["int_col"].to_list() == sample_dataframe_with_various_types["int_col"].to_list()
    assert restored_df["str_col"].to_list() == sample_dataframe_with_various_types["str_col"].to_list()
    assert restored_df["bool_col"].to_list() == sample_dataframe_with_various_types["bool_col"].to_list()


# ============================================================================
# Tests for empty DataFrames
# ============================================================================


@pytest.mark.asyncio
async def test_empty_dataframe(ctx_with_test_raw_data_path):
    """Test roundtrip with empty DataFrame."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.DataFrame)

    # Create empty DataFrame with schema
    empty_df = pl.DataFrame({"name": [], "age": []}).cast({"name": pl.Utf8, "age": pl.Int64})

    # Encode
    lit = await fdt.to_literal(empty_df, python_type=pl.DataFrame, expected=lt)

    # Decode
    restored_df = await fdt.to_python_value(lit, expected_python_type=pl.DataFrame)

    assert isinstance(restored_df, pl.DataFrame)
    assert restored_df.shape[0] == 0
    assert restored_df.columns == ["name", "age"]


@pytest.mark.asyncio
async def test_empty_lazyframe(ctx_with_test_raw_data_path):
    """Test roundtrip with empty LazyFrame."""
    fdt = DataFrameTransformerEngine()
    lt = TypeEngine.to_literal_type(pl.LazyFrame)

    # Create empty LazyFrame with schema
    empty_lf = pl.DataFrame({"name": [], "value": []}).cast({"name": pl.Utf8, "value": pl.Float64}).lazy()

    # Encode
    lit = await fdt.to_literal(empty_lf, python_type=pl.LazyFrame, expected=lt)

    # Decode
    restored_lf = await fdt.to_python_value(lit, expected_python_type=pl.LazyFrame)

    assert isinstance(restored_lf, pl.LazyFrame)
    collected = restored_lf.collect()
    assert collected.shape[0] == 0
