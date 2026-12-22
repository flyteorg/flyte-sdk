import typing
from collections import OrderedDict

import pytest
from flyteidl2.core import types_pb2
from fsspec.utils import get_protocol

import flyte
import flyte.storage as storage
from flyte.io._dataframe import lazy_import_dataframe_handler
from flyte.io._dataframe.dataframe import (
    PARQUET,
    DataFrame,
    DataFrameEncoder,
    DataFrameTransformerEngine,
    extract_cols_and_format,
)
from flyte.io._hashing_io import HashFunction, HashMethod
from flyte.types import TypeEngine

lazy_import_dataframe_handler()

pd = pytest.importorskip("pandas")

# Sample data for testing
TEST_DATA = {"name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35], "city": ["NYC", "SF", "LA"]}
DATAFRAME_TAG = f"{pd.DataFrame.__module__}.{pd.DataFrame.__qualname__}"


@pytest.fixture
def sample_dataframe():
    """Create a sample pandas DataFrame for testing."""
    return pd.DataFrame(TEST_DATA)


def test_protocol():
    assert get_protocol("s3://my-s3-bucket/file") == "s3"
    assert get_protocol("/file") == "file"


def test_types_pandas():
    pt = pd.DataFrame
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None
    assert lt.structured_dataset_type.format == ""
    assert lt.structured_dataset_type.columns == []

    pt = typing.Annotated[pd.DataFrame, "csv"]
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type.format == "csv"


def test_annotate_extraction():
    xyz = typing.Annotated[pd.DataFrame, "myformat"]
    a, b, c, d, e = extract_cols_and_format(xyz)
    assert a is pd.DataFrame
    assert b is None
    assert c == "myformat"
    assert d is None
    assert e is None

    a, b, c, d, e = extract_cols_and_format(pd.DataFrame)
    assert a is pd.DataFrame
    assert b is None
    assert c == ""
    assert d is None
    assert e is None


def test_annotate_extraction_with_hash_function():
    """Test that HashFunction can be extracted from type annotations."""

    def hash_pandas_df(df: pd.DataFrame) -> str:
        return str(pd.util.hash_pandas_object(df).sum())

    hash_method = HashFunction.from_fn(hash_pandas_df)
    xyz = typing.Annotated[pd.DataFrame, hash_method]
    a, b, c, d, e = extract_cols_and_format(xyz)
    assert a is pd.DataFrame
    assert b is None
    assert c == ""
    assert d is None
    assert isinstance(e, HashMethod)
    assert e is hash_method

    # Test with multiple annotations including hash_method
    my_cols = OrderedDict(x=int, y=str)
    xyz = typing.Annotated[pd.DataFrame, my_cols, "parquet", hash_method]
    a, b, c, d, e = extract_cols_and_format(xyz)
    assert a is pd.DataFrame
    assert b == my_cols
    assert c == "parquet"
    assert d is None
    assert isinstance(e, HashMethod)
    assert e is hash_method


def test_types_annotated():
    my_cols = OrderedDict(w=typing.Dict[str, typing.Dict[str, int]], x=typing.List[typing.List[int]], y=int, z=str)
    pt = typing.Annotated[pd.DataFrame, my_cols]
    lt = TypeEngine.to_literal_type(pt)
    assert len(lt.structured_dataset_type.columns) == 4
    assert (
        lt.structured_dataset_type.columns[0].literal_type.map_value_type.map_value_type.simple
        == types_pb2.SimpleType.INTEGER
    )
    assert (
        lt.structured_dataset_type.columns[1].literal_type.collection_type.collection_type.simple
        == types_pb2.SimpleType.INTEGER
    )
    assert lt.structured_dataset_type.columns[2].literal_type.simple == types_pb2.SimpleType.INTEGER
    assert lt.structured_dataset_type.columns[3].literal_type.simple == types_pb2.SimpleType.STRING

    pt = typing.Annotated[pd.DataFrame, OrderedDict(a=None)]
    with pytest.raises(AssertionError, match="type None is currently not supported by DataFrame"):
        TypeEngine.to_literal_type(pt)


def test_types_sd():
    my_cols = OrderedDict(w=typing.Dict[str, typing.Dict[str, int]], x=typing.List[typing.List[int]], y=int, z=str)
    pt = DataFrame
    lt = TypeEngine.to_literal_type(pt)
    assert lt.structured_dataset_type is not None

    pt = typing.Annotated[DataFrame, my_cols]
    lt = TypeEngine.to_literal_type(pt)
    assert len(lt.structured_dataset_type.columns) == 4

    pt = typing.Annotated[DataFrame, my_cols, "csv"]
    lt = TypeEngine.to_literal_type(pt)
    assert len(lt.structured_dataset_type.columns) == 4
    assert lt.structured_dataset_type.format == "csv"

    pt = typing.Annotated[DataFrame, {}, "csv"]
    lt = TypeEngine.to_literal_type(pt)
    assert len(lt.structured_dataset_type.columns) == 0
    assert lt.structured_dataset_type.format == "csv"


@pytest.mark.asyncio
async def test_passthrough_df_no_io_pure_local(sample_dataframe):
    """
    Take in a DF and return it directly. This is purely local, shouldn't involve Flyte at all, so trivially the same.
    This should NOT trigger the engine or i/o - just pass through.
    """
    env = flyte.TaskEnvironment(name="test-passthrough")

    @env.task
    async def passthrough_task(df: DataFrame) -> DataFrame:
        # Just return the DataFrame directly - no processing
        return df

    input_df = DataFrame.from_existing_remote("s3://test-bucket/doesnotexist.parquet", format="parquet")

    result = await passthrough_task(input_df)
    # Should return the same DataFrame reference
    assert result is input_df
    assert result.uri == input_df.uri
    assert result.format == input_df.format


@pytest.mark.asyncio
async def test_passthrough_df_no_io(sample_dataframe):
    """
    Take in a DF and return it directly.
    This should NOT trigger the engine or i/o - just pass through.
    """
    flyte.init()
    env = flyte.TaskEnvironment(name="test-passthrough")

    @env.task
    async def passthrough_task(df: DataFrame) -> DataFrame:
        # Just return the DataFrame directly - no processing
        return df

    input_df = DataFrame.from_existing_remote("s3://test-bucket/doesnotexist.parquet", format="parquet")

    run = flyte.with_runcontext("local").run(passthrough_task, input_df)
    result = run._outputs[0]
    lit = await TypeEngine.to_literal(result, DataFrame, TypeEngine.to_literal_type(DataFrame))
    assert lit.scalar.structured_dataset.uri == input_df.uri
    assert result.format == input_df.format
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == input_df.format


def test_retrieving():
    class MyDF(pd.DataFrame): ...

    assert DataFrameTransformerEngine.get_encoder(pd.DataFrame, "file", PARQUET) is not None
    # Asking for a generic means you're okay with any one registered for that
    # type assuming there's just one.
    assert DataFrameTransformerEngine.get_encoder(pd.DataFrame, "file", "") is DataFrameTransformerEngine.get_encoder(
        pd.DataFrame, "file", PARQUET
    )

    class TempEncoder(DataFrameEncoder):
        def __init__(self, protocol):
            super().__init__(MyDF, protocol)

        def encode(self): ...

    DataFrameTransformerEngine.register(TempEncoder("gs"), default_for_type=False)
    with pytest.raises(ValueError):
        DataFrameTransformerEngine.register(TempEncoder("gs://"), default_for_type=False)

    with pytest.raises(ValueError, match="Use None instead"):
        e = TempEncoder("")
        e._protocol = ""
        DataFrameTransformerEngine.register(e)

    class TempEncoder:
        pass

    with pytest.raises(TypeError, match="We don't support this type of handler"):
        DataFrameTransformerEngine.register(TempEncoder, default_for_type=False)


@pytest.mark.asyncio
async def test_to_literal(ctx_with_test_raw_data_path, sample_dataframe):
    lt = TypeEngine.to_literal_type(pd.DataFrame)

    fdt = DataFrameTransformerEngine()

    lit = await fdt.to_literal(sample_dataframe, python_type=pd.DataFrame, expected=lt)
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == PARQUET
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == PARQUET

    sd_with_literal_and_df = DataFrame.from_df(val=sample_dataframe)
    sd_with_literal_and_df._literal_sd = lit

    with pytest.raises(ValueError, match="Shouldn't have specified both literal"):
        await fdt.to_literal(sd_with_literal_and_df, python_type=DataFrame, expected=lt)

    sd_with_nothing = DataFrame()
    with pytest.raises(ValueError, match="If dataframe is not specified"):
        await fdt.to_literal(sd_with_nothing, python_type=DataFrame, expected=lt)

    sd_with_uri = DataFrame.from_existing_remote(remote_path="s3://some/extant/df.parquet")

    lt = TypeEngine.to_literal_type(typing.Annotated[DataFrame, {}, "new-df-format"])
    lit = await fdt.to_literal(sd_with_uri, python_type=DataFrame, expected=lt)
    assert lit.scalar.structured_dataset.uri == "s3://some/extant/df.parquet"
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == "new-df-format"


@pytest.mark.asyncio
async def test_to_literal_through_df_with_format(ctx_with_test_raw_data_path, sample_dataframe):
    lt = TypeEngine.to_literal_type(typing.Annotated[pd.DataFrame, "csv"])
    fdf = DataFrame.from_df(val=sample_dataframe)

    fdt = DataFrameTransformerEngine()

    lit = await fdt.to_literal(fdf, python_type=pd.DataFrame, expected=lt)
    assert lit.scalar.structured_dataset.metadata.structured_dataset_type.format == "csv"

    # go backwards to get a python value
    py_val = await fdt.to_python_value(lit, expected_python_type=DataFrame)
    restored_df = await py_val.open(pd.DataFrame).all()

    restored_df_2 = await fdt.to_python_value(lit, expected_python_type=pd.DataFrame)
    assert restored_df.equals(restored_df_2)
    assert restored_df.equals(sample_dataframe)


@pytest.mark.asyncio
async def test_raw_df_io_triggers_engine(sample_dataframe, ctx_with_test_raw_data_path):
    """
    Use case 3: Return a raw df, take in a raw df.
    Taking in a raw df and returning it directly should trigger i/o and the engine.
    """
    flyte.init()
    env = flyte.TaskEnvironment(name="test-raw-df")

    @env.task
    async def process_raw_df(df: pd.DataFrame) -> pd.DataFrame:
        return df

    run = flyte.with_runcontext("local").run(process_raw_df, sample_dataframe)
    result = run.outputs()[0]
    assert result.equals(sample_dataframe)


def test_get_type_tag_for_dataframe():
    """Test _get_type_tag returns None for DataFrame class itself."""
    fdt = DataFrameTransformerEngine()
    assert fdt._get_type_tag(DataFrame) is None


def test_get_type_tag_for_annotated_dataframe():
    """Test _get_type_tag returns None for annotated DataFrame."""
    fdt = DataFrameTransformerEngine()
    my_cols = OrderedDict(name=str, age=int)
    annotated_df = typing.Annotated[DataFrame, my_cols]
    assert fdt._get_type_tag(annotated_df) is None


def test_get_type_tag_for_pandas_dataframe():
    """Test _get_type_tag returns the fully qualified name for pd.DataFrame."""
    fdt = DataFrameTransformerEngine()
    tag = fdt._get_type_tag(pd.DataFrame)
    assert tag == DATAFRAME_TAG


def test_get_type_tag_for_annotated_pandas():
    """Test _get_type_tag extracts base type from Annotated and returns tag."""
    fdt = DataFrameTransformerEngine()
    my_cols = OrderedDict(name=str, age=int)
    annotated_pd = typing.Annotated[pd.DataFrame, my_cols]
    tag = fdt._get_type_tag(annotated_pd)
    assert tag == DATAFRAME_TAG


def test_get_literal_type_includes_tag_for_pandas():
    """Test get_literal_type includes TypeStructure tag for pd.DataFrame."""
    lt = TypeEngine.to_literal_type(pd.DataFrame)
    assert lt.structured_dataset_type is not None
    assert lt.HasField("structure")
    assert lt.structure.tag == DATAFRAME_TAG


def test_get_literal_type_no_tag_for_dataframe():
    """Test get_literal_type does NOT include tag for DataFrame class."""
    lt = TypeEngine.to_literal_type(DataFrame)
    assert lt.structured_dataset_type is not None
    # DataFrame itself should not have a tag
    assert not lt.structure.tag


def test_get_literal_type_includes_tag_for_annotated_pandas():
    """Test get_literal_type includes tag for annotated pd.DataFrame."""
    my_cols = OrderedDict(name=str, age=int)
    annotated_pd = typing.Annotated[pd.DataFrame, my_cols]
    lt = TypeEngine.to_literal_type(annotated_pd)
    assert lt.structured_dataset_type is not None
    assert len(lt.structured_dataset_type.columns) == 2
    assert lt.HasField("structure")
    assert lt.structure.tag == DATAFRAME_TAG


def test_guess_python_type_returns_dataframe_for_no_tag():
    """Test guess_python_type returns DataFrame when no tag is present."""
    fdt = DataFrameTransformerEngine()
    lt = types_pb2.LiteralType(structured_dataset_type=types_pb2.StructuredDatasetType())
    pt = fdt.guess_python_type(lt)
    assert pt is DataFrame


def test_guess_python_type_returns_dataframe_by_default_even_with_tag():
    """Test guess_python_type returns DataFrame by default even when pandas tag is present.

    This is because preserve_original_types defaults to False.
    """
    fdt = DataFrameTransformerEngine()
    lt = types_pb2.LiteralType(
        structured_dataset_type=types_pb2.StructuredDatasetType(),
        structure=types_pb2.TypeStructure(tag=DATAFRAME_TAG),
    )
    pt = fdt.guess_python_type(lt)
    # Default behavior: always return DataFrame
    assert pt is DataFrame


def test_guess_python_type_returns_pandas_when_preserve_original_types_enabled(ctx_with_preserve_original_types):
    """Test guess_python_type returns pd.DataFrame when preserve_original_types is enabled."""
    # Ensure pandas handlers are registered (needed for pd.DataFrame to be in DECODERS)
    lazy_import_dataframe_handler()

    fdt = DataFrameTransformerEngine()
    lt = types_pb2.LiteralType(
        structured_dataset_type=types_pb2.StructuredDatasetType(),
        structure=types_pb2.TypeStructure(tag=DATAFRAME_TAG),
    )

    # With preserve_original_types=True (set via ctx_with_preserve_original_types fixture)
    pt = fdt.guess_python_type(lt)
    assert pt is pd.DataFrame


def test_guess_python_type_roundtrip_pandas_with_preserve_original_types(ctx_with_preserve_original_types):
    """Test roundtrip: to_literal_type -> guess_python_type for pd.DataFrame with preserve_original_types."""
    # Ensure pandas handlers are registered (needed for pd.DataFrame to be in DECODERS)
    lazy_import_dataframe_handler()

    lt = TypeEngine.to_literal_type(pd.DataFrame)

    # With preserve_original_types=True (set via ctx_with_preserve_original_types fixture)
    pt = TypeEngine.guess_python_type(lt)
    assert pt is pd.DataFrame


def test_guess_python_type_roundtrip_pandas_default_returns_dataframe():
    """Test roundtrip: to_literal_type -> guess_python_type for pd.DataFrame returns DataFrame by default."""
    lt = TypeEngine.to_literal_type(pd.DataFrame)
    # Default behavior: return DataFrame even for pd.DataFrame literal type
    pt = TypeEngine.guess_python_type(lt)
    assert pt is DataFrame


def test_guess_python_type_roundtrip_dataframe():
    """Test roundtrip: to_literal_type -> guess_python_type for DataFrame."""
    lt = TypeEngine.to_literal_type(DataFrame)
    pt = TypeEngine.guess_python_type(lt)
    assert pt is DataFrame


def test_guess_python_type_fallback_for_unknown_tag(ctx_with_preserve_original_types):
    """Test guess_python_type falls back to DataFrame for unknown tags."""
    # Ensure pandas handlers are registered (needed for pd.DataFrame to be in DECODERS)
    lazy_import_dataframe_handler()

    fdt = DataFrameTransformerEngine()
    lt = types_pb2.LiteralType(
        structured_dataset_type=types_pb2.StructuredDatasetType(),
        structure=types_pb2.TypeStructure(tag="unknown.module.UnknownDataFrame"),
    )

    # Even with preserve_original_types=True (set via ctx_with_preserve_original_types fixture),
    # should fall back to DataFrame for unknown types
    pt = fdt.guess_python_type(lt)
    # Should fall back to DataFrame for unknown types
    assert pt is DataFrame


@pytest.mark.asyncio
async def test_pandas_parquet_encode_remote_uri_uses_forward_slashes(sample_dataframe, monkeypatch):
    """Remote parquet paths must use forward slashes on every OS; os.path.join inserts '\\' on Windows.

    pandas receives the protocol-stripped path plus a filesystem, so the backslash would corrupt the key.
    """
    from flyte.io._dataframe.basic_dfs import PandasToParquetEncodingHandler

    captured = {}

    def fake_to_parquet(self, path, *args, **kwargs):
        captured["path"] = path

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    sd = DataFrame.from_df(val=sample_dataframe, uri="s3://my-bucket/models")
    result = await PandasToParquetEncodingHandler().encode(sd, types_pb2.StructuredDatasetType(format=PARQUET))

    assert captured["path"] == "my-bucket/models/00000"
    assert "\\" not in captured["path"]
    assert result.uri == "s3://my-bucket/models"


@pytest.mark.asyncio
async def test_arrow_parquet_encode_remote_uri_uses_forward_slashes(sample_dataframe, monkeypatch):
    """Arrow parquet encoder must also build remote paths with forward slashes."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from flyte.io._dataframe.basic_dfs import ArrowToParquetEncodingHandler

    captured = {}

    def fake_write_table(table, where, *args, **kwargs):
        captured["path"] = where

    monkeypatch.setattr(pq, "write_table", fake_write_table)
    monkeypatch.setattr(storage, "get_underlying_filesystem", lambda *a, **k: None)

    sd = DataFrame.from_df(val=pa.Table.from_pandas(sample_dataframe), uri="s3://my-bucket/models")
    result = await ArrowToParquetEncodingHandler().encode(sd, types_pb2.StructuredDatasetType(format=PARQUET))

    assert "\\" not in captured["path"]
    assert captured["path"].endswith("my-bucket/models/00000")
    assert result.uri == "s3://my-bucket/models"


def test_guess_python_type_raises_for_non_structured_dataset():
    """Test guess_python_type raises ValueError for non-structured dataset types."""
    fdt = DataFrameTransformerEngine()
    lt = types_pb2.LiteralType(simple=types_pb2.SimpleType.INTEGER)
    with pytest.raises(ValueError, match="DataFrameTransformerEngine cannot reverse"):
        fdt.guess_python_type(lt)


# ============================================================================
# Tests for DataFrame inputs via flyte.run()
# ============================================================================


def test_flyte_run_with_raw_pd_dataframe_input(sample_dataframe):
    """Test passing a raw pd.DataFrame as input to a task via flyte.run()."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-pd-df-input")

    @env.task
    async def process_df(df: pd.DataFrame) -> pd.DataFrame:
        return df

    run = flyte.run(process_df, df=sample_dataframe)
    result = run.outputs()[0]
    assert isinstance(result, pd.DataFrame)
    assert result.equals(sample_dataframe)


def test_flyte_run_with_raw_pd_dataframe_input_returning_int(sample_dataframe):
    """Test passing a raw pd.DataFrame as input to a task that returns an int."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-pd-df-input-int")

    @env.task
    async def count_rows(df: pd.DataFrame) -> int:
        return len(df)

    run = flyte.run(count_rows, df=sample_dataframe)
    result = run.outputs()[0]
    assert result == 3  # TEST_DATA has 3 rows


def test_flyte_run_with_flyte_dataframe_input(sample_dataframe):
    """Test passing a flyte.io.DataFrame as input to a task via flyte.run()."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-fdf-input")

    @env.task
    async def process_fdf(df: DataFrame) -> DataFrame:
        return df

    flyte_dataframe = DataFrame.from_df(sample_dataframe)
    run = flyte.run(process_fdf, df=flyte_dataframe)
    result = run.outputs()[0]
    assert isinstance(result, DataFrame)


def test_flyte_run_with_flyte_dataframe_to_pd_dataframe(sample_dataframe):
    """Test passing a flyte.io.DataFrame input and returning pd.DataFrame."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-fdf-to-pd")

    @env.task
    async def fdf_to_df(df: DataFrame) -> pd.DataFrame:
        return await df.open(pd.DataFrame).all()

    flyte_dataframe = DataFrame.from_df(sample_dataframe)
    run = flyte.run(fdf_to_df, df=flyte_dataframe)
    result = run.outputs()[0]
    assert isinstance(result, pd.DataFrame)
    assert result.equals(sample_dataframe)


def test_flyte_run_with_pd_dataframe_to_flyte_dataframe(sample_dataframe):
    """Test passing a pd.DataFrame input and returning flyte.io.DataFrame."""
    flyte.init()
    env = flyte.TaskEnvironment(name="test-pd-to-fdf")

    @env.task
    async def df_to_fdf(df: pd.DataFrame) -> DataFrame:
        return DataFrame.from_df(df)

    run = flyte.run(df_to_fdf, df=sample_dataframe)
    result = run.outputs()[0]
    assert isinstance(result, DataFrame)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["ds", "ds with space"])
async def test_dataframe_handlers_file_uri(tmp_path, sample_dataframe, prefix):
    """Test that all basic dataframe encoders and decoders work with file:// URIs."""
    pa = pytest.importorskip("pyarrow")
    from flyteidl2.core.literals_pb2 import StructuredDatasetMetadata

    from flyte.io._dataframe.basic_dfs import (
        CSV,
        PARQUET,
        ArrowToParquetEncodingHandler,
        CSVToPandasDecodingHandler,
        PandasToCSVEncodingHandler,
        PandasToParquetEncodingHandler,
        ParquetToArrowDecodingHandler,
        ParquetToPandasDecodingHandler,
    )

    # 1. PandasToParquet encode with file:// URI
    p_uri = (tmp_path / f"parquet {prefix}").as_uri()
    df = DataFrame.wrap_df(val=sample_dataframe, uri=p_uri)
    encoder = PandasToParquetEncodingHandler()
    sd = await encoder.encode(df, types_pb2.StructuredDatasetType(format=PARQUET))
    assert sd.uri == p_uri

    # 2. ParquetToPandas decode with file:// URI
    decoder = ParquetToPandasDecodingHandler()
    df_read = await decoder.decode(sd, StructuredDatasetMetadata())
    assert df_read.equals(sample_dataframe)

    # 3. ParquetToArrow decode with file:// URI
    arrow_decoder = ParquetToArrowDecodingHandler()
    table_read = await arrow_decoder.decode(sd, StructuredDatasetMetadata())
    assert table_read.num_rows == len(sample_dataframe)

    # 4. ArrowToParquet encode + ParquetToArrow round-trip with file:// URI
    a_uri = (tmp_path / f"arrow {prefix}").as_uri()
    arrow_table = pa.Table.from_pandas(sample_dataframe)
    df_arrow = DataFrame.wrap_df(val=arrow_table, uri=a_uri)
    arrow_encoder = ArrowToParquetEncodingHandler()
    sd_arrow = await arrow_encoder.encode(df_arrow, types_pb2.StructuredDatasetType(format=PARQUET))
    assert sd_arrow.uri == a_uri
    arrow_roundtrip = await arrow_decoder.decode(sd_arrow, StructuredDatasetMetadata())
    assert arrow_roundtrip.equals(arrow_table)

    # 5. PandasToCSV encode with file:// URI
    csv_uri = (tmp_path / f"csv {prefix}").as_uri()
    df_csv = DataFrame.wrap_df(val=sample_dataframe, uri=csv_uri)
    csv_encoder = PandasToCSVEncodingHandler()
    sd_csv = await csv_encoder.encode(df_csv, types_pb2.StructuredDatasetType(format=CSV))
    assert sd_csv.uri == csv_uri

    # 6. CSVToPandas decode with file:// URI
    csv_decoder = CSVToPandasDecodingHandler()
    csv_read = await csv_decoder.decode(sd_csv, StructuredDatasetMetadata())
    assert len(csv_read) == len(sample_dataframe)
