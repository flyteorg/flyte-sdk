# Polars Plugin

This plugin provides native support for **Polars DataFrames and LazyFrames** in Flyte, enabling efficient data processing with Polars' high-performance DataFrame library.

The plugin supports:
- `polars.DataFrame` - Eager evaluation DataFrames
- `polars.LazyFrame` - Lazy evaluation DataFrames for optimized query execution

Both types can be serialized to and deserialized from Parquet format, making them ideal for large-scale data processing workflows.

Remote reads and writes use Flyte's storage configuration. Temporary credentials are not refreshed: collect a `polars.LazyFrame` before the ones it was opened with expire.

To install the plugin, run the following command:

```bash
pip install --pre flyteplugins-polars
```
