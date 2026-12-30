"""Flyte's storage settings, for libraries that bring an object store client of their own."""

from __future__ import annotations

import datetime
import inspect
import typing
from dataclasses import dataclass, field

from fsspec.utils import get_protocol

from flyte.storage._storage import (
    _OBSTORE_SUPPORTED_PROTOCOLS,
    _azure_config_for_bucket,
    get_configured_fsspec_kwargs,
    strip_file_header,
)

# How flyte's own client behaves, rather than where the store is or who asks.
_CLIENT_BEHAVIOR = ("client_options", "retry_config")


@dataclass(frozen=True)
class StorageOptions:
    """
    What a library needs to reach a store the way Flyte does. See `flyte.storage.get_storage_options`.

    Attributes:
        options: Settings under the names of the Rust `object_store` crate, such as `endpoint` or
            `access_key_id`. They can hold secrets, so they are left out of the repr. Empty when the store
            is a local path, or when the environment says all there is to say (a workload identity, say).
        expires_at: When the credentials in `options` stop working, or None if they don't.
    """

    options: typing.Dict[str, str] = field(default_factory=dict, repr=False)
    expires_at: datetime.datetime | None = None


async def get_storage_options(path: str) -> StorageOptions:
    """
    Get Flyte's settings for the store that holds `path`, for a library with an object store client of its own.

    Flyte's I/O goes through the functions of this module. Some libraries (SlateDB, delta-rs, Lance, Polars) can't
    use them, but take their settings as strings, under the names of the Rust `object_store` crate:

    ```python
    import flyte.storage as storage

    found = await storage.get_storage_options("s3://bucket/table")
    table = DeltaTable("s3://bucket/table", storage_options=found.options)
    ```

    The settings are those of `flyte.init(storage=...)` or of the `FLYTE_*` environment variables, and win over what
    the library reads from the environment itself. An `abfs://` path that names its storage account is never given
    the key of another account.

    Credentials that Flyte refreshes (an AWS profile that signs in, a federated store) are given as they are now,
    with the time they expire: a library that keeps its client for longer has to ask again. Flyte's timeouts and
    retries are not included.

    Args:
        path: A path or prefix in the store.

    Returns:
        StorageOptions: The settings, and when they expire.

    Raises:
        ValueError: If the credentials can't be given as settings: `object_store` has no name for the access token of a
            federated Google Cloud Storage bucket.
    """
    protocol = get_protocol(path)
    if protocol not in _OBSTORE_SUPPORTED_PROTOCOLS:
        return StorageOptions()

    kwargs = get_configured_fsspec_kwargs(protocol)
    provider = kwargs.pop("credential_provider", None)
    client_options = kwargs.get("client_options") or {}
    found = {
        # A provider can know the region, as an AWS profile does.
        **(getattr(provider, "config", None) or {}),
        **(kwargs.pop("config", None) or {}),
        **{k: v for k, v in kwargs.items() if k not in _CLIENT_BEHAVIOR},
    }
    if protocol in ("abfs", "abfss"):
        bucket = strip_file_header(path).split("://", 1)[1].split("/", 1)[0]
        found = _azure_config_for_bucket(bucket, found)
    if client_options.get("allow_http"):
        found["allow_http"] = True

    expires_at = None
    if provider is not None:
        credential = provider()
        if inspect.isawaitable(credential):
            credential = await credential
        if "access_key_id" not in credential:
            raise ValueError(
                f"the credentials for {protocol}:// are an access token, which can't be given as an option"
            )
        found["access_key_id"] = credential["access_key_id"]
        found["secret_access_key"] = credential["secret_access_key"]
        # Only temporary credentials have a token. A provider gives a key that lasts an expiry too: when to look again.
        if credential.get("token"):
            found["session_token"] = credential["token"]
            expires_at = credential.get("expires_at")

    return StorageOptions(
        options={k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in found.items() if v is not None},
        expires_at=expires_at,
    )
