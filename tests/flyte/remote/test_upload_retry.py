"""Tests for _upload_with_retry timeout and retry behavior."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from flyte.errors import RuntimeSystemError, RuntimeUserError
from flyte.remote._data import (
    _BUCKET_NOT_FOUND_CODE,
    _RETRIES_EXHAUSTED_CODE,
    _STORE_FORBIDDEN_CODE,
    _UPLOAD_EXPIRES_IN,
    _UPLOAD_TIMEOUT,
    _is_expired_signed_url,
    _is_retryable_store_error,
    _is_store_authorization_failure,
    _missing_bucket,
    _redact_signed_url,
    _upload_with_retry,
)

# What S3 actually answers when the signature was valid but the clock ran out (FLYTE-SDK-5F).
S3_EXPIRED_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    "<Error><Code>AccessDenied</Code><Message>Request has expired</Message>"
    "<X-Amz-Expires>60</X-Amz-Expires><Expires>2026-08-01T01:18:50Z</Expires>"
    "<ServerTime>2026-08-01T01:18:50Z</ServerTime><RequestId>5ZA7RGJDKJDF8S3Z</RequestId></Error>"
)

# What S3 answers when the PUT body stopped arriving and it hung up on us (FLYTE-SDK-5F). The
# status is 400, which the retry table otherwise reads as "malformed, do not retry".
S3_REQUEST_TIMEOUT_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    "<Error><Code>RequestTimeout</Code><Message>Your socket connection to the server was not read "
    "from or written to within the timeout period. Idle connections will be closed.</Message>"
    "<RequestId>9PNQK5AEAFBKHM7E</RequestId></Error>"
)


@pytest.fixture
def upload_file(tmp_path):
    f = tmp_path / "bundle.tar.gz"
    f.write_bytes(b"fake bundle content")
    return f


@pytest.mark.asyncio
async def test_upload_success(upload_file):
    resp = httpx.Response(200)
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = resp
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        result = await _upload_with_retry(upload_file, "https://signed.url/upload", {}, verify=True)
        assert result.status_code == 200
        mock_cls.assert_called_with(verify=True, timeout=_UPLOAD_TIMEOUT)


@pytest.mark.asyncio
async def test_upload_timeout_default():
    assert _UPLOAD_TIMEOUT.read == 600.0
    assert _UPLOAD_TIMEOUT.connect == 30.0


@pytest.mark.asyncio
async def test_upload_timeout_env_override():
    with patch.dict("os.environ", {"FLYTE_UPLOAD_TIMEOUT": "120"}):
        import importlib

        import flyte.remote._data as data_mod

        importlib.reload(data_mod)
        assert data_mod._UPLOAD_TIMEOUT.read == 120.0
        assert data_mod._UPLOAD_TIMEOUT.connect == 30.0

        # Restore default
        del data_mod
        import flyte.remote._data

        importlib.reload(flyte.remote._data)


@pytest.mark.asyncio
async def test_upload_retries_on_timeout(upload_file):
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = httpx.ReadTimeout("timed out")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="timed out"):
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=2, min_backoff_sec=0.01
            )

        assert client.put.call_count == 3  # initial + 2 retries


@pytest.mark.asyncio
async def test_upload_retries_on_connect_error(upload_file):
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = httpx.ConnectError("connection refused")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="connection refused"):
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=1, min_backoff_sec=0.01
            )

        assert client.put.call_count == 2


@pytest.mark.asyncio
async def test_upload_retries_on_read_error(upload_file):
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = httpx.ReadError("connection reset by peer")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="connection reset by peer"):
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=1, min_backoff_sec=0.01
            )

        assert client.put.call_count == 2


@pytest.mark.asyncio
async def test_upload_retries_on_server_error_then_succeeds(upload_file):
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = [
            httpx.Response(503, text="service unavailable"),
            httpx.Response(200),
        ]
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        result = await _upload_with_retry(
            upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
        )
        assert result.status_code == 200
        assert client.put.call_count == 2


@pytest.mark.asyncio
async def test_upload_error_message_includes_type_when_empty(upload_file):
    # httpx.ReadError() with no message used to surface as
    # "Failed to upload ... after N retries: " (trailing colon, no cause).
    # The error message must include the exception type so the failure stays actionable.
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = httpx.ReadError("")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="ReadError") as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=1, min_backoff_sec=0.01
            )

        # Must not end with a bare ": " (the empty-cause regression).
        assert not str(exc_info.value).rstrip().endswith("retries:")


@pytest.mark.asyncio
async def test_upload_no_retry_on_client_error(upload_file):
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(403, text="forbidden")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="status 403"):
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
            )

        assert client.put.call_count == 1  # no retries for 4xx


@pytest.mark.asyncio
async def test_upload_honors_retry_after_seconds(upload_file):
    """When the server returns 429 with Retry-After: <int>, we sleep that long."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = [
            httpx.Response(429, headers={"Retry-After": "2"}, text="slow down"),
            httpx.Response(200),
        ]
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with patch("flyte.remote._data.asyncio", sleep=AsyncMock()) as mock_asyncio:
            result = await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
            )

        assert result.status_code == 200
        assert client.put.call_count == 2
        # Honored the Retry-After value (2s) rather than the exponential value (~0.01s).
        mock_asyncio.sleep.assert_awaited_once_with(2.0)


@pytest.mark.asyncio
async def test_upload_caps_absurd_retry_after(upload_file):
    """A misbehaving server returning Retry-After: 99999 should be clamped."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = [
            httpx.Response(429, headers={"Retry-After": "99999"}, text="slow down"),
            httpx.Response(200),
        ]
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with patch("flyte.remote._data.asyncio", sleep=AsyncMock()) as mock_asyncio:
            result = await _upload_with_retry(
                upload_file,
                "https://signed.url/upload",
                {},
                verify=True,
                max_retries=3,
                min_backoff_sec=0.01,
                retry_after_cap_sec=5.0,
            )

        assert result.status_code == 200
        mock_asyncio.sleep.assert_awaited_once_with(5.0)


@pytest.mark.asyncio
async def test_upload_429_without_retry_after_uses_exponential(upload_file):
    """If no Retry-After header is sent, normal exponential backoff applies."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = [
            httpx.Response(429, text="slow down"),
            httpx.Response(200),
        ]
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with patch("flyte.remote._data.asyncio", sleep=AsyncMock()) as mock_asyncio:
            result = await _upload_with_retry(
                upload_file,
                "https://signed.url/upload",
                {},
                verify=True,
                max_retries=3,
                min_backoff_sec=0.01,
                max_backoff_sec=10.0,
            )

        assert result.status_code == 200
        # Exponential value for the first retry: min_backoff_sec * 2**0 = 0.01
        mock_asyncio.sleep.assert_awaited_once_with(0.01)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://bucket.s3.amazonaws.com/org/key.tar.gz", "https://bucket.s3.amazonaws.com/org/key.tar.gz"),
        (
            "https://bucket.s3.amazonaws.com/org/key.tar.gz?X-Amz-Signature=deadbeef&X-Amz-Security-Token=secret",
            "https://bucket.s3.amazonaws.com/org/key.tar.gz?<redacted>",
        ),
        ("https://bucket.s3.amazonaws.com/key?", "https://bucket.s3.amazonaws.com/key?<redacted>"),
    ],
)
def test_redact_signed_url(url, expected):
    assert _redact_signed_url(url) == expected


@pytest.mark.asyncio
async def test_upload_client_error_message_redacts_signed_url(upload_file):
    """FLYTE-SDK-6R: the non-retryable-error message must not leak signed-URL credentials."""
    signed_url = (
        "https://bucket.s3.us-west-2.amazonaws.com/org/proj/bundle.tar.gz"
        "?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=ASIAEXAMPLE"
        "&X-Amz-Security-Token=SUPERSECRETTOKEN&X-Amz-Signature=deadbeef"
    )
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(403, text="forbidden")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(upload_file, signed_url, {}, verify=True, max_retries=0)

    message = str(exc_info.value)
    assert "SUPERSECRETTOKEN" not in message
    assert "X-Amz-Signature" not in message
    # The bucket/key is still there, so the message stays diagnostic.
    assert "https://bucket.s3.us-west-2.amazonaws.com/org/proj/bundle.tar.gz?<redacted>" in message


def test_signed_url_outlives_a_full_upload_attempt():
    """FLYTE-SDK-5F: the URL must not expire while an upload we're still waiting on is in flight.

    The SDK used to ask for a 60s URL while allowing a single PUT to run for 600s, so any bundle
    that took longer than a minute to push died on an opaque S3 "403 Request has expired".
    """
    assert _UPLOAD_EXPIRES_IN.total_seconds() > _UPLOAD_TIMEOUT.read


def test_expires_in_tracks_a_raised_upload_timeout():
    """Raising FLYTE_UPLOAD_TIMEOUT must carry the URL lifetime with it, or the two disagree again."""
    import importlib

    with patch.dict("os.environ", {"FLYTE_UPLOAD_TIMEOUT": "1800"}):
        import flyte.remote._data as data_mod

        importlib.reload(data_mod)
        assert data_mod._UPLOAD_EXPIRES_IN.total_seconds() > data_mod._UPLOAD_TIMEOUT.read

    import flyte.remote._data

    importlib.reload(flyte.remote._data)


def test_derived_expires_in_stays_under_the_platform_cap():
    """A huge FLYTE_UPLOAD_TIMEOUT must not derive an expires_in the control plane will reject.

    dataproxy validates expires_in against ``upload.maxExpiresIn`` (1h by default) and fails the
    CreateUploadLocation outright, so an over-derived default would break uploads entirely rather
    than merely shortening them.
    """
    import importlib

    with patch.dict("os.environ", {"FLYTE_UPLOAD_TIMEOUT": "7200"}):
        import flyte.remote._data as data_mod

        importlib.reload(data_mod)
        assert data_mod._UPLOAD_EXPIRES_IN.total_seconds() == 3600.0

    import flyte.remote._data

    importlib.reload(flyte.remote._data)


def test_expires_in_env_override():
    import importlib

    with patch.dict("os.environ", {"FLYTE_UPLOAD_EXPIRES_IN": "3000"}):
        import flyte.remote._data as data_mod

        importlib.reload(data_mod)
        assert data_mod._UPLOAD_EXPIRES_IN.total_seconds() == 3000.0

    # An explicit value above the default platform cap is honored, not clamped: it is the escape
    # hatch for a deployment that raised its own upload.maxExpiresIn.
    with patch.dict("os.environ", {"FLYTE_UPLOAD_EXPIRES_IN": "7200"}):
        import flyte.remote._data as data_mod

        importlib.reload(data_mod)
        assert data_mod._UPLOAD_EXPIRES_IN.total_seconds() == 7200.0

    import flyte.remote._data

    importlib.reload(flyte.remote._data)


@pytest.mark.parametrize(
    "status_code, body, expected",
    [
        (403, S3_EXPIRED_BODY, True),
        (403, "<Error><Code>ExpiredToken</Code><Message>The provided token has expired.</Message></Error>", True),
        (400, "<Error><Code>ExpiredToken</Code></Error>", True),
        (
            403,
            "<?xml version='1.0'?><Error><Code>AuthenticationFailed</Code>"
            "<Message>Signature not valid in the specified time frame</Message></Error>",
            True,
        ),
        # A genuine authorization failure is not an expiry, and needs different advice.
        (403, "<Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>", False),
        (403, "forbidden", False),
        # Only authorization statuses carry the expiry meaning; don't reinterpret a 500.
        (500, S3_EXPIRED_BODY, False),
    ],
)
def test_is_expired_signed_url(status_code, body, expected):
    assert _is_expired_signed_url(status_code, body) is expected


@pytest.mark.asyncio
async def test_expired_url_gets_its_own_actionable_error(upload_file):
    """An expired URL must say so — and point at the knob — instead of dumping S3's XML."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(403, text=S3_EXPIRED_BODY)
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
            )

    message = str(exc_info.value)
    assert "expired" in message
    assert "FLYTE_UPLOAD_EXPIRES_IN" in message
    # Re-PUTting the same expired signature can only fail the same way.
    assert client.put.call_count == 1


@pytest.mark.asyncio
async def test_expired_url_error_redacts_credentials(upload_file):
    """The expiry branch must redact like every other message (FLYTE-SDK-6R)."""
    signed_url = (
        "https://bucket.s3.us-west-2.amazonaws.com/org/proj/bundle.tar.gz"
        "?X-Amz-Credential=ASIAEXAMPLE&X-Amz-Security-Token=SUPERSECRETTOKEN&X-Amz-Signature=deadbeef"
    )
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(403, text=S3_EXPIRED_BODY)
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(upload_file, signed_url, {}, verify=True, max_retries=0)

    message = str(exc_info.value)
    assert "SUPERSECRETTOKEN" not in message
    assert "https://bucket.s3.us-west-2.amazonaws.com/org/proj/bundle.tar.gz?<redacted>" in message


@pytest.mark.parametrize(
    "status_code, body, expected",
    [
        (400, S3_REQUEST_TIMEOUT_BODY, True),
        # The code match is on the store's own <Code> element, not loose prose.
        (400, "<Error><Code>requesttimeout</Code></Error>", True),
        (400, "<Error><Code>InvalidArgument</Code><Message>bad request</Message></Error>", False),
        (400, "<Error><Code>ExpiredToken</Code></Error>", False),
        # A message that merely mentions a timeout is not the store asking for a retry.
        (400, "the request timed out", False),
        # Only 400 is reinterpreted; every other status already means what the table says.
        (403, S3_REQUEST_TIMEOUT_BODY, False),
        (500, S3_REQUEST_TIMEOUT_BODY, False),
    ],
)
def test_is_retryable_store_error(status_code, body, expected):
    assert _is_retryable_store_error(status_code, body) is expected


@pytest.mark.asyncio
async def test_stalled_upload_is_retried_instead_of_failing(upload_file):
    """S3's `400 RequestTimeout` means "the socket went idle, send it again", not "give up"."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = [
            httpx.Response(400, text=S3_REQUEST_TIMEOUT_BODY),
            httpx.Response(200),
        ]
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        result = await _upload_with_retry(
            upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
        )

    assert result.status_code == 200
    assert client.put.call_count == 2


@pytest.mark.asyncio
async def test_stalled_upload_that_never_recovers_reports_the_retries(upload_file):
    """A stall that outlasts the budget still fails — but as a retried upload, not a hard 400."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(400, text=S3_REQUEST_TIMEOUT_BODY)
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="after 2 retries") as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=2, min_backoff_sec=0.01
            )

    assert "RequestTimeout" in str(exc_info.value)
    assert client.put.call_count == 3  # initial attempt + 2 retries


@pytest.mark.asyncio
async def test_expired_token_still_beats_the_retry_branch(upload_file):
    """`400 ExpiredToken` shares the status but not the meaning — it must stay unretried."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(400, text="<Error><Code>ExpiredToken</Code></Error>")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
            )

    assert "expired" in str(exc_info.value)
    assert client.put.call_count == 1


@pytest.mark.asyncio
async def test_exhausted_transient_status_gets_its_own_error_code(upload_file):
    """A 502 that outlasts the retry budget is reported as exhausted retries, not a plain failure.

    The status is in the retry table, so the module has already called it transient. The code it
    fails with is what `flyte._sentry` keys on to keep the object store's bad day out of Sentry
    (FLYTE-SDK-7N, FLYTE-SDK-7P).
    """
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(502, text="<html><title>502 Bad Gateway</title></html>")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError, match="after 2 retries") as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=2, min_backoff_sec=0.01
            )

    assert exc_info.value.code == _RETRIES_EXHAUSTED_CODE
    assert client.put.call_count == 3


@pytest.mark.asyncio
async def test_exhausted_transport_failure_shares_the_exhausted_code(upload_file):
    """The transport half of the same retry loop reports the same way as the HTTP-status half."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.side_effect = httpx.ReadError("Connection reset by peer")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=2, min_backoff_sec=0.01
            )

    assert exc_info.value.code == _RETRIES_EXHAUSTED_CODE


@pytest.mark.asyncio
async def test_non_retryable_status_keeps_the_plain_upload_failure_code(upload_file):
    """A status the retry table never retries is a different condition and keeps its own code."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(403, text="forbidden")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3, min_backoff_sec=0.01
            )

    assert exc_info.value.code == "UploadFailed"
    assert exc_info.value.code != _RETRIES_EXHAUSTED_CODE


# What a Ceph RGW (S3-compatible) store answered for a PUT to a bucket that does not exist
# (FLYTE-SDK-94): the backend was still configured with a placeholder bucket name.
S3_NO_SUCH_BUCKET_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?><Error><Code>NoSuchBucket</Code><Message></Message>'
    "<BucketName>NOME-BUCKET</BucketName><RequestId>tx00000e51f14f8a2baf67c-006ac4a207</RequestId>"
    "<HostId>1328172192-zhw-b-ch</HostId></Error>"
)


@pytest.mark.parametrize(
    "status_code, body, expected",
    [
        (404, S3_NO_SUCH_BUCKET_BODY, "NOME-BUCKET"),
        (404, "<Error><Code>NoSuchBucket</Code></Error>", "<unknown>"),
        (404, "<Error><Code>NoSuchKey</Code></Error>", None),
        (404, "not found", None),
        (403, S3_NO_SUCH_BUCKET_BODY, None),
    ],
)
def test_missing_bucket(status_code, body, expected):
    assert _missing_bucket(status_code, body) == expected


@pytest.mark.asyncio
async def test_no_such_bucket_is_a_user_error_naming_the_bucket(upload_file):
    """A bucket the backend's storage config names but the store doesn't have is not an SDK fault."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(404, text=S3_NO_SUCH_BUCKET_BODY)
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeUserError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://signed.url/upload?X-Amz-Signature=s3cr3t", {}, verify=True, max_retries=3
            )

    assert exc_info.value.code == _BUCKET_NOT_FOUND_CODE
    assert "'NOME-BUCKET'" in str(exc_info.value)
    assert "s3cr3t" not in str(exc_info.value)
    # Not retried: the bucket will not appear between attempts.
    assert client.put.call_count == 1


@pytest.mark.asyncio
async def test_plain_404_keeps_the_upload_failure_code(upload_file):
    """Only the store's NoSuchBucket code is reclassified; any other 404 stays a reported failure."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(404, text="<Error><Code>NoSuchKey</Code></Error>")
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeSystemError) as exc_info:
            await _upload_with_retry(upload_file, "https://signed.url/upload", {}, verify=True, max_retries=3)

    assert exc_info.value.code == "UploadFailed"


def test_no_such_bucket_upload_error_is_filtered_from_sentry(upload_file):
    from flyte import _sentry

    exc = RuntimeUserError(_BUCKET_NOT_FOUND_CODE, "bucket 'NOME-BUCKET' does not exist")
    assert _sentry._is_user_error(exc)


# What Azure Blob Storage answered when the storage account's network rules did not admit the client
# (FLYTE-SDK-97, FLYTE-SDK-9M). Note the leading BOM Azure puts on the XML body.
AZURE_AUTHORIZATION_FAILURE_BODY = (
    '\ufeff<?xml version="1.0" encoding="utf-8"?><Error><Code>AuthorizationFailure</Code>'
    "<Message>This request is not authorized to perform this operation.\n"
    "RequestId:2709764a-301e-0043-3c0b-657813000000\nTime:2026-10-26T05:36:14.7672330Z</Message></Error>"
)


@pytest.mark.parametrize(
    "status_code, body, expected",
    [
        (403, AZURE_AUTHORIZATION_FAILURE_BODY, True),
        (403, "<Error><Code>AuthenticationFailed</Code></Error>", False),
        (403, "forbidden", False),
        (400, AZURE_AUTHORIZATION_FAILURE_BODY, False),
    ],
)
def test_is_store_authorization_failure(status_code, body, expected):
    assert _is_store_authorization_failure(status_code, body) is expected


@pytest.mark.asyncio
async def test_azure_authorization_failure_is_a_user_error(upload_file):
    """A storage account that will not admit this client is deployment config, not an SDK fault."""
    with patch("flyte.remote._data.httpx.AsyncClient") as mock_cls:
        client = AsyncMock()
        client.put.return_value = httpx.Response(403, text=AZURE_AUTHORIZATION_FAILURE_BODY)
        ctx = AsyncMock()
        ctx.__aenter__.return_value = client
        ctx.__aexit__.return_value = False
        mock_cls.return_value = ctx

        with pytest.raises(RuntimeUserError) as exc_info:
            await _upload_with_retry(
                upload_file, "https://acct.blob.core.windows.net/c/f?sig=s3cr3t&sp=aw", {}, verify=True, max_retries=3
            )

    assert exc_info.value.code == _STORE_FORBIDDEN_CODE
    assert "network rules" in str(exc_info.value)
    assert "s3cr3t" not in str(exc_info.value)
    # Not retried: the network rules will not change between attempts.
    assert client.put.call_count == 1


def test_azure_authorization_failure_upload_error_is_filtered_from_sentry():
    from flyte import _sentry

    exc = RuntimeUserError(_STORE_FORBIDDEN_CODE, "the object store refused the request")
    assert _sentry._is_user_error(exc)
