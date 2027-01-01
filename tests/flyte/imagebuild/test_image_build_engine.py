import json

import mock
import pytest
from flyteidl2.common import phase_pb2

from flyte._build import ImageBuild
from flyte._image import Image
from flyte._internal.imagebuild.image_builder import (
    DockerAPIImageChecker,
    ImageBuildEngine,
    LocalDockerCommandImageChecker,
    PersistentCacheImageChecker,
    RunIdentifierData,
)


def test_get_builder_accepts_instance():
    """A builder instance (e.g. from ``flyte.init(image_builder=MyBuilder())``) is used as-is.

    Regression for FLYTE-SDK-61: passing an instance previously fell through to the
    entry-point name lookup and raised ``ValueError: Unknown image builder type``.
    """

    class _CustomBuilder:
        async def build_image(self, image, dry_run, wait=True, force=False):  # pragma: no cover
            raise NotImplementedError

        def get_checkers(self):
            return None

    instance = _CustomBuilder()
    assert ImageBuildEngine._get_builder(instance) is instance


def test_get_builder_unknown_name_still_raises():
    """An unknown builder name is a config error (FLYTE-SDK-9D), so it must not reach Sentry as an SDK crash."""
    from flyte._sentry import _is_user_error
    from flyte.errors import ImageBuildError

    with pytest.raises(ImageBuildError, match="Unknown image builder type: does-not-exist") as exc_info:
        ImageBuildEngine._get_builder("does-not-exist")
    assert "plugin is installed" in str(exc_info.value)
    assert _is_user_error(exc_info.value)


@mock.patch("flyte._internal.imagebuild.image_builder.DockerAPIImageChecker.image_exists")
@mock.patch("flyte._internal.imagebuild.image_builder.LocalDockerCommandImageChecker.image_exists")
@mock.patch("flyte._internal.imagebuild.image_builder.PersistentCacheImageChecker.image_exists")
@pytest.mark.asyncio
async def test_cached(mock_checker_cache, mock_checker_cli, mock_checker_api):
    # Simulate that the image exists via persistent cache
    mock_checker_cache.return_value = True

    img = Image.from_debian_base()
    await ImageBuildEngine.image_exists(img)
    await ImageBuildEngine.image_exists(img)

    # The persistent cache checker should be called once, and its result cached by alru_cache
    mock_checker_cache.assert_called_once()
    # All other checkers should not be called
    mock_checker_cli.assert_not_called()
    mock_checker_api.assert_not_called()


def test_persistent_cache_write_and_read(tmp_path, monkeypatch):
    """PersistentCacheImageChecker reads back what _write_image_cache wrote."""
    import flyte._internal.imagebuild.image_builder as ib
    import flyte._persistence._db as db
    from flyte._persistence._db import LocalDB

    monkeypatch.setattr(db, "_cache_scope", lambda: "test-scope")
    monkeypatch.setattr(LocalDB, "_get_db_path", staticmethod(lambda: str(tmp_path / "cache.db")))
    monkeypatch.setattr(LocalDB, "_initialized", False)
    monkeypatch.setattr(LocalDB, "_conn_sync", None)
    monkeypatch.setattr(LocalDB, "_conn", None)
    LocalDB.initialize_sync()

    try:
        # Initially nothing cached — PersistentCacheImageChecker raises LookupError on miss
        import asyncio

        with pytest.raises(LookupError):
            asyncio.get_event_loop().run_until_complete(
                PersistentCacheImageChecker.image_exists("myrepo", "v1.0", ("linux/amd64",))
            )

        # Write to cache
        ib._write_image_cache("myrepo", "v1.0", ("linux/amd64",), "myrepo:v1.0")

        # Now it should be found
        result = asyncio.get_event_loop().run_until_complete(
            PersistentCacheImageChecker.image_exists("myrepo", "v1.0", ("linux/amd64",))
        )
        assert result == "myrepo:v1.0"

        # Different arch should NOT be found
        with pytest.raises(LookupError):
            asyncio.get_event_loop().run_until_complete(
                PersistentCacheImageChecker.image_exists("myrepo", "v1.0", ("linux/arm64",))
            )

        # Nor, for a remote build for a queue, one cached without it: that queue's pool may push to
        # another registry.
        with ib._image_cache_scope("shared-gpu"), pytest.raises(LookupError):
            asyncio.get_event_loop().run_until_complete(
                PersistentCacheImageChecker.image_exists("myrepo", "v1.0", ("linux/amd64",))
            )
        with ib._image_cache_scope("shared-gpu"):
            ib._write_image_cache("myrepo", "v1.0", ("linux/amd64",), "registry.example/pool:v1.0")
            result = asyncio.get_event_loop().run_until_complete(
                PersistentCacheImageChecker.image_exists("myrepo", "v1.0", ("linux/amd64",))
            )
        assert result == "registry.example/pool:v1.0"
        result = asyncio.get_event_loop().run_until_complete(
            PersistentCacheImageChecker.image_exists("myrepo", "v1.0", ("linux/amd64",))
        )
        assert result == "myrepo:v1.0", "the queue-less entry is untouched"
    finally:
        LocalDB.close_sync()


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_skips_when_image_exists(mock_image_exists, mock_get_builder):
    """When image already exists and force=False, build_image should not be called."""
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = "docker.io/test-image:v1.0"
    mock_builder = mock.AsyncMock()
    mock_get_builder.return_value = mock_builder

    img = Image.from_debian_base()
    result = await ImageBuildEngine.build(image=img)
    assert isinstance(result, ImageBuild)
    assert result.uri == "docker.io/test-image:v1.0"
    # Builder should NOT have been called since image exists
    mock_builder.build_image.assert_not_called()
    # Nothing recorded a build run for this image, so the cache hit carries none
    assert result.build_run is None


def _remote_builder(build_image=None):
    """A stand-in remote builder (isinstance RemoteImageBuilder, so builds are queue-scoped)."""
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    builder = mock.AsyncMock(spec=RemoteImageBuilder)
    if build_image is not None:
        builder.build_image.side_effect = build_image
    return builder


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_looks_up_in_the_explicit_build_queue(mock_image_exists, mock_get_builder):
    """flyte.build(image, queue=...) outside a run looks the image up for that queue, with the queue
    set in the context the remote lookup routes by."""
    from flyte._upload_queue import current_upload_queue

    ImageBuildEngine._build.cache_clear()
    seen = []

    async def exists(image, queue=None, builder=None):
        seen.append((queue, current_upload_queue()))
        return "registry.example/pool:v1"

    mock_image_exists.side_effect = exists
    mock_get_builder.return_value = _remote_builder()

    await ImageBuildEngine.build(image=Image.from_debian_base(), builder="remote", queue="shared-gpu")
    assert seen == [("shared-gpu", "shared-gpu")]
    assert current_upload_queue() is None, "the context is restored"


def _app_image():
    return Image.from_base("ghcr.io/example/base:latest").clone(
        name="my-app", registry="registry.example", extendable=True
    )


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
@pytest.mark.parametrize(("explicit", "context"), [("shared-gpu", None), (None, "shared-gpu"), ("shared-gpu", "other")])
@pytest.mark.parametrize("force", [False, True])
async def test_build_queue_scopes_the_whole_build(
    mock_image_exists, mock_get_builder, mock_write_cache, force, explicit, context
):
    """A remote build (a lookup miss, or forced) uploads, runs and is cached for one queue: the explicit
    one, else the run's."""
    import flyte._internal.imagebuild.image_builder as ib
    from flyte._build import ImageBuild
    from flyte._upload_queue import current_upload_queue, upload_queue

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    seen = {}

    async def build_image(image, **kwargs):
        seen["upload"] = current_upload_queue()
        seen["run"] = kwargs.get("queue")
        return ImageBuild(uri="registry.example/pool:v1", remote_run=None)

    mock_get_builder.return_value = _remote_builder(build_image)
    mock_write_cache.side_effect = lambda *a, **k: seen.setdefault("cache", ib._image_cache_queue.get())

    with upload_queue(context):
        await ImageBuildEngine.build(image=_app_image(), builder="remote", queue=explicit, force=force)
    assert seen["upload"] == "shared-gpu", "the spec and context go to that queue's storage"
    assert seen["run"] == "shared-gpu", "the build run goes to that queue"
    assert seen["cache"] == "shared-gpu", "and it is cached for that queue"
    assert current_upload_queue() is None


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_cache_is_per_context_queue(mock_image_exists, mock_get_builder):
    """build(image) from two runs on different queues is two lookups, not one cached result."""
    from flyte._upload_queue import upload_queue

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.side_effect = lambda image, queue=None, builder=None: f"registry.example/{queue}:v1"
    mock_get_builder.return_value = _remote_builder()

    with upload_queue("a"):
        a = await ImageBuildEngine.build(image=_app_image(), builder="remote")
    with upload_queue("b"):
        b = await ImageBuildEngine.build(image=_app_image(), builder="remote")
    assert (a.uri, b.uri) == ("registry.example/a:v1", "registry.example/b:v1")


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_local_builds_ignore_the_queue(mock_image_exists, mock_get_builder):
    """A local builder's images live in one registry: no queue in its lookup or cache key."""
    from flyte._upload_queue import upload_queue

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = "registry.example/my-app:v1"
    mock_get_builder.return_value = mock.AsyncMock()  # not a RemoteImageBuilder

    with upload_queue("shared-gpu"):
        await ImageBuildEngine.build(image=_app_image(), builder="local")
    assert mock_image_exists.call_args.args[1] is None


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@pytest.mark.asyncio
async def test_image_exists_with_a_queue_routes_and_caches_by_it(mock_get_builder):
    """image_exists(image, "q") outside any run routes the lookup by q and keys its caches by q."""
    import flyte._internal.imagebuild.image_builder as ib
    from flyte._upload_queue import current_upload_queue

    ImageBuildEngine._image_exists.cache_clear()
    seen = []

    class Checker:
        @classmethod
        async def image_exists(cls, repository, tag, arch=("linux/amd64",)):
            seen.append((current_upload_queue(), ib._image_cache_queue.get()))
            return None

    builder = _remote_builder()
    builder.get_checkers = mock.Mock(return_value=[Checker])
    mock_get_builder.return_value = builder

    assert await ImageBuildEngine.image_exists(_app_image(), "q", builder="remote") is None
    assert seen == [("q", "q")]
    assert current_upload_queue() is None


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_cache_hit_attaches_recorded_build_run(mock_image_exists, mock_get_builder, monkeypatch):
    """A cache-hit ImageBuild carries the build run recorded during the existence check."""
    import flyte._internal.imagebuild.image_builder as ib

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = "docker.io/test-image:v1.0"
    mock_get_builder.return_value = mock.AsyncMock()
    monkeypatch.setattr(ib, "_image_build_runs", {})
    run_id = ib.RunIdentifierData(org="my-org", project="my-project", domain="development", name="run123")
    ib.record_image_build_run("docker.io/test-image:v1.0", run_id)

    img = Image.from_debian_base()
    result = await ImageBuildEngine.build(image=img)
    assert result.uri == "docker.io/test-image:v1.0"
    assert result.build_run == run_id
    assert result.remote_run is None


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._image._get_push_registry", return_value="ghcr.io/test-owner")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_applies_configured_push_registry_to_preinit_image(
    mock_image_exists, mock_get_builder, mock_get_push_registry, mock_write_cache
):
    """Images declared before init have no registry, but local build should honor
    image.registry once init_from_config has loaded it."""
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    mock_builder = mock.AsyncMock()
    mock_builder.build_image.return_value = ImageBuild(uri="ghcr.io/test-owner/my-app:tag", remote_run=None)
    mock_get_builder.return_value = mock_builder

    img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
    assert img.registry is None

    result = await ImageBuildEngine.build(image=img)

    assert result.uri == "ghcr.io/test-owner/my-app:tag"
    checked_image = mock_image_exists.call_args.args[0]
    built_image = mock_builder.build_image.call_args.args[0]
    assert checked_image.registry == "ghcr.io/test-owner"
    assert built_image.registry == "ghcr.io/test-owner"


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_hard_errors_without_push_registry(mock_image_exists, mock_get_builder):
    """A cloned image built locally with no push registry must hard-error before building,
    rather than silently defaulting to (and 403ing against) ghcr.io/flyteorg."""
    from flyte.errors import ImageBuildError

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None  # image does not already exist -> must build
    mock_builder = mock.AsyncMock()
    mock_get_builder.return_value = mock_builder

    img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
    assert img._is_cloned is True
    assert img.registry is None

    with pytest.raises(ImageBuildError, match="no container registry is configured"):
        await ImageBuildEngine.build(image=img)

    # We must fail before invoking the builder / attempting any push.
    mock_builder.build_image.assert_not_called()


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_no_registry_error_when_already_exists(mock_image_exists, mock_get_builder):
    """If the registry-less image already exists, there's nothing to push — don't hard-error."""
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = "my-app:sometag"  # already present
    mock_builder = mock.AsyncMock()
    mock_get_builder.return_value = mock_builder

    img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
    result = await ImageBuildEngine.build(image=img)
    assert result.uri == "my-app:sometag"
    mock_builder.build_image.assert_not_called()


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_remote_builder_allows_missing_registry(mock_image_exists, mock_get_builder, mock_write_cache):
    """The remote builder resolves the registry server-side, so a missing client-side registry
    must NOT hard-error there."""
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    mock_builder = mock.AsyncMock()
    mock_builder.build_image.return_value = ImageBuild(uri="remote/my-app:tag", remote_run=None)
    mock_get_builder.return_value = mock_builder

    img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
    result = await ImageBuildEngine.build(image=img, builder="remote")
    assert result.uri == "remote/my-app:tag"
    mock_builder.build_image.assert_called_once()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_check():
    assert await DockerAPIImageChecker.image_exists("alpine", "3.9", {"linux/amd64"})


@pytest.mark.integration
@pytest.mark.asyncio
async def test_local_docker():
    await LocalDockerCommandImageChecker.image_exists("ghcr.io/flyteorg/flyte", "91793d843c8385ae386eeb41b54572a9")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_all_image_checkers():
    img = Image.from_debian_base()
    await ImageBuildEngine.image_exists(img)


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_force_bypasses_existence_check_and_rebuilds(mock_image_exists, mock_get_builder, mock_write_cache):
    """When force=True, build_image should be called without checking image_exists."""
    ImageBuildEngine._build.cache_clear()
    mock_builder = mock.AsyncMock()
    mock_builder.build_image.return_value = ImageBuild(uri="docker.io/test-image:v1.0", remote_run=None)
    mock_get_builder.return_value = mock_builder

    # A local build needs a push registry; forcing a build of a registry-less image now errors.
    img = Image.from_debian_base(registry="docker.io/test", name="test-image")
    result = await ImageBuildEngine.build(image=img, force=True)
    assert isinstance(result, ImageBuild)
    # image_exists should NOT have been called
    mock_image_exists.assert_not_called()
    # The builder should have been called
    mock_builder.build_image.assert_called_once()
    # force=True should be passed through to build_image
    assert mock_builder.build_image.call_args.kwargs.get("force") is True


def _copying_image(source):
    return Image.from_debian_base(registry="docker.io/test", name="test-image").with_source_folder(source, "/root/lib")


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_build_cache_follows_copied_files(mock_image_exists, mock_get_builder, mock_write_cache, tmp_path):
    """An edit to a copied folder builds again under the new tag, though the Image object is reused."""
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    mock_builder = mock.AsyncMock()
    mock_builder.build_image.side_effect = lambda image, **kwargs: ImageBuild(uri=image.uri, remote_run=None)
    mock_get_builder.return_value = mock_builder
    (tmp_path / "lib.py").write_text("v = 1\n")
    image = _copying_image(tmp_path)

    before = await ImageBuildEngine.build(image=image)
    (tmp_path / "lib.py").write_text("v = 2\n")
    after = await ImageBuildEngine.build(image=image)

    assert after.uri == _copying_image(tmp_path).uri != before.uri
    assert mock_builder.build_image.call_count == 2


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._check_image", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_image_exists_cache_follows_copied_files(mock_check_image, tmp_path):
    """An edit to a copied folder looks the image up again."""
    ImageBuildEngine._image_exists.cache_clear()
    mock_check_image.return_value = None
    (tmp_path / "lib.py").write_text("v = 1\n")
    image = _copying_image(tmp_path)

    await ImageBuildEngine.image_exists(image)
    await ImageBuildEngine.image_exists(image)
    (tmp_path / "lib.py").write_text("v = 2\n")
    await ImageBuildEngine.image_exists(image)

    assert mock_check_image.call_count == 2


def _make_mock_build_run():
    """A mock remote.Run as returned by launching the build-image task: a successful,
    awaitable run whose pb2 carries a fully populated run identifier."""
    mock_run = mock.AsyncMock()
    mock_run.url = "http://test"
    mock_run.wait.aio = mock.AsyncMock()
    mock_run_details = mock.AsyncMock()
    mock_run_details.action_details.raw_phase = phase_pb2.ACTION_PHASE_SUCCEEDED
    mock_run_details.outputs.aio = mock.AsyncMock(return_value=mock.MagicMock())
    mock_run.details.aio = mock.AsyncMock(return_value=mock_run_details)
    run_id = mock_run.pb2.action.id.run
    run_id.org = "test-org"
    run_id.project = "test"
    run_id.domain = "development"
    run_id.name = "build123"
    return mock_run


@mock.patch("flyte._internal.imagebuild.remote_builder.remote")
@mock.patch("flyte._internal.imagebuild.remote_builder.flyte")
@mock.patch("flyte._internal.imagebuild.remote_builder._validate_configuration", new_callable=mock.AsyncMock)
@mock.patch("flyte._internal.imagebuild.remote_builder._get_fully_qualified_image_name")
@mock.patch("flyte._internal.imagebuild.remote_builder._get_build_secrets_from_image")
@mock.patch("flyte._initialize.get_init_config")
@pytest.mark.asyncio
@pytest.mark.parametrize("queue", [None, "union-serverless"])
async def test_remote_builder_default_does_not_overwrite_cache(
    mock_get_init_config, mock_get_secrets, mock_get_fqin, mock_validate, mock_flyte_module, mock_remote, queue
):
    """When force=False (default), RemoteImageBuilder should pass overwrite_cache=False."""
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    mock_validate.return_value = ("spec_url", "context_url")
    mock_get_secrets.return_value = None
    mock_get_fqin.return_value = "registry/image:tag"

    mock_cfg = mock.MagicMock()
    mock_cfg.project = "test"
    mock_cfg.domain = "development"
    mock_get_init_config.return_value = mock_cfg

    mock_run = _make_mock_build_run()

    mock_runner = mock.MagicMock()
    mock_runner.run.aio = mock.AsyncMock(return_value=mock_run)
    mock_flyte_module.with_runcontext.return_value = mock_runner

    mock_task = mock.MagicMock()
    mock_task.override.aio = mock.AsyncMock(return_value=mock_task)
    mock_remote.Task.get.return_value = mock_task

    builder = RemoteImageBuilder()
    img = Image.from_debian_base()
    result = await builder.build_image(img, queue=queue)

    mock_flyte_module.with_runcontext.assert_called_once()
    call_kwargs = mock_flyte_module.with_runcontext.call_args.kwargs
    assert call_kwargs.get("overwrite_cache") is False
    assert call_kwargs["queue"] == queue
    # The launched run's identifier is exposed as build_run alongside the live handle.
    assert result.remote_run is mock_run
    assert result.build_run == RunIdentifierData(org="test-org", project="test", domain="development", name="build123")


@mock.patch("flyte._internal.imagebuild.remote_builder.remote")
@mock.patch("flyte._internal.imagebuild.remote_builder.flyte")
@mock.patch("flyte._internal.imagebuild.remote_builder._validate_configuration", new_callable=mock.AsyncMock)
@mock.patch("flyte._internal.imagebuild.remote_builder._get_fully_qualified_image_name")
@mock.patch("flyte._internal.imagebuild.remote_builder._get_build_secrets_from_image")
@mock.patch("flyte._initialize.get_init_config")
@pytest.mark.asyncio
async def test_remote_builder_force_sets_overwrite_cache(
    mock_get_init_config, mock_get_secrets, mock_get_fqin, mock_validate, mock_flyte_module, mock_remote
):
    """When force=True, RemoteImageBuilder should pass overwrite_cache=True to with_runcontext."""
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    mock_validate.return_value = ("spec_url", "context_url")
    mock_get_secrets.return_value = None
    mock_get_fqin.return_value = "registry/image:tag"

    mock_cfg = mock.MagicMock()
    mock_cfg.project = "test"
    mock_cfg.domain = "development"
    mock_get_init_config.return_value = mock_cfg

    mock_run = _make_mock_build_run()

    mock_runner = mock.MagicMock()
    mock_runner.run.aio = mock.AsyncMock(return_value=mock_run)
    mock_flyte_module.with_runcontext.return_value = mock_runner

    mock_task = mock.MagicMock()
    mock_task.override.aio = mock.AsyncMock(return_value=mock_task)
    mock_remote.Task.get.return_value = mock_task

    builder = RemoteImageBuilder()
    img = Image.from_debian_base()
    await builder.build_image(img, force=True)

    mock_flyte_module.with_runcontext.assert_called_once()
    call_kwargs = mock_flyte_module.with_runcontext.call_args.kwargs
    assert call_kwargs.get("overwrite_cache") is True


@mock.patch("flyte._internal.imagebuild.remote_builder.remote")
@mock.patch("flyte._internal.imagebuild.remote_builder.flyte")
@mock.patch("flyte._internal.imagebuild.remote_builder._validate_configuration", new_callable=mock.AsyncMock)
@mock.patch("flyte._internal.imagebuild.remote_builder._get_fully_qualified_image_name")
@mock.patch("flyte._internal.imagebuild.remote_builder._get_build_secrets_from_image")
@mock.patch("flyte._initialize.get_init_config")
@pytest.mark.asyncio
async def test_remote_builder_wait_false_still_returns_build_run(
    mock_get_init_config, mock_get_secrets, mock_get_fqin, mock_validate, mock_flyte_module, mock_remote
):
    """With wait=False the build is in flight (uri=None), but its run identifier is known."""
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    mock_validate.return_value = ("spec_url", "context_url")
    mock_get_secrets.return_value = None

    mock_cfg = mock.MagicMock()
    mock_cfg.project = "test"
    mock_cfg.domain = "development"
    mock_get_init_config.return_value = mock_cfg

    mock_run = _make_mock_build_run()

    mock_runner = mock.MagicMock()
    mock_runner.run.aio = mock.AsyncMock(return_value=mock_run)
    mock_flyte_module.with_runcontext.return_value = mock_runner

    mock_task = mock.MagicMock()
    mock_task.override.aio = mock.AsyncMock(return_value=mock_task)
    mock_remote.Task.get.return_value = mock_task

    builder = RemoteImageBuilder()
    img = Image.from_debian_base()
    result = await builder.build_image(img, wait=False)

    assert result.uri is None
    assert result.remote_run is mock_run
    assert result.build_run == RunIdentifierData(org="test-org", project="test", domain="development", name="build123")
    mock_run.wait.aio.assert_not_called()


def _make_mock_process(returncode, stdout_bytes, stderr_bytes):
    proc = mock.AsyncMock()
    proc.communicate.return_value = (stdout_bytes, stderr_bytes)
    proc.returncode = returncode
    return proc


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_multiplatform_found(mock_exec):
    """Image with matching multi-platform manifest list is found."""
    manifest = {
        "manifests": [
            {"platform": {"os": "linux", "architecture": "amd64"}, "digest": "sha256:aaa"},
            {"platform": {"os": "linux", "architecture": "arm64"}, "digest": "sha256:bbb"},
        ]
    }
    mock_exec.return_value = _make_mock_process(0, json.dumps(manifest).encode(), b"")
    result = await LocalDockerCommandImageChecker.image_exists("localhost:30000/flyte", "abc123")
    assert result == "localhost:30000/flyte:abc123"


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_filters_attestation_manifests(mock_exec):
    """Attestation manifests (no platform.os) are filtered out."""
    manifest = {
        "manifests": [
            {"platform": {"os": "linux", "architecture": "amd64"}, "digest": "sha256:aaa"},
            {
                "digest": "sha256:ccc",
                "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
            },
        ]
    }
    mock_exec.return_value = _make_mock_process(0, json.dumps(manifest).encode(), b"")
    result = await LocalDockerCommandImageChecker.image_exists("registry/img", "tag1")
    assert result == "registry/img:tag1"


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_single_platform_manifest(mock_exec):
    """Single-platform image without a manifests key is treated as found."""
    manifest = {"schemaVersion": 2, "config": {"digest": "sha256:abc"}}
    mock_exec.return_value = _make_mock_process(0, json.dumps(manifest).encode(), b"")
    result = await LocalDockerCommandImageChecker.image_exists("registry/img", "tag1")
    assert result == "registry/img:tag1"


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_not_found(mock_exec):
    """When stderr contains 'no such manifest', returns None."""
    mock_exec.return_value = _make_mock_process(1, b"", b"no such manifest: registry/img:tag1")
    result = await LocalDockerCommandImageChecker.image_exists("registry/img", "tag1")
    assert result is None


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_manifest_unknown(mock_exec):
    """When stderr contains 'manifest unknown', returns None."""
    mock_exec.return_value = _make_mock_process(1, b"", b"manifest unknown")
    result = await LocalDockerCommandImageChecker.image_exists("registry/img", "tag1")
    assert result is None


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_arch_mismatch(mock_exec):
    """Image exists but doesn't have the requested architecture."""
    manifest = {
        "manifests": [
            {"platform": {"os": "linux", "architecture": "arm64"}, "digest": "sha256:bbb"},
        ]
    }
    mock_exec.return_value = _make_mock_process(0, json.dumps(manifest).encode(), b"")
    result = await LocalDockerCommandImageChecker.image_exists("registry/img", "tag1", arch=("linux/amd64",))
    assert result is None


@mock.patch("asyncio.create_subprocess_exec")
@pytest.mark.asyncio
async def test_local_docker_checker_unexpected_error_raises(mock_exec):
    """Non-zero exit with unexpected stderr raises RuntimeError."""
    mock_exec.return_value = _make_mock_process(1, b"", b"connection refused")
    with pytest.raises(RuntimeError, match="Failed to run docker buildx imagetools inspect"):
        await LocalDockerCommandImageChecker.image_exists("registry/img", "tag1")


def _plugin_builder(exc):
    """A third-party builder (not one of the SDK's own) whose build_image raises ``exc``."""

    class _PluginBuilder:
        async def build_image(self, image, dry_run, wait=True, force=False):
            raise exc

        def get_checkers(self):
            return None

    return _PluginBuilder()


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_plugin_builder_failure_becomes_image_build_error(mock_image_exists, mock_get_builder):
    """A bare exception from a third-party builder is surfaced as ImageBuildError.

    Regression for FLYTE-SDK-58: a plugin builder registered through the
    `flyte.plugins.image_builders` entry point raised
    ``RuntimeError("Failed to get GitHub credentials from git askpass ...")`` — a message about the
    user's own environment — which escaped the engine untouched and was reported as an SDK crash.
    """
    from flyte._sentry import _is_user_error
    from flyte.errors import ImageBuildError

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    original = RuntimeError("Failed to get GitHub credentials from git askpass - please reload your terminal")
    mock_get_builder.return_value = _plugin_builder(original)

    img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
    with pytest.raises(ImageBuildError, match="failed to build") as exc_info:
        await ImageBuildEngine.build(image=img, builder="remote")

    # The original message survives, and the cause chain is kept for debugging.
    assert "git askpass" in str(exc_info.value)
    assert exc_info.value.__cause__ is original
    # The point of the exercise: it no longer looks like an SDK crash to Sentry.
    assert _is_user_error(exc_info.value)


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_plugin_builder_classified_errors_pass_through(mock_image_exists, mock_get_builder):
    """Exceptions that already carry a classification are re-raised as-is, not double-wrapped."""
    import click

    from flyte.errors import ImageBuildError

    for original in (ImageBuildError("already classified"), click.Abort(), click.ClickException("bad flag")):
        ImageBuildEngine._build.cache_clear()
        mock_image_exists.return_value = None
        mock_get_builder.return_value = _plugin_builder(original)

        img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
        with pytest.raises(type(original)) as exc_info:
            await ImageBuildEngine.build(image=img, builder="remote")
        assert exc_info.value is original


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_builtin_builder_failure_is_not_wrapped(mock_image_exists):
    """Failures in the SDK's own builders are real bugs — they must keep reaching crash reporting."""
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    original = RuntimeError("boom inside the SDK builder")

    img = Image.from_base("ghcr.io/example/base:latest").clone(name="my-app", extendable=True)
    with mock.patch.object(RemoteImageBuilder, "build_image", new_callable=mock.AsyncMock) as mock_build:
        mock_build.side_effect = original
        with pytest.raises(RuntimeError) as exc_info:
            await ImageBuildEngine.build(image=img, builder="remote")

    assert exc_info.value is original


def test_custom_builder_load_failure_raises_image_build_error():
    """A plugin that fails to import is a user-environment problem, not an SDK crash."""
    from flyte._sentry import _is_user_error
    from flyte.errors import ImageBuildError

    class _FailingEntryPoint:
        name = "my-builder"

        @staticmethod
        def load():
            raise ImportError("No module named 'my_builder_deps'")

    with mock.patch("flyte._internal.imagebuild.image_builder.entry_points", return_value=[_FailingEntryPoint()]):
        with pytest.raises(ImageBuildError, match="Failed to load image builder my-builder") as exc_info:
            ImageBuildEngine._get_builder("my-builder")

    assert isinstance(exc_info.value.__cause__, ImportError)
    assert _is_user_error(exc_info.value)


@pytest.mark.asyncio
async def test_concurrent_builds_on_different_queues_are_not_coalesced():
    import asyncio

    from flyte._build import ImageBuild
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    builder = RemoteImageBuilder()
    image = Image.from_debian_base().with_pip_packages("requests")
    ImageBuildEngine._build.cache_clear()
    with (
        mock.patch.object(ImageBuildEngine, "_get_builder", return_value=builder),
        mock.patch.object(builder, "build_image", new_callable=mock.AsyncMock) as build,
        mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache"),
    ):
        build.return_value = ImageBuild(uri="registry/image:tag", remote_run=None)
        await asyncio.gather(
            ImageBuildEngine.build(image, builder="remote", force=True, queue="union-serverless"),
            ImageBuildEngine.build(image, builder="remote", force=True, queue="dogfood"),
        )
        assert {call.kwargs["queue"] for call in build.await_args_list} == {"union-serverless", "dogfood"}
        assert build.await_count == 2
    ImageBuildEngine._build.cache_clear()


def _localhost_init_config(builder):
    cfg = mock.MagicMock()
    cfg.image_registry = None
    cfg.image_builder = builder
    cfg.client.endpoint = "dns:///localhost:30080"
    return cfg


@pytest.fixture
def no_ambient_registry(monkeypatch):
    monkeypatch.delenv("FLYTE_IMAGE_REGISTRY", raising=False)
    with mock.patch("flyte.config._config.ImageConfig.auto") as auto:
        auto.return_value = mock.MagicMock(registry=None)
        yield


@pytest.mark.parametrize(
    ("builder", "expected_registry"),
    [
        # A remote builder (unibox, a port-forward to a cluster) gets the bare name and picks
        # its own repository; localhost:30000/<name> would get that repository prefixed on.
        ("remote", None),
        # A local build next to `flyte start devbox` still pushes to its registry.
        ("local", "localhost:30000"),
    ],
)
@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_localhost_registry_only_for_local_builds(
    mock_image_exists, mock_get_builder, mock_write_cache, no_ambient_registry, builder, expected_registry
):
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    mock_builder = mock.AsyncMock()
    mock_builder.build_image.return_value = ImageBuild(uri="built", remote_run=None)
    mock_get_builder.return_value = mock_builder

    cfg = _localhost_init_config(builder)
    with (
        mock.patch("flyte._initialize._get_init_config", return_value=cfg),
        mock.patch("flyte._internal.imagebuild.image_builder._get_init_config", return_value=cfg),
    ):
        img = Image.from_debian_base(name="my-app").with_pip_packages("requests")
        assert img.registry is None
        await ImageBuildEngine.build(image=img)

    built_image = mock_builder.build_image.call_args.args[0]
    assert built_image.registry == expected_registry
    if expected_registry is None:
        assert built_image.uri.startswith("my-app:")
    else:
        assert built_image.uri.startswith(f"{expected_registry}/my-app:")


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_configured_registry_used_by_remote_builds(
    mock_image_exists, mock_get_builder, mock_write_cache, no_ambient_registry
):
    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = None
    mock_builder = mock.AsyncMock()
    mock_builder.build_image.return_value = ImageBuild(uri="built", remote_run=None)
    mock_get_builder.return_value = mock_builder

    cfg = _localhost_init_config("remote")
    cfg.image_registry = "cfg.registry.io/team"
    with (
        mock.patch("flyte._initialize._get_init_config", return_value=cfg),
        mock.patch("flyte._internal.imagebuild.image_builder._get_init_config", return_value=cfg),
    ):
        img = Image.from_debian_base(name="my-app").with_pip_packages("requests")
        await ImageBuildEngine.build(image=img)

    assert mock_builder.build_image.call_args.args[0].registry == "cfg.registry.io/team"


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@pytest.mark.asyncio
async def test_prebuilt_images_need_no_builder(mock_get_builder):
    """An image that is never built (a plain base image) is used as is, without loading any builder:
    a configured plugin that is unavailable does not break deploying it."""
    mock_get_builder.side_effect = ValueError("unknown builder")
    ImageBuildEngine._image_exists.cache_clear()
    img = Image.from_base("python:3.12")
    assert await ImageBuildEngine.image_exists(img, "q", builder="some-plugin") == img.uri
    mock_get_builder.assert_not_called()


@mock.patch("flyte._internal.imagebuild.image_builder._write_image_cache")
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@pytest.mark.asyncio
async def test_build_and_lookup_use_the_same_builder(mock_get_builder, _mock_write_cache):
    """build(..., builder="local") looks up with the local builder's checkers, unscoped by the queue,
    even when the configured builder is remote."""
    from flyte._upload_queue import upload_queue

    ImageBuildEngine._build.cache_clear()
    ImageBuildEngine._image_exists.cache_clear()
    asked = []

    class LocalChecker:
        @classmethod
        async def image_exists(cls, repository, tag, arch=("linux/amd64",)):
            return "registry.example/my-app:local"

    local = mock.AsyncMock()
    local.get_checkers = mock.Mock(return_value=[LocalChecker])

    def get_builder(spec):
        asked.append(spec)
        return local if spec == "local" else _remote_builder()

    mock_get_builder.side_effect = get_builder
    with mock.patch(
        "flyte._internal.imagebuild.image_builder._get_init_config", return_value=mock.Mock(image_builder="remote")
    ):
        with upload_queue("a"):
            got = await ImageBuildEngine.build(image=_app_image(), builder="local")
    assert got.uri == "registry.example/my-app:local"
    assert set(asked) == {"local"}, "the remote builder is never consulted"


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@pytest.mark.asyncio
async def test_named_remote_plugin_is_queue_scoped(mock_get_builder, mock_image_exists):
    """A builder plugin named by string that subclasses the remote builder builds per queue."""
    import flyte._internal.imagebuild.image_builder as ib
    from flyte._upload_queue import upload_queue

    ImageBuildEngine._build.cache_clear()
    ib._plugin_queue_scoped.clear()
    mock_get_builder.return_value = _remote_builder()
    mock_image_exists.side_effect = lambda image, queue=None, builder=None: f"registry.example/{queue}:v1"

    with upload_queue("a"):
        a = await ImageBuildEngine.build(image=_app_image(), builder="my-remote-plugin")
    with upload_queue("b"):
        b = await ImageBuildEngine.build(image=_app_image(), builder="my-remote-plugin")
    assert (a.uri, b.uri) == ("registry.example/a:v1", "registry.example/b:v1")


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine.image_exists", new_callable=mock.AsyncMock)
@pytest.mark.asyncio
async def test_unhashable_builder_instance(mock_image_exists):
    """A configured builder that is not hashable (a mutable dataclass) still builds and caches."""
    import dataclasses

    @dataclasses.dataclass
    class MyBuilder:
        name: str = "mine"

        def get_checkers(self):
            return None

    ImageBuildEngine._build.cache_clear()
    mock_image_exists.return_value = "registry.example/my-app:v1"
    builder = MyBuilder()
    first = await ImageBuildEngine.build(image=_app_image(), builder=builder)
    second = await ImageBuildEngine.build(image=_app_image(), builder=builder)
    assert first.uri == second.uri == "registry.example/my-app:v1"
    assert mock_image_exists.await_count == 1, "the second build is served from the cache"


@mock.patch("flyte._internal.imagebuild.image_builder.ImageBuildEngine._get_builder")
@pytest.mark.asyncio
async def test_building_a_prebuilt_image_needs_no_builder(mock_get_builder):
    """flyte.build(Image.from_base(...)) needs no build, so a configured plugin that is unavailable is
    never loaded, whatever the queue."""
    import flyte._internal.imagebuild.image_builder as ib
    from flyte._upload_queue import upload_queue

    mock_get_builder.side_effect = ValueError("unknown builder")
    ImageBuildEngine._build.cache_clear()
    ib._plugin_queue_scoped.clear()
    img = Image.from_base("python:3.12")
    with upload_queue("q"):
        result = await ImageBuildEngine.build(image=img, builder="unavailable-plugin")
    assert result.uri == img.uri
    mock_get_builder.assert_not_called()
