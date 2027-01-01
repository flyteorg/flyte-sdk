from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
import sqlite3
import time
import typing
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, ClassVar, Dict, Iterator, Optional, Tuple

from async_lru import alru_cache
from typing_extensions import Protocol

from flyte._image import Architecture, Image
from flyte._initialize import _get_init_config

# ImageCache is re-exported: released plugins import it from this module.
from flyte._internal.image_cache import ImageCache, RunIdentifierData  # noqa: F401
from flyte._logging import logger
from flyte._persistence._db import LocalDB
from flyte._status import status
from flyte._utils.entry_points import entry_points

_IMAGE_CACHE_TTL_DAYS = 1

if TYPE_CHECKING:
    from flyte._build import ImageBuild


class ImageBuilder(Protocol):
    async def build_image(
        self, image: Image, dry_run: bool, wait: bool = True, force: bool = False
    ) -> "ImageBuild": ...

    def get_checkers(self) -> Optional[typing.List[typing.Type[ImageChecker]]]:
        """
        Returns ImageCheckers that can be used to check if the image exists in the registry.
        If None, then use the default checkers.
        """
        return None


class ImageChecker(Protocol):
    @classmethod
    async def image_exists(
        cls, repository: str, tag: str, arch: Tuple[Architecture, ...] = ("linux/amd64",)
    ) -> Optional[str]:
        """
        Check whether an image exists in a registry or cache.

        Returns the image URI if found, or None if the image definitively does not exist.
        Raise an exception if existence cannot be determined (e.g. cache miss, network failure)
        so the next checker in the chain gets a chance.
        """
        ...


class DockerAPIImageChecker(ImageChecker):
    """
    Unfortunately only works for docker hub as there's no way to get a public token for ghcr.io. See SO:
    https://stackoverflow.com/questions/57316115/get-manifest-of-a-public-docker-image-hosted-on-docker-hub-using-the-docker-regi
    The token used here seems to be short-lived (<1 second), so copy pasting doesn't even work.
    """

    @classmethod
    async def image_exists(
        cls, repository: str, tag: str, arch: Tuple[Architecture, ...] = ("linux/amd64",)
    ) -> Optional[str]:
        import httpx

        if "/" not in repository:
            repository = f"library/{repository}"

        auth_url = "https://auth.docker.io/token"
        service = "registry.docker.io"
        scope = f"repository:{repository}:pull"

        async with httpx.AsyncClient() as client:
            # Get auth token
            auth_response = await client.get(auth_url, params={"service": service, "scope": scope})
            if auth_response.status_code != 200:
                raise Exception(f"Failed to get auth token: {auth_response.status_code}")

            token = auth_response.json()["token"]

            # ghcr.io/union-oss/flyte:latest
            manifest_url = f"https://registry-1.docker.io/v2/{repository}/manifests/{tag}"
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": (
                    "application/vnd.docker.distribution.manifest.v2+json,"
                    "application/vnd.docker.distribution.manifest.list.v2+json"
                ),
            }

            manifest_response = await client.get(manifest_url, headers=headers)
            if manifest_response.status_code != 200:
                logger.warning(f"Image not found: {repository}:{tag} (HTTP {manifest_response.status_code})")
                return None

            manifest_list = manifest_response.json()["manifests"]
            architectures = [f"{m['platform']['os']}/{m['platform']['architecture']}" for m in manifest_list]

            if set(arch).issubset(set(architectures)):
                logger.debug(f"Image {repository}:{tag} found with arch {architectures}")
                return f"{repository}:{tag}"
            else:
                logger.debug(f"Image {repository}:{tag} has {architectures}, but missing {arch}")
                return None


# The queue a remote image lookup or build is for, set by ImageBuildEngine while it runs one: the
# remote builder's images live in the registry of that queue's cluster pool, which can differ
# between pools, so their persistent cache entries are per queue. Unset for the local builders,
# whose images live in one registry whatever the queue.
_image_cache_queue: ContextVar[str | None] = ContextVar("_image_cache_queue", default=None)


@contextmanager
def _image_cache_scope(queue: str | None) -> Iterator[None]:
    token = _image_cache_queue.set(queue)
    try:
        yield
    finally:
        _image_cache_queue.reset(token)


def _cache_key(repository: str, tag: str, arch: Tuple[str, ...]) -> str:
    """Return a stable cache key for an image, scoped to the current endpoint/project/domain and,
    for a remote build, to the queue it is for (see `_image_cache_queue`)."""
    from flyte._persistence._db import _cache_scope

    raw = f"{_cache_scope()}:{repository}:{tag}:{','.join(sorted(arch))}"
    if queue := _image_cache_queue.get():
        raw += f":queue={queue}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _read_image_cache(repository: str, tag: str, arch: Tuple[str, ...]) -> Optional[str]:
    """Look up a previously verified image URI by repository, tag, and arch. Returns image_uri or None."""
    try:
        cutoff = time.time() - _IMAGE_CACHE_TTL_DAYS * 86400
        key = _cache_key(repository, tag, arch)
        with LocalDB.sync_conn() as conn:
            row = conn.execute(
                "SELECT image_uri FROM image_cache WHERE key = ? AND created_at > ?",
                (key, cutoff),
            ).fetchone()
        # Prune expired entries ~5% of the time to avoid doing it on every read
        if random.random() < 0.05:
            with LocalDB._write_lock:
                conn.execute("DELETE FROM image_cache WHERE created_at <= ?", (cutoff,))
                conn.commit()
        if row:
            return row[0]
    except (OSError, sqlite3.Error) as e:
        logger.debug(f"Failed to read image cache: {e}")
    return None


def _write_image_cache(repository: str, tag: str, arch: Tuple[str, ...], image_uri: str) -> None:
    """Persist a verified image URI to the SQLite cache."""
    try:
        conn = LocalDB.get_sync()
        with LocalDB._write_lock:
            conn.execute(
                "INSERT OR REPLACE INTO image_cache (key, image_uri, created_at) VALUES (?, ?, ?)",
                (_cache_key(repository, tag, arch), image_uri, time.time()),
            )
            conn.commit()
    except (OSError, sqlite3.Error) as e:
        logger.debug(f"Failed to write image cache: {e}")


class PersistentCacheImageChecker(ImageChecker):
    """Check if image was previously verified and cached in SQLite (~0ms)."""

    @classmethod
    async def image_exists(
        cls, repository: str, tag: str, arch: Tuple[Architecture, ...] = ("linux/amd64",)
    ) -> Optional[str]:
        uri = _read_image_cache(repository, tag, arch)
        if uri:
            logger.debug(f"Image {uri} found in persistent cache")
            return uri
        # Cache miss — raise so the next checker in the chain gets a chance.
        # Returning None would mean "image definitely doesn't exist".
        raise LookupError(f"Image {repository}:{tag} not found in persistent cache")


class LocalDockerCommandImageChecker(ImageChecker):
    command_name: ClassVar[str] = "docker"

    @classmethod
    async def image_exists(
        cls, repository: str, tag: str, arch: Tuple[Architecture, ...] = ("linux/amd64",)
    ) -> Optional[str]:
        # Use buildx imagetools inspect which works with both OCI and Docker manifest formats,
        # including local/insecure registries that docker manifest inspect doesn't handle well.
        process = await asyncio.create_subprocess_exec(
            cls.command_name,
            "buildx",
            "imagetools",
            "inspect",
            f"{repository}:{tag}",
            "--raw",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode != 0:
            stderr_str = stderr.decode() if stderr else ""
            if "manifest unknown" in stderr_str or "no such manifest" in stderr_str or "not found" in stderr_str:
                logger.debug(f"Image {repository}:{tag} not found using the docker command.")
                return None
            raise RuntimeError(f"Failed to run docker buildx imagetools inspect {repository}:{tag}: {stderr_str}")

        inspect_data = json.loads(stdout.decode())
        if "manifests" not in inspect_data:
            # Single-platform image without a manifest list — image exists
            logger.debug(f"Image {repository}:{tag} found (single-platform manifest)")
            return f"{repository}:{tag}"
        manifest_list = [m for m in inspect_data["manifests"] if "platform" in m and "os" in m.get("platform", {})]
        architectures = [f"{x['platform']['os']}/{x['platform']['architecture']}" for x in manifest_list]
        if set(architectures) >= set(arch):
            logger.debug(f"Image {repository}:{tag} found for architecture(s) {arch}, has {architectures}")
            return f"{repository}:{tag}"

        # Otherwise write a message and return false to trigger build
        logger.debug(f"Image {repository}:{tag} not found for architecture(s) {arch}, only has {architectures}")
        return None


class LocalPodmanCommandImageChecker(LocalDockerCommandImageChecker):
    command_name: ClassVar[str] = "podman"


def _is_builtin_builder(builder: ImageBuilder) -> bool:
    """True for the builders shipped with the SDK; anything else is third-party plugin code."""
    from flyte._internal.imagebuild.docker_builder import DockerImageBuilder
    from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

    # PodmanImageBuilder subclasses DockerImageBuilder, so it is covered here.
    return isinstance(builder, (DockerImageBuilder, RemoteImageBuilder))


def _builds_locally(builder: "str | ImageBuilder | None") -> bool:
    """True for the builders that build on this machine and push from the client.

    Only these need a push registry resolved client-side; the remote builder resolves it
    server-side, and a third-party builder makes its own arrangements.
    """
    if isinstance(builder, str) or builder is None:
        return str(builder) in ("local", "local-podman")
    from flyte._internal.imagebuild.docker_builder import DockerImageBuilder

    # PodmanImageBuilder subclasses DockerImageBuilder.
    return isinstance(builder, DockerImageBuilder)


def _is_already_classified(e: Exception) -> bool:
    """True when the exception already carries its own user-facing classification."""
    import click

    from flyte.errors import BaseRuntimeError

    return isinstance(e, (BaseRuntimeError, click.Abort, click.exceptions.Exit, click.ClickException))


def _pin_tag(image: Image) -> Image:
    """A copy of `image` with its tag computed, so cache keys and the URI follow the files the layers copy."""
    pinned = copy.copy(image)
    pinned.__dict__.pop("uri", None)
    object.__setattr__(pinned, "_tag", image._final_tag)
    return pinned


class _BuilderRef:
    """A builder instance as a cache key: compared by identity, so an instance that is not hashable
    (e.g. a mutable dataclass) can still key the build and lookup caches."""

    __slots__ = ("builder",)

    def __init__(self, builder: ImageBuilder):
        self.builder = builder

    def __hash__(self) -> int:
        return id(self.builder)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _BuilderRef) and other.builder is self.builder

    @staticmethod
    def key(spec: "str | ImageBuilder") -> "str | _BuilderRef":
        return spec if isinstance(spec, str) else _BuilderRef(spec)

    @staticmethod
    def unwrap(key: "str | _BuilderRef | ImageBuilder") -> "str | ImageBuilder":
        return key.builder if isinstance(key, _BuilderRef) else key


# Whether an image builder plugin named by string builds remotely (ImageBuildEngine._queue_scoped).
_plugin_queue_scoped: Dict[str, bool] = {}


class ImageBuildEngine:
    """
    ImageBuildEngine contains a list of builders that can be used to build an ImageSpec.
    """

    ImageBuilderType = typing.Literal["local", "local-podman", "remote"]

    @staticmethod
    def _builder_spec(builder: str | ImageBuilder | None) -> str | ImageBuilder:
        """The builder a build or lookup uses, as asked for (a name or an instance): `builder`, else the
        configured one, else local. Constructing it is left to where it is used."""
        if builder is not None:
            return builder
        cfg = _get_init_config()
        return cfg.image_builder if cfg and cfg.image_builder else "local"

    @staticmethod
    def _queue_scoped(spec: str | ImageBuilder | _BuilderRef) -> bool:
        """Whether builds and lookups by `spec` depend on the queue: the remote builder's images (and a
        plugin's that subclasses it) live in the registry of the queue's cluster pool; the local
        builders' do not. A plugin named by string is resolved once to tell."""
        from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

        if isinstance(spec, _BuilderRef):
            spec = spec.builder
        if spec == "remote":
            return True
        if spec in ("local", "local-podman"):
            return False
        if isinstance(spec, str):
            if spec not in _plugin_queue_scoped:
                _plugin_queue_scoped[spec] = isinstance(ImageBuildEngine._get_builder(spec), RemoteImageBuilder)
            return _plugin_queue_scoped[spec]
        return isinstance(spec, RemoteImageBuilder)

    @staticmethod
    def _needs_check(image: Image) -> bool:
        """Whether the image's existence must be checked at all (see the shortcuts in _check_image)."""
        return image._is_cloned and image.name is not None and image._final_tag != "latest"

    @staticmethod
    async def image_exists(
        image: Image,
        queue: str | None = None,
        builder: ImageBuildEngine.ImageBuilderType | str | ImageBuilder | None = None,
    ) -> Optional[str]:
        """Whether the image exists, by `builder`'s checkers (the configured builder when None), for
        `queue` (else the queue the current run is sent to, `flyte._upload_queue`). A remote lookup asks
        a cluster of that queue's pool, and its result is cached per queue; for the local builders the
        queue does not matter."""
        from flyte._upload_queue import current_upload_queue

        if not ImageBuildEngine._needs_check(image):
            return await ImageBuildEngine._check_image(image, None)  # no builder needed
        spec = ImageBuildEngine._builder_spec(builder)
        queue = (queue or current_upload_queue()) if ImageBuildEngine._queue_scoped(spec) else None
        return await ImageBuildEngine._image_exists(_pin_tag(image), queue, _BuilderRef.key(spec))

    @staticmethod
    @alru_cache
    async def _image_exists(image: Image, queue: str | None, spec: str | _BuilderRef) -> Optional[str]:
        from flyte._upload_queue import upload_queue

        # The lookup routes by the context queue, and its persistent cache entry is per queue.
        with upload_queue(queue) if queue else nullcontext(), _image_cache_scope(queue):
            return await ImageBuildEngine._check_image(image, spec)

    @staticmethod
    async def _check_image(image: Image, spec: str | _BuilderRef | None) -> Optional[str]:
        if not image._is_cloned:
            # Unmodified flyte default images are built and pushed as part of flyte releases,
            # so they are guaranteed to exist — skip the existence check.
            return image.uri
        if image.name is None:
            logger.debug(f"Image {image} has no name. Skip existence check.")
            return image.uri

        tag = image._final_tag

        if tag == "latest":
            logger.debug(f"Image {image} has tag 'latest', skip existence check, always build")
            return image.uri

        builder = ImageBuildEngine._builder_spec(None) if spec is None else _BuilderRef.unwrap(spec)
        image_builder = ImageBuildEngine._get_builder(builder)
        image_checker = image_builder.get_checkers()
        if image_checker is None:
            status.info(f"No image checkers found for builder `{image_builder}`, assuming it exists")
            return image.uri
        for checker in image_checker:
            try:
                repository = image.registry + "/" + image.name if image.registry else image.name
                image_uri = await checker.image_exists(repository, tag, tuple(image.platform))
                if image_uri:
                    logger.debug(f"Image {image_uri} in registry")
                    # Persist to disk so future process invocations skip network checks
                    if checker is not PersistentCacheImageChecker:
                        _write_image_cache(repository, tag, tuple(image.platform), image_uri)
                    return image_uri
                # Checker ran successfully and returned None — image not found
                return None
            except Exception as e:
                logger.debug(f"Error checking image existence with {checker.__name__}: {e}")
                continue

        # All checkers raised exceptions (e.g. network failures) — assume image exists
        status.info(f"All checkers failed to check existence of {image.uri}, assuming it exists")
        return image.uri

    @classmethod
    async def build(
        cls,
        image: Image,
        builder: ImageBuildEngine.ImageBuilderType | str | ImageBuilder | None = None,
        dry_run: bool = False,
        force: bool = False,
        wait: bool = True,
        queue: str | None = None,
    ) -> "ImageBuild":
        """
        Build the image. Images to be tagged with latest will always be built. Otherwise, this engine will check the
        registry to see if the manifest exists.

        Args:
            image:
            builder:
            dry_run: Tell the builder to not actually build. Different builders will have different behaviors.
            force: Skip the existence check and force a rebuild. When using the remote builder, this
                also sets overwrite_cache=True on the build run.
            queue: Queue of the cluster pool a remote build is for (the run's queue when None): the
                lookup, the uploads, the build run and the cache entries all use it. Ignored by the
                local builders.
            wait: Wait for the build to finish. If wait is False when using the remote image builder, the function
                will return the build image task URL.

        Returns:
            An ImageBuild object with the image URI and remote run (if applicable).
        """
        from flyte._upload_queue import current_upload_queue, upload_queue

        # A remote build is for a queue's cluster pool (the explicit one, else the run's): it is looked
        # up there, its spec and context are uploaded to storage that pool reads, the build run goes to
        # that queue, and it is cached for that queue. The local builders do not depend on the queue.
        # One builder for the whole build, its lookup and its cache keys.
        spec = cls._builder_spec(builder)
        # An image that is neither checked nor built (unless forced) needs no builder resolved, so its
        # queue scope is not asked: an unavailable configured plugin cannot break using it.
        builds = force or dry_run or cls._needs_check(image)
        effective_queue = (queue or current_upload_queue()) if builds and cls._queue_scoped(spec) else None
        with upload_queue(effective_queue) if effective_queue else nullcontext():
            return await cls._build(_pin_tag(image), _BuilderRef.key(spec), dry_run, force, wait, effective_queue)

    @classmethod
    @alru_cache
    async def _build(
        cls,
        image: Image,
        builder_key: str | _BuilderRef,
        dry_run: bool,
        force: bool,
        wait: bool,
        queue: str | None,
    ) -> "ImageBuild":
        from flyte._build import ImageBuild
        from flyte._image import _get_push_registry

        builder = _BuilderRef.unwrap(builder_key)

        # Images are commonly declared at module import time, before flyte.init_from_config()
        # records image.registry, and they are given only a configured registry then. Resolve
        # the push registry at build time for local builds: a config-loaded registry, else the
        # localhost dev registry for a localhost endpoint. A remote build keeps the bare name
        # and the backend picks its repository.
        if _builds_locally(builder) and image._is_cloned and not image.registry:
            if registry := _get_push_registry():
                image = image.clone(registry=registry)

        # Skip the existence check when force or dry_run is set.
        image_uri: str | None
        if force or dry_run:
            image_uri = image.uri
            status.step(f"Building image {image_uri}...")
        else:
            image_uri = await cls.image_exists(image, queue, builder)
            if image_uri:
                status.info(f"Image {image_uri} already exists, skipping build")
                return ImageBuild(uri=image_uri, remote_run=None, build_run=get_image_build_run(image_uri))
            image_uri = image.uri
            status.step(f"Image {image_uri} not found, building...")

        # Validate the image before building
        image.validate()

        # If a builder is not specified, use the first registered builder
        img_builder = ImageBuildEngine._get_builder(builder)
        logger.debug(f"Using `{img_builder}` image builder to build image.")

        # Fail fast, before any docker build, when a to-be-built image has no push registry.
        # The default base registry (ghcr.io/flyteorg) is pullable but not pushable by end
        # users, so silently defaulting to it there produces a 403 on push (or a slow
        # ImagePullBackOff at run time). Only the local builders (docker, podman) push from the
        # client; the remote builder resolves the registry server-side. We reach here only when
        # the image does not already exist and must actually be built.
        if _builds_locally(builder) and image._is_cloned and not image.registry:
            from flyte.errors import ImageBuildError

            raise ImageBuildError(
                f"Cannot build image '{image.name or image.uri}': no container registry is configured to push to. "
                "The default base registry (ghcr.io/flyteorg) is read-only for pulls and cannot be pushed to. "
                "Set a push registry via any of:\n"
                "  - add `registry: <your-registry>` under the `image:` section of your config.yaml\n"
                "  - re-run `flyte create config` and add `--registry <your-registry>`\n"
                "  - set the FLYTE_IMAGE_REGISTRY environment variable to <your-registry>\n"
                "  - flyte.Image(...): pass registry='<your-registry>' (e.g. registry='docker.io/<user>')"
            )

        from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

        if isinstance(img_builder, RemoteImageBuilder):
            result = await img_builder.build_image(image, dry_run=dry_run, wait=wait, force=force, queue=queue)
        elif _is_builtin_builder(img_builder):
            result = await img_builder.build_image(image, dry_run=dry_run, wait=wait, force=force)
        else:
            # Third-party builders (registered through the `flyte.plugins.image_builders` entry point, or
            # passed in directly) are not SDK code. Anything they raise describes the user's build setup,
            # not an SDK bug, so surface it as ImageBuildError instead of letting a bare exception escape.
            try:
                result = await img_builder.build_image(image, dry_run=dry_run, wait=wait, force=force)
            except Exception as e:
                if _is_already_classified(e):
                    raise
                from flyte.errors import ImageBuildError

                raise ImageBuildError(
                    f"Image builder `{type(img_builder).__name__}` failed to build {image.uri}: {e}"
                ) from e

        # Persist the freshly built image URI so future runs skip the registry check.
        # Skip when the build wasn't actually pushed (dry_run) or hasn't finished yet (wait=False).
        if not dry_run and wait and result.uri and image.name is not None:
            repository = image.registry + "/" + image.name if image.registry else image.name
            with _image_cache_scope(queue):
                _write_image_cache(repository, image._final_tag, tuple(image.platform), result.uri)

        return result

    @classmethod
    def _get_builder(
        cls, builder: ImageBuildEngine.ImageBuilderType | str | ImageBuilder | None = "local"
    ) -> ImageBuilder:
        if builder is None:
            builder = "local"
        if not isinstance(builder, str):
            return builder
        if builder == "remote":
            from flyte._internal.imagebuild.remote_builder import RemoteImageBuilder

            return RemoteImageBuilder()
        elif builder == "local":
            from flyte._internal.imagebuild.docker_builder import DockerImageBuilder

            return DockerImageBuilder()
        elif builder == "local-podman":
            from flyte._internal.imagebuild.docker_builder import PodmanImageBuilder

            return PodmanImageBuilder()
        else:
            return cls._load_custom_image_builders(builder)

    @classmethod
    def _load_custom_image_builders(cls, name: str) -> ImageBuilder:
        plugins = entry_points(group="flyte.plugins.image_builders")
        for ep in plugins:
            if ep.name != name:
                continue
            try:
                status.info(f"Loading image builder: {ep.name}")
                builder = ep.load()
                if callable(builder):
                    return builder()
                return builder
            except Exception as e:
                from flyte.errors import ImageBuildError

                raise ImageBuildError(f"Failed to load image builder {ep.name} with error: {e}") from e
        # The name comes from the user's config (`image.builder`) or `flyte.init(image_builder=...)`, so an
        # unknown one is a configuration problem -- usually the plugin that registers it is not installed.
        from flyte.errors import ImageBuildError

        raise ImageBuildError(
            f"Unknown image builder type: {name}. Available builders:"
            f" {[ep.name for ep in plugins] + ['local', 'local-podman', 'remote']}."
            f" If `{name}` is provided by a plugin, make sure that plugin is installed in this environment."
        )


# Side channel mapping an image's fully qualified name to the remote build run that
# produced it. The public ImageChecker protocol (flyte.extend) returns only a URI, so a
# checker that learns the originating build run during an existence check records it here
# for ImageBuildEngine.build to attach to cache-hit results. Bounded: one entry per
# unique image checked in this process.
_image_build_runs: Dict[str, RunIdentifierData] = {}


def record_image_build_run(image_uri: str, run_id: RunIdentifierData) -> None:
    _image_build_runs[image_uri] = run_id


def get_image_build_run(image_uri: str) -> Optional[RunIdentifierData]:
    return _image_build_runs.get(image_uri)
