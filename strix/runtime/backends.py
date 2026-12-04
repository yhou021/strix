"""Sandbox backend registry — selected via STRIX_RUNTIME_BACKEND (default: docker)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from agents.sandbox.manifest import Manifest


logger = logging.getLogger(__name__)


SandboxBackend = Callable[..., Awaitable[tuple[Any, Any]]]

_WORKSPACE_READY_TIMEOUT_S = 120.0
_WORKSPACE_READY_POLL_S = 0.25
_WORKSPACE_READY_PROBE_TIMEOUT_S = 10.0

# Wait until the container's entrypoint UID remap (when active) has updated
# /etc/passwd and chowned /workspace. Without this, an immediate write after
# session.start() (such as staging --workspace-file archives) races with
# `chown -R /home/pentester` and fails with EACCES as the remapped UID.
_WORKSPACE_READY_SCRIPT = (
    'if [ -n "${STRIX_HOST_UID:-}" ] && [ "${STRIX_HOST_UID}" != "0" ] '
    "&& grep -q STRIX_HOST_UID /usr/local/bin/docker-entrypoint.sh 2>/dev/null; then "
    '[ "$(id -u)" = "${STRIX_HOST_UID}" ] && [ -w /workspace ]; '
    "else "
    "[ -w /workspace ]; "
    "fi"
)


async def _wait_for_workspace_ready(
    session: Any,
    *,
    timeout_s: float = _WORKSPACE_READY_TIMEOUT_S,
    poll_s: float = _WORKSPACE_READY_POLL_S,
) -> None:
    """Block until the sandbox user can write to ``/workspace``."""
    deadline = time.monotonic() + timeout_s
    last_detail = ""
    while True:
        result = await session.exec(
            "sh",
            "-c",
            _WORKSPACE_READY_SCRIPT,
            timeout=_WORKSPACE_READY_PROBE_TIMEOUT_S,
        )
        if result.ok():
            return
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        last_detail = f"exit {result.exit_code}" + (f": {stderr}" if stderr else "")
        if not await session.running():
            raise RuntimeError(
                f"Sandbox container exited before /workspace became writable ({last_detail})"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Timed out waiting for sandbox /workspace to become writable after "
                f"{timeout_s:.0f}s ({last_detail})"
            )
        await asyncio.sleep(min(poll_s, remaining))


async def _docker_backend(
    *,
    image: str,
    manifest: Manifest,
    exposed_ports: tuple[int, ...],
    bind_mounts: list[dict[str, Any]] | None = None,
) -> tuple[Any, Any]:
    """Bring up a session backed by the local Docker daemon.

    Uses :class:`StrixDockerSandboxClient` to inject NET_ADMIN /
    NET_RAW caps + ``host.docker.internal`` host-gateway, on the same
    endpoint the startup check resolved (``DOCKER_HOST``, docker context,
    default socket). Imports ``docker`` lazily so deployments that target
    a non-Docker backend don't need the docker-py library installed.

    ``session.start()`` is what materializes the manifest into the running
    container — the SDK's ``client.create()`` only builds the inner session
    object without applying it. ``async with session:`` would call it too, but
    Strix manages session lifetime explicitly via ``client.delete()`` so we
    trigger ``start()`` ourselves.
    """
    from agents.sandbox.sandboxes.docker import DockerSandboxClientOptions

    from strix.runtime.docker_client import StrixDockerSandboxClient
    from strix.runtime.docker_connection import connect_docker

    client = StrixDockerSandboxClient(connect_docker())
    client.strix_bind_mounts = bind_mounts or []
    options = DockerSandboxClientOptions(image=image, exposed_ports=exposed_ports)
    session = await client.create(options=options, manifest=manifest)
    try:
        await session.start()
        await _wait_for_workspace_ready(session)
    except BaseException:
        with contextlib.suppress(Exception):
            await client.delete(session)
        raise
    return client, session


_BACKENDS: dict[str, SandboxBackend] = {
    "docker": _docker_backend,
}

_BIND_MOUNT_BACKENDS: set[str] = {"docker"}


def get_backend(name: str) -> SandboxBackend:
    """Return the backend factory for ``name`` or raise.

    Args:
        name: Backend identifier (e.g. ``"docker"``). Match is exact;
            no fallback. Unknown values raise so config typos surface
            immediately instead of silently picking a default.
    """
    backend = _BACKENDS.get(name)
    if backend is None:
        supported = ", ".join(sorted(_BACKENDS))
        raise ValueError(
            f"Unknown STRIX_RUNTIME_BACKEND: {name!r} (supported: {supported})",
        )
    logger.debug("Selected sandbox backend: %s", name)
    return backend


def register_backend(
    name: str,
    backend: SandboxBackend,
    *,
    supports_bind_mounts: bool = False,
) -> None:
    """Register a custom backend under ``name``.

    Intended for downstream users who ship their own runtime — register
    before any ``session_manager.create_or_reuse`` call. Re-registering
    an existing name overwrites the prior entry. ``supports_bind_mounts``
    defaults to False: a remote runtime cannot see the caller's filesystem, so
    it is handed local sources as manifest entries to upload instead.
    """
    _BACKENDS[name] = backend
    if supports_bind_mounts:
        _BIND_MOUNT_BACKENDS.add(name)
    else:
        _BIND_MOUNT_BACKENDS.discard(name)
    logger.info("Registered sandbox backend: %s (bind mounts: %s)", name, supports_bind_mounts)


def backend_supports_bind_mounts(name: str) -> bool:
    return name in _BIND_MOUNT_BACKENDS


def supported_backends() -> list[str]:
    return sorted(_BACKENDS)
