# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restore-time environment and configuration helpers for Dynamo snapshot."""

import contextlib
import logging
import os
import signal
import sys
import time
from inspect import isawaitable
from pathlib import Path
from typing import Awaitable, Callable, TypeVar

from dynamo.common.snapshot.constants import (
    KUBERNETES_OPTIONAL_ENV_NAMES,
    KUBERNETES_REQUIRED_ENV_NAMES,
    RESTORE_COMPLETE_FILE,
    RESTORE_FAILED_FILE,
    RESTORE_RUNTIME_ENV_NAMES,
    SNAPSHOT_CONTROL_DIR,
    SNAPSHOT_CONTROL_DIR_ENV,
    SNAPSHOT_REFRESH_ENVIRONMENT_FILE,
    SNAPSHOT_RESTORE_STANDBY_ENV,
)

logger = logging.getLogger(__name__)
ConfigT = TypeVar("ConfigT")
_PROC_ROOT = Path("/proc")
_FOLLOW_INTERVAL_S = 1.0
_CHILD_GRACE_S = 10.0

_RESTORE_RUNTIME_CONFIG_FIELDS = (
    "namespace",
    "discovery_backend",
    "request_plane",
    "event_plane",
)

_SUPPORTED_RESTORE_ENV_NAMES = {
    *KUBERNETES_REQUIRED_ENV_NAMES,
    *KUBERNETES_OPTIONAL_ENV_NAMES,
    *RESTORE_RUNTIME_ENV_NAMES,
}


async def refresh_snapshot_restore_config(
    config: ConfigT,
    parse_config: Callable[[], object | Awaitable[object]],
    runtime_config: Callable[[object], object] | None = None,
) -> ConfigT:
    """Apply restore env, then rebuild backend config through normal parsing.

    Read the restore Pod's env that Snapshot publishes. Apply that env first
    and then re-run the runtime parser so fields derived from env (namespace,
    discovery backend, request plane, event plane, etc.) follow the same CLI/env
    precedence as a cold start. This avoids brittle ad hoc patches to an
    already-parsed config object.

    Args:
        parse_config: Zero-argument callable that returns a config object after
            reparsing runtime arguments against the updated environment.
        runtime_config: Selector for the Dynamo runtime config object. Backends
            that embed runtime config under a field (for example SGLang's
            ``config.dynamo_args``) can provide a selector while preserving the
            existing backend config and pre-created engine arguments.

    Returns:
        The original config object with runtime fields refreshed.
    """

    apply_snapshot_restore_env()
    parsed = parse_config()
    if isawaitable(parsed):
        parsed_config = await parsed
    else:
        parsed_config = parsed

    target_runtime_config = runtime_config(config) if runtime_config else config
    parsed_runtime_config = (
        runtime_config(parsed_config) if runtime_config else parsed_config
    )
    _copy_restore_runtime_config(target_runtime_config, parsed_runtime_config)
    _validate_kubernetes_restore_env_for_config(target_runtime_config)
    logger.info(
        "Refreshed snapshot restore runtime config",
        extra={
            "dynamo_namespace": getattr(target_runtime_config, "namespace", None),
            "discovery_backend": getattr(
                target_runtime_config, "discovery_backend", None
            ),
            "request_plane": getattr(target_runtime_config, "request_plane", None),
            "event_plane": getattr(target_runtime_config, "event_plane", None),
        },
    )
    return config


def parse_snapshot_restore_runtime_config(argv: list[str] | None) -> object:
    """Parse Dynamo runtime args after restore env has been applied.

    This uses the same ``DynamoRuntimeArgGroup`` env/CLI handling as normal
    backend startup, but avoids reparsing backend engine args or redoing
    backend-specific side effects such as model fetching.
    """

    import argparse

    from dynamo.common.configuration.groups.runtime_args import (
        DynamoRuntimeArgGroup,
        DynamoRuntimeConfig,
    )

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    DynamoRuntimeArgGroup().add_arguments(parser)
    args, _ = parser.parse_known_args(argv)
    config = DynamoRuntimeConfig.from_cli_args(args)
    config.validate()
    return config


def apply_snapshot_restore_env() -> dict[str, str | None]:
    """Apply the restore Pod's env that Snapshot publishes to ``os.environ``.

    A restored process keeps the source Pod's env. Before it restores, the
    Snapshot agent writes the restore container's env to
    ``refresh-environment`` in the control directory, in the format of
    ``/proc/<pid>/environ``.
    """

    control_dir = (
        os.environ.get("SNAPSHOT_CONTROL_DIR")
        or os.environ.get(SNAPSHOT_CONTROL_DIR_ENV)
        or SNAPSHOT_CONTROL_DIR
    )
    environment_path = Path(control_dir) / SNAPSHOT_REFRESH_ENVIRONMENT_FILE
    try:
        environment = environment_path.read_bytes()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"snapshot restore environment not found: {environment_path}"
        ) from exc

    # Clear capture-time values for settings absent from the restore Pod.
    restored_env: dict[str, str | None] = dict.fromkeys(
        sorted(_SUPPORTED_RESTORE_ENV_NAMES)
    )
    for entry in environment.split(b"\0"):
        key, separator, raw_value = entry.partition(b"=")
        name = os.fsdecode(key)
        if separator and name in restored_env:
            restored_env[name] = os.fsdecode(raw_value)

    applied: list[str] = []
    cleared: list[str] = []
    for name, value in restored_env.items():
        if value is None:
            os.environ.pop(name, None)
            cleared.append(name)
        else:
            os.environ[name] = value
            applied.append(name)
    logger.info(
        "Applied snapshot restore environment",
        extra={
            "source": str(environment_path),
            "applied_env": applied,
            "cleared_env": cleared,
        },
    )
    return restored_env


def _validate_kubernetes_restore_env_for_config(config: object) -> None:
    if getattr(config, "discovery_backend", None) == "kubernetes":
        _validate_kubernetes_restore_env()


def _copy_restore_runtime_config(target: object, source: object) -> None:
    for name in _RESTORE_RUNTIME_CONFIG_FIELDS:
        if hasattr(source, name):
            setattr(target, name, getattr(source, name))


def _validate_kubernetes_restore_env() -> None:
    for env_name in KUBERNETES_REQUIRED_ENV_NAMES:
        if not os.environ.get(env_name):
            raise RuntimeError(
                "snapshot restore context requires a non-empty "
                f"{env_name} for kubernetes discovery"
            )


def maybe_run_restore_standby_mode() -> None:
    """Follow the restored worker in standby mode.

    Snapshot restores the worker as a child of this process, PID 1 of the
    restore container. This process forwards SIGTERM and SIGINT to it, so it
    drains, and exits with its status once it is gone. Snapshot restores a Pod
    once, so a restarted container whose Pod already used its restore starts
    the worker cold instead.
    """

    if os.environ.get(SNAPSHOT_RESTORE_STANDBY_ENV) != "1":
        return

    control_dir = Path(os.environ.get(SNAPSHOT_CONTROL_DIR_ENV, SNAPSHOT_CONTROL_DIR))
    if any(
        (control_dir / name).exists()
        for name in (RESTORE_COMPLETE_FILE, RESTORE_FAILED_FILE)
    ):
        logger.warning("This Pod's restore was already used; starting the worker cold")
        cold_env = {
            name: value
            for name, value in os.environ.items()
            if name not in (SNAPSHOT_RESTORE_STANDBY_ENV, SNAPSHOT_CONTROL_DIR_ENV)
        }
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], cold_env)

    sys.exit(_follow_restored_worker())


def _follow_restored_worker() -> int:
    """Forward stop signals to the restored worker and wait for it to exit.

    The restored worker is the PID Snapshot writes to the control directory's
    restore-complete file. Any other child, such as an orphan of a
    `kubectl exec`, is reaped and otherwise ignored. When the worker exits,
    the remaining children get SIGTERM and, after a grace period, SIGKILL, so
    the Pod ends with the worker. A worker that exited before the file named
    it ends the standby as soon as the file appears.

    Returns:
        The worker's exit code, 128 + N if signal N killed it, 1 if the
        worker is gone without having been this process's child, or 0 when
        stopped before a worker was restored.
    """
    stopping: int | None = None
    exited: dict[int, int] = {}

    def note(signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = signum

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, note)
    signalled = False
    while True:
        while (reaped := _reap_child()) is not None:
            exited[reaped[0]] = reaped[1]
        worker = _restored_pid()
        if worker is not None and not (_PROC_ROOT / str(worker)).exists():
            _end_children()
            return exited.get(worker, 1)
        if worker is None and stopping is not None:
            return 0
        # A worker without a handler yet would drop the signal; it gets it
        # once it has one.
        # Read once: a second stop may replace it between the check and the kill.
        stop = stopping
        if worker is not None and stop is not None and not signalled:
            if _catches_signal(worker, stop):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(worker, stop)
                signalled = True
        time.sleep(_FOLLOW_INTERVAL_S)


def _restored_pid() -> int | None:
    """The restored worker's PID from restore-complete, once Snapshot wrote it."""
    control_dir = Path(os.environ.get(SNAPSHOT_CONTROL_DIR_ENV, SNAPSHOT_CONTROL_DIR))
    try:
        text = (control_dir / RESTORE_COMPLETE_FILE).read_text()
    except FileNotFoundError:
        return None
    for line in text.splitlines():
        key, _, value = line.strip().partition("=")
        if key == "pid":
            return int(value)
    return None


def _end_children() -> None:
    """SIGTERM the remaining children, then SIGKILL those still alive."""
    for signum in (signal.SIGTERM, signal.SIGKILL):
        for pid in _list_children():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signum)
        deadline = time.monotonic() + _CHILD_GRACE_S
        while _list_children() and time.monotonic() < deadline:
            while _reap_child() is not None:
                pass
            time.sleep(_FOLLOW_INTERVAL_S / 10)
    while _reap_child() is not None:
        pass


def _reap_child() -> tuple[int, int] | None:
    """Reap one exited child and return its PID and exit code, if any exited."""
    try:
        pid, status = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        return None
    if pid == 0:
        return None
    code = os.waitstatus_to_exitcode(status)
    return pid, code if code >= 0 else 128 - code


def _list_children() -> list[int]:
    """Return the PIDs of this process's live children."""
    children = []
    for proc in _PROC_ROOT.iterdir():
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / "stat").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # The command name in parentheses may contain spaces; ppid follows it.
        if int(stat.rpartition(b")")[2].split()[1]) == os.getpid():
            children.append(int(proc.name))
    return children


def _catches_signal(pid: int, signum: int) -> bool:
    """Return whether process ``pid`` has a handler installed for ``signum``."""
    try:
        status = (_PROC_ROOT / str(pid) / "status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    for line in status.splitlines():
        if line.startswith("SigCgt:"):
            return bool(int(line.split()[1], 16) >> (signum - 1) & 1)
    return False
