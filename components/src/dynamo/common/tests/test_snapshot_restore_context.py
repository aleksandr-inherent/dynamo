# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from dynamo.common.snapshot import restore_context
from dynamo.common.snapshot.constants import (
    KUBERNETES_OPTIONAL_ENV_NAMES,
    KUBERNETES_REQUIRED_ENV_NAMES,
    RESTORE_RUNTIME_ENV_NAMES,
    SNAPSHOT_CONTROL_DIR_ENV,
    SNAPSHOT_REFRESH_ENVIRONMENT_FILE,
    SNAPSHOT_RESTORE_STANDBY_ENV,
)
from dynamo.common.snapshot.restore_context import (
    apply_snapshot_restore_env,
    refresh_snapshot_restore_config,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(60),
]


@pytest.fixture(autouse=True)
def clean_restore_env(monkeypatch):
    restore_env_names = {
        *KUBERNETES_REQUIRED_ENV_NAMES,
        *KUBERNETES_OPTIONAL_ENV_NAMES,
        *RESTORE_RUNTIME_ENV_NAMES,
        "SNAPSHOT_CONTROL_DIR",
        SNAPSHOT_CONTROL_DIR_ENV,
        SNAPSHOT_RESTORE_STANDBY_ENV,
    }
    for name in restore_env_names:
        monkeypatch.delenv(name, raising=False)
    yield
    for name in restore_env_names:
        os.environ.pop(name, None)


def write_restore_environment(monkeypatch, tmp_path, env, extra=b""):
    """Write the file the Snapshot agent publishes, in /proc/<pid>/environ format."""
    environment_path = tmp_path / SNAPSHOT_REFRESH_ENVIRONMENT_FILE
    environment_path.write_bytes(
        b"".join(f"{name}={value}".encode() + b"\0" for name, value in env.items())
        + extra
    )
    monkeypatch.setenv(SNAPSHOT_CONTROL_DIR_ENV, str(tmp_path))
    return environment_path


async def test_refresh_uses_restore_pod_identity_before_parsing(monkeypatch, tmp_path):
    """Restore Pod values replace the source Pod's before the config is parsed."""
    destination = {
        name: f"destination-{name}" for name in KUBERNETES_REQUIRED_ENV_NAMES
    }
    destination.update(
        DYN_DISCOVERY_BACKEND="kubernetes",
        DYN_REQUEST_PLANE="tcp",
        DYN_EVENT_PLANE="nats",
    )
    monkeypatch.setenv("POD_UID", "capture-uid")
    monkeypatch.setenv("DYN_TCP_RPC_HOST", "capture-host")
    monkeypatch.setenv("HF_TOKEN", "capture-token")
    write_restore_environment(
        monkeypatch, tmp_path, destination, extra=b"HF_TOKEN=secret\xff\0"
    )
    monkeypatch.setenv("SNAPSHOT_CONTROL_DIR", str(tmp_path))
    monkeypatch.setenv(SNAPSHOT_CONTROL_DIR_ENV, str(tmp_path / "legacy"))

    def parse_config():
        for name, value in destination.items():
            assert os.environ[name] == value
        assert "DYN_TCP_RPC_HOST" not in os.environ
        assert os.environ["HF_TOKEN"] == "capture-token"
        return SimpleNamespace(
            namespace=os.environ["DYN_NAMESPACE"],
            discovery_backend=os.environ["DYN_DISCOVERY_BACKEND"],
            request_plane=os.environ["DYN_REQUEST_PLANE"],
            event_plane=os.environ["DYN_EVENT_PLANE"],
        )

    config = await refresh_snapshot_restore_config(SimpleNamespace(), parse_config)

    assert config.namespace == destination["DYN_NAMESPACE"]


def test_apply_snapshot_restore_env_applies_and_clears_values(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_REQUEST_PLANE", "tcp")
    monkeypatch.setenv("DYN_EVENT_PLANE_HOST", "192.0.2.10")
    monkeypatch.setenv("DYN_TCP_RPC_HOST", "192.0.2.15")
    monkeypatch.setenv("DYN_TCP_RPC_PORT", "25000")
    monkeypatch.setenv("DYN_TCP_RESPONSE_STREAM_HOST", "192.0.2.20")
    monkeypatch.setenv("DYN_TCP_RESPONSE_STREAM_PORT", "8080")
    monkeypatch.setenv("DYN_TCP_LISTEN_BACKLOG", "128")
    write_restore_environment(
        monkeypatch,
        tmp_path,
        {
            "DYN_DISCOVERY_BACKEND": "etcd",
            "DYN_TCP_RPC_HOST": "198.51.100.15",
            "DYN_TCP_RPC_PORT": "25001",
            "DYN_TCP_RESPONSE_STREAM_HOST": "198.51.100.20",
            "DYN_TCP_LISTEN_BACKLOG": "8192",
            "UNSUPPORTED_ENV": "ignored",
        },
    )

    restored = apply_snapshot_restore_env()

    # Names the restore Pod does not set are cleared.
    assert restored["DYN_REQUEST_PLANE"] is None
    assert restored["DYN_EVENT_PLANE_HOST"] is None
    assert restored["DYN_TCP_RESPONSE_STREAM_PORT"] is None
    assert {name: value for name, value in restored.items() if value} == {
        "DYN_DISCOVERY_BACKEND": "etcd",
        "DYN_TCP_RPC_HOST": "198.51.100.15",
        "DYN_TCP_RPC_PORT": "25001",
        "DYN_TCP_RESPONSE_STREAM_HOST": "198.51.100.20",
        "DYN_TCP_LISTEN_BACKLOG": "8192",
    }
    assert os.environ["DYN_DISCOVERY_BACKEND"] == "etcd"
    assert "DYN_REQUEST_PLANE" not in os.environ
    assert "DYN_EVENT_PLANE_HOST" not in os.environ
    assert os.environ["DYN_TCP_RPC_HOST"] == "198.51.100.15"
    assert os.environ["DYN_TCP_RPC_PORT"] == "25001"
    assert os.environ["DYN_TCP_RESPONSE_STREAM_HOST"] == "198.51.100.20"
    assert "DYN_TCP_RESPONSE_STREAM_PORT" not in os.environ
    assert os.environ["DYN_TCP_LISTEN_BACKLOG"] == "8192"
    assert "UNSUPPORTED_ENV" not in os.environ


async def test_refresh_snapshot_restore_config_reparses_runtime_fields(
    monkeypatch, tmp_path
):
    config = SimpleNamespace(
        namespace="snapshot-ns",
        discovery_backend="file",
        request_plane="nats",
        event_plane="zmq",
        engine_args=SimpleNamespace(enable_sleep_mode=True),
    )
    write_restore_environment(
        monkeypatch,
        tmp_path,
        {
            "DYN_NAMESPACE": "restore-ns",
            "DYN_DISCOVERY_BACKEND": "etcd",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "nats",
        },
    )

    def parse_config():
        assert os.environ["DYN_NAMESPACE"] == "restore-ns"
        assert os.environ["DYN_DISCOVERY_BACKEND"] == "etcd"
        return SimpleNamespace(
            namespace=os.environ["DYN_NAMESPACE"],
            discovery_backend=os.environ["DYN_DISCOVERY_BACKEND"],
            request_plane=os.environ["DYN_REQUEST_PLANE"],
            event_plane=os.environ["DYN_EVENT_PLANE"],
        )

    refreshed = await refresh_snapshot_restore_config(config, parse_config)

    assert refreshed is config
    assert config.namespace == "restore-ns"
    assert config.discovery_backend == "etcd"
    assert config.request_plane == "tcp"
    assert config.event_plane == "nats"
    # Preserve the existing backend/engine config object; only runtime fields
    # are refreshed from the parser.
    assert config.engine_args.enable_sleep_mode is True


async def test_refresh_snapshot_restore_config_supports_async_parser(
    monkeypatch, tmp_path
):
    config = SimpleNamespace(
        namespace="snapshot-ns",
        discovery_backend="file",
        request_plane="nats",
        event_plane="zmq",
        server_args=SimpleNamespace(enable_memory_saver=True),
    )
    write_restore_environment(
        monkeypatch,
        tmp_path,
        {
            "DYN_NAMESPACE": "restore-ns",
            "DYN_DISCOVERY_BACKEND": "mem",
            "DYN_REQUEST_PLANE": "tcp",
        },
    )

    async def parse_config():
        return SimpleNamespace(
            namespace=os.environ["DYN_NAMESPACE"],
            discovery_backend=os.environ["DYN_DISCOVERY_BACKEND"],
            request_plane=os.environ["DYN_REQUEST_PLANE"],
            event_plane=os.environ.get("DYN_EVENT_PLANE"),
        )

    refreshed = await refresh_snapshot_restore_config(
        config,
        parse_config,
    )

    assert refreshed is config
    assert config.namespace == "restore-ns"
    assert config.discovery_backend == "mem"
    assert config.request_plane == "tcp"
    assert config.event_plane is None
    assert config.server_args.enable_memory_saver is True


async def test_refresh_snapshot_restore_config_supports_runtime_selector(
    monkeypatch, tmp_path
):
    config = SimpleNamespace(
        dynamo_args=SimpleNamespace(
            namespace="snapshot-ns",
            discovery_backend="file",
            request_plane="nats",
            event_plane="zmq",
        ),
        server_args=SimpleNamespace(enable_memory_saver=True),
    )
    write_restore_environment(monkeypatch, tmp_path, {"DYN_NAMESPACE": "restore-ns"})

    refreshed = await refresh_snapshot_restore_config(
        config,
        lambda: SimpleNamespace(
            dynamo_args=SimpleNamespace(
                namespace="restore-ns",
                discovery_backend="mem",
                request_plane="tcp",
                event_plane=None,
            )
        ),
        runtime_config=lambda parsed_config: parsed_config.dynamo_args,
    )

    assert refreshed is config
    assert config.dynamo_args.namespace == "restore-ns"
    assert config.dynamo_args.discovery_backend == "mem"
    assert config.server_args.enable_memory_saver is True


async def test_refresh_snapshot_restore_config_validates_kubernetes_env(
    monkeypatch, tmp_path
):
    config = SimpleNamespace(
        namespace="snapshot-ns",
        discovery_backend="file",
        request_plane="nats",
        event_plane="zmq",
    )
    write_restore_environment(
        monkeypatch,
        tmp_path,
        {
            "DYN_NAMESPACE": "restore-ns",
            "DYN_DISCOVERY_BACKEND": "kubernetes",
            "DYN_REQUEST_PLANE": "tcp",
        },
    )

    with pytest.raises(RuntimeError, match="snapshot restore context requires"):
        await refresh_snapshot_restore_config(
            config,
            lambda: SimpleNamespace(
                namespace="restore-ns",
                discovery_backend="kubernetes",
                request_plane="tcp",
                event_plane=None,
            ),
        )


# Runs in a process of its own, standing in for the restore container's PID 1,
# so the standby installs its handlers and reaps children there and not in pytest.
_STANDBY_PREAMBLE = """
import ctypes, os, signal, sys, time
from pathlib import Path
from dynamo.common.snapshot import restore_context as rc

rc._PROC_ROOT = Path("/proc")
rc._FOLLOW_INTERVAL_S = 0.05
rc._CHILD_GRACE_S = 1.0
control = Path(os.environ["{control_env}"])
go = control / "go"
# A child that does nothing until the scenario creates the go file.
WAIT_FOR_GO = f"import os, time\\nwhile not os.path.exists({{str(go)!r}}): time.sleep(0.01)\\n"

def spawn(code):
    return os.posix_spawn(sys.executable, [sys.executable, "-c", code], os.environ)

def restored(pid):
    (control / "restore-complete").write_text(f"pid={{pid}}\\n")

def on_reap(hook):
    # Calls hook(n, reaped) after the standby's n-th reap attempt, which it
    # makes once per loop after installing its signal handlers.
    reap, calls = rc._reap_child, []
    def hooked():
        calls.append(reap())
        hook(len(calls), calls[-1])
        return calls[-1]
    rc._reap_child = hooked

def follow():
    code = rc._follow_restored_worker()
    assert rc._list_children() == [], rc._list_children()
    sys.exit(code)
"""


def run_standby(tmp_path, scenario):
    """Run a standby scenario in its own process and return its exit code."""
    script = _STANDBY_PREAMBLE.format(control_env=SNAPSHOT_CONTROL_DIR_ENV) + scenario
    env = os.environ | {SNAPSHOT_CONTROL_DIR_ENV: str(tmp_path)}
    return subprocess.run(
        [sys.executable, "-c", script], env=env, timeout=30
    ).returncode


def test_standby_forwards_stop_once_worker_handles_it(tmp_path):
    """A stop that arrives before the worker installs its handler still drains it."""
    scenario = """
worker = spawn(WAIT_FOR_GO + "import signal, sys\\n"
    "signal.signal(signal.SIGTERM, lambda *_: sys.exit(7))\\ntime.sleep(60)\\n")
restored(worker)
def hook(n, _):
    if n == 1:
        signal.raise_signal(signal.SIGTERM)
    if n == 3:
        # The standby has seen the worker without a handler at least once.
        go.touch()
on_reap(hook)
follow()
"""
    assert run_standby(tmp_path, scenario) == 7


def test_standby_exits_with_worker_status(tmp_path):
    assert (
        run_standby(tmp_path, 'restored(spawn("raise SystemExit(3)"))\nfollow()') == 3
    )


def test_standby_ends_for_a_worker_that_exited_before_it_was_named(tmp_path):
    scenario = """
worker = spawn("raise SystemExit(3)")
on_reap(lambda n, reaped: reaped and reaped[0] == worker and restored(worker))
follow()
"""
    assert run_standby(tmp_path, scenario) == 3


def test_standby_follows_a_worker_whose_pid_an_earlier_child_had(tmp_path):
    """Restore keeps the captured PID, which a reaped child may have had."""
    scenario = """
worker = spawn(WAIT_FOR_GO + "raise SystemExit(4)")
reap, earlier = rc._reap_child, [(worker, 9)]
rc._reap_child = lambda: earlier.pop() if earlier else reap()
on_reap(lambda n, _: n == 3 and (restored(worker), go.touch()))
follow()
"""
    assert run_standby(tmp_path, scenario) == 4


def test_standby_ends_when_the_named_worker_does_not_exist(tmp_path):
    scenario = """
gone = spawn("pass")
os.waitpid(gone, 0)
restored(gone)
follow()
"""
    assert run_standby(tmp_path, scenario) == 1


def test_standby_exits_on_stop_before_restore(tmp_path):
    scenario = """
on_reap(lambda n, _: n == 1 and signal.raise_signal(signal.SIGTERM))
follow()
"""
    assert run_standby(tmp_path, scenario) == 0


def test_standby_ends_children_the_worker_leaves(tmp_path):
    """A worker that dies leaving a child behind still ends the Pod."""
    scenario = """
# Like PID 1 in a Pod, adopt the worker's orphans (PR_SET_CHILD_SUBREAPER).
assert ctypes.CDLL(None, use_errno=True).prctl(36, 1) == 0
# The worker exits only once its child ignores SIGTERM, so ending it takes SIGKILL.
ignore_stop = (
    "import pathlib, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "pathlib.Path(sys.argv[1]).touch(); time.sleep(60)"
)
worker = spawn(
    "import subprocess, sys\\n"
    f"subprocess.Popen([sys.executable, '-c', {ignore_stop!r}, {str(go)!r}])\\n"
    + WAIT_FOR_GO + "raise SystemExit(5)\\n"
)
restored(worker)
follow()
"""
    assert run_standby(tmp_path, scenario) == 5


def test_standby_ignores_other_children(tmp_path):
    """An orphan exiting before the worker appears, and one with a lower PID
    that outlives it, neither end nor misidentify the worker."""
    scenario = """
orphan = spawn("raise SystemExit(9)")
# The go file names the worker, so roles follow the PIDs the kernel handed out.
role = WAIT_FOR_GO + (
    f"import time\\nif int(open({str(go)!r}).read()) != os.getpid(): time.sleep(60)\\n"
    "raise SystemExit(4)\\n"
)
lower, worker = sorted([spawn(role), spawn(role)])
def hook(n, reaped):
    if reaped and reaped[0] == orphan:
        restored(worker)
        (control / "go.tmp").write_text(str(worker))
        (control / "go.tmp").rename(go)
on_reap(hook)
follow()
"""
    assert run_standby(tmp_path, scenario) == 4


@pytest.mark.parametrize("sentinel", ["restore-complete", "restore-failed"])
def test_standby_starts_worker_cold_after_used_restore(monkeypatch, tmp_path, sentinel):
    """A restarted container must not wait for a restore its Pod already used."""
    (tmp_path / sentinel).touch()
    monkeypatch.setenv(SNAPSHOT_CONTROL_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(SNAPSHOT_RESTORE_STANDBY_ENV, "1")
    monkeypatch.setattr(
        sys, "orig_argv", ["python3", "-m", "dynamo.vllm", "--model", "m"]
    )
    calls = []

    def fake_execve(path, argv, env):
        calls.append((path, argv, env))
        raise SystemExit(0)

    monkeypatch.setattr(restore_context.os, "execve", fake_execve)
    with pytest.raises(SystemExit):
        restore_context.maybe_run_restore_standby_mode()
    [(path, argv, env)] = calls
    assert path == sys.executable
    assert argv == [sys.executable, "-m", "dynamo.vllm", "--model", "m"]
    assert SNAPSHOT_RESTORE_STANDBY_ENV not in env
    assert SNAPSHOT_CONTROL_DIR_ENV not in env
