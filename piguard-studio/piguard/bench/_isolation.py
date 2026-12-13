"""Run untrusted Python in a disposable, local Linux Docker container."""

import math
import os
import re
import selectors
import shutil
import stat
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_SOCKET = "/var/run/docker.sock"
_ENV = {"HOME": "/nonexistent", "PATH": os.defpath, "LANG": "C"}
MAX_SOURCE_BYTES = 256 * 1024
_READY = b"python-worker-ready"
_SCRIPT_DRIVER = """import sys
print('python-worker-ready', flush=True)
exec(compile(sys.stdin.read(), '<benchmark>', 'exec'), {'__name__': '__main__'})
"""


class IsolationUnavailable(RuntimeError):
    """The configured runtime could not provide or clean up isolation."""


class WorkerFailed(RuntimeError):
    """The isolated process failed to complete the expected protocol."""


class WorkerTimeout(WorkerFailed):
    """The isolated process exceeded the host wall-clock deadline."""


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise WorkerTimeout("Isolated Python execution exceeded its wall-clock deadline")
    return seconds


class PythonSandbox:
    """An approved local image with no mounts, network or inherited application environment."""

    def __init__(self) -> None:
        self.image = os.environ.get("PIGUARD_SANDBOX_IMAGE", "")
        docker = shutil.which("docker")
        if not _IMAGE_ID.fullmatch(self.image):
            raise IsolationUnavailable("An approved local Python image ID is required in PIGUARD_SANDBOX_IMAGE")
        if docker is None:
            raise IsolationUnavailable("Local Docker CLI is unavailable")
        try:
            socket_is_local = stat.S_ISSOCK(os.stat(_SOCKET).st_mode)
        except OSError:
            socket_is_local = False
        if not socket_is_local:
            raise IsolationUnavailable("Local Docker socket is unavailable")
        self.command = [docker, "--host", f"unix://{_SOCKET}"]
        info = self._control(
            [
                "info",
                "--format",
                "{{.OSType}} {{.MemoryLimit}} {{.SwapLimit}} {{.PidsLimit}} {{.CPUCfsQuota}} {{json .SecurityOptions}}",
            ]
        )
        if not info.startswith("linux true true true true ") or '"name=seccomp,profile=builtin"' not in info:
            raise IsolationUnavailable(
                "Local Docker lacks required Linux resource limits or the built-in seccomp profile"
            )
        volumes = self._control(["image", "inspect", "--format", '{{json (index .Config "Volumes")}}', self.image])
        if volumes not in ("null", "{}"):
            raise IsolationUnavailable("Approved Python image declares writable volumes")

    def _control(self, arguments: list[str], timeout: float = 5.0, *, auto_removing: bool = False) -> str:
        try:
            proc = subprocess.run(
                [*self.command, *arguments],
                capture_output=True,
                env=_ENV,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise IsolationUnavailable("Local Docker control command could not finish") from exc
        if proc.returncode != 0:
            error = proc.stderr.lower()
            if auto_removing and (
                b"no such container" in error or (b"removal of container" in error and b"already in progress" in error)
            ):
                return ""
            raise IsolationUnavailable(f"Local Docker could not complete {arguments[0]}")
        return proc.stdout.decode("utf-8", errors="replace").strip()

    @contextmanager
    def start(
        self,
        python_args: list[str],
        *,
        deadline: float,
        output_limit: int,
    ) -> Iterator["PythonWorker"]:
        cpu_seconds = min(60, math.ceil(_remaining(deadline)))
        name = f"piguard-python-{uuid.uuid4().hex}"
        create = [
            "create",
            "--interactive",
            "--rm",
            "--pull",
            "never",
            "--name",
            name,
            "--stop-timeout",
            "1",
            "--network",
            "none",
            "--ipc",
            "none",
            "--cgroupns",
            "private",
            "--log-driver",
            "none",
            "--user",
            "65532:65532",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--workdir",
            "/tmp",
            "--pids-limit",
            "16",
            "--memory",
            "128m",
            "--memory-swap",
            "128m",
            "--cpus",
            "1",
            "--ulimit",
            "core=0:0",
            "--ulimit",
            "nofile=64:64",
            "--ulimit",
            "fsize=16777216:16777216",
            "--ulimit",
            f"cpu={cpu_seconds}:{cpu_seconds}",
            "--no-healthcheck",
            "--entrypoint",
            "/usr/bin/env",
            self.image,
            "-i",
            "/bin/sh",
            "-c",
            'seconds="$1"; shift; exec /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp LANG=C.UTF-8 '
            '/usr/bin/timeout --signal=KILL "$seconds" python3 -I -S -B -u "$@" 2>&1',
            "piguard-python",
            str(cpu_seconds),
            *python_args,
        ]
        # Creation cannot execute image code. Start only after Docker acknowledges the container ID.
        container_id = self._control(create, timeout=min(5, _remaining(deadline)))
        try:
            _remaining(deadline)
            with subprocess.Popen(
                [*self.command, "start", "--attach", "--interactive", container_id],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=_ENV,
            ) as process:
                try:
                    yield PythonWorker(process, deadline, output_limit)
                finally:
                    if process.poll() is None:
                        process.kill()
        except OSError as exc:
            raise IsolationUnavailable("Local Docker could not start the Python worker") from exc
        finally:
            self._control(["rm", "--force", "--volumes", container_id], auto_removing=True)


class PythonWorker:
    """Deadline- and size-limited duplex process I/O."""

    def __init__(self, process: subprocess.Popen, deadline: float, output_limit: int) -> None:
        self.process = process
        self.deadline = deadline
        self.output_limit = output_limit
        self.output_bytes = 0
        self.buffer = bytearray()
        self.stdin = process.stdin
        self.stdout = process.stdout
        assert self.stdin is not None and self.stdout is not None
        os.set_blocking(self.stdin.fileno(), False)
        os.set_blocking(self.stdout.fileno(), False)

    def _ready(self, stream, event: int) -> None:
        with selectors.DefaultSelector() as selector:
            selector.register(stream, event)
            if not selector.select(_remaining(self.deadline)):
                raise WorkerTimeout("Isolated Python execution exceeded its wall-clock deadline")

    def send(self, payload: bytes) -> None:
        data = memoryview(payload)
        while data:
            self._ready(self.stdin, selectors.EVENT_WRITE)
            try:
                data = data[os.write(self.stdin.fileno(), data) :]
            except BlockingIOError:
                continue
            except BrokenPipeError as exc:
                raise WorkerFailed("Isolated Python worker closed its input early") from exc

    def _read(self) -> bytes:
        while True:
            self._ready(self.stdout, selectors.EVENT_READ)
            try:
                data = os.read(self.stdout.fileno(), 8192)
                break
            except BlockingIOError:
                continue
        self.output_bytes += len(data)
        if self.output_bytes > self.output_limit:
            raise WorkerFailed("Isolated Python worker exceeded its output limit")
        return data

    def require_ready(self) -> None:
        if self.read_line(1024) != _READY:
            raise IsolationUnavailable("The configured container did not start the isolated Python driver")

    def read_line(self, limit: int) -> bytes | None:
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                if newline > limit:
                    break
                line = bytes(self.buffer[:newline])
                del self.buffer[: newline + 1]
                return line
            if len(self.buffer) > limit:
                break
            incoming = self._read()
            if not incoming and not self.buffer:
                return None
            if not incoming:
                raise WorkerFailed("Isolated Python worker emitted an incomplete message")
            self.buffer.extend(incoming)
        raise WorkerFailed("Isolated Python worker emitted an oversized message")

    def finish(self, *, expect_no_output: bool = False) -> int:
        self.stdin.close()
        if expect_no_output and self.buffer:
            raise WorkerFailed("Isolated Python worker emitted extra messages")
        while self._read():
            if expect_no_output:
                raise WorkerFailed("Isolated Python worker emitted extra messages")
        try:
            return self.process.wait(timeout=_remaining(self.deadline))
        except subprocess.TimeoutExpired as exc:
            raise WorkerTimeout("Isolated Python execution exceeded its wall-clock deadline") from exc


def run_python_script(script: str, timeout_s: float) -> None:
    """Run a coding-benchmark script without host access or arbitrary output retention."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise WorkerFailed("Python benchmark requires a positive finite wall timeout")
    payload = script.encode("utf-8", errors="replace")
    if len(payload) > MAX_SOURCE_BYTES:
        raise WorkerFailed("Python benchmark script exceeded its source limit")
    sandbox = PythonSandbox()
    with sandbox.start(
        ["-c", _SCRIPT_DRIVER], deadline=time.monotonic() + timeout_s, output_limit=64 * 1024
    ) as worker:
        worker.require_ready()
        worker.send(payload)
        status = worker.finish()
        if status != 0:
            raise WorkerFailed(f"Isolated Python script exited with status {status}")
