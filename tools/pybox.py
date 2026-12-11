"""Offline, stateful Python sandbox. Use one PyBox per execution path."""
import os
import selectors
import signal
import subprocess
import time
from pathlib import Path


class PyBox:
    def __init__(self, env=None, timeout=12, output_limit=65536):
        self.timeout = timeout
        self.output_limit = output_limit
        self.env = Path(env or Path.home() / "miniconda3/envs/baas").resolve()
        self.process = None

    def _start(self):
        args = ["prlimit", "--as=1073741824", "--nofile=128",
                "--fsize=1048576", "--core=0", "--", "bwrap", "--unshare-all",
                "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
        for path in ("/usr", "/lib", "/lib64"):
            if Path(path).exists():
                args.extend(["--ro-bind", path, path])
        args.extend(["--ro-bind", str(self.env), "/env", "--dev", "/dev",
                     "--proc", "/proc", "--tmpfs", "/tmp",
                     "--chdir", "/tmp", "--clearenv", "--setenv", "PATH", "/env/bin",
                     "--setenv", "OPENBLAS_NUM_THREADS", "1", "/env/bin/python",
                     "-I", "-u", "-c", _WORKER])
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        self._read(b"PYBOX_READY\n", 90)

    def _read(self, marker, timeout):
        deadline = time.monotonic() + timeout
        data = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while not data.endswith(marker):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("pybox deadline exceeded")
                chunk = os.read(self.process.stdout.fileno(), 4096)
                if not chunk:
                    raise RuntimeError("pybox exited: " + data.decode(errors="replace")[-500:])
                data.extend(chunk)
                if len(data) > self.output_limit + len(marker):
                    raise OverflowError("pybox output limit exceeded")
        return data[:-len(marker)].decode(errors="replace")

    def execute(self, code):
        """Return combined stdout/stderr and status. Timeout or overflow discards session."""
        import json
        import secrets
        if not isinstance(code, str) or len(code.encode()) > 32768:
            raise ValueError("expected Python source up to 32 KiB")
        nonce = secrets.token_hex(16)
        try:
            if self.process is None:
                self._start()
            self.process.stdin.write((json.dumps([code, nonce]) + "\n").encode())
            self.process.stdin.flush()
            try:
                result = self._read((nonce + "\n").encode(), self.timeout)
            except RuntimeError:
                if self.process.wait(timeout=2) != 42:
                    raise
                self.close()
                return {"status": "error", "output": "MemoryError: Python sandbox exhausted its memory limit"}
            output, status = result[:-1].rsplit("\x00", 1)
            return {"status": status, "output": output}
        except (TimeoutError, OverflowError) as exc:
            self.close()
            return {"status": "timeout" if isinstance(exc, TimeoutError) else "output_limit",
                    "output": str(exc)}
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process is not None:
            p = self.process
            self.process = None
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            p.stdin.close()
            p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


_WORKER = r"""
import json, os, resource, sys, traceback
# Apply after bwrap creates namespaces so host model threads cannot block startup.
limit = resource.getrlimit(resource.RLIMIT_NPROC)[1]
limit = 64 if limit == resource.RLIM_INFINITY else min(64, limit)
resource.setrlimit(resource.RLIMIT_NPROC, (limit, limit))
namespace = {"__name__": "__main__"}
print("PYBOX_READY", flush=True)
for line in sys.stdin:
    code, nonce = json.loads(line)
    try:
        exec(compile(code, "<pybox>", "exec"), namespace)
        status = "ok"
    except MemoryError:
        # Report exhaustion without allocating memory for a traceback.
        os._exit(42)
    except BaseException:
        traceback.print_exc()
        status = "error"
    sys.stdout.flush()
    sys.stderr.flush()
    print("\x00" + status + "\x00" + nonce, flush=True)
"""
