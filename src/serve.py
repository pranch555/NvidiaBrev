"""Launch / health-check / tear down a vLLM OpenAI server for ONE model.

Used as a context manager so the GPU is always freed even if the benchmark crashes:

    with VLLMServer(spec, port=8000) as server:
        run_benchmark(server.base_url, spec.key, ...)
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import requests

from .config import ModelSpec, REPO_ROOT


class VLLMServerError(RuntimeError):
    pass


class VLLMServer:
    def __init__(
        self,
        spec: ModelSpec,
        port: int = 8000,
        startup_timeout: int = 1800,   # cold model downloads can be slow
        log_dir: Optional[Path] = None,
    ):
        self.spec = spec
        self.port = port
        self.startup_timeout = startup_timeout
        self.log_dir = Path(log_dir) if log_dir else (REPO_ROOT / "results" / "server_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.proc: Optional[subprocess.Popen] = None
        self._log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def health_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/health"

    def start(self) -> "VLLMServer":
        cmd = self.spec.vllm_command(self.port)
        log_path = self.log_dir / f"{self.spec.key}.log"
        print(f"[serve] starting {self.spec.key}  ->  {log_path}")
        print(f"[serve] $ {' '.join(cmd)}")
        self._log_fh = open(log_path, "w", encoding="utf-8")
        # New process group so we can kill vLLM + its CUDA workers together.
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            start_new_session=(os.name != "nt"),
        )
        self._wait_until_healthy()
        return self

    def _wait_until_healthy(self) -> None:
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise VLLMServerError(
                    f"{self.spec.key} server exited early (code {self.proc.returncode}). "
                    f"See log: {self.log_dir / (self.spec.key + '.log')}"
                )
            try:
                if requests.get(self.health_url, timeout=2).status_code == 200:
                    print(f"[serve] {self.spec.key} is healthy on port {self.port}")
                    return
            except requests.RequestException:
                pass
            time.sleep(3)
        self.stop()
        raise VLLMServerError(
            f"{self.spec.key} did not become healthy within {self.startup_timeout}s."
        )

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            print(f"[serve] stopping {self.spec.key} (pid {self.proc.pid})")
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
                else:
                    self.proc.terminate()
                self.proc.wait(timeout=60)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                try:
                    if os.name != "nt":
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    else:
                        self.proc.kill()
                except ProcessLookupError:
                    pass
        if self._log_fh:
            self._log_fh.close()
            self._log_fh = None
        # Give the driver a moment to fully release VRAM before the next model loads.
        time.sleep(8)

    def __enter__(self) -> "VLLMServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
