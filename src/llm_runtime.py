"""Lightweight llama-server lifecycle manager with on-demand loading and RSS tracking."""
from __future__ import annotations

import atexit
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import requests

from .config import LLAMA_SERVER_BIN
from .metrics import read_proc_memory_mb

_ACTIVE_SERVERS: list["LlamaServer"] = []


def _cleanup_all() -> None:
    for srv in list(_ACTIVE_SERVERS):
        try:
            srv.stop()
        except Exception:
            pass


atexit.register(_cleanup_all)


class LlamaServer:
    """Manages a single local llama-server process bound to 127.0.0.1."""

    def __init__(
        self,
        name: str,
        model_path: Path,
        port: int,
        ctx_size: int = 2048,
        threads: int = 4,
        embedding: bool = False,
        kv_cache_type: str | None = None,
        extra_args: list[str] | None = None,
        host: str = "127.0.0.1",
        n_gpu_layers: int = 0,
        binary_path: Path | None = None,
        verbose_log: bool = False,
        flash_attn: str = "on",
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        self.port = port
        self.ctx_size = ctx_size
        self.threads = threads
        self.embedding = embedding
        self.kv_cache_type = kv_cache_type
        self.extra_args = extra_args or []
        self.host = host
        self.n_gpu_layers = int(n_gpu_layers)
        self.binary_path = Path(binary_path) if binary_path else LLAMA_SERVER_BIN
        self.verbose_log = bool(verbose_log)
        self.flash_attn = flash_attn
        self.base_url = f"http://{host}:{port}"
        self.proc: subprocess.Popen | None = None
        self.load_time_s: float = 0.0
        self.peak_rss_mb: float = 0.0
        self.log_path = Path(tempfile.gettempdir()) / f"opencortex_llama_{name}_{port}.log"
        self._log_file = None
        self._session = requests.Session()
        _ACTIVE_SERVERS.append(self)

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _lib_dirs(self) -> list[str]:
        """Return binary dir plus any sibling cudart* shared-library dirs (llama.cpp tarballs extract separately)."""
        dirs: list[str] = [str(self.binary_path.parent)]
        parent = self.binary_path.parent.parent
        if parent.exists():
            for sib in sorted(parent.iterdir()):
                if sib.is_dir() and sib != self.binary_path.parent and sib.name.lower().startswith("cudart"):
                    dirs.append(str(sib))
        # Deduplicate while preserving order
        seen: set[str] = set()
        out: list[str] = []
        for d in dirs:
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out

    def start(self, timeout_s: float = 90.0) -> None:
        if self.is_running:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.binary_path.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.binary_path}")

        use_log = self.verbose_log or self.n_gpu_layers > 0
        cmd = [
            str(self.binary_path),
            "-m", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-t", str(self.threads),
            "-ngl", str(self.n_gpu_layers),
            "--no-warmup",
        ]
        if use_log:
            cmd.extend(["--log-file", str(self.log_path), "--log-colors", "off"])
        else:
            cmd.append("--log-disable")
        if self.embedding:
            cmd.extend(["--embedding", "--pooling", "mean"])
        else:
            cmd.extend(["--jinja"])
            if self.flash_attn in ("on", "off", "auto"):
                cmd.extend(["-fa", self.flash_attn])
            if self.kv_cache_type:
                if self.flash_attn == "off":
                    pass  # q8_0/q4_0 V cache requires flash attention
                else:
                    cmd.extend(["-ctk", self.kv_cache_type, "-ctv", self.kv_cache_type])
        cmd.extend(self.extra_args)

        env = os.environ.copy()
        env.pop("CUDA_LAUNCH_BLOCKING", None)
        if self.n_gpu_layers > 0:
            env.setdefault("CUDA_MODULE_LOADING", "LAZY")
        lib_dirs = self._lib_dirs()
        if os.name == "nt":
            joined = ";".join(lib_dirs)
            cur = env.get("PATH", "")
            env["PATH"] = f"{joined};{cur}" if cur else joined
        else:
            joined = ":".join(lib_dirs)
            cur = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{joined}:{cur}" if cur else joined

        t0 = time.perf_counter()
        if use_log:
            self.log_path.write_text("", encoding="utf-8")
            self.stderr_path = self.log_path.with_suffix(".stderr.log")
            self._log_file = open(self.stderr_path, "w")
            proc_out = self._log_file
        else:
            self.stderr_path = self.log_path
            self._log_file = open(self.log_path, "w")
            proc_out = self._log_file
        self.proc = subprocess.Popen(
            cmd,
            stdout=proc_out,
            stderr=subprocess.STDOUT,
            env=env,
        )

        deadline = t0 + timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                self._close_log()
                err = self.log_path.read_text()[-1500:] if self.log_path.exists() else ""
                raise RuntimeError(f"llama-server[{self.name}] exited early ({self.proc.returncode}): {err}")
            try:
                r = self._session.get(f"{self.base_url}/health", timeout=1.0)
                if r.status_code == 200 and self.proc.poll() is None:
                    self.load_time_s = time.perf_counter() - t0
                    mem = self.memory_mb()
                    self.peak_rss_mb = max(self.peak_rss_mb, mem["hwm_mb"], mem["rss_mb"])
                    return
            except requests.RequestException:
                pass
            time.sleep(0.15)

        self.stop()
        raise TimeoutError(f"llama-server[{self.name}] did not become healthy within {timeout_s}s")

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            mem = self.memory_mb()
            self.peak_rss_mb = max(self.peak_rss_mb, mem["hwm_mb"], mem["rss_mb"])
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        self._close_log()

    def memory_mb(self) -> dict[str, float]:
        if not self.is_running or self.proc is None:
            return {"rss_mb": 0.0, "hwm_mb": self.peak_rss_mb}
        m = read_proc_memory_mb(self.proc.pid)
        self.peak_rss_mb = max(self.peak_rss_mb, m["hwm_mb"], m["rss_mb"])
        return m

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        response_format: dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        timeout_s: float = 360.0,
        stop: list[str] | None = None,
        cache_prompt: bool | None = None,
    ) -> dict[str, Any]:
        if not self.is_running:
            self.start()
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
        if stop is not None:
            payload["stop"] = stop
        if cache_prompt is not None:
            payload["cache_prompt"] = bool(cache_prompt)

        t0 = time.perf_counter()
        r = self._session.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=timeout_s)
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            raise RuntimeError(f"llama-server[{self.name}] HTTP {r.status_code}: {r.text[:600]}")
        data = r.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or ""
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        self.memory_mb()  # update peak RSS
        return {
            "content": content,
            "reasoning_content": reasoning_content,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "latency_s": dt,
            "predicted_per_second": float(timings.get("predicted_per_second", 0.0)),
            "prompt_per_second": float(timings.get("prompt_per_second", 0.0)),
        }

    def embed(self, texts: list[str], timeout_s: float = 60.0) -> list[list[float]]:
        if not self.is_running:
            self.start()
        if not texts:
            return []
        payload = {"input": texts}
        r = self._session.post(f"{self.base_url}/v1/embeddings", json=payload, timeout=timeout_s)
        if r.status_code != 200:
            raise RuntimeError(f"llama-server[{self.name}] embed HTTP {r.status_code}: {r.text[:400]}")
        data = r.json()
        items = sorted(data["data"], key=lambda x: x["index"])
        self.memory_mb()
        return [item["embedding"] for item in items]
