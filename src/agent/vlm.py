"""Run one local OpenAI-compatible vision model for a harness run."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LocalModel:
    checkpoint: str
    tool_parser: str | None
    reasoning_parser: str
    efforts: tuple[str, ...]
    default_effort: str


QWEN_CODE_MODELS = {
    "qwen3.8-27b": LocalModel("Qwen/Qwen3.8-27B", "qwen3_coder", "qwen3", ("low", "medium", "xhigh"), "xhigh"),
    "qwen4-35b-a3b": LocalModel("Qwen/Qwen4-35B-A3B", "qwen4", "qwen4", ("low", "high", "xhigh"), "high"),
}
LOCAL_MODELS = {
    **QWEN_CODE_MODELS,
    "pear": LocalModel("mit-han-lab/Qwen3.8-27B-PEAR", None, "qwen3", ("xhigh",), "xhigh"),
    "fastrua": LocalModel("Haodong082399/Fast-RUA-27B-RL", "qwen3_xml", "qwen3", ("none",), "none"),
}


@dataclass(frozen=True)
class VLMConfig:
    port: int = 9100
    tensor_parallel_size: int = 8
    gpu_memory_utilization: float = 0.65
    max_model_len: int = 65536
    startup_timeout: float = 1800
    checkpoint: str | None = None
    record_reasoning: bool = False

    def __post_init__(self):
        if type(self.record_reasoning) is not bool:
            raise ValueError("vlm.record_reasoning must be a boolean")
        for name in ("tensor_parallel_size", "max_model_len", "port"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"vlm.{name} must be a positive integer")
        if self.port > 65535:
            raise ValueError("vlm.port must be in 1..65535")
        for name in ("gpu_memory_utilization", "startup_timeout"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"vlm.{name} must be positive and finite")
        if self.gpu_memory_utilization > 1:
            raise ValueError("vlm.gpu_memory_utilization must be at most 1")
        if self.checkpoint is not None and (not isinstance(self.checkpoint, str) or not self.checkpoint.strip()):
            raise ValueError("vlm.checkpoint must be a nonempty path or model ID")

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"


class VLMService:
    def __init__(self, model: str, config: VLMConfig, log_path: Path):
        self.model = model
        self.config = config
        self.log_path = log_path
        self.process = None

    def command(self):
        config = self.config
        spec = LOCAL_MODELS[self.model]
        source = config.checkpoint or spec.checkpoint
        path = ROOT / Path(source).expanduser()
        if path.is_dir():
            source = str(path)
        elif source.startswith(("/", ".", "~")) or source.count("/") != 1:
            raise FileNotFoundError(f"Missing VLM checkpoint directory: {path}")
        executable = shutil.which(os.environ.get("VLLM_BIN") or "vllm")
        if not executable and "VLLM_BIN" not in os.environ:
            executable = shutil.which(str(Path.home() / ".local/share/harness-vlm/bin/vllm"))
        if not executable:
            raise FileNotFoundError("Install the local vLLM environment and set VLLM_BIN (see README)")
        args = [executable, "serve", source, "--served-model-name", self.model,
                "--host", "127.0.0.1", "--port", str(config.port),
                "--distributed-executor-backend", "mp", "--tensor-parallel-size", str(config.tensor_parallel_size),
                "--gpu-memory-utilization", str(config.gpu_memory_utilization), "--max-model-len", str(config.max_model_len),
                "--reasoning-parser", spec.reasoning_parser,
                "--mm-encoder-tp-mode", "data"]
        if spec.tool_parser:
            args.extend(["--enable-auto-tool-choice", "--tool-call-parser", spec.tool_parser])
        if self.model in ("pear", "fastrua"):
            args.append("--enforce-eager")
        if self.model == "fastrua":
            args.extend(["--dtype", "bfloat16", "--generation-config", "vllm",
                         "--default-chat-template-kwargs", '{"enable_thinking":false}',
                         "--limit-mm-per-prompt", '{"image":100}', "--skip-mm-profiling",
                         "--max-num-seqs", "48", "--max-num-batched-tokens", "8192"])
        if self.model == "qwen4-35b-a3b":
            args.append("--trust-remote-code")  # Official Qwen4 processor and tokenizer.
        return args

    def start(self):
        command = self.command()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            devices = {item.strip() for item in visible.split(",") if item.strip() and item.strip() != "-1"}
            if len(devices) < self.config.tensor_parallel_size:
                raise ValueError(f"vlm.tensor_parallel_size={self.config.tensor_parallel_size} requires more GPUs "
                                 f"than CUDA_VISIBLE_DEVICES={visible!r} exposes")
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", self.config.port))
        opener = build_opener(ProxyHandler({}))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logging.info("Starting %s with tensor parallel size %d on %s (log %s)",
                     self.model, self.config.tensor_parallel_size, self.config.base_url, self.log_path)
        with self.log_path.open("ab") as log:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            cwd=ROOT, start_new_session=True)
        try:
            deadline = time.monotonic() + self.config.startup_timeout
            while self.process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out loading {self.model}. See {self.log_path}")
                try:
                    with opener.open(self.config.base_url + "/models", timeout=min(2, remaining)) as response:
                        models = json.load(response)["data"]
                except (URLError, OSError):
                    time.sleep(min(0.5, remaining))
                    continue
                if any(entry["id"] == self.model for entry in models):
                    logging.info("%s ready at %s", self.model, self.config.base_url)
                    return
                raise RuntimeError(f"VLM endpoint did not advertise {self.model}. See {self.log_path}")
            raise RuntimeError(f"{self.model} exited with code {self.process.returncode}. See {self.log_path}")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process is None:
            return
        process = self.process
        try:
            os.killpg(process.pid, signal.SIGTERM)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.1)
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            process.wait()
            self.process = None


def main():
    """Own the shared service until the batch launcher terminates this process."""
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    service = VLMService(config["model"], VLMConfig(**config.get("vlm", {})), args.log)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        service.start()
        args.ready_file.touch()
        status = service.process.wait()
        raise RuntimeError(f"Shared {service.model} exited with code {status}. See {service.log_path}")
    finally:
        service.close()
        args.ready_file.unlink(missing_ok=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
