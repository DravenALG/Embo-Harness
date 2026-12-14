"""Resident SAM3 image segmentation in a dedicated Python environment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image, ImageDraw
from websockets.sync.client import connect

from src.evaluation.robolab_bench.websocket_server import Packer, WebsocketPolicyServer, unpackb


@dataclass(frozen=True)
class SAM3Config:
    enabled: bool = False
    checkpoint: str | None = None
    port: int = 9200
    startup_timeout: float = 1200.0
    timeout: float = 60.0

    @classmethod
    def from_mapping(cls, options, **overrides):
        if not isinstance(options, dict):
            raise ValueError("sam3 must be a mapping")
        return cls(**{**options, **{k: v for k, v in overrides.items() if v is not None}})

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("sam3.enabled must be a boolean")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("sam3.port must be an integer in 1..65535")
        if self.checkpoint is not None and (not isinstance(self.checkpoint, str) or not self.checkpoint.strip()):
            raise ValueError("sam3.checkpoint must be a nonempty path")
        for name in ("startup_timeout", "timeout"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"sam3.{name} must be positive and finite")


def render_instances(image, masks, boxes, scores):
    """Use the observation's pixel coordinates for both mask labels and boxes."""
    height, width = image.shape[:2]
    count = len(scores)
    if masks.shape != (count, 1, height, width) or boxes.shape != (count, 4) or scores.shape != (count,):
        raise ValueError("SAM3 returned inconsistent masks, boxes or scores")
    if not (np.isfinite(boxes).all() and np.isfinite(scores).all()):
        raise ValueError("SAM3 returned non-finite predictions")

    overlay = image.copy()
    colors = [(255, 87, 51), (0, 183, 235), (255, 193, 7), (155, 89, 225), (0, 200, 120)]
    order = np.argsort(-scores, kind="stable")
    instances = []
    for rank, index in enumerate(order):
        mask = masks[index, 0]
        color = np.array(colors[rank % len(colors)], dtype=np.uint16)
        overlay[mask] = (overlay[mask].astype(np.uint16) + color) // 2
        box = np.clip(boxes[index], 0, [width, height, width, height]).tolist()
        instances.append({"id": rank + 1, "bbox_xyxy": box, "score": float(scores[index])})
    annotated = Image.fromarray(overlay)
    draw = ImageDraw.Draw(annotated)
    for rank, instance in enumerate(instances):
        box = instance["bbox_xyxy"]
        draw.rectangle(box, outline=colors[rank % len(colors)])
        label = str(instance["id"])
        x = min(int(box[0]), max(0, width - int(draw.textlength(label)) - 4))
        y = min(int(box[1]), max(0, height - 16))
        draw.text((x, y), label, fill="white", stroke_fill="black", stroke_width=2)
    return {"overlay": np.asarray(annotated), "instances": instances}


class SAM3Predictor:
    def __init__(self, checkpoint):
        import torch
        from huggingface_hub import try_to_load_from_cache
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        if checkpoint is None:
            cached = try_to_load_from_cache("facebook/sam3", "sam3.pt")
            if isinstance(cached, str):
                checkpoint = cached
        self.metadata = {"policy": "sam3", "pid": os.getpid()}
        self.processor = Sam3Processor(build_sam3_image_model(checkpoint_path=checkpoint, device="cuda"))
        self.torch = torch

    def infer(self, request):
        image = request["image"]
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(image))
            result = self.processor.set_text_prompt(prompt=request["prompt"], state=state)
            return render_instances(image, result["masks"].cpu().numpy(),
                                    result["boxes"].float().cpu().numpy(), result["scores"].float().cpu().numpy())


class SAM3Service:
    """Own one model process across episodes. A cancelled query discards its connection."""

    def __init__(self, config: SAM3Config, *, root: Path, log_path: Path):
        self.config = config
        self.root = Path(root).resolve()
        self.log_path = Path(log_path)
        self.process = None

    def _connect(self, timeout):
        return connect(f"ws://127.0.0.1:{self.config.port}", proxy=None, compression=None,
                       max_size=None, open_timeout=timeout, close_timeout=0.2, ping_interval=None)

    def _check_process(self):
        if self.process is None:
            raise RuntimeError("SAM3 service has not been started")
        status = self.process.poll()
        if status is not None:
            with self.log_path.open("rb") as log:
                log.seek(max(0, self.log_path.stat().st_size - 2048))
                detail = log.read().decode(errors="replace").strip()
            raise RuntimeError(f"SAM3 exited with code {status}; see {self.log_path}\n{detail}")

    def _receive(self, connection, deadline, check_cancelled):
        while True:
            check_cancelled()
            self._check_process()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for SAM3")
            try:
                reply = connection.recv(timeout=min(0.2, remaining))
            except TimeoutError:
                continue
            check_cancelled()
            if isinstance(reply, str):
                raise RuntimeError(f"SAM3 inference failed; see {self.log_path}")
            return unpackb(reply)

    def _handshake(self, connection, deadline, check_cancelled):
        metadata = self._receive(connection, deadline, check_cancelled)
        if metadata.get("policy") != "sam3" or metadata.get("pid") != self.process.pid:
            raise RuntimeError("Unexpected service on the SAM3 port")

    def _command(self):
        python = self.root / "third_party/sam3/.venv/bin/python"
        if not python.is_file():
            raise FileNotFoundError(f"Missing SAM3 Python: {python}. See SAM3 setup in README.md")
        command = [str(python), "-u", "-m", "src.agent.sam3", "--port", str(self.config.port)]
        if self.config.checkpoint is not None:
            checkpoint = self.root / Path(self.config.checkpoint).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing SAM3 checkpoint: {checkpoint}")
            command.extend(["--checkpoint", str(checkpoint)])
        return command

    def _ready(self, deadline):
        try:
            connection = self._connect(min(1, deadline - time.monotonic()))
        except (OSError, TimeoutError):
            return False
        with connection:
            self._handshake(connection, deadline, lambda: None)
        return True

    def start(self):
        if self.process is not None:
            raise RuntimeError("SAM3 service has already been started")
        command = self._command()
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", self.config.port))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.config.startup_timeout
        logging.info("Loading SAM3; log: %s", self.log_path)
        try:
            with self.log_path.open("ab") as log:
                self.process = subprocess.Popen(command, cwd=self.root, stdin=subprocess.DEVNULL,
                                                stdout=log, stderr=subprocess.STDOUT)
            while True:
                self._check_process()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out loading SAM3; see {self.log_path}")
                if self._ready(deadline):
                    break
                time.sleep(min(0.1, remaining))
        except BaseException:
            self.close()
            raise
        logging.info("SAM3 ready on port %d", self.config.port)

    def infer(self, image, prompt, *, check_cancelled):
        check_cancelled()
        self._check_process()
        deadline = time.monotonic() + self.config.timeout
        with self._connect(self.config.timeout) as connection:
            self._handshake(connection, deadline, check_cancelled)
            connection.send(Packer().pack({"image": image, "prompt": prompt}))
            return self._receive(connection, deadline, check_cancelled)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None


class FastRuaSAM3Service(SAM3Service):
    """Own Fast-RUA's HTTP server for cached masks and interactive segmentation."""

    @property
    def url(self):
        return f"http://127.0.0.1:{self.config.port}"

    def _command(self):
        python = self.root / "third_party/sam3/.venv/bin/python"
        script = self.root / "third_party/Fast-RUA/harness/services/sam3_server.py"
        for path in (python, script):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Fast-RUA SAM3 dependency: {path}")
        checkpoint = "hf://facebook/sam3/sam3.pt"
        if self.config.checkpoint:
            checkpoint = self.root / Path(self.config.checkpoint).expanduser()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing SAM3 checkpoint: {checkpoint}")
        return [str(python), "-u", str(script), "--port", str(self.config.port), "--checkpoint", str(checkpoint)]

    def _ready(self, deadline):
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(self.url + "/health", timeout=min(1, deadline - time.monotonic())) as response:
                health = json.load(response)
        except OSError:
            return False
        if not health.get("ok") or health.get("pid") != self.process.pid:
            raise RuntimeError("Unexpected service on the Fast-RUA SAM3 port")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    predictor = SAM3Predictor(args.checkpoint)
    predictor.infer({"image": np.zeros((64, 96, 3), dtype=np.uint8), "prompt": "object"})
    WebsocketPolicyServer(predictor, host="127.0.0.1", port=args.port).serve_forever()
