"""Managed VLA inference in each policy's own Python environment."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
from openpi_client.image_tools import resize_with_pad
from websockets.sync.client import connect

from src.agent.executor import robot_state
from src.agent.async_context import PrefetchCancelled
from src.evaluation.robolab_bench.websocket_server import Packer, unpackb


logger = logging.getLogger(__name__)
DEFAULT_CHECKPOINT = "/data/NTU_slab/draven/.cache/openpi/openpi-assets-simeval/pi05_droid_jointpos/pi05_droid_jointpos"


@dataclass(frozen=True)
class VLAPolicy:
    name: str
    horizon: int
    response_key: str


VLA_POLICIES = {
    "pi": VLAPolicy("pi0.5", 15, "actions"),
    "flux-action": VLAPolicy("Flux-Action", 32, "action"),
}
PI_CAMERAS = {
    "exterior_image": "observation/exterior_image_1_left",
    "wrist_image": "observation/wrist_image_left",
}
FLUX_CAMERAS = {**PI_CAMERAS, "exterior_right_image": "observation/exterior_image_2_left"}
FLUX_IMAGE_HW = (360, 640)


@dataclass(frozen=True)
class VLAConfig:
    enabled: bool = False
    checkpoint: str | None = None
    port: int = 9000
    startup_timeout: float = 1200.0
    timeout: float = 60.0
    policy: str = "pi"

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("vla.enabled must be a boolean")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("vla.port must be an integer in 1..65535")
        if not isinstance(self.policy, str) or self.policy not in VLA_POLICIES:
            raise ValueError("vla.policy must be 'pi' or 'flux-action'")
        if self.checkpoint is None:
            if self.policy == "pi":
                object.__setattr__(self, "checkpoint", DEFAULT_CHECKPOINT)
            elif self.enabled:
                raise ValueError("vla.checkpoint is required when flux-action is enabled")
        elif not isinstance(self.checkpoint, str) or not self.checkpoint.strip():
            raise ValueError("vla.checkpoint must be a nonempty checkpoint path or model ID")
        for name in ("startup_timeout", "timeout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"vla.{name} must be positive and finite")


@dataclass(frozen=True)
class JointActionChunk:
    """Absolute seven-joint positions and a binary gripper, one row per frame."""

    actions: np.ndarray
    execution_limit: int | None = None


def validate_joint_actions(value, policy: str = "pi") -> np.ndarray:
    spec = VLA_POLICIES[policy]
    actions = np.asarray(value, dtype=np.float64)
    if actions.shape != (spec.horizon, 8) or not np.isfinite(actions).all():
        raise ValueError(f"{spec.name} must return {spec.horizon} x 8 finite joint actions")
    if np.any(np.abs(actions[:, :7]) > np.finfo(np.float32).max):
        raise ValueError("Joint positions must be representable as finite float32 values")
    actions = actions.copy()
    actions[:, 7] = actions[:, 7] > 0.5
    return actions.astype(np.float32)


def pack_observation(observation: dict, instruction: str, policy: str = "pi") -> dict:
    state = robot_state(observation)
    request = {}
    flux = policy == "flux-action"
    images = observation if flux else observation["vla_images"]
    cameras = FLUX_CAMERAS if flux else PI_CAMERAS
    for source, destination in cameras.items():
        if source not in images:
            raise ValueError(f"{policy} requires camera {source}")
        image = np.asarray(images[source])
        if flux:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
                raise ValueError(f"{policy} camera {source} must be a nonempty uint8 RGB image")
            image = resize_with_pad(image, *FLUX_IMAGE_HW)
        elif image.dtype != np.uint8 or image.shape != (224, 224, 3):
            raise ValueError("VLA images must be 224 x 224 uint8 RGB arrays")
        request[destination] = image
    request.update({
        "observation/joint_position": np.asarray(state["joint_positions"], dtype=np.float32),
        "observation/gripper_position": np.asarray([state["gripper"]], dtype=np.float32),
        "prompt": instruction,
    })
    return request


class VLAService:
    """Owned by the harness entrypoint, never by an individual Codex episode.

    Inference failures latch unavailable until restart. Requests are never resent.
    Startup connection polling happens before any inference or robot execution.
    """

    def __init__(self, config: VLAConfig, *, root: Path, log_path: Path):
        self.config = config
        self.root = Path(root).absolute()
        self.log_path = Path(log_path)
        self.process = self.connection = self._log_stream = None
        self._connections = ExitStack()
        self.error = None
        self._packer = Packer()
        self._cancelled_request = False

    def reconnect_cancelled(self, check_cancelled) -> None:
        """Replace only a deliberately cancelled transport; never retry a prediction."""
        if not self._cancelled_request or self.error is not None:
            return
        try:
            self._check_process()
            self.connection = self._connections.enter_context(connect(
                f"ws://127.0.0.1:{self.config.port}", proxy=None, compression=None,
                max_size=None, open_timeout=10, close_timeout=1, ping_interval=None,
            ))
            self._receive(time.monotonic() + self.config.timeout, check_cancelled)
            self._cancelled_request = False
        except BaseException as error:
            self.error = f"{type(error).__name__}: {error}"
            self._close_connection()
            raise

    def _launch_command(self) -> tuple[list[str], Path, dict[str, str]]:
        source = self.config.checkpoint
        if source is None:
            raise ValueError(f"vla.checkpoint is required to start {self.config.policy}")
        checkpoint = self.root / Path(source).expanduser()
        port = str(self.config.port)
        env = dict(os.environ)
        if self.config.policy == "pi":
            directory = self.root / "third_party/openpi"
            python = directory / ".venv/bin/python"
            if not python.is_file():
                raise FileNotFoundError(f"Missing openpi Python: {python}")
            if not checkpoint.is_dir():
                raise FileNotFoundError(f"Missing pi0.5 checkpoint: {checkpoint}")
            env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
            command = [str(python), "-u", "scripts/serve_policy.py", "--port", port, "policy:checkpoint",
                       "--policy.config=pi05_droid_jointpos", f"--policy.dir={checkpoint}"]
        else:
            directory = self.root / "third_party/flux-action"
            executable = directory / ".venv/bin/flux-action"
            if not executable.is_file():
                raise FileNotFoundError(f"Missing flux-action executable: {executable}")
            if checkpoint.is_dir():
                source = str(checkpoint)
            elif checkpoint.exists() or source.startswith(("/", ".", "~")) or source.count("/") != 1:
                raise FileNotFoundError(f"Missing flux-action checkpoint directory: {checkpoint}")
            env["PYTHONUNBUFFERED"] = "1"
            command = [str(executable), "serve-robolab", "--checkpoint", source, "--host", "127.0.0.1",
                       "--port", port, "--warmup", "0"]
        return command, directory, env

    def start(self) -> None:
        if self.process is not None:
            raise RuntimeError("VLA service has already been started")
        command, directory, env = self._launch_command()
        policy = self.config.policy
        # Never attach to somebody else's already-running policy server.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", self.config.port))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.config.startup_timeout
        try:
            self._log_stream = self.log_path.open("ab")
            self.process = subprocess.Popen(
                command,
                cwd=directory, env=env, stdin=subprocess.DEVNULL,
                stdout=self._log_stream, stderr=subprocess.STDOUT,
            )
            logger.info("Loading %s with %s; log: %s", policy, command[0], self.log_path)
            while self.connection is None:
                self._check_process()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out loading {policy}")
                try:
                    self.connection = self._connections.enter_context(connect(
                        f"ws://127.0.0.1:{self.config.port}", proxy=None, compression=None,
                        max_size=None, open_timeout=min(1, remaining), close_timeout=1, ping_interval=None,
                    ))
                except (OSError, TimeoutError):
                    time.sleep(min(0.1, max(0, deadline - time.monotonic())))
            self._receive(deadline, lambda: None)  # Server metadata.
            # Compile before readiness; this advances no simulator or episode.
            cameras = FLUX_CAMERAS if policy == "flux-action" else PI_CAMERAS
            hw = FLUX_IMAGE_HW if policy == "flux-action" else (224, 224)
            self.connection.send(self._packer.pack({
                **{key: np.zeros((*hw, 3), dtype=np.uint8) for key in cameras.values()},
                "observation/joint_position": np.zeros(7, dtype=np.float32),
                "observation/gripper_position": np.zeros(1, dtype=np.float32),
                "prompt": "hold position",
            }))
            self._receive_actions(deadline, lambda: None)
            logger.info("%s warmed up and standing by on port %d", policy, self.config.port)
        except BaseException:
            self.close()
            raise

    def _check_process(self) -> None:
        if self.process is None:
            raise RuntimeError(f"{self.config.policy} process is unavailable; see {self.log_path}")
        returncode = self.process.poll()
        if returncode is None:
            return
        message = f"{self.config.policy} process exited with code {returncode}; see {self.log_path}"
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 8192))
                tail = "\n".join(stream.read().decode("utf-8", errors="replace").splitlines()[-20:])
            if tail:
                message += f"\nLast {self.config.policy} log lines:\n{tail}"
        except OSError:
            pass
        raise RuntimeError(message)

    def _receive(self, deadline: float, check_cancelled) -> dict:
        while True:
            check_cancelled()
            self._check_process()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for {self.config.policy}")
            try:
                response = self.connection.recv(timeout=min(0.2, remaining))
            except TimeoutError:
                continue
            check_cancelled()
            if isinstance(response, str):
                raise RuntimeError(f"{self.config.policy} inference failed: {response}")
            return unpackb(response)

    def _receive_actions(self, deadline: float, check_cancelled) -> np.ndarray:
        response = self._receive(deadline, check_cancelled)
        policy = self.config.policy
        return validate_joint_actions(response[VLA_POLICIES[policy].response_key], policy)

    def infer(self, observation: dict, instruction: str, *, check_cancelled) -> np.ndarray:
        check_cancelled()
        if self.error is not None:
            raise RuntimeError(f"VLA unavailable until harness restart: {self.error}")
        try:
            self._check_process()
            request = pack_observation(observation, instruction, self.config.policy)
            self.connection.send(self._packer.pack(request))
            return self._receive_actions(time.monotonic() + self.config.timeout, check_cancelled)
        except PrefetchCancelled:
            self._cancelled_request = True
            self._close_connection()
            raise
        except BaseException as error:
            # A true transport/service error stays unavailable until restart.
            self.error = f"{type(error).__name__}: {error}"
            self._close_connection()
            raise

    def _close_connection(self) -> None:
        self.connection = None
        try:
            self._connections.close()
        except Exception:
            logger.warning("Failed to close %s connection", self.config.policy, exc_info=True)

    def close(self) -> None:
        self._close_connection()
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None
