"""Fast-RUA policy. Protocol v5 carries one simulator RPC per exchange."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from src.agent.embodiment import BENCHMARKS
from src.agent.errors import PolicyValidationError
from src.agent.executor import positive_float, positive_int
from src.agent.sam3 import SAM3Config
from src.agent.vlm import ROOT, VLMConfig
from src.evaluation.robolab_bench.episode_stats import EpisodeStats

RUA = ROOT / "third_party/Fast-RUA/harness"
ACTION_FORMAT = "fastrua_native"
OPERATIONS = ("open", "observe", "state", "goto", "gripper", "arc", "wait", "home", "finalize")


@dataclass(frozen=True)
class FastRuaConfig:
    vlm: VLMConfig
    sam3: SAM3Config
    max_turns: int
    budget_s: float
    timeout: float
    benchmark: str = "robolab"


def validate_fastrua_config(config, args):
    if not (RUA / "src/rua_harness/runtime/episode.py").is_file():
        raise FileNotFoundError("Initialize Fast-RUA with git submodule update --init third_party/Fast-RUA")
    benchmark = args.benchmark or config.get("benchmark", "robolab")
    if benchmark not in BENCHMARKS:
        raise ValueError("Unknown Fast-RUA benchmark")
    fixed = dict(action_format=ACTION_FORMAT, reasoning_effort="none",
                 views="dual", image_size=640, depth=True, include_camera_pose=True,
                 async_inference=False, include_eef_frame=False, include_note=False, plan=False, multiact=False,
                 direct_action_chunk=False, adaptive_action_chunk=False, disable_ik=False,
                 include_async_prompt=False, vla_as_reference=False)
    for name, expected in fixed.items():
        value = getattr(args, name, None)
        if value is None:
            value = config.get(name, expected)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Fast-RUA requires {name}={expected!r}")
    for name in ("codex_prompt", "codex_source", "codex_local_path", "codex_max_retries",
                 "action_chunk_size", "action_horizon", "note_file", "async_tail_steps",
                 "eef_destination_translation_speed", "eef_destination_rotation_speed", "vla_policy",
                 "vla_checkpoint", "vla_port", "vla_startup_timeout", "vla_timeout"):
        if name in config or getattr(args, name, None) is not None:
            raise ValueError(f"Fast-RUA does not support {name}")
    vla = config.get("vla", {})
    if not isinstance(vla, dict) or vla.get("enabled", False) is not False or args.enable_vla:
        raise ValueError("Fast-RUA requires disabled VLA")
    sam = SAM3Config.from_mapping(config.get("sam3", {}), enabled=args.enable_sam3,
                                   port=args.sam3_port, checkpoint=args.sam3_checkpoint)
    if not sam.enabled:
        raise ValueError("Fast-RUA requires sam3.enabled=true")
    vlm = VLMConfig(**config.get("vlm", {}))
    if vlm.record_reasoning:
        raise ValueError("Fast-RUA runs with thinking disabled")
    if len({vlm.port, sam.port, args.port}) != 3:
        raise ValueError("VLM, SAM3 and harness must use different ports")
    timeout = args.timeout if args.timeout is not None else config.get("timeout", 900)
    return FastRuaConfig(vlm, sam, positive_int(config.get("max_turns", 60), "max_turns"),
                         positive_float(config.get("budget_s", 1800), "budget_s"), positive_float(timeout, "timeout"), benchmark)


class FastRuaClient:
    """Manage one isolated agent process per episode, across a persistent WebSocket."""

    model = backend = "fastrua"
    metadata = dict(policy="harness", backend=backend, model=model, auth="local", protocol_version=5,
                    action_format=ACTION_FORMAT, action_representation=ACTION_FORMAT, reasoning_effort="none",
                    image_size=640, views="dual", depth=True, include_camera_pose=True, vla_enabled=False,
                    async_inference=False, supports_batch_inference=False)

    def __init__(self, config, log_path, sam_url):
        source = str(RUA / "src")
        if source not in sys.path:
            sys.path.insert(0, source)
        from rua_harness.benches import wire

        self.wire = wire
        self.config = config
        self.operations = OPERATIONS
        if config.benchmark != "robolab":
            self.metadata = dict(self.metadata, benchmark=config.benchmark)
            self.operations = (*OPERATIONS, "reach", "push_arc")
            if config.benchmark == "robodojo":
                self.metadata.update(views="triple")
                self.operations = ("open", "step", "finalize")
        self.sam_url = sam_url
        self.log_path = Path(log_path).resolve()
        self.stats_path = self.log_path.with_suffix(".episodes.jsonl")
        self.index = 0
        self.process = self.channel = self.stats = None
        self.disconnected = threading.Event()

    def connect(self):
        self.disconnected.clear()

    def disconnect(self):
        self.disconnected.set()
        channel = self.channel
        if channel is not None:
            with suppress(OSError):
                channel.shutdown(socket.SHUT_RDWR)

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if self.stats is not None:
            self.stats.finish("interrupted", "disconnected", time.monotonic())
            self.stats = None

    def _start(self, req, started):
        if self.stats or req.get("control_step") != 0 or req["seq"] != 0:
            raise PolicyValidationError("Expected a new Fast-RUA episode at step zero")
        for name in ("episode_id", "task", "instruction"):
            if not isinstance(req.get(name), str) or not req[name].strip():
                raise PolicyValidationError(f"Invalid {name}")
        if type(req.get("seed")) is not int:
            raise PolicyValidationError("Invalid episode seed")
        self.max_steps = positive_int(req["max_steps"], "max_steps")
        dt = positive_float(req["control_dt"], "control_dt")
        self.episode_id = req["episode_id"]
        self.step = self.seq = self.turns = 0
        self.usage = {}
        self.pending = None
        self.index += 1
        self.stats = EpisodeStats(log_path=self.log_path, stats_path=self.stats_path, metadata=self.metadata,
                                  episode_id=self.episode_id, episode_index=self.index, instruction=req["instruction"],
                                  max_steps=self.max_steps, control_dt=dt, started=started)
        folder = self.stats.events_path.parent
        folder.mkdir(parents=True, exist_ok=True)
        self.stats.events_path.touch()
        self.channel, peer = socket.socketpair()
        self.channel.settimeout(2 * self.config.budget_s + 120)
        python = os.environ.get("CLIENT_PYTHON") or str(ROOT / "third_party/RoboLab/.venv/bin/python")
        worker = Path(__file__).with_name("fastrua_worker.py")
        with peer, (folder / "stderr.log").open("ab") as log:
            self.process = subprocess.Popen(
                [python, "-I", "-B", str(worker), str(peer.fileno())], pass_fds=(peer.fileno(),),
                env={"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "local", "OPENBLAS_NUM_THREADS": "1",
                     "OMP_NUM_THREADS": "1", "HOME": str(folder)}, cwd=folder, stdin=subprocess.DEVNULL,
                stderr=log, stdout=log, start_new_session=True)
        if self.disconnected.is_set():
            raise ConnectionError("Fast-RUA disconnected at startup")
        self.wire.send(self.channel, dict(benchmark=self.config.benchmark, task=req["task"], seed=req["seed"],
                                          layout=req.get("layout"), log_dir=str(folder),
                                          base_url=self.config.vlm.base_url, sam_url=self.sam_url,
                                          max_turns=self.config.max_turns, budget_s=self.config.budget_s,
                                          timeout=self.config.timeout, sam_timeout=self.config.sam3.timeout))

    def _decision(self, event):
        usage = event.get("usage") or {}
        counts = dict(inputTokens=usage.get("prompt_tokens"), outputTokens=usage.get("completion_tokens"),
                      totalTokens=usage.get("total_tokens"),
                      cachedInputTokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      reasoningOutputTokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        for key, value in counts.items():
            previous = self.usage.get(key, 0)
            self.usage[key] = previous + value if previous is not None and type(value) is int and value >= 0 else None
        self.turns += 1
        tokens = {"total": self.usage}
        with self.stats.events_path.open("a") as stream:
            for method, params in [
                ("thread/tokenUsage/updated", {"tokenUsage": tokens}),
                ("item/completed", {"item": {"id": f"fastrua-{self.turns}", "type": "agentMessage",
                                             "text": event["text"] or ""}}),
            ]:
                stream.write(json.dumps({"direction": "receive", "event": dict(method=method, params=params)}) + "\n")
        record = dict(type="infer", status="ok", decision_step=self.turns - 1, model_output=event["text"],
                      tool_calls=event["tools"], finish_reason=event["finish_reason"], usage=tokens)
        self._log(**record)
        # One simulator exchange can contain several decisions. Charge wall time
        # once per exchange and count each model response independently.
        now = time.monotonic()
        self._record(record, now, now, called_backend=True)

    def _record(self, record, started, finished, called_backend=False):
        self.stats.request(record=record, started=started, finished=finished, called_backend=called_backend,
                           confirmed_control_step=self.step, disconnected=self.disconnected.is_set())

    def _log(self, **record):
        if self.config.benchmark != "robolab":
            record["benchmark"] = self.config.benchmark
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(dict(episode_id=self.episode_id, control_step=self.step,
                                         backend=self.backend, model=self.model, **record)) + "\n")

    def _next(self):
        while True:
            event = self.wire.recv(self.channel)
            if event.get("event") != "decision":
                break
            self._decision(event)
        if event.get("event") == "finished":
            self.process.wait(timeout=10)
            self._log(type="native_result", **event)
            if (self.process.returncode or not event["valid"] or event["end"] in ("error", "gateway_error")
                    or self.pending != "finalize" or event["step"] != self.step or event["turns"] != self.turns):
                raise RuntimeError(f"Fast-RUA episode failed: {event}")
            self.pending = "end_episode"
            self.result_dir = Path(event["directory"])
            return dict(type="finished", end=event["end"], turns=self.turns, cells=event["cells"])
        if (self.pending == "finalize" or event.get("op") not in self.operations
                or (event["op"] == "open") != (self.seq == 0)):
            raise RuntimeError("Unexpected Fast-RUA simulator operation")
        self.pending = event["op"]
        return dict(type="call", op=self.pending, args=event["args"])

    def infer(self, request):
        started = time.monotonic()
        try:
            if self.disconnected.is_set():
                raise ConnectionError("Fast-RUA disconnected")
            kind = request.get("type")
            if type(request.get("seq")) is not int or type(request.get("control_step")) is not int:
                raise PolicyValidationError("Fast-RUA requires integer sequence and control step")
            if kind == "begin_episode":
                self._start(request, started)
            elif (self.stats is None or request.get("episode_id") != self.episode_id
                  or request.get("seq") != self.seq):
                raise PolicyValidationError("Stale Fast-RUA response or episode ID")
            elif kind == "end_episode" and self.pending == "end_episode":
                if request["control_step"] != self.step:
                    raise PolicyValidationError("Incorrect final control step")
                reason = request["reason"]
                record = dict(type=kind, status="ended", reason=reason, decision_step=self.turns)
                self._log(**record)
                self._record(record, started, time.monotonic())
                self.close()
                return {"type": "ended", "episode_id": self.episode_id}
            elif kind == "result" and self.pending in self.operations:
                step, reply = request["control_step"], request["reply"]
                if (not self.step <= step <= self.max_steps
                        or (self.pending in ("open", "observe", "state", "finalize") and step != self.step)
                        or reply["status"]["step"] != step or reply["status"]["horizon"] != self.max_steps
                        or request.get("op") != self.pending):
                    raise PolicyValidationError("Invalid simulator reply or control step")
                self.step = step
                self.wire.send(self.channel, reply)
            else:
                raise PolicyValidationError("Unexpected Fast-RUA message")
            response = self._next()
            self.seq += 1
            self._record(dict(type=kind, status="ok", new_decision=False), started, time.monotonic())
            return dict(response, episode_id=self.episode_id, seq=self.seq)
        except BaseException as exc:
            try:
                if self.stats is not None:
                    self._record(dict(type="native_error", status="execution_error",
                                      error_type=type(exc).__name__, error=str(exc)), started, time.monotonic())
            finally:
                self.close()
            raise


def smoke_test(client):
    """Exercise the real chat template and sandbox against a stationary synthetic camera rig."""
    import numpy as np

    benchmark = client.config.benchmark
    episode = "smoke"
    instruction = ("Inspect the scene without moving. In one Python tool call, print robot.state() "
                   "and robot.find('over_shoulder', 'red block').")
    camera_name = {"robodojo": "head", "robolab": "over_shoulder"}.get(benchmark, "agentview")
    instruction = instruction.replace("over_shoulder", camera_name)
    task = {"libero": "libero_spatial_t0", "libero_pro": "libero_spatial_lan_t0",
            "robodojo": "stack_blocks"}.get(benchmark, "SmokeTask")
    request = dict(type="begin_episode", episode_id=episode, task=task, seed=0, layout=0,
                   seq=0, control_step=0, control_dt=1 / 15, max_steps=1, instruction=instruction)
    status = dict(step=0, horizon=1, over=False, success=False, infrastructure_valid=True)
    camera = dict(width=640, height=360, focal=250., pose=np.eye(4),
                  k=np.array([[250., 0., 319.5], [0., 250., 179.5], [0., 0., 1.]]))
    image = np.full((360, 640, 3), 150, np.uint8)
    image[150:210, 285:345] = (225, 25, 25)
    cams = (camera_name, "wrist")
    obs = dict(images=dict.fromkeys(cams, image), cameras=dict.fromkeys(cams, camera),
               depth=dict.fromkeys(cams, np.ones((360, 640), np.float32)), step=0)
    start = dict(tcp=np.eye(4), width=.085)
    results = dict(open=dict(facts=dict(instruction=instruction, robot="DROID", step_s=1 / 15), start=start),
                   observe=dict(obs=obs), state=dict(proprio=start, grip_goal=1., level=-1.),
                   finalize=dict(native_result=None))
    if benchmark in ("libero", "libero_pro"):
        request["control_dt"] = 1 / 20
        results["open"].update(facts=dict(instruction=instruction, horizon=1, robot="Panda", step_s=1 / 20),
                               level=-1.)
        start.update(width=.08, joints=np.zeros(7))
        obs.update(proprio=start, robot=dict.fromkeys(cams, np.zeros(image.shape[:2], bool)))
    elif benchmark == "robodojo":
        request["control_dt"] = 1 / 25
        info = dict(task_name=task, step=0, step_limit=1, layout=0, eval_seed=0, pictures_behind=0)
        head = dict(color=image, depth=np.ones(image.shape[:2], np.float32),
                    intrinsic_matrix=camera["k"], extrinsic_matrix=camera["pose"])
        vision = dict(cam_head=head, cam_left_wrist=dict(color=image), cam_right_wrist=dict(color=image))
        results["open"] = dict(obs=dict(state={}, vision=vision, instruction=instruction,
                                        additional_info=dict(rua_harness=info)))
    while True:
        response = client.infer(request)
        if response["type"] == "finished":
            break
        op = response["op"]
        reply = dict(ok=True, **results[op]) if op in results else dict(
            ok=False, kind="refused", error="Motion disabled during smoke test")
        request = dict(type="result", episode_id=episode, seq=response["seq"], op=op, control_step=0,
                       reply=dict(reply, status=status, seconds=0.))
    client.infer(dict(type="end_episode", episode_id=episode, seq=response["seq"], control_step=0, reason="smoke"))
    if not response["cells"]:
        raise RuntimeError("Fast-RUA smoke test received no Python tool call")
    cells = (client.result_dir / "cells.jsonl").read_text().splitlines()
    if not any(not json.loads(row)["error"] for row in cells):
        raise RuntimeError(f"Fast-RUA smoke test executed no successful Python cell. See {client.result_dir}")
    return dict(status="ok", **client.metadata, benchmark_result=False, turns=response["turns"],
                cells=response["cells"], log_path=str(client.log_path), episode_stats_path=str(client.stats_path))
