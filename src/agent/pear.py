"""PEAR's native benchmark conversations over a local vLLM Chat Completions stream."""

from __future__ import annotations

from contextlib import suppress
from http.client import HTTPConnection, HTTPException
import json
from importlib import import_module
import socket
import threading
import time

from src.agent.embodiment import BENCHMARKS
from src.agent.client import image_data_url, validate_codex_stream_idle_timeout
from src.agent.errors import PolicyProtocolError, PolicyValidationError, validate_policy_output
from src.agent.executor import positive_float
from src.agent.vlm import ROOT, VLMConfig


PEAR = ROOT / "third_party/pear/pear"
ACTION_FORMAT = "pear_delta"


def validate_pear_config(config, args):
    """Validate the effective settings, including batch and single-run overrides."""
    if not (PEAR / "agent_loop/protocol.py").is_file():
        raise FileNotFoundError("Initialize PEAR with git submodule update --init third_party/pear")
    if (args.benchmark or config.get("benchmark", "robolab")) not in BENCHMARKS:
        raise ValueError("Unknown PEAR benchmark")
    fixed = {
        "action_format": ACTION_FORMAT, "reasoning_effort": "xhigh",
        "image_size": 640, "views": "dual", "depth": False, "include_camera_pose": False,
        "include_eef_frame": False, "include_note": False, "plan": False, "multiact": False, "async_inference": False,
        "disable_ik": False, "direct_action_chunk": False, "adaptive_action_chunk": False,
        "vla_as_reference": False, "include_async_prompt": False,
    }
    conflicts = []
    for key, expected in fixed.items():
        override = getattr(args, key, None)
        value = config.get(key, expected) if override is None else override
        if type(value) is not type(expected) or value != expected:
            conflicts.append(f"{key} must be {expected!r}")
    for key in ("codex_prompt", "codex_source", "codex_local_path", "codex_max_retries", "action_chunk_size",
                "action_horizon", "note_file", "async_tail_steps", "eef_destination_translation_speed",
                "eef_destination_rotation_speed", "sam3_port", "sam3_checkpoint", "vla_policy",
                "vla_checkpoint", "vla_port", "vla_startup_timeout", "vla_timeout"):
        if key in config or getattr(args, key, None) is not None:
            conflicts.append(f"remove {key}")
    for tool in ("vla", "sam3"):
        options = config.get(tool, {})
        if (not isinstance(options, dict) or options.get("enabled", False) is not False
                or getattr(args, "enable_" + tool, False)):
            conflicts.append(f"disable {tool}")
    if conflicts:
        raise ValueError("PEAR requires config/harness/pear.yaml or equivalent settings: " + ", ".join(conflicts))
    positive_float(args.timeout if args.timeout is not None else config.get("timeout", 5400), "timeout")
    validate_codex_stream_idle_timeout(args.codex_stream_idle_timeout if args.codex_stream_idle_timeout is not None
                                      else config.get("codex_stream_idle_timeout", 600))
    options = config.get("vlm", {})
    if not isinstance(options, dict):
        raise ValueError("vlm must be a mapping")
    return VLMConfig(**options)


class PearClient:
    backend = model = "pear"
    auth = "local"
    benchmark = "robolab"
    reasoning_effort = "xhigh"
    action_format = ACTION_FORMAT
    views = "dual"

    def __init__(self, *, vlm_config: VLMConfig, benchmark="robolab", timeout=5400, idle_timeout=600):
        # Only this backend requires the optional submodule. No Ray, verl or Isaac imports.
        from third_party.pear.pear.agent_loop.protocol import JsonBlockProtocol
        if benchmark not in BENCHMARKS:
            raise ValueError("Unknown PEAR benchmark")
        self.benchmark = benchmark
        MotionController = import_module(f"third_party.pear.pear.envs.{benchmark}.controller").MotionController
        self.cameras, self.image_shape = {
            "robolab": (("over_shoulder", "wrist"), (360, 640, 3)),
            "robodojo": (("head", "left_wrist", "right_wrist"), (480, 640, 3)),
        }.get(benchmark, (("agentview", "wrist"), (512, 512, 3)))
        if benchmark == "robodojo":
            self.views = "triple"

        self.protocol = JsonBlockProtocol
        self.schema = MotionController.SCHEMA
        self.max_motion_steps = MotionController.MAX_ACTION_STEP_N
        self.vlm_config = vlm_config
        self.record_reasoning = vlm_config.record_reasoning
        self.timeout = positive_float(timeout, "timeout")
        self.idle_timeout = validate_codex_stream_idle_timeout(idle_timeout)
        self._cancelled = threading.Event()
        self._socket = None
        self.connection_cancelled = threading.Event()
        self._messages = []

    def start_episode(self, instruction, *, max_steps, control_dt, log_dir):
        self._cancelled.clear()
        self.last_response_text = self.last_reasoning_text = ""
        self.last_usage = None
        self.events_path = log_dir / "events.jsonl"
        self.stderr_path = log_dir / "stderr.log"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.events_path.touch()
        self.stderr_path.touch()
        prompt = self.protocol.system_prompt(
            (PEAR / "envs/system_prompt.md").read_text(),
            (PEAR / "envs" / self.benchmark / "environment_prompt.md").read_text().strip(), instruction,
        )
        (log_dir / "prompt.md").write_text(prompt)
        self._messages = [{"role": "system", "content": prompt}]

    def _event(self, method, params):
        with self.events_path.open("a") as stream:
            stream.write(json.dumps({"direction": "receive", "event": {"method": method, "params": params}}) + "\n")

    def _usage(self, usage):
        counts = {
            "inputTokens": usage.get("prompt_tokens"), "outputTokens": usage.get("completion_tokens"),
            "totalTokens": usage.get("total_tokens"), "cacheWriteInputTokens": None,
            "cachedInputTokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoningOutputTokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        }
        previous = self.last_usage["total"] if self.last_usage else {}
        self.last_usage = {"total": {
            key: previous.get(key, 0) + value if type(value) is int and value >= 0 and previous.get(key, 0) is not None
            else None for key, value in counts.items()
        }}
        self._event("thread/tokenUsage/updated", {"tokenUsage": self.last_usage})

    def _interrupt(self):
        # Closing the response from another thread can block behind a buffered read.
        sock = self._socket
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def _check_cancelled(self):
        if self._cancelled.is_set() or self.connection_cancelled.is_set():
            raise RuntimeError("PEAR episode cancelled")

    def _generate(self):
        body = {
            "model": self.model, "messages": self._messages, "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 1.0, "top_p": 0.95, "top_k": -1, "repetition_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True,
                                     "reasoning_effort": self.reasoning_effort},
        }
        connection = HTTPConnection("127.0.0.1", self.vlm_config.port, timeout=min(self.idle_timeout, self.timeout))
        deadline = time.monotonic() + self.timeout
        timer = threading.Timer(self.timeout, self._interrupt)
        try:
            self._check_cancelled()
            connection.connect()
            self._socket = connection.sock
            self._check_cancelled()
            timer.start()
            connection.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    reason = response.read(1024).decode(errors="replace")
                    if response.status == 400 and "context" in reason.lower():
                        raise PolicyProtocolError("PEAR context budget exhausted")
                    raise RuntimeError(f"PEAR vLLM HTTP {response.status}: {reason}")
                answer, thinking, usage, finish = [], [], {}, None
                for line in response:
                    self._check_cancelled()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        self._usage(usage)
                        if finish != "stop":
                            raise PolicyProtocolError(f"PEAR generation ended with {finish!r}")
                        return "".join(answer), "".join(thinking)
                    chunk = json.loads(payload)
                    if "error" in chunk:
                        raise RuntimeError("PEAR vLLM stream returned an error")
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta") or {}
                        answer.append(delta.get("content") or "")
                        thinking.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                raise ConnectionError("PEAR stream closed before [DONE]")
        except (OSError, HTTPException) as error:
            self._check_cancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError("PEAR action timeout") from error
            raise
        finally:
            timer.cancel()
            self._socket = None
            connection.close()

    def act(self, observation, *, control_step):
        self.last_response_text = self.last_reasoning_text = ""
        state = observation["state"]
        validate_policy_output(self.protocol.check_action, state, self.schema)
        content = [{"type": "text", "text": self.protocol.turn_text(state, self.protocol.REMINDER)}]
        for name in self.cameras:
            image = observation[name]
            if image.shape != self.image_shape:
                raise PolicyValidationError(f"Expected a {self.image_shape} RGB frame for {name}")
            content.extend([{"type": "text", "text": f"[{name}]"},
                            {"type": "image_url", "image_url": {"url": image_data_url(image, 640)}}])
        self._messages.append({"role": "user", "content": content})
        answer, thinking = self._generate()
        self._check_cancelled()
        # Some compatible servers return inline reasoning instead of a separate delta.
        inline, _, answer = answer.rpartition("</think>")
        if inline:
            thinking += inline.removeprefix("<think>")
        self._messages.append({"role": "assistant", "content": answer, "reasoning_content": thinking})
        self.last_response_text = answer
        if self.record_reasoning:
            self.last_reasoning_text = thinking
        self._event("item/completed", {"item": {"id": f"pear-{control_step}", "type": "agentMessage",
                                                 "text": answer}})
        blocks = self.protocol.JSON_BLOCK_PATTERN.findall(answer)
        if not blocks:
            raise PolicyProtocolError("Missing PEAR json action block")
        action = validate_policy_output(json.loads, blocks[-1])
        validate_policy_output(self.protocol.check_action, action, self.schema)
        return action

    def end_episode(self, observation, *, control_step, reason):
        self._messages.clear()
        self.last_response_text = self.last_reasoning_text = ""
        return "completed"

    def abort(self):
        self._cancelled.set()
        self._interrupt()

    def close(self):
        self.abort()
        self._messages.clear()
