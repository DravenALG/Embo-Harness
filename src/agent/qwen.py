"""Qwen Code stream-json sessions with episode-local robot MCP tools."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Thread
import time
from uuid import uuid4

import requests

from src.agent.errors import PolicyProtocolError
from src.agent.mcp import MCPClient
from src.agent.mcp_http import RobotHTTPTransport, RobotMCPHandler
from src.agent.vlm import QWEN_CODE_MODELS, VLMConfig


QWEN_BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
PROVIDER = "qwencloud-standard"
EFFORTS = ("low", "medium", "high")
IMAGE_REFERENCE = re.compile(r"\[robot-image:([0-9a-f]{64})\]")


def _attach_camera_images(messages, images):
    """Attach measured images after all results of the same assistant tool call group."""
    converted, attachments = [], []
    for message in messages:
        if message["role"] != "tool" and attachments:
            converted.append({"role": "user", "content": attachments})
            attachments = []
        content = message.get("content")
        if message["role"] == "tool" and isinstance(content, str) and IMAGE_REFERENCE.search(content):
            parts = IMAGE_REFERENCE.split(content)
            for prefix, digest in zip(parts[::2], parts[1::2]):
                # The tool message retains the complete state. Label each image once.
                label = prefix.rstrip().rsplit("\n", 1)[-1] or "Measured camera image"
                attachments.append({"type": "text", "text": label})
                attachments.append({"type": "image_url", "image_url": {"url": images[digest].read_text()}})
            message = {**message, "content": IMAGE_REFERENCE.sub("[attached image]", content)}
        converted.append(message)
    if attachments:
        converted.append({"role": "user", "content": attachments})
    return converted


class QwenHandler(RobotMCPHandler):
    """Restore MCP images at the Qwen Code 1.0 preview's provider boundary."""

    def do_POST(self):
        if self.path != self.server.path + "/v1/chat/completions":
            return super().do_POST()
        try:
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            body["messages"] = _attach_camera_images(body["messages"], self.server.images)
            if self.server.local_vlm:
                # Both official tokenizers accept the effort as a chat template kwarg.
                body.setdefault("chat_template_kwargs", {})["reasoning_effort"] = self.server.reasoning_effort
                body.pop("reasoning_effort", None)
        except (ValueError, TypeError, KeyError, OSError):
            self.send_error(400, "Invalid Qwen request or missing episode image")
            return
        try:
            response = requests.post(self.server.base_url + "/chat/completions", json=body, stream=True,
                                     headers=self.server.model_headers,
                                     proxies={"http": "", "all": ""} if self.server.local_vlm else None,
                                     timeout=(20, self.server.model_timeout), allow_redirects=False)
        except requests.RequestException as error:
            self.send_error(502, f"Qwen model endpoint unavailable ({type(error).__name__})")
            return
        with response:
            self.send_response(response.status_code)
            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
            self.end_headers()
            usage = {}
            reasoning_parts = []
            reasoning_delivered = False
            last_activity = time.monotonic()
            try:
                for line in response.iter_lines(chunk_size=512):
                    if self.server.stopping.is_set():
                        return
                    # Headless Qwen can remain silent on stdout while reasoning streams.
                    if time.monotonic() - last_activity >= min(5, self.server.model_timeout / 2):
                        self.server.inbox.put(("qwen", {"type": "provider_activity"}))
                        last_activity = time.monotonic()
                    if line.startswith(b"data:"):
                        payload = line[5:].strip()
                        if payload != b"[DONE]" and (self.server.record_reasoning or b'"usage"' in line):
                            chunk = json.loads(payload)
                            usage = chunk.get("usage") or usage
                            if self.server.record_reasoning:
                                for choice in chunk.get("choices", []):
                                    delta = choice.get("delta") or {}
                                    reasoning = delta.get("reasoning_content")
                                    if not isinstance(reasoning, str):
                                        reasoning = delta.get("reasoning")
                                    if isinstance(reasoning, str):
                                        reasoning_parts.append(reasoning)
                    if line.strip() == b"data: [DONE]":
                        if self.server.record_reasoning:
                            self.server.inbox.put(("qwen", {"type": "provider_reasoning",
                                                              "text": "".join(reasoning_parts)}))
                            reasoning_delivered = True
                        self.server.inbox.put(("qwen", {"type": "provider_usage", "usage": usage}))
                    self.wfile.write(line + b"\n")
            except (OSError, ValueError, requests.RequestException):
                return
            finally:
                if (self.server.record_reasoning and reasoning_parts and not reasoning_delivered
                        and not self.server.stopping.is_set()):
                    self.server.inbox.put(("qwen", {"type": "provider_reasoning",
                                                      "text": "".join(reasoning_parts)}))


def _read_stream(stream, inbox):
    try:
        for line in stream:
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                raise ValueError("expected a stream-json event")
            inbox.put(("qwen", event))
    except (ValueError, OSError) as error:
        inbox.put(("error", f"Malformed Qwen Code stream: {error}"))
    finally:
        inbox.put(("error", "Qwen Code closed its output stream"))


class QwenClient(RobotHTTPTransport, MCPClient):
    backend = "qwen"
    auth = "qwencloud_api_key"
    contract_policy = "qwen_bounded_recovery_v1"

    def __init__(self, model, *, reasoning_effort=None, vlm_config=None, record_reasoning=None, **kwargs):
        self.local_model = QWEN_CODE_MODELS.get(model)
        self.vlm_config = (vlm_config or VLMConfig()) if self.local_model else None
        if record_reasoning is None:
            record_reasoning = self.vlm_config.record_reasoning if self.local_model else False
        if type(record_reasoning) is not bool:
            raise ValueError("record_reasoning must be a boolean")
        if record_reasoning and not self.local_model:
            raise ValueError("record_reasoning is supported only for local Qwen models")
        self.record_reasoning = record_reasoning
        self.last_reasoning_text = "" if record_reasoning else None
        self.efforts = self.local_model.efforts if self.local_model else EFFORTS
        self.provider = "local-vllm" if self.local_model else PROVIDER
        if reasoning_effort is None:
            reasoning_effort = self.local_model.default_effort if self.local_model else "high"
        super().__init__(model, reasoning_effort=reasoning_effort, **kwargs)

    def _resolve_executable(self, source, local_path):
        executable = shutil.which("qwen") or str(Path.home() / ".local/bin/qwen")
        if not Path(executable).is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError("Qwen Code is missing; install qwen in PATH or ~/.local/bin/qwen")
        return os.path.abspath(executable)

    def _configure_environment(self):
        super()._configure_environment()
        if self.reasoning_effort not in self.efforts:
            raise ValueError(f"{self.model} reasoning_effort must be one of {', '.join(self.efforts)}")
        cloud_key = self.env.pop("QWENCLOUD_API_KEY", "").strip()
        self._api_key = None if self.local_model else cloud_key
        if self.local_model:
            self.auth = "local"
        elif not self._api_key:
            raise RuntimeError("Qwen Code requires QWENCLOUD_API_KEY")
        self.env["QWEN_TELEMETRY_DISABLED"] = "1"

    def _settings(self, base_url):
        capabilities = {"tools": True, "vision": True, "thinking": {
            "modes": ["adaptive"], "supportedEffortLevels": list(self.efforts)}}
        return {"security": {"auth": {"selectedType": "openai"}}, "providers": {self.provider: {
            "protocol": "openai", "baseUrl": base_url, "apiKey": "episode-local",
            "models": [{"model": self.model, "capabilities": capabilities}],
            "streamIdleTimeoutMs": self.codex_stream_idle_timeout * 1000,
        }}}

    def _start_session(self, *, log_dir, deadline):
        work = self._prepare_session(log_dir)
        self._check_sandbox(work, [], deadline=deadline)
        self._thread_id = str(uuid4())
        self._prompt_id = None
        self._usage_total = {}
        config_dir = work.parent / "qwen"
        config_dir.mkdir(mode=0o700)
        url = self._start_robot_server(QwenHandler)
        self._server.images = {}
        self._server.image_dir = work.parent / "camera"
        self._server.image_dir.mkdir(mode=0o700)
        self._server.local_vlm = self.vlm_config is not None
        self._server.record_reasoning = self.record_reasoning
        self._server.base_url = self.vlm_config.base_url if self.vlm_config else QWEN_BASE_URL
        self._server.model_headers = {"Authorization": "Bearer " + self._api_key} if self._api_key else {}
        self._server.reasoning_effort = self.reasoning_effort
        self._server.model_timeout = self.codex_stream_idle_timeout
        (config_dir / "settings.json").write_text(json.dumps(self._settings(url + "/v1")))
        robot = {"type": "http", "url": url,
                 "timeout": max(86400000, int(self.timeout * 1000))}
        args = [self.executable, "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                "--session-id", self._thread_id, "--config-dir", str(config_dir), "--no-session-persistence",
                "--model", f"{self.provider}/{self.model}", "--reasoning-effort", self.reasoning_effort,
                "--system-prompt", self._thread_prompt, "--tools", "", "--permission-mode", "dont_ask",
                "--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": {"robot": robot}}),
                "--max-model-request-retries", str(self.codex_max_retries)]
        if self.vlm_config:
            args.extend(["--context-window", str(self.vlm_config.max_model_len)])
        for name in sorted(self._tool_names):
            args.extend(["--allowed-tools", f"mcp__robot__{name}"])
        with self._process_lock:
            self._check_cancelled()
            self._stderr = self.stderr_path.open("ab")
            self._process = subprocess.Popen(
                args, cwd=work, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._stderr, start_new_session=True)
        self._reader = Thread(target=_read_stream, args=(self._process.stdout, self._inbox), daemon=True)
        self._reader.start()

    def _mcp_reply(self, request_id, message_id, result):
        # v1.0 preview flattens MCP tool results to text before model inference.
        # Keep image references with their original camera labels across turns.
        content = []
        for block in result.get("content", []):
            if block["type"] == "image":
                data = block["data"]
                digest = hashlib.sha256(data.encode("ascii")).hexdigest()
                if digest not in self._server.images:
                    path = self._server.image_dir / digest
                    path.write_text(f"data:{block['mimeType']};base64,{data}")
                    self._server.images[digest] = path
                block = {"type": "text", "text": f"[robot-image:{digest}]"}
            content.append(block)
        if content:
            result = {**result, "content": content}
        super()._mcp_reply(request_id, message_id, result)

    def _send_turn(self, text):
        self._prompt_id = self._wire_turn
        self._send({"type": "user", "message": {"role": "user", "content": text}})

    def act(self, observation, *, control_step, async_context=None):
        if self.record_reasoning:
            self.last_reasoning_text = ""
        return super().act(observation, control_step=control_step, async_context=async_context)

    def end_episode(self, observation, *, control_step, reason):
        if self.record_reasoning:
            self.last_reasoning_text = ""
        return super().end_episode(observation, control_step=control_step, reason=reason)

    def _cli_event(self, event):
        kind = event["type"]
        if kind == "provider_reasoning":
            if self.record_reasoning:
                text = event.get("text")
                if not isinstance(text, str):
                    raise PolicyProtocolError("Invalid Qwen reasoning text")
                if text:
                    if self.last_reasoning_text:
                        self.last_reasoning_text += "\n"
                    self.last_reasoning_text += text
            return
        if kind == "provider_usage":
            self._record_usage(event["usage"])
            return
        if kind != "result":
            return
        if self._prompt_id is None:
            raise PolicyProtocolError("Qwen Code returned a result outside an active turn")
        self._prompt_id = None
        if event.get("is_error") or event.get("subtype") != "success":
            details = event.get("errors") or event.get("result")
            message = f"Qwen Code turn failed: {details}"
            raise RuntimeError(message.replace(self._api_key, "[redacted]") if self._api_key else message)
        text = event.get("result", "")
        if not isinstance(text, str):
            raise PolicyProtocolError("Invalid Qwen Code result text")
        if text:
            self._emit("item/completed", {"turnId": self._wire_turn, "item": {
                "type": "agentMessage", "id": self._wire_turn + "-message", "text": text}})
        self._finish_turn(text)

    def _record_usage(self, usage):
        def count(key, detail=None):
            source = usage.get(detail) if detail else usage
            value = source.get(key) if isinstance(source, dict) else None
            return value if type(value) is int and value >= 0 else None

        counts = {"inputTokens": count("prompt_tokens"), "outputTokens": count("completion_tokens"),
                  "totalTokens": count("total_tokens"), "cacheWriteInputTokens": None,
                  "cachedInputTokens": count("cached_tokens", "prompt_tokens_details"),
                  "reasoningOutputTokens": count("reasoning_tokens", "completion_tokens_details")}
        for field, value in counts.items():
            previous = self._usage_total.get(field, 0)
            self._usage_total[field] = previous + value if previous is not None and value is not None else None
        self._emit("thread/tokenUsage/updated", {"tokenUsage": {"total": dict(self._usage_total)}})
