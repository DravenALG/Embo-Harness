"""Claude Code transport for the shared robot episode state machine.

The CLI owns model requests; the harness hosts its MCP tools over the SDK
control protocol. Native host tools are disabled. Robot motion is acknowledged
only after the environment returns its measured observation.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import time
from uuid import uuid4

from src.agent.client import CodexClient
from src.agent.errors import PolicyProtocolError
from src.agent.mcp import MCPClient


logger = logging.getLogger(__name__)
EFFORTS = ("low", "medium", "high", "xhigh", "max")
CONTRACT_POLICY = "claude_bounded_recovery_v1"


class ClaudeClient(MCPClient):
    """Reuse robot behavior, replacing only Codex's session/transport boundary."""

    backend = "claude"
    auth = "claude_settings"
    contract_policy = CONTRACT_POLICY

    def _resolve_executable(self, source, local_path):
        executable = shutil.which("claude")
        fallback = Path.home() / ".local/bin/claude"
        if executable is None and fallback.is_file() and os.access(fallback, os.X_OK):
            executable = str(fallback)
        if executable is None:
            raise RuntimeError("Claude Code is missing; install claude in PATH or ~/.local/bin/claude")
        return os.path.abspath(executable)

    def _configure_environment(self):
        if self.reasoning_effort not in EFFORTS:
            raise ValueError(f"Claude reasoning_effort must be one of {', '.join(EFFORTS)}")
        super()._configure_environment()
        self._settings_path = Path(self.env.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "settings.json"
        for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID"):
            self.env.pop(key, None)

    def _runtime_settings(self):
        # These settings override the user file for this process only. Keep the
        # user's API endpoint, token and model settings without logging secrets.
        settings = json.loads(self._settings_path.read_text()) if self._settings_path.is_file() else {}
        if not isinstance(settings, dict) or not isinstance(settings.get("env", {}), dict):
            raise ValueError("Claude settings must be an object with an env object")
        allowed = {key: settings[key] for key in ("env", "model", "modelSettings", "apiKeyHelper") if key in settings}
        allowed["env"] = {**allowed.get("env", {}),
            "CLAUDE_CODE_MAX_RETRIES": str(self.codex_max_retries),
            "CLAUDE_STREAM_IDLE_TIMEOUT_MS": str(self.codex_stream_idle_timeout * 1000),
            "CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS": str(self.codex_stream_idle_timeout * 1000),
            "API_TIMEOUT_MS": str(max(1, int(self.timeout * 1000))),
            "CLAUDE_CODE_RETRY_WATCHDOG": "0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
        }
        return allowed

    def _start_session(self, *, log_dir: Path, deadline: float):
        work = self._prepare_session(log_dir)
        self._thread_id = str(uuid4())
        self._message_number = 0
        self._usage_by_message = {}
        self._finished_usage = {}
        self._current_usage = {}
        self._claude_initialized = False
        try:
            self._check_sandbox(work, [], deadline=deadline)
            config_dir = work.parent / "claude"
            config_dir.mkdir(mode=0o700)
            settings = self._runtime_settings()
            settings_path = config_dir / "settings.json"
            settings_path.touch(mode=0o600)
            settings_path.write_text(json.dumps(settings))
            args = [self.executable, "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                    "--verbose", "--include-partial-messages", "--model", self.model,
                    "--effort", self.reasoning_effort, "--tools", "", "--strict-mcp-config",
                    "--disable-slash-commands", "--no-session-persistence", "--setting-sources", "",
                    "--settings", str(settings_path), "--system-prompt", self._thread_prompt,
                    "--permission-mode", "dontAsk", "--allowedTools",
                    *[f"mcp__robot__{name}" for name in sorted(self._tool_names)]]
            with self._process_lock:
                self._check_cancelled()
                self._stderr = self.stderr_path.open("ab")
                self._process = subprocess.Popen(
                    args, cwd=work, env={**self.env, "CLAUDE_CONFIG_DIR": str(config_dir)},
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr, start_new_session=True)
            self._selector = selectors.DefaultSelector()
            self._selector.register(self._process.stdout, selectors.EVENT_READ)
            self._send({"type": "control_request", "request_id": "harness-initialize", "request": {
                "subtype": "initialize", "sdkMcpServers": ["robot"],
                "sdkMcpServerConfigs": {"robot": {"timeout": max(86400000, int(self.timeout * 1000)),
                                                   "disableAutoBackground": True}},
            }})
            while not self._claude_initialized:
                self._receive_wire(deadline)
            if self.codex_max_retries > 15:
                logger.warning("Claude Code may cap codex_max_retries=%d at its native limit (15); "
                               "the harness never replays motions to extend retries", self.codex_max_retries)
        except BaseException:
            self.close()
            raise

    def _send_turn(self, text):
        self._current_usage = {}
        self._usage_by_message = {}
        self._send({"type": "user", "message": {"role": "user", "content": text}})

    def _drain_wire(self, deadline):
        while b"\n" in self._buffer or self._selector.select(0):
            self._receive_wire(deadline)

    def _receive_wire(self, deadline):
        event = CodexClient._read(self, min(deadline, time.monotonic() + self.codex_stream_idle_timeout))
        kind = event.get("type")
        if kind == "control_request":
            self._control_request(event, deadline)
        elif kind == "control_response":
            response = event.get("response", {})
            if response.get("request_id") == "harness-initialize":
                if response.get("subtype") != "success":
                    raise RuntimeError("Claude initialization failed: " + str(response.get("error")))
                self._claude_initialized = True
        elif kind == "assistant":
            message = event.get("message", {})
            if event.get("error"):
                raise RuntimeError(f"Claude API error: {event['error']}")
            self._record_message_usage(message)
            text = "\n".join(block.get("text", "") for block in message.get("content", [])
                             if block.get("type") == "text")
            if text:
                self._message_number += 1
                self._emit("item/completed", {"turnId": self._wire_turn,
                           "item": {"type": "agentMessage", "text": text,
                                    "id": event.get("uuid") or f"claude-message-{self._message_number}"}})
        elif kind == "result":
            if event.get("is_error") or event.get("subtype") != "success":
                raise RuntimeError(f"Claude turn failed ({event.get('subtype')}): "
                                   f"{event.get('errors', event.get('result', ''))}")
            self._current_usage = self._normalize_usage(event.get("usage", {}))
            self._publish_usage()
            self._finished_usage = self._total_usage()
            self._current_usage = {}
            self._finish_turn(event.get("result", ""))

    def _control_reply(self, request_id, response):
        self._send({"type": "control_response", "response": {
            "subtype": "success", "request_id": request_id, "response": response}})

    def _mcp_reply(self, request_id, message_id, result):
        self._control_reply(request_id, {"mcp_response": {"jsonrpc": "2.0", "id": message_id, "result": result}})

    def _control_request(self, event, deadline):
        request = event.get("request", {})
        request_id = event.get("request_id")
        if not isinstance(request_id, str) or not isinstance(request, dict):
            raise PolicyProtocolError("Malformed Claude control request")
        if request.get("subtype") == "can_use_tool":
            # Only the explicitly registered MCP tools may run without a human.
            self._control_reply(request_id, {"behavior": "deny", "message": "Only harness MCP tools are permitted"})
            return
        if request.get("subtype") != "mcp_message" or request.get("server_name") != "robot":
            raise PolicyProtocolError("Unexpected Claude control request")
        self._handle_mcp(request_id, request.get("message", {}), deadline)

    @staticmethod
    def _normalize_usage(usage):
        usage = usage if isinstance(usage, dict) else {}
        def count(key):
            value = usage.get(key)
            return value if type(value) is int and value >= 0 else None
        read, write, plain, output = (count(k) for k in (
            "cache_read_input_tokens", "cache_creation_input_tokens", "input_tokens", "output_tokens"))
        inputs = sum((plain, read, write)) if all(v is not None for v in (plain, read, write)) else None
        details = usage.get("output_tokens_details")
        thinking = details.get("thinking_tokens") if isinstance(details, dict) else None
        return {"inputTokens": inputs, "cachedInputTokens": read, "cacheWriteInputTokens": write,
                "outputTokens": output, "totalTokens": inputs + output if inputs is not None and output is not None else None,
                "reasoningOutputTokens": thinking if type(thinking) is int and thinking >= 0 else None}

    def _record_message_usage(self, message):
        if isinstance(message.get("usage"), dict) and isinstance(message.get("id"), str):
            self._usage_by_message[message["id"]] = self._normalize_usage(message["usage"])
            self._current_usage = {key: sum(values) if all(v is not None for v in values) else None
                                   for key in next(iter(self._usage_by_message.values()))
                                   for values in [[v[key] for v in self._usage_by_message.values()]]}
            self._publish_usage()

    def _publish_usage(self):
        self._emit("thread/tokenUsage/updated", {"tokenUsage": {"total": self._total_usage()}})

    def _total_usage(self):
        return {key: value + self._finished_usage.get(key, 0)
                if value is not None and self._finished_usage.get(key, 0) is not None else None
                for key, value in self._current_usage.items()}
