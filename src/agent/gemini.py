"""Antigravity ACP transport with a private, episode-local robot MCP server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Thread

from src.agent.errors import PolicyProtocolError
from src.agent.mcp import MCPClient
from src.agent.mcp_http import RobotHTTPTransport


def _read_acp(stream, inbox):
    try:
        for line in stream:
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("jsonrpc") != "2.0":
                raise ValueError("expected an ACP JSON-RPC message")
            inbox.put(("acp", event))
    except (ValueError, OSError) as error:
        inbox.put(("error", f"Malformed Antigravity stream: {error}"))
    finally:
        inbox.put(("error", "Antigravity closed its ACP stream"))


class GeminiClient(RobotHTTPTransport, MCPClient):
    backend = "gemini"
    auth = "antigravity_login"
    contract_policy = "gemini_bounded_recovery_v1"

    def _resolve_executable(self, source, local_path):
        executable = shutil.which("agy") or str(Path.home() / ".local/bin/agy")
        if not Path(executable).is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError("Antigravity CLI is missing; install agy in PATH or ~/.local/bin/agy")
        return os.path.abspath(executable)

    def _configure_environment(self):
        super()._configure_environment()
        self._thread_prompt += (
            "Use only the tools supplied by the robot MCP server for this episode. "
            "Send each tool call separately and wait for its result.\n")
        # A full model ID from 'agy models' includes its thinking level.
        level = self.model.rsplit("-", 1)[-1]
        if level in ("low", "medium", "high", "xhigh", "max"):
            self.reasoning_effort = level

    def _start_session(self, *, log_dir: Path, deadline: float):
        work = self._prepare_session(log_dir)
        self._check_sandbox(work, [], deadline=deadline)
        self._usage_total = {}
        self._waiting_id = None
        self._thread_id = None
        self._prompt_id = None
        url = self._start_robot_server()
        with self._process_lock:
            self._check_cancelled()
            self._stderr = self.stderr_path.open("ab")
            self._process = subprocess.Popen(
                [self.executable, "acp", "--stdio", "--sandbox", "--include-default-customizations=false"],
                cwd=work, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._stderr, start_new_session=True)
        self._reader = Thread(target=_read_acp, args=(self._process.stdout, self._inbox), daemon=True)
        self._reader.start()
        init = self._acp_rpc("initialize", {
            "protocolVersion": 1, "clientCapabilities": {},
            "clientInfo": {"name": "robot-harness", "version": "1"},
        }, deadline)
        if not init.get("agentCapabilities", {}).get("promptCapabilities", {}).get("image"):
            raise RuntimeError("Antigravity ACP must support image content")
        session = self._acp_rpc("session/new", {
            "cwd": str(work), "mcpServers": [{"type": "http", "name": "robot",
                "url": url, "headers": []}],
            "_meta": {"antigravity": {"systemPrompt": {"append": self._thread_prompt}}},
        }, deadline)
        self._thread_id = session["sessionId"]
        models = session["models"]
        available = [entry["modelId"] for entry in models["availableModels"]]
        selected = self.model if self.model in available else f"{self.model}-{self.reasoning_effort}"
        if selected not in available:
            raise ValueError(f"Gemini model {selected!r} is unavailable; available IDs: {', '.join(available)}")
        if selected != models.get("currentModelId"):
            self._acp_rpc("session/set_model", {"sessionId": self._thread_id, "modelId": selected}, deadline)
        self._log("antigravity_session", {"model": selected, "sessionId": self._thread_id})

    def _request(self, method, params):
        self._request_id += 1
        self._send({"jsonrpc": "2.0", "id": self._request_id, "method": method, "params": params})
        return self._request_id

    def _acp_rpc(self, method, params, deadline):
        self._waiting_id = self._request(method, params)
        while self._waiting_id is not None:
            self._receive_wire(deadline)
        return self._response

    def _send_turn(self, text):
        self._message_chunks = []
        self._prompt_id = self._request("session/prompt", {
            "sessionId": self._thread_id, "prompt": [{"type": "text", "text": text}]})

    def _cli_event(self, event):
        if "method" in event:
            self._acp_event(event)
        else:
            self._acp_response(event)

    def _acp_event(self, event):
        method = event.get("method")
        params = event.get("params", {})
        if self._thread_id and params.get("sessionId", self._thread_id) != self._thread_id:
            raise PolicyProtocolError("Unexpected Antigravity session")
        if method == "session/update":
            update = params["update"]
            if update.get("sessionUpdate") == "agent_message_chunk" and self._prompt_id is not None:
                content = update["content"]
                if content["type"] == "text":
                    self._message_chunks.append(content["text"])
        elif method == "session/request_permission":
            name = params.get("toolCall", {}).get("name")
            allowed = {f"mcp_robot_{tool}" for tool in self._tool_names}
            decision = "allow_once" if name in allowed else "reject_once"
            option = next((o for o in params["options"] if o["kind"] == decision), None)
            outcome = ({"outcome": "selected", "optionId": option["optionId"]}
                       if option else {"outcome": "cancelled"})
            self._send({"jsonrpc": "2.0", "id": event["id"], "result": {"outcome": outcome}})
        elif "id" in event:
            self._send({"jsonrpc": "2.0", "id": event["id"], "error": {
                "code": -32601, "message": "Unavailable client capability"}})

    def _acp_response(self, event):
        if "error" in event:
            raise RuntimeError(f"Antigravity ACP request failed: {event['error']}")
        request_id = event["id"]
        result = event["result"]
        if self._waiting_id is not None and request_id == self._waiting_id:
            self._response = result
            self._waiting_id = None
            return
        if self._prompt_id is None or self._prompt_id != request_id:
            raise PolicyProtocolError("Unexpected Antigravity ACP response ID")
        self._prompt_id = None
        if result.get("stopReason") != "end_turn":
            raise PolicyProtocolError(f"Antigravity stopped the turn: {result.get('stopReason')}")
        text = "".join(self._message_chunks)
        if text:
            self._emit("item/completed", {"turnId": self._wire_turn, "item": {
                "type": "agentMessage", "id": self._wire_turn + "-message", "text": text}})
        self._record_usage(result.get("usage") or {})
        self._finish_turn(text)

    def _record_usage(self, usage):
        # ACP reports uncached input separately. The shared counters include cached input.
        fields = {"outputTokens": "outputTokens", "totalTokens": "totalTokens",
                  "cachedInputTokens": "cachedReadTokens", "cacheWriteInputTokens": "cachedWriteTokens",
                  "reasoningOutputTokens": "thoughtTokens"}
        counts = {field: usage.get(key) for field, key in fields.items()}
        inputs = [usage.get(k) for k in ("inputTokens", "cachedReadTokens", "cachedWriteTokens")]
        counts["inputTokens"] = sum(inputs) if all(type(n) is int and n >= 0 for n in inputs) else None
        for field, count in counts.items():
            previous = self._usage_total.get(field, 0)
            self._usage_total[field] = (previous + count if previous is not None and
                                        type(count) is int and count >= 0 else None)
        self._emit("thread/tokenUsage/updated", {"tokenUsage": {"total": dict(self._usage_total)}})

    def _log(self, direction, event):
        if event.get("method") == "session/new":
            params = {**event["params"], "mcpServers": [{"name": "robot", "type": "http"}]}
            event = {**event, "params": params}
        super()._log(direction, event)
