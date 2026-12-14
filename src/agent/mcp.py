"""Shared robot MCP tools and goal handling for CLI-backed episode sessions."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from tempfile import TemporaryFile
import time

from src.agent.client import CodexClient
from src.agent.errors import PolicyProtocolError, PolicyValidationError


CONTRACT_STEP_LIMIT = 3
CONTRACT_EPISODE_LIMIT = 10
CONTROL_TOOLS = [
    {"name": "get_goal", "description": "Read the current harness-assigned goal. Pass exactly {}.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "update_goal", "description": (
        "Acknowledge the episode goal with status=complete only after a robot result says done=true. "
        "Visual success is not permission to end the episode; blocked cannot end it early either. "
        "Exception: a harness-assigned planning subgoal can be completed once measured observations "
        "show that subgoal is achieved. Wait for every motion result first, then finish the turn."),
     "inputSchema": {"type": "object", "properties": {
         "status": {"type": "string", "enum": ["complete", "blocked"]}},
         "required": ["status"], "additionalProperties": False}},
    {"name": "exec_command", "description": (
        "Run a shell command for calculations or scratch files in the isolated episode workspace. "
        "System Python is available. No host files, credentials, or networking are accessible. "
        "Commands must finish within 60 seconds; output is truncated to 32000 bytes."),
     "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}},
                     "required": ["command"], "additionalProperties": False}},
]


class MCPClient(CodexClient):
    """Map model tool calls into the shared episode state machine."""

    def _configure_environment(self):
        self.codex_source = "system"
        # Model traffic inherits the caller's proxies. Local robot traffic
        # must remain local even when all HTTP(S) proxy variants are exported.
        for key in ("NO_PROXY", "no_proxy"):
            entries = [v for v in self.env.get(key, "").split(",") if v]
            self.env[key] = ",".join(dict.fromkeys([*entries, "localhost", "127.0.0.1", "::1"]))
        self._compute_process = None
        self._mcp_pending = {}
        self._ended = False
        self._goal = None
        self._prompt_options[f"{self.backend}_contract_policy"] = {
            "version": self.contract_policy, "per_control_step_limit": CONTRACT_STEP_LIMIT,
            "per_episode_limit": CONTRACT_EPISODE_LIMIT,
        }
        self._thread_prompt += (
            f"\n{self.backend.capitalize()} transport: all robot and goal tools are provided by the robot MCP server. "
            "Use exec_command for isolated calculations and scratch files. "
            "Use get_goal to inspect the harness-assigned goal.\n"
            f"{self.backend.capitalize()} execution contract:\n"
            "- Call observe and get_goal with exactly {}. Never add _call, explanations, or other keys. "
            "Use only the parameters in each registered tool schema.\n"
            "- Only done=true in an actual robot observation permits episode completion. Your visual "
            "judgment, remaining_steps estimate, or text saying 'finished' cannot end the episode. "
            "While done=false, keep executing; neither complete nor blocked may stop the episode goal.\n"
            "- If placement appears finished, verify release and stability and withdraw the gripper "
            "as appropriate. If needed, advance simulation with an act holding the measured pose and "
            "the appropriate legal gripper command. observe() does not advance simulation: repeated "
            "observations or a text-only 'waiting' response cannot make the environment end.\n"
            "- Wait for each motion result before issuing another motion. Never replay a motion after "
            "a transport error. For a recoverable tool error, correct the indicated call in this same "
            "episode; do not interpret that error as episode termination. Recovery is bounded.\n"
            "- When done=true, stop acting and acknowledge complete, then finish your response. "
            "done means the episode ended, not that it succeeded.\n"
            "- Only a harness-assigned planning subgoal may be completed before done=true, once "
            "measured observations establish its objective; then finish the turn and let the harness "
            "select the next goal. Completing a subgoal never completes the episode.\n")
        if not self.adaptive_action_chunk:
            self._thread_prompt += "- Fixed action chunks: never add a steps argument to act or multiact targets.\n"

    def _prepare_session(self, log_dir):
        work = super()._prepare_session(log_dir)
        self._work = work
        self._mcp_pending = {}
        self._mcp_seen = set()
        self._goal = None
        self._ended = False
        self._contract_step = 0
        self._contract_step_count = 0
        self._contract_episode_count = 0
        self._wire_turn = None
        self._turn_number = 0
        self._mcp_tools = [
            {key: tool[key] for key in ("name", "description", "inputSchema")}
            for tool in self._dynamic_tools()
        ] + CONTROL_TOOLS
        self._tool_names = {tool["name"] for tool in self._mcp_tools}
        for tool in self._mcp_tools:
            if tool["name"] == "observe":
                tool["description"] += " Pass exactly {}; do not add _call or any other argument. Does not advance simulation."
        return work

    def _emit(self, method, params, *, request_id=None):
        event = {"method": method, "params": {"threadId": self._thread_id, **params}}
        if request_id is not None:
            event["id"] = request_id
        self._log("receive", event)
        self._queue.append(event)

    def _start_turn(self, text):
        self._turn_number += 1
        self._turn_start_control_step = self._contract_step
        self._wire_turn = f"{self.backend}-turn-{self._turn_number}"
        self._emit("turn/started", {"turn": {"id": self._wire_turn}})
        self._send_turn(text)
        return {"turn": {"id": self._wire_turn}}

    def _rpc(self, method, params, deadline):
        self._check_cancelled()
        if method == "thread/settings/update":
            mode = params["collaborationMode"]["mode"]
            self._emit("thread/settings/updated", {"threadSettings": {"collaborationMode": {"mode": mode}}})
            return {}
        if method == "thread/goal/set":
            self._goal = {**(self._goal or {}), **{k: params[k] for k in ("status", "objective") if k in params}}
            if params["status"] == "active" and self._turn_started:
                self._start_turn(self._goal["objective"])
            return {"goal": dict(self._goal)}
        if method == "thread/goal/get":
            self._drain_wire(deadline)
            return {"goal": dict(self._goal) if self._goal is not None else None}
        if method == "turn/start":
            text = "\n".join(item["text"] for item in params["input"])
            if self._phase != "plan" and self._goal:
                text += "\nCurrent goal: " + self._goal["objective"]
            return self._start_turn(text)
        raise PolicyProtocolError(f"Unsupported MCP session operation: {method}")

    def _read(self, deadline):
        while not self._queue:
            self._receive_wire(deadline)
        return self._queue.popleft()

    def _finish_turn(self, text):
        if self._mcp_pending:
            raise PolicyProtocolError(f"{self.backend} ended a turn with unanswered tool calls")
        if self._phase == "plan":
            plans = re.findall(r"<proposed_plan>\s*(.*?)\s*</proposed_plan>", text, re.S)
            self._emit("item/completed", {"turnId": self._wire_turn,
                       "item": {"type": "plan", "id": f"{self._wire_turn}-plan",
                                "text": plans[0] if len(plans) == 1 else None}})
        self._emit("turn/completed", {"turn": {"id": self._wire_turn, "status": "completed"}})
        if self._phase == "execute" and self._goal and self._goal["status"] == "active" and not self._ended:
            # A text-only response is not episode termination. Continue the
            # same conversation without resubmitting any motion request.
            message = (
                "The environment has not ended: done=false. Continue the current goal in this same episode. "
                "Use observe({}) if needed, then act on the measured state. observe does not advance simulation. "
                "If placement appears complete, verify release/stability and withdraw as appropriate; "
                "use a pose-holding act if needed to advance simulation. "
                "Only a completed planning subgoal may be acknowledged before done=true."
            )
            if self._contract_step == self._turn_start_control_step:
                feedback = self._contract_error("turn", "no_progress_turn", message)
                message = feedback["content"][0]["text"]
            else:
                state = self._contract_state()
                self._log("contract_continuation", {"policy": self.contract_policy, **state})
                message += "\n" + json.dumps(state)
            self._start_turn(message)

    def _observation(self, observation, control_step, *, done, reason=None):
        content = super()._observation(observation, control_step, done=done, reason=reason)
        # Only measured environment progress resets the local allowance. Tool
        # acknowledgements, goal changes and new conversation turns do not.
        if control_step > self._contract_step:
            self._contract_step = control_step
            self._contract_step_count = 0
        self._ended |= done
        return content

    def _contract_state(self):
        return {
            "done": self._ended, "control_step": self._contract_step,
            "remaining_steps": max(0, self._max_steps - self._contract_step),
            "goal_status": self._goal["status"] if self._goal else None,
            "goal_kind": "subgoal" if self._executing_subgoal else "episode",
        }

    def _contract_error(self, tool, code, message):
        """Reject a side-effect-free call without mutating the goal or replaying motion."""
        self._contract_step_count += 1
        self._contract_episode_count += 1
        recoverable = (self._contract_step_count <= CONTRACT_STEP_LIMIT
                       and self._contract_episode_count <= CONTRACT_EPISODE_LIMIT)
        record = {
            "policy": self.contract_policy, "tool": tool, "code": code, "message": message,
            **self._contract_state(), "step_count": self._contract_step_count,
            "episode_count": self._contract_episode_count, "recoverable": recoverable,
        }
        self._log("contract_violation", record)
        if not recoverable:
            raise PolicyProtocolError(
                f"MCP contract recovery limit exceeded ({code}; "
                f"control step {self._contract_step}: {self._contract_step_count}/{CONTRACT_STEP_LIMIT}, "
                f"episode: {self._contract_episode_count}/{CONTRACT_EPISODE_LIMIT})")
        return {"content": [{"type": "text", "text": json.dumps(record)}], "isError": True}

    def _handle_mcp(self, request_id, message, deadline):
        method, message_id = message.get("method"), message.get("id", 0)
        if method == "initialize":
            result = {"protocolVersion": message.get("params", {}).get("protocolVersion", "2024-11-05"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "robot_harness", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": self._mcp_tools}
        elif method == "ping" or method == "notifications/initialized":
            result = {}
        elif method == "tools/call":
            if request_id in self._mcp_seen or message_id in self._mcp_seen:
                raise PolicyProtocolError("Repeated MCP tool call; no replay is allowed")
            self._mcp_seen.update((request_id, message_id))
            params = message.get("params", {})
            tool, arguments = params.get("name"), params.get("arguments", {})
            if tool not in self._tool_names or not isinstance(arguments, dict):
                raise PolicyValidationError(f"Unknown or malformed MCP tool: {tool}")
            if self._phase == "plan" and tool != "observe":
                raise PolicyProtocolError("Planning only allows observe(); robot actions are unavailable")
            if tool in ("observe", "get_goal") and arguments:
                result = self._contract_error(tool, "invalid_arguments",
                    f"{tool} takes no arguments. Call {tool}({{}}), without _call or any other keys. "
                    "The rejected call did not advance simulation or change the goal.")
                self._mcp_reply(request_id, message_id, result)
                return
            if tool in ("get_goal", "update_goal"):
                if tool == "update_goal":
                    if self._pending_motion is not None or self._mcp_pending:
                        raise PolicyProtocolError("Wait for motion results before updating the goal")
                    if not self._goal:
                        raise PolicyProtocolError("No harness-assigned goal")
                    if set(arguments) != {"status"} or arguments["status"] not in ("complete", "blocked"):
                        result = self._contract_error(tool, "invalid_arguments",
                            'update_goal accepts only {"status":"complete"} or {"status":"blocked"}. '
                            "The episode goal must remain active until done=true; only a measured, achieved "
                            "planning subgoal may be completed earlier. The goal was not changed.")
                        self._mcp_reply(request_id, message_id, result)
                        return
                    if not self._ended and not (self._executing_subgoal and arguments["status"] == "complete"):
                        result = self._contract_error(tool, "premature_goal_update",
                            f"Rejected status={arguments['status']}: the environment has not ended (done=false). "
                            "The goal remains active. Continue acting from measured observations; "
                            "visual success is not episode termination. observe({}) does not advance simulation. "
                            "Only an achieved planning subgoal may be completed before done=true.")
                        self._mcp_reply(request_id, message_id, result)
                        return
                    self._goal["status"] = arguments["status"]
                    self._emit("thread/goal/updated", {"goal": dict(self._goal)})
                result = {"content": [{"type": "text", "text": json.dumps({"goal": self._goal})}]}
            elif tool == "exec_command":
                if set(arguments) != {"command"} or not isinstance(arguments["command"], str):
                    raise PolicyValidationError("exec_command requires a command string")
                code, output = self._run_sandbox(["/bin/sh", "-c", arguments["command"]],
                                               min(deadline, time.monotonic() + 60))
                result = {"content": [{"type": "text", "text": f"Exit code: {code}\n{output}"}], "isError": code != 0}
            else:
                self._mcp_pending[request_id] = message_id
                self._emit("item/tool/call", {"callId": request_id, "tool": tool, "arguments": arguments},
                           request_id=request_id)
                return
        else:
            raise PolicyProtocolError(f"Unsupported robot MCP operation: {method}")
        self._mcp_reply(request_id, message_id, result)

    def _tool_result(self, request_id, content, *, success=True):
        if request_id not in self._mcp_pending:
            raise PolicyProtocolError("MCP tool response has no pending request")
        converted = []
        for item in content:
            if item["type"] == "inputText":
                converted.append({"type": "text", "text": item["text"]})
            elif item["type"] == "inputImage":
                header, data = item["imageUrl"].split(",", 1)
                converted.append({"type": "image", "mimeType": header[5:].split(";", 1)[0], "data": data})
            else:
                raise PolicyProtocolError("Unsupported MCP tool result content")
        self._log("send", {"id": request_id, "result": {"contentItems": content, "success": success}})
        self._mcp_reply(request_id, self._mcp_pending.pop(request_id), {"content": converted, "isError": not success})


    def _sandbox_command(self, command):
        binary = shutil.which("bwrap")
        if binary is None:
            raise RuntimeError("MCP harness tool isolation requires bubblewrap (bwrap)")
        args = [binary, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
                "--ro-bind", "/usr", "/usr"]
        for name in ("bin", "sbin", "lib", "lib64"):
            path = Path("/") / name
            if path.is_symlink():
                args += ["--symlink", os.readlink(path), str(path)]
            elif path.exists():
                args += ["--ro-bind", str(path), str(path)]
        # Do not mount host /proc; this also works in containers that prohibit
        # mounting a fresh procfs in a child namespace.
        return [*args, "--dir", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--bind", str(self._work), "/workspace", "--chdir", "/workspace",
                "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--", *command]

    def _run_sandbox(self, command, deadline):
        with TemporaryFile() as output:
            with self._process_lock:
                self._check_cancelled()
                process = subprocess.Popen(self._sandbox_command(command), stdin=subprocess.DEVNULL,
                                           stdout=output, stderr=subprocess.STDOUT,
                                           env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
                self._compute_process = process
            try:
                while process.poll() is None:
                    self._check_cancelled()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("MCP scratch command timed out")
                    try:
                        process.wait(timeout=min(.1, max(.001, deadline - time.monotonic())))
                    except subprocess.TimeoutExpired:
                        pass
                output.seek(0)
                data = output.read(32001)
                return process.returncode, data[:32000].decode("utf-8", "replace") + ("\n[truncated]" if len(data) > 32000 else "")
            finally:
                self._kill_compute()
                process.wait()
                self._compute_process = None

    def _check_sandbox(self, work, config, *, deadline=None):
        self._work = work
        probe = (
            "import os,socket; from pathlib import Path; "
            f"assert not Path({str(Path(__file__).resolve().parents[2] / 'README.md')!r}).exists(); "
            f"assert not Path({str(getattr(self, '_settings_path', Path.home() / '.gemini'))!r}).exists(); "
            "assert set(os.environ) <= {'PATH','PWD','LC_CTYPE'}; "
            "Path('.probe').write_text('ok'); Path('.probe').unlink(); "
            "s=socket.socket(); s.settimeout(1); assert s.connect_ex(('1.1.1.1',443)) != 0; s.close()")
        code, output = self._run_sandbox(["/usr/bin/python3", "-c", probe],
                                         min(deadline or float('inf'), time.monotonic() + 20))
        if code:
            raise RuntimeError(f"MCP tool isolation is unavailable: {output}")

    def _kill_compute(self):
        process = getattr(self, "_compute_process", None)
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def abort(self):
        super().abort()
        with self._process_lock:
            self._kill_compute()
