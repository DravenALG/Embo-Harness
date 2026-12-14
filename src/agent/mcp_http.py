"""Episode-local HTTP transport for robot MCP tools and a streaming CLI peer."""

from concurrent.futures import Future, TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Empty, Queue
import secrets
from threading import Event, Thread
import time

from src.agent.errors import PolicyProtocolError


class RobotMCPHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # The private URL is a capability. Robot events are logged by the client.

    def do_GET(self):
        self.send_error(405)  # No unsolicited server events.

    def do_POST(self):
        if self.path != self.server.path:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4 * 1024 * 1024:
                raise ValueError("invalid request length")
            message = json.loads(self.rfile.read(length))
            if not isinstance(message, dict) or not isinstance(message.get("method"), str):
                raise ValueError("invalid MCP request")
        except (ValueError, UnicodeError):
            self.send_error(400)
            return
        if "id" not in message:
            if message["method"] == "notifications/cancelled":
                self.server.inbox.put(("cancel", message["params"]["requestId"]))
            self.send_response(202)
            self.end_headers()
            return
        reply = Future()
        self.server.inbox.put(("mcp", (message, reply)))
        while not self.server.stopping.is_set():
            try:
                result = reply.result(timeout=0.2)
            except FutureTimeout:
                continue
            body = json.dumps({"jsonrpc": "2.0", "id": message["id"], **result}, allow_nan=False).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                self.server.inbox.put(("error", "Model CLI disconnected during an MCP reply"))
            return


class RobotHTTPTransport:
    """Multiplex CLI messages and deferred MCP replies on the episode thread."""

    def _configure_environment(self):
        super()._configure_environment()
        self._server = None
        self._reader = None

    def _start_robot_server(self, handler=RobotMCPHandler):
        self._inbox = Queue()
        self._mcp_replies = {}
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.path = "/" + secrets.token_urlsafe(32)
        server.stopping = Event()
        server.inbox = self._inbox
        self._server = server
        self._server_thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        self._server_thread.start()
        return f"http://127.0.0.1:{server.server_port}{server.path}"

    def _receive_wire(self, deadline):
        deadline = min(deadline, time.monotonic() + self.codex_stream_idle_timeout)
        while True:
            self._check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for model CLI")
            try:
                source, event = self._inbox.get(timeout=min(remaining, 0.2))
            except Empty:
                continue
            self._dispatch(source, event, deadline)
            return

    def _drain_wire(self, deadline):
        while True:
            try:
                source, event = self._inbox.get_nowait()
            except Empty:
                return
            self._check_cancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out draining model CLI events")
            self._dispatch(source, event, deadline)

    def _dispatch(self, source, event, deadline):
        if source == "error":
            raise PolicyProtocolError(f"{event}; see {self.stderr_path}")
        if source == "cancel":
            if f"robot:{event}" in self._mcp_replies:
                raise PolicyProtocolError("model CLI cancelled a pending robot request")
            return
        if source == "mcp":
            self._mcp_request(*event, deadline)
            return
        self._cli_event(event)

    def _mcp_request(self, message, reply, deadline):
        method = message["method"]
        if method not in ("initialize", "tools/list", "tools/call", "ping"):
            reply.set_result({"error": {"code": -32601, "message": "Unsupported MCP method"}})
            return
        if method == "tools/call" and self._prompt_id is None:
            raise PolicyProtocolError("Robot tool call outside an active model turn")
        message_id = message["id"]
        if type(message_id) not in (str, int):
            raise PolicyProtocolError("Invalid model CLI MCP request ID")
        request_id = f"robot:{message_id}"
        if request_id in self._mcp_replies:
            raise PolicyProtocolError("Repeated model CLI MCP request ID")
        self._mcp_replies[request_id] = reply
        self._handle_mcp(request_id, message, deadline)

    def _mcp_reply(self, request_id, message_id, result):
        self._mcp_replies.pop(request_id).set_result({"result": result})

    def close(self):
        if self._server is not None:
            self._server.stopping.set()
            self._server.shutdown()
            self._server.server_close()
            self._server_thread.join()
            self._server = None
        super().close()
        if self._reader is not None:
            self._reader.join()
            self._reader = None
