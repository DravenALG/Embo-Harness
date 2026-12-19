"""Fast-RUA's native episode host. Runs under the RoboLab Python, without Isaac."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import socket
import sys
import time

# This entry point uses Python -I, so explicitly import only the vendored runtime.
# ruff: noqa: E402
RUA = Path(__file__).resolve().parents[2] / "third_party/Fast-RUA/harness/src"
sys.path.insert(0, str(RUA))

from rua_harness.benches import wire
from rua_harness.benches.robolab.session import RoboLabSession
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.benches.session import SimServer
from rua_harness.runtime.episode import Episode, Settings
from rua_harness.runtime.llm import Gateway
from rua_harness.vision.rgbd import DepthScene
from rua_harness.vision.sam3_client import Sam3Client


def worker_prefix(workspace):
    """Only the cell workspace is writable. L40S hosts do not provide Landlock."""
    args = ["bwrap", "--die-with-parent", "--unshare-user", "--unshare-net", "--unshare-pid",
            "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL", "--dev", "/dev"]
    for path in dict.fromkeys(("/usr", "/lib", "/lib64", "/etc/ld.so.cache",
                               sys.base_prefix, sys.prefix, str(RUA / "rua_harness"))):
        if Path(path).exists():
            args.extend(["--ro-bind", path, path])
    return [*args, "--bind", str(workspace), str(workspace), "--chdir", str(workspace)]


class HarnessSession(RoboLabSession):
    # The simulator is owned by RoboLab's runner. Use a connected descriptor
    # instead of starting a second process or opening another listening port.
    sim_socket = "harness"

    def __init__(self, channel, config):
        super().__init__(dict(task_name=config["task"], eval_seed=config["seed"], height_seed=None,
                              wrist_rotate_180=True), python=sys.executable, size=640)
        self.channel = channel
        self.sam_timeout = config["sam_timeout"]

    def start_server(self, log_path):
        self.server = SimServer(self.server_module, sys.executable)
        self.server.sock = self.channel.dup()

    def _scene(self, settings):
        # Perception is required. Do not silently continue if SAM3 fails to load.
        client = Sam3Client(settings.sam3_url, timeout_s=self.sam_timeout)
        return DepthScene(settings.sam3_url, cams=list(self.cams), check_cam=self.check_cam,
                          log=self.rec.event, client=client)


class PandaSession(LiberoSession):
    start_server = HarnessSession.start_server
    _scene = HarnessSession._scene

    def __init__(self, channel, config):
        super().__init__(dict(task_name=config["task"], eval_seed=config["seed"]), python=sys.executable)
        self.channel = channel
        self.sam_timeout = config["sam_timeout"]

    def conclude(self, timeout_s):
        self.call("finalize")
        return super().conclude(timeout_s)


class DojoBridge:
    """Translate the native synchronous X5 action/observation interface into simulator RPCs."""

    def __init__(self, channel):
        self.channel = channel
        self.seconds = 0.
        self.verdict = None
        self.current = None

    def request(self, op, **kwargs):
        started = time.monotonic()
        wire.send(self.channel, dict(op=op, args=kwargs))
        reply = wire.recv(self.channel)
        self.seconds += time.monotonic() - started
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        status = reply["status"]
        if status["over"] or op == "finalize":
            self.verdict = dict(success=status["success"], step=status["step"], step_limit=status["horizon"])
        if "obs" in reply:
            self.current = status["step"], reply["obs"]
        return self.current

    def latest(self):
        return self.current or self.request("open")

    @property
    def over(self):
        return self.verdict is not None

    def act(self, action):
        if self.over:
            from rua_harness.motion.driver import EpisodeOver
            raise EpisodeOver("Episode ended")
        return self.request("step", action=action)

    def timing(self):
        return dict(simulator_wait_s=self.seconds)


def make_session(channel, config):
    if config["benchmark"] == "robolab":
        return HarnessSession(channel, config)
    if config["benchmark"] != "robodojo":
        return PandaSession(channel, config)

    from rua_harness.xpl.session import RoboDojoSession
    from rua_harness.vision.scene import Scene

    class DojoSession(RoboDojoSession):
        def conclude(self, timeout_s):
            self.bridge.request("finalize")
            return self.bridge.verdict

        def _scene(self, settings):
            client = Sam3Client(settings.sam3_url, timeout_s=config["sam_timeout"])
            return Scene(settings.sam3_url, log=self.rec.event, client=client)

    return DojoSession(DojoBridge(channel), dict(task_name=config["task"], eval_seed=config["seed"],
                                                layout=config["layout"]))


class LocalGateway(Gateway):
    def __init__(self, *args, channel, **kwargs):
        super().__init__(*args, **kwargs)
        self.channel = channel

    def body(self, messages, tools):
        return dict(super().body(messages, tools), stream=False, temperature=1.0, top_p=0.95,
                    chat_template_kwargs={"enable_thinking": False})

    def _post(self, payload, timeout_s):
        status, data, problem = super()._post(payload, timeout_s)
        if status == 200 and isinstance(data, dict) and data.get("choices"):
            choice = data["choices"][0]
            message = choice.get("message") or {}
            wire.send(self.channel, dict(event="decision", text=message.get("content"),
                                         tools=message.get("tool_calls") or [], usage=data.get("usage"),
                                         finish_reason=choice.get("finish_reason")))
            if choice.get("finish_reason") == "length":
                # Keep the reply in the log, but never execute incomplete tool arguments.
                message.pop("tool_calls", None)
        return status, data, problem


def main(channel):
    config = wire.recv(channel)
    settings = Settings(api_base=config["base_url"], api_key_file="", model="fastrua", depth=True,
                        reasoning_effort="", stream=False, sam3_url=config["sam_url"],
                        max_turns=config["max_turns"], budget_s=config["budget_s"],
                        request_timeout_s=config["timeout"], images_max=20, images_low=14)
    session = make_session(channel, config)
    episode = Episode(session, settings, Path(config["log_dir"]))
    episode.gateway_class = partial(LocalGateway, channel=channel)
    episode.worker_prefix = worker_prefix(episode.rec.workspace)
    episode.run()
    result = json.loads((episode.rec.dir / "result.json").read_text())
    wire.send(channel, dict(event="finished", directory=str(episode.rec.dir), end=result["end"],
                            valid=result.get("infrastructure_valid", result["step"] is not None), errors=result["errors"],
                            cells=result["cells"], turns=result["turns"], step=result["step"]))


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        main(channel)
