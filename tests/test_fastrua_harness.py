"""Native Fast-RUA without model weights, Isaac or a GPU."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import shutil
import subprocess
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from scripts.serve_harness import build_parser
from src.agent.client import model_backend
from src.agent.errors import PolicyValidationError
from src.agent.fastrua import FastRuaClient, RUA, smoke_test, validate_fastrua_config
from src.agent.sam3 import FastRuaSAM3Service
from src.agent.vlm import ROOT, VLMService

CONFIG = ROOT / "config/harness/fastrua.yaml"
pytestmark = pytest.mark.skipif(not (RUA / "src/rua_harness").is_dir(), reason="Initialize third_party/Fast-RUA")


def options(*argv):
    return validate_fastrua_config(yaml.safe_load(CONFIG.read_text()), build_parser().parse_args(argv))


def test_native_model_and_launch(tmp_path, monkeypatch):
    assert model_backend("fastrua") == "fastrua"
    config = options()
    monkeypatch.setenv("VLLM_BIN", "/bin/true")
    command = VLMService("fastrua", config.vlm, tmp_path / "vlm.log").command()
    assert command[2] == "Haodong082399/Fast-RUA-27B-RL"
    assert command[command.index("--tool-call-parser") + 1] == "qwen3_xml"
    assert command[command.index("--tensor-parallel-size") + 1] == "4"
    assert json.loads(command[command.index("--default-chat-template-kwargs") + 1]) == {"enable_thinking": False}
    assert "--speculative-config" not in command
    service = FastRuaSAM3Service(config.sam3, root=ROOT, log_path=tmp_path / "sam.log")
    assert service.url == "http://127.0.0.1:9200"
    with pytest.raises(FileNotFoundError):
        FastRuaSAM3Service(config.sam3, root=tmp_path, log_path=tmp_path / "sam.log").start()
    cmd = ["bash", "scripts/main_harness_robolab.sh", "--config", str(CONFIG), "--gpus", "0,1", "--dry-run"]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=True)
    assert result.stdout.count("-m src.agent.vlm") == 1
    assert result.stdout.count("--shared-vlm") == 2
    assert "--sam3-port 9200" in result.stdout and "--sam3-port 9201" in result.stdout
    assert "--request-timeout 3780" in result.stdout
    assert subprocess.run(cmd + ["--async-inference"], cwd=ROOT, capture_output=True).returncode != 0


@pytest.mark.parametrize("args", [["--enable-vla"], ["--plan"], ["--include-eef-frame"], ["--action-format", "pear_delta"],
                                  ["--sam3-port", "9100"], ["--port", "9200"], ["--timeout", "0"]])
def test_reject_conflicts(args):
    with pytest.raises(ValueError):
        options(*args)


@pytest.mark.parametrize("override", [dict(depth=False), dict(include_camera_pose=False), dict(views="triple"),
                                      dict(sam3=dict(enabled=False)), dict(max_turns=0), dict(reasoning_effort="xhigh")])
def test_validate_config(override):
    with pytest.raises(ValueError):
        validate_fastrua_config({**yaml.safe_load(CONFIG.read_text()), **override}, build_parser().parse_args([]))


class LocalHTTP(BaseHTTPRequestHandler):
    def respond(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assert self.path == "/health"
        self.respond({"ok": True})

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        index = len(self.server.requests)
        self.server.requests.append(request)
        self.server.entered.set()
        self.server.release.wait(10)
        code = self.server.cells[index]
        calls = [dict(id=f"call_{index}", type="function",
                      function=dict(name="python", arguments=json.dumps(dict(code=code))))]
        msg = dict(role="assistant", tool_calls=calls, content="")
        self.respond(dict(choices=[dict(message=msg, finish_reason=self.server.finish_reason)],
                          usage=dict(prompt_tokens=12, completion_tokens=3, total_tokens=15)))

    def log_message(self, *_):
        pass


@pytest.fixture
def native(tmp_path):
    if not shutil.which("bwrap") or not (ROOT / "third_party/RoboLab/.venv/bin/python").is_file():
        pytest.skip("Requires bubblewrap and the RoboLab Python environment")
    with ThreadingHTTPServer(("127.0.0.1", 0), LocalHTTP) as server:
        server.requests, server.cells = [], []
        server.finish_reason = "tool_calls"
        server.entered, server.release = Event(), Event()
        server.release.set()
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        config = options()
        config = replace(config, vlm=replace(config.vlm, port=server.server_port), max_turns=2)
        client = FastRuaClient(config, tmp_path / "native.jsonl", f"http://127.0.0.1:{server.server_port}")
        try:
            yield server, client
        finally:
            server.release.set()
            client.close()
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("benchmark,cameras", [("libero", 2), ("libero_pro", 2), ("robodojo", 3)])
def test_simulator_sessions(native, benchmark, cameras):
    server, template = native
    config = replace(template.config, benchmark=benchmark, max_turns=1)
    client = FastRuaClient(config, template.log_path, template.sam_url)
    server.cells = ["print(42)"]
    try:
        assert smoke_test(client)["cells"] == 1
        first = server.requests[0]["messages"][1]
        assert sum(part["type"] == "image_url" for part in first["content"]) == cameras
    finally:
        client.close()


def test_conversation_and_persistent_kernel(native):
    server, client = native
    server.cells = ["x = 42; print(robot.state()); robot.look()", "print(x); print(robot.wait(1))"]
    summary = smoke_test(client)
    assert summary["cells"] == 2 and not summary["benchmark_result"]
    first, second = server.requests
    assert first["model"] == "fastrua" and first["stream"] is False
    assert first["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in first and first["max_tokens"] == 8192
    assert [t["function"]["name"] for t in first["tools"]] == ["python"]
    assert sum(p["type"] == "image_url" for p in first["messages"][1]["content"]) == 2
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool", "user"]
    folder = client.log_path.with_suffix("") / "episode-0001"
    cells = [json.loads(line) for line in next(folder.glob("*/cells.jsonl")).read_text().splitlines()]
    assert cells[-1]["output"].strip() == "42"
    assert "Motion disabled" in cells[-1]["error"]
    stats = json.loads(client.stats_path.read_text())
    assert stats["decision_count"] == 2 and stats["tokens"]["total_tokens"] == 30
    assert stats["executed_control_steps"] == 0 and stats["control_steps_complete"]
    assert client.process is client.channel is None


def test_cancel_blocked_gateway(native):
    server, client = native
    server.release.clear()
    server.cells = ["print(1)"]
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(smoke_test, client)
        assert server.entered.wait(25)
        client.disconnect()
        with pytest.raises(client.wire.WireError):
            future.result(timeout=8)
    assert client.process is client.channel is None
    assert json.loads(client.stats_path.read_text())["status"] == "interrupted"


def test_stale_result_cannot_replay_motion(native):
    _, client = native
    with pytest.raises(PolicyValidationError):
        client.infer(dict(type="result", episode_id="stale", seq=1, control_step=1))


def test_truncated_response_is_never_executed(native):
    server, client = native
    server.cells = ["robot.wait(1)"] * 2
    server.finish_reason = "length"
    with pytest.raises(RuntimeError, match="no Python tool call"):
        smoke_test(client)
    assert not (client.result_dir / "cells.jsonl").exists() or not (client.result_dir / "cells.jsonl").stat().st_size


def test_invalid_python_fails_smoke(native):
    server, client = native
    server.cells = ["unknown_variable"] * 2
    with pytest.raises(RuntimeError, match="no successful Python cell"):
        smoke_test(client)


def test_live_camera_pose_and_wrist_rotation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(RUA / "src"))
    monkeypatch.syspath_prepend(str(RUA.parent / "src"))
    from fast_rua.envs.robolab.controller import MotionController
    from rua_harness.benches.robolab.backend import Backend
    from rua_harness.vision.cameras import Camera

    backend = Backend(tmp_path)
    data = SimpleNamespace(root_pos_w=np.zeros((1, 3)), root_quat_w=np.array([[1, 0, 0, 0]]))
    backend.env = SimpleNamespace(scene=SimpleNamespace(env_origins=np.zeros((1, 3))))
    rgb = np.zeros((1, 360, 640, 3), np.uint8)
    rgb[0, 30, 80] = (10, 20, 30)
    depth = np.ones((1, 360, 640, 1), np.float32)
    depth[0, 30, 80, 0] = .5
    k = np.array([[[250., 0., 310.], [0., 245., 176.], [0., 0., 1.]]])
    pose = np.array([[.1, .2, .3, 1., 0., 0., 0.]])
    obs = {name + suffix: item for name in backend.cameras.values()
           for suffix, item in [("", rgb), ("_K", k), ("_depth", depth), ("_robot_pose", pose)]}
    backend.size = 640
    backend.controller = SimpleNamespace(robot=SimpleNamespace(data=data), observation=dict(image_obs=obs),
                                         quat_to_matrix=MotionController.quat_to_matrix)
    result = backend.observe()["obs"]
    for name, xy in [("over_shoulder", (80, 30)), ("wrist", (559, 329))]:
        x, y = xy
        assert result["images"][name][y, x].tolist() == [10, 20, 30]
        assert result["depth"][name][y, x] == .5
        camera = Camera(name, **result["cameras"][name])
        point = np.array([.1 + .5 * (80 - 310) / 250, .2 + .5 * (30 - 176) / 245, .8])
        np.testing.assert_allclose(camera.pixel(point), xy)
    pose[0, 0] += .1
    assert backend.observe()["obs"]["cameras"]["wrist"]["pose"][0, 3] == .2


def test_x5_motion_reaches_simulator_and_finalizes(native):
    from src.evaluation.sim.dojo import X5
    from src.evaluation.sim.episode import Connection

    server, template = native
    client = FastRuaClient(replace(template.config, benchmark="robodojo", max_turns=1),
                           template.log_path, template.sam_url)
    server.cells = ["robot.wait(1)"]
    seen = []

    class Env:
        step_lim = 1
        take_action_cnt = [0]
        end_flag = [False]
        success = [True]
        unstable_envs = set()

        def get_obs(self):
            rgb = np.full((100, 160, 3), 120, np.uint8)
            vision = {k: dict(color=rgb) for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")}
            return dict(state={}, instruction="Hold position", vision=vision)

        def take_action(self, action):
            seen.append(action)
            self.take_action_cnt[0] += 1
            self.end_flag[0] = True

    job = dict(id="x5", task="stack_blocks", seed=0, index=0)
    conn = Connection.__new__(Connection)
    conn.meta = client.metadata
    conn.call = lambda **request: client.infer(request)
    sim = X5(Env(), conn.meta, job, False)
    try:
        assert not sim.success
        assert conn.drive(sim, job)["decisions"] == 1
        assert sim.success
        assert len(seen) == 1 and set(seen[0]) == {
            "left_arm_joint_state", "right_arm_joint_state", "left_ee_joint_state", "right_ee_joint_state"}
    finally:
        client.close()
