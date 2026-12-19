"""Offline contract tests for both simulator adapters and all policy presets."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from scripts import report_harness_batch, run_harness, serve_harness
from src.agent import bimanual
from src.agent.client import robot_tools
from src.agent.embodiment import SIM_BENCHMARKS, action_dim, camera_names, get_executor, prompt_path
from src.agent.executor import ACTION_FORMATS
from src.agent.pear import PearClient
from src.agent.prompts import load_system_prompt
from src.agent.vlm import VLMConfig
from src.evaluation.robolab_bench.harness_policy import HarnessPolicy
from src.evaluation.sim import dojo
from src.evaluation.sim.episode import Connection, PolicyFailure, write_json
from src.evaluation.sim.plan import groups, jobs, report
from src.evaluation.sim.smoke import Feedback


def options(benchmark, *args):
    return run_harness.parser().parse_args(["--benchmark", benchmark, *args])


def test_mujoco_gpu_selection(tmp_path, monkeypatch):
    vendor = tmp_path / "10_nvidia.json"
    vendor.touch()
    monkeypatch.setattr(run_harness, "NVIDIA_EGL", vendor)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("__EGL_VENDOR_LIBRARY_DIRS", "/conda/mesa")
    monkeypatch.delenv("__EGL_VENDOR_LIBRARY_FILENAMES", raising=False)
    for gpu in ("0", "3"):
        _, env = run_harness.sim_env("libero_pro", gpu)
        assert env["__EGL_VENDOR_LIBRARY_FILENAMES"] == str(vendor)
        assert env["MUJOCO_EGL_DEVICE_ID"] == env["CUDA_VISIBLE_DEVICES"] == gpu
    monkeypatch.setenv("__EGL_VENDOR_LIBRARY_FILENAMES", "/custom.json")
    assert run_harness.sim_env("libero", "0")[1]["__EGL_VENDOR_LIBRARY_FILENAMES"] == "/custom.json"


@pytest.mark.parametrize("benchmark", SIM_BENCHMARKS)
@pytest.mark.parametrize("config", ["robolab", "pear", "fastrua"])
def test_offline_launch(tmp_path, benchmark, config, capsys):
    run_harness.run(options(benchmark, "--config", f"config/harness/{config}.yaml", "--set", "full",
                            "--gpus", "0,1", "--dry-run", "--run-dir", str(tmp_path)), [])
    launch = json.loads(capsys.readouterr().out)
    assert launch["workers"] == 2 and launch["ports"][:2] == [8000, 8001]
    assert launch["ports"].count(9100) == int(config in ("pear", "fastrua"))
    assert (9201 in launch["ports"]) == (config == "fastrua")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("benchmark", SIM_BENCHMARKS)
@pytest.mark.parametrize("model,client_type", [
    ("gpt-6.2-astra", serve_harness.CodexClient),
    ("claude-fable-5-2", serve_harness.ClaudeClient),
    ("gemini-4-neon", serve_harness.GeminiClient),
    ("qwen3.8-27b", serve_harness.QwenClient),
])
def test_generic_backend_contract(benchmark, model, client_type, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(client_type, "_resolve_executable", lambda *args: sys.executable)
    monkeypatch.setattr(serve_harness, "start_vlm", lambda *args: None)
    policies = []
    monkeypatch.setattr(serve_harness.WebsocketPolicyServer, "serve_forever",
                        lambda server: policies.append(server.policy))
    serve_harness.main(["--model", model, "--benchmark", benchmark, "--log-dir", str(tmp_path)])
    policy, = policies
    assert type(policy.backend) is client_type
    assert policy.metadata["benchmark"] == benchmark
    assert policy.metadata["model"] == model
    obs = serve_harness.smoke_request(benchmark=benchmark)["observation"]
    labels = [item["text"] for item in policy.backend._image_content(obs) if item["type"] == "inputText"]
    assert labels == [f"Camera: {name}" for name in camera_names(benchmark, "dual")]
    schema = next(t["inputSchema"] for t in policy.backend.tools if t["name"] == "act")
    expected = {"left", "right"} if benchmark == "robodojo" else {"position", "quaternion", "gripper"}
    assert set(schema["required"]) == expected


@pytest.mark.parametrize("benchmark,count", [("libero", 2000), ("libero_pro", 8000), ("robodojo", 6300)])
def test_official_layouts(benchmark, count):
    selected = list(jobs(options(benchmark, "--set", "full", "--official")))
    assert len(selected) == len({j["id"] for j in selected}) == count
    if benchmark == "robodojo":
        assert {len(group) for group in groups(selected)} == {25, 50}
        assert {j["seed"] for j in selected} == {0, 1, 2}
        assert len({j["task"] for j in selected}) == 54
    else:
        assert {j["index"] for j in selected} == set(range(50))


def test_validation_and_resume(tmp_path, capsys):
    assert len(list(jobs(options("libero", "--suite", "libero_90")))) == 90
    for argv in (("libero", "--seed", "49", "--runs", "2"), ("libero_pro", "--suite", "libero_90"),
                 ("robodojo", "--seed", "3"), ("robodojo", "--task", "missing")):
        with pytest.raises(ValueError):
            list(jobs(options(*argv)))
    for args in (["--enable-vla"], ["--config", "config/harness/real_world.yaml"]):
        with pytest.raises(SystemExit):
            serve_harness.main(["--benchmark", "libero", *args], check_only=True)
    args = options("libero", "--run-dir", str(tmp_path), "--task", "0", "--resume")
    work = list(jobs(args))
    cfg = yaml.safe_load(args.config.read_text())
    manifest = dict(benchmark="libero", smoke=False, config=cfg, model=cfg["model"], jobs=work,
                    policy_flags=["--config", str(args.config.resolve()), "--benchmark", "libero"])
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "episodes" / (work[0]["id"] + ".json"),
               dict(**work[0], error="bad action", success=False, score=0))
    run_harness.run(args, [])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["success_rate"] == 0 and summary["policy_errors"] == 1
    capsys.readouterr()
    assert report_harness_batch.main(["--run-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["suites"]["libero_spatial"]["completed"] == 1
    assert "success_rate" not in report(tmp_path, {**manifest, "smoke": True})
    with pytest.raises(ValueError, match="changed"):
        run_harness.run(args, ["--action-format", "eef_delta"])


def test_missing_fastrua_sandbox_fails_before_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(run_harness, "sim_env", lambda *args: (Path(sys.executable), {}))
    monkeypatch.setattr(run_harness.shutil, "which", lambda *args, **kwargs: None)
    args = options("libero", "--config", "config/harness/fastrua.yaml", "--run-dir", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="bubblewrap"):
        run_harness.run(args, [])
    assert not list(tmp_path.iterdir())


def arm_target(fmt, n):
    fields = {"eef_absolute": dict(position=[.5, 0., .4], quaternion=[1., 0, 0, 0]),
              "eef_delta": dict(delta_position=[.05, 0., 0.], delta_rotation=[0., 0., .1]),
              "joint_absolute": dict(joint_positions=[.1] * n),
              "joint_delta": dict(delta_joint_positions=[.1] * n)}
    return dict(fields.get(fmt, fields["eef_absolute"]), gripper=0)


@pytest.mark.parametrize("benchmark", SIM_BENCHMARKS)
@pytest.mark.parametrize("fmt", ACTION_FORMATS)
@pytest.mark.parametrize("asynchronous", [True, False])
def test_measured_motion(tmp_path, benchmark, fmt, asynchronous):
    dual = benchmark == "robodojo"
    request = serve_harness.smoke_request(benchmark=benchmark, action_format=fmt, depth=True, include_camera_pose=True)
    obs = request["observation"]
    assert all(name in obs for name in camera_names(benchmark, "dual"))
    executor = get_executor(benchmark)
    target = arm_target(fmt, 6 if dual else 7)
    if dual:
        target = dict(left=target, right=dict(target, gripper=1))
    command = executor.validate_fixed_target(target, action_format=fmt, action_chunk_size=3)
    client = Feedback(benchmark)
    client.action_format = fmt
    client.async_inference = asynchronous
    client.last_action_metadata = {}
    client.act = lambda *args, **kwargs: command
    client.commit_action = lambda **kwargs: None
    client.end_episode = lambda *args, **kwargs: "completed"
    policy = HarnessPolicy(client, tmp_path / "log.jsonl", image_size=640,
                           async_inference=asynchronous, async_tail_steps=1)
    try:
        for _ in range(2):
            rows = policy.infer(request)["actions"]
            assert rows.shape[1] == action_dim(benchmark, fmt)
            if dual:
                assert rows[-1, -1] == 1 and rows[-1, rows.shape[1] // 2 - 1] == 0
            request["control_step"] += len(rows)
            request["decision_step"] += 1
        policy.infer(dict(request, type="end_episode", reason="native_terminal"))
    finally:
        policy.close()
    prompt = load_system_prompt(prompt_path(benchmark), benchmark=benchmark, action_format=fmt,
                                enable_sam3=True, include_eef_frame=True)
    assert "Robotiq" not in prompt and "{{" not in prompt
    if dual:
        assert "left" in prompt and "right" in prompt and "panda_joint" not in prompt


@pytest.mark.parametrize("fmt", ACTION_FORMATS[:-1])
def test_dual_chunk(fmt):
    obs = serve_harness.smoke_request(benchmark="robodojo")["observation"]
    target = dict.fromkeys(("left", "right"), arm_target(fmt, 6))
    _, frames = bimanual.prepare_action_chunk(obs, [target] * 2, action_chunk_size=2, action_format=fmt)
    assert frames.shape == (2, 14 if fmt.startswith("joint") else 16)
    if fmt.endswith("delta"):
        assert frames[1, 0] > frames[0, 0]
    opts = dict(benchmark="robodojo", adaptive_action_chunk=True, action_format=fmt)
    schema = robot_tools(**opts)[1]["inputSchema"]
    assert set(schema["required"]) == {"left", "right", "steps"}
    assert "steps" not in schema["properties"]["left"]["properties"]
    targets = bimanual.validate_actions([dict(target, steps=2)], action_format=fmt, remaining_steps=2,
                                        adaptive_action_chunk=True, action_chunk_size=1)
    assert targets[0]["steps"] == 2
    with pytest.raises(ValueError):
        bimanual.validate_target(dict(left=target["left"], steps=2), action_format=fmt)


def test_dual_prefix_and_x5_roundtrip():
    obs = serve_harness.smoke_request(benchmark="robodojo")["observation"]
    left = arm_target("eef_absolute", 6)
    target = dict(left=left, right=dict(left, position=[.6, 0, .4]))
    _, rows = bimanual.prepare_eef_destination_actions(obs, target, control_dt=.1, action_chunk_size=2,
                                                       translation_speed=.5, rotation_speed=1., remaining_steps=4)
    assert rows.shape == (2, 16)
    np.testing.assert_allclose(rows[-1, [0, 8]], [.45, .5])
    state = dojo.arm_state(dojo.action(rows[-1]) | {"left_arm_joint_state": np.zeros(6)}, "left")
    np.testing.assert_allclose(state["position"], rows[-1, :3])
    np.testing.assert_allclose(abs(state["quaternion"][0]), 1.)
    assert state["gripper"] == 0


@pytest.mark.parametrize("benchmark", SIM_BENCHMARKS)
def test_native_pear(tmp_path, benchmark):
    client = PearClient(benchmark=benchmark, vlm_config=VLMConfig())
    action = {part: dict.fromkeys(fields, 0.) for part, fields in client.schema.items()}
    client._generate = lambda: ("\x60\x60\x60json\n" + json.dumps(action) + "\n\x60\x60\x60", "")
    request = serve_harness.smoke_request()
    request.update(observation=dict(state=action, **{c: np.zeros(client.image_shape, np.uint8)
                                                    for c in client.cameras}))
    policy = HarnessPolicy(client, tmp_path / "log.jsonl", image_size=640)
    try:
        assert policy.infer(request)["pear_action"] == action
        assert len(action) == (4 if benchmark == "robodojo" else 2)
        assert len(client.cameras) == (3 if benchmark == "robodojo" else 2)
        assert policy.infer(dict(request, type="end_episode", reason="native_terminal",
                                 decision_step=1, control_step=2))["ended"]
        assert json.loads(policy.stats_path.read_text())["benchmark"] == benchmark
    finally:
        policy.close()


def test_terminal_step_ack_and_policy_failure():
    conn = Connection.__new__(Connection)
    conn.meta = dict(backend="feedback")
    sim = SimpleNamespace(instruction="move", limit=20, dt=.05, steps=0, over=False,
                          success=False, observe=lambda: {})
    calls = []

    def step(_):
        sim.steps += 1
        sim.success = sim.over = sim.steps == 2

    def call(**req):
        calls.append(req)
        return dict(actions=np.zeros((8, 8)))

    sim.step, conn.call = step, call
    assert conn.drive(sim, dict(id="test"))["reason"] == "native_terminal"
    assert calls[-1]["control_step"] == 2 and calls[-1]["type"] == "end_episode"
    sim.over = False
    conn.call = lambda **kwargs: (_ for _ in ()).throw(PolicyFailure("invalid"))
    assert conn.drive(sim, dict(id="test"))["reason"] == "policy_error"
