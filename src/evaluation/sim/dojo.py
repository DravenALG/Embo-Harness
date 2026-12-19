"""RoboDojo one-slot policy adapter. The fork owns resets, dynamics and scoring."""

import argparse
import ctypes
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .episode import optical_pose, quaternion, rotation, save

SIDES = ("left", "right")
CAMERAS = ("head", "left_wrist", "right_wrist")
# Same shared robot frame and finger-pad center as the PEAR X5 controller.
AXES = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
ORIGIN = np.array([0., -0.45, 0.765])
GRIPPER = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
OFFSET = np.array([0.155, 0., 0.])


def arm_state(raw, side):
    pose = np.asarray(raw[side + "_ee_pose"])
    wrist = rotation(pose[3:])
    return dict(position=AXES @ (pose[:3] + wrist @ OFFSET - ORIGIN), quaternion=quaternion(AXES @ wrist @ GRIPPER),
                joint_positions=np.asarray(raw[side + "_arm_joint_state"]),
                gripper=float(np.clip(1 - raw[side + "_ee_joint_state"][0], 0, 1)))


def action(frame):
    commands = {}
    for side, row in zip(SIDES, np.split(frame, 2)):
        if len(row) == 7:
            commands[side + "_arm_joint_state"] = row[:6]
        else:
            wrist = AXES.T @ rotation(row[3:7]) @ GRIPPER.T
            xyz = AXES.T @ row[:3] + ORIGIN - wrist @ OFFSET
            commands[side + "_ee_pose"] = np.r_[xyz, quaternion(wrist)]
        commands[side + "_ee_joint_state"] = np.array([1.0 - row[-1]])
    return commands


class X5:
    dt = 1 / 25

    def __init__(self, env, meta, job, smoke):
        self.env, self.meta, self.job = env, meta, job
        self.limit = 4 if smoke else int(env.step_lim)
        self.raw = env.get_obs()
        instruction = self.raw["instruction"]
        self.instruction = str(instruction[0] if isinstance(instruction, (list, tuple)) else instruction)
        if meta["backend"] == "pear":
            from pear.envs.robodojo.controller import MotionController
            self.controller = MotionController(env, self.raw)

    @property
    def steps(self):
        return int(self.env.take_action_cnt[0])

    @property
    def over(self):
        return bool(self.env.end_flag[0]) or self.steps >= self.limit

    @property
    def success(self):
        # The fork initializes success to True before any rewards have been computed.
        return bool(self.env.end_flag[0] and self.env.success[0] and 0 not in self.env.unstable_envs)

    def observe(self):
        if self.raw is None:
            self.raw = self.env.get_obs()
        vision = self.raw["vision"]
        if self.meta["backend"] == "pear":
            return dict(state=self.controller.state(), **{c: vision["cam_" + c]["color"] for c in CAMERAS})
        obs = {s: arm_state(self.raw["state"], s) for s in SIDES}
        for name in CAMERAS[:1] if self.meta["views"] == "single" else CAMERAS:
            view = vision["cam_" + name]
            obs[name + "_image"] = view["color"]
            if self.meta["depth"]:
                obs[name + "_depth"] = view["depth"]
            if self.meta["include_camera_pose"]:
                pose = view["extrinsic_matrix"]
                obs[name + "_pose"] = optical_pose(AXES @ (pose[:3, 3] - ORIGIN), AXES @ pose[:3, :3])
        return obs

    def step(self, frame):
        self.env.take_action(action(frame))
        self.raw = None

    def pear(self, command):
        self.controller.move(command)
        self.raw = None

    def rpc(self, op, args):
        if op == "finalize":
            return {}
        if op == "step":
            self.env.take_action(args["action"])
            self.raw = self.env.get_obs()
        info = dict(task_name=self.job["task"], eval_seed=self.job["seed"], layout=self.job["index"],
                    step=self.steps, step_limit=self.limit, pictures_behind=0)
        return dict(obs=dict(instruction=self.instruction, state=self.raw["state"], vision=self.raw["vision"],
                             additional_info={"rua_harness": info}))


def config(job, meta, count):
    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from task.RoboDojo import task_registry
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    base = Path(ENV_CONFIG_PATH)
    task = job["task"]
    settings = load_yaml(str(base / "arx_x5.yml"))
    settings.update(task_name=task, num_envs=1, device_id=0, eval_batch=False, policy_name="harness",
                    seed=job["seed"], physx_monitor_enabled=True, eval_num=count)
    sections = {k: load_yaml(str(base / k / (settings["config"][k] + ".yml")))
                for k in ("sim", "scene", "camera", "robot")}
    task_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task)
    cfg = OmegaConf.create(dict(**sections, eval_cfg=settings, task_env=load_yaml(task_path),
                                deploy_cfg=dict(policy_name="harness", host="127.0.0.1", port=0)))
    cfg.sim.scene.num_envs = 1
    cfg, _ = process_config(process_randomization(cfg), task_name=task)
    cfg.eval_cfg.observation.vision.update(depth=meta["depth"], intrinsic_matrix=meta["include_camera_pose"],
                                           extrinsic_matrix=meta["include_camera_pose"])
    if meta["depth"]:
        for cam in CAMERAS:
            cfg.camera.annotator["cam_" + cam].distance_to_image_plane_capture = dict(
                type="distance_to_image_plane", device="cpu")
    cfg.camera.default_frequency = cfg.eval_cfg.observation.collect_freq
    cfg.sim.seed = [0]
    return cfg


def headless_vulkan():
    """On headless NVIDIA containers GLX can load but expose no Vulkan functions."""
    manifest = Path("/etc/vulkan/icd.d/nvidia_icd.json")
    if not manifest.is_file() or "VK_ICD_FILENAMES" in os.environ or "VK_DRIVER_FILES" in os.environ:
        return
    config = json.loads(manifest.read_text())
    if config["ICD"]["library_path"] != "libGLX_nvidia.so.0":
        return

    def available(library):
        try:
            resolve = ctypes.CDLL(library).vk_icdGetInstanceProcAddr
            resolve.restype = ctypes.c_void_p
            return bool(resolve(None, b"vkCreateInstance"))
        except (AttributeError, OSError):
            return False

    if not available("libGLX_nvidia.so.0") and available("libEGL_nvidia.so.0"):
        config["ICD"]["library_path"] = "libEGL_nvidia.so.0"
        local = Path.cwd() / "nvidia_icd.json"
        local.write_text(json.dumps(config))
        os.environ["VK_ICD_FILENAMES"] = str(local)


def launch(checkout):
    headless_vulkan()
    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    from src.eval_client.physx_warning_monitor import get_monitor

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(["--headless", "--enable_cameras", "--device", "cuda:0"])
    # Isaac Sim 5.1 pip includes importer 2.4.30. Avoid Kit's remote registry
    # when using that wheel, keeping the pinned IsaacLab checkout unchanged.
    import isaacsim
    lab = checkout / "third_party/IsaacLab"
    importer = Path(isaacsim.__file__).parent / "exts/isaacsim.asset.importer.urdf/config/extension.toml"
    if importer.exists() and "2.4.30" in importer.read_text():
        experience = Path.cwd() / "isaaclab.python.kit"
        kit = (lab / "apps/isaaclab.python.kit").read_text()
        experience.write_text(kit.replace('version = "2.4.31"', 'version = "2.4.30"')
                              .replace('$' + '{app}/../source', str(lab / "source")))
        args.experience = str(experience)
    args.kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
    get_monitor().start(enabled=True)
    add_zero_delay_kit_args(args)
    return AppLauncher(args).app


def run(plan, conn):
    app = launch(Path(plan["checkout"]))
    from src.eval_client import eval_env

    # The harness already owns the persistent WebSocket. The native reset callback
    # is represented by the next unique episode_id on that connection.
    eval_env.WsModelClient = lambda **kw: SimpleNamespace(call=lambda **kw: None)
    jobs = plan["jobs"]
    env = eval_env.create_eval_env(config(jobs[0], conn.meta, len(jobs)), app)
    try:
        for job in jobs:
            env.reset(seed=[job["index"]])
            if 0 in env.unstable_envs:
                raise RuntimeError(f"Unstable RoboDojo layout {job['id']}")
            sim = X5(env, conn.meta, job, plan["smoke"])
            result = {}
            env.eval_one_episode = lambda: result.update(conn.drive(sim, job))
            env.run_eval()
            if 0 in env.unstable_envs or not result:
                raise RuntimeError(f"No stable episode for {job['id']}")
            detail = list(env.eval_result["details"].values())[-1]
            if detail["layout_id"] != job["index"]:
                raise RuntimeError("Unexpected layout in RoboDojo verdict")
            save(job, sim, result, plan["directory"], score=detail["score"])
    finally:
        env.close()
        app.close()
