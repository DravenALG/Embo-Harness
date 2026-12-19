"""Single-arm LIBERO and LIBERO-Pro via the same LIBERO-PRO checkout."""

import os
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .episode import optical_pose, quaternion, rotation, save, write_json

CAMERAS = {"exterior": "agentview", "wrist": "robot0_eye_in_hand"}


def configure(checkout, pro_data=None):
    root = Path(checkout) / "libero/libero"
    tasks = Path(pro_data) if pro_data else root
    directory = Path.cwd() / "libero_config"
    write_json(directory / "config.yaml", {k: str(p) for k, p in dict(
        benchmark_root=root, assets=root / "assets", bddl_files=tasks / "bddl_files",
        init_states=tasks / "init_files", datasets=root.parent).items()})
    os.environ["LIBERO_CONFIG_PATH"] = str(directory)
    return tasks


class Panda:
    dt = 0.05

    def __init__(self, scene, meta, job, state, smoke, instruction):
        self.scene, self.meta = scene, meta
        self.limit = 4 if smoke else job["limit"]
        self.steps, self.success = 0, False
        self.joint = meta["action_format"].startswith("joint_")
        self.instruction = instruction.strip()
        scene.seed(job["seed"] if meta["backend"] == "fastrua" else 7)
        scene.reset()
        scene.set_init_state(state)
        for _ in range(10):
            self.raw = scene.step(np.r_[np.zeros(self.dof), -1.])[0]
        sim = scene.sim
        base = sim.model.body_name2id("robot0_base")
        self.origin = sim.data.body_xpos[base].copy()
        self.axes = sim.data.body_xmat[base].reshape(3, 3).copy()
        if meta["backend"] == "pear":
            from importlib import import_module
            self.controller = import_module(f"pear.envs.{meta['benchmark']}.controller").MotionController
            self.instruction = re.sub(r"\b(left|right)\b", lambda m: "left" if m[0] == "right" else "right",
                                      self.instruction)
        if meta["backend"] == "fastrua":
            from .fast_libero import FastPanda
            self.fast = FastPanda(self)

    @property
    def dof(self):
        return 7 if self.joint else 6

    @property
    def over(self):
        return self.success or self.steps >= self.limit

    def observe(self):
        raw = self.raw
        if self.meta["backend"] == "pear":
            return dict(state=self.controller.state(self.scene, raw), agentview=raw["agentview_image"][::-1, ::-1],
                        wrist=raw["robot0_eye_in_hand_image"][::-1, ::-1])
        hand = Rotation.from_quat(raw["robot0_eef_quat"]).as_matrix()
        q = raw["robot0_gripper_qpos"]
        obs = dict(position=self.axes.T @ (raw["robot0_eef_pos"] - self.origin),
                   quaternion=quaternion(self.axes.T @ hand), joint_positions=raw["robot0_joint_pos"],
                   gripper=float(np.clip(1 - (q[0] - q[1]) / 0.08, 0, 1)))
        sim = self.scene.sim
        for name, camera in CAMERAS.items():
            if name == "wrist" and self.meta["views"] == "single":
                continue
            obs[name + "_image"] = raw[camera + "_image"][::-1]
            if self.meta["include_camera_pose"]:
                index = sim.model.camera_name2id(camera)
                obs[name + "_pose"] = optical_pose(self.axes.T @ (sim.data.cam_xpos[index] - self.origin),
                                                   self.axes.T @ sim.data.cam_xmat[index].reshape(3, 3))
            if self.meta["depth"]:
                from robosuite.utils.camera_utils import get_real_depth_map
                obs[name + "_depth"] = get_real_depth_map(sim, raw[camera + "_depth"][::-1, :, 0])
        return obs

    def step(self, frame):
        ctrl = self.scene.robots[0].controller
        if self.joint:
            error = frame[:7] - self.raw["robot0_joint_pos"]
        else:
            delta = self.axes @ frame[:3] + self.origin - self.raw["robot0_eef_pos"]
            actual = Rotation.from_quat(self.raw["robot0_eef_quat"])
            rot = Rotation.from_matrix(self.axes @ rotation(frame[3:7])) * actual.inv()
            error = np.r_[delta, rot.as_rotvec()]
        command = np.clip(error / ctrl.output_max, -1, 1)
        self.raw = self.scene.step(np.r_[command, 2 * frame[-1] - 1])[0]
        self.steps += 1
        self.success = bool(self.scene.check_success())

    def pear(self, action):
        controller = self.controller(self.scene, self.raw, action)
        self.raw, actions, _, _, _ = controller.move(self.limit - self.steps)
        self.steps += len(actions)
        self.success = bool(self.scene.check_success())

    def rpc(self, op, args):
        reply = self.fast.handle(op, args)
        self.steps, self.success = self.fast.sim.steps, bool(self.fast.sim.success)
        return reply


def run(plan, conn):
    import torch
    tasks = configure(plan["checkout"], plan["pro_data"])
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs import OffScreenRenderEnv

    job = plan["jobs"][0]
    suite = get_benchmark(job["suite"])()
    task = suite.get_task(job["task_id"])
    path = tasks / "init_files" / task.problem_folder / task.init_states_file
    states = torch.load(path, map_location="cpu", weights_only=False)
    meta = conn.meta
    size = 512 if meta["backend"] in ("pear", "fastrua") else meta["image_size"]
    ctrl = "JOINT_POSITION" if meta["action_format"].startswith("joint_") else "OSC_POSE"
    scene = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(job["task_id"]),
                               camera_heights=size, camera_widths=size, controller=ctrl, hard_reset=False,
                               camera_depths=meta["depth"], control_freq=20)
    try:
        # These two Pro variants keep the original filenames while changing the goal text.
        changed = job["suite"].endswith(("_lan", "_task"))
        instruction = scene.language_instruction if changed else task.language
        for job in plan["jobs"]:
            sim = Panda(scene, meta, job, states[job["index"]], plan["smoke"], instruction)
            result = conn.drive(sim, job)
            save(job, sim, result, plan["directory"])
    finally:
        scene.close()
