"""Bind Fast-RUA's Panda controller to the already-reset robosuite 1.4 scene."""

from types import SimpleNamespace

import numpy as np
from rua_harness.benches import arm
from rua_harness.benches.armserver import Refused
from rua_harness.benches.libero import control, protocol, sim
from rua_harness.benches.libero.server import Server


class Scene(sim.LiberoSim):
    def __init__(self, panda):
        self.env = panda.scene
        self.horizon = panda.limit
        self.size = protocol.IMAGE_SIZE
        self.steps = 0
        self.success = self.drawn = False
        self.embodiment = "panda"
        self.calibrated_cameras = None
        self.timings = dict(physics_s=0., observation_s=0.)
        self.model = m = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.to_start = np.linalg.inv(self.body_world(sim.BASE_BODY))
        robot = self.env.robots[0]
        self.site_id = m.site(robot.controller.eef_name).id
        self.link0_id = m.body(sim.ARM_BASE_BODY).id
        self.shoulder_id = m.body(sim.SHOULDER_BODY).id
        fingers = [m.joint(name).id for name in robot.gripper.joints]
        self.finger_qpos = m.jnt_qposadr[fingers]
        self.finger_dof = m.jnt_dofadr[fingers]
        self.cam_ids = {cam: m.camera(name).id for cam, name in protocol.CAMERAS.items()}
        self.robot_geoms = np.array([i for i in range(m.ngeom)
                                     if m.body(int(m.geom_bodyid[i])).name.startswith(sim.ROBOT_PREFIXES)])
        self.arm_qpos, self.arm_dof, self.arm_limits = arm.arm_joints(m)


class Robot(control.Robot):
    def __init__(self, scene):
        robot = scene.rs.robots[0]
        # robosuite 1.4's OSC uses world-frame deltas, without a composite controller.
        osc = SimpleNamespace(input_type="delta", origin_ori=np.eye(3), **{
            name: getattr(robot.controller, name)
            for name in ("name", "input_max", "input_min", "output_max", "output_min", "kp", "kd")})
        arm.Arm.__init__(self, scene, osc, robot.gripper)


class FastPanda(Server):
    def __init__(self, panda):
        super().__init__()
        self.sim = Scene(panda)
        self.robot = Robot(self.sim)
        self.start_tcp = self.sim.tcp()
        self.home_joints = self.sim.arm_joints()
        self.facts = dict(instruction=panda.instruction, robot="Panda", environment=panda.meta["benchmark"],
                          embodiment="panda", horizon=panda.limit, step_s=panda.dt)

    def handle(self, op, args):
        if op == "open":
            return dict(facts=dict(self.facts, init_state=args["seed"]), start=self.sim.proprio(),
                        level=self.robot.level())
        if op == "finalize":
            return {}
        try:
            return super().handle(op, args)
        except Refused as exc:
            return dict(ok=False, kind="refused", error=str(exc))
