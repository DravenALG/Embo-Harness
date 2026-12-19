"""One policy connection per simulator. Importable without model dependencies."""

import inspect
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from websockets.sync.client import connect

from .wire import Packer, unpackb


def quaternion(matrix):
    return np.roll(Rotation.from_matrix(matrix).as_quat(), 1)


def rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1)).as_matrix()


def optical_pose(position, camera_to_base):
    return np.r_[position, quaternion(camera_to_base @ np.diag([1, -1, -1]))]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class PolicyFailure(Exception):
    """A terminal model error counts as a failed episode."""


class Connection:
    def __init__(self, port, benchmark):
        options = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
        self.socket = connect(f"ws://127.0.0.1:{port}", max_size=None, compression=None, **options)
        self.packer = Packer()
        self.meta = unpackb(self.socket.recv())
        if self.meta.get("benchmark") != benchmark:
            self.close()
            raise ValueError(f"Expected {benchmark} policy, received {self.meta}")

    def close(self):
        self.socket.close()

    def call(self, **request):
        self.socket.send(self.packer.pack(request))
        raw = self.socket.recv()
        if isinstance(raw, str):
            raise RuntimeError(raw)
        response = unpackb(raw)
        if "error" in response:
            if response["error"]["kind"] == "policy_execution":
                raise PolicyFailure(response["error"]["message"])
            raise RuntimeError(response["error"])
        return response

    def drive(self, sim, job):
        common = dict(episode_id=job["id"], instruction=sim.instruction, max_steps=sim.limit, control_dt=sim.dt)
        decisions = 0
        try:
            if self.meta["backend"] == "fastrua":
                return self.fast(sim, common, job)
            while not sim.over:
                before = sim.steps
                message = self.call(**common, env_id=0, type="infer", control_step=before,
                                    decision_step=decisions, observation=sim.observe())
                decisions += 1
                if self.meta["backend"] == "pear":
                    sim.pear(message["pear_action"])
                else:
                    for frame in message["actions"]:
                        sim.step(frame)
                        if sim.over:
                            break
                if not before < sim.steps <= sim.limit:
                    raise RuntimeError("Simulator made no progress or exceeded the episode budget")
            reason = "time_limit" if sim.steps == sim.limit and not sim.success else "native_terminal"
            self.call(**common, env_id=0, type="end_episode", reason=reason, decision_step=decisions,
                      control_step=sim.steps, observation=sim.observe())
            return dict(decisions=decisions, reason=reason)
        except PolicyFailure as error:
            return dict(decisions=decisions, reason="policy_error", error=str(error))

    def fast(self, sim, common, job):
        response = self.call(**common, type="begin_episode", seq=0, control_step=0, task=job["task"],
                             seed=job["seed"], layout=job["index"])
        while response["type"] == "call":
            op = response["op"]
            reply = sim.rpc(op, response["args"])
            reply.setdefault("ok", True)
            reply["status"] = dict(step=sim.steps, horizon=sim.limit, over=sim.over, success=sim.success,
                                   infrastructure_valid=True)
            response = self.call(type="result", episode_id=job["id"], seq=response["seq"], control_step=sim.steps,
                                 op=op, reply=reply)
        if response["type"] != "finished":
            raise RuntimeError(response)
        self.call(type="end_episode", episode_id=job["id"], seq=response["seq"], control_step=sim.steps,
                  reason=response["end"])
        return dict(decisions=response["turns"], reason=response["end"])


def save(job, sim, result, directory, *, score=None):
    success = sim.success and "error" not in result
    write_json(Path(directory) / "episodes" / (job["id"] + ".json"),
               dict(**job, **result, steps=sim.steps, instruction=sim.instruction, success=success,
                    score=float(success) if score is None else float(score)))
