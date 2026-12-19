"""Deterministic feedback policy for simulator integration tests only."""

import numpy as np


class Feedback:
    backend = model = "feedback"
    reasoning_effort = auth = "none"
    last_response_text = last_usage = events_path = stderr_path = None
    action_format = "eef_destination"
    action_chunk_size = 2
    eef_destination_translation_speed = 0.12
    views = "dual"
    depth = include_camera_pose = True

    def __init__(self, benchmark):
        self.benchmark = benchmark

    def start_episode(self, instruction, **kwargs):
        self.initial = None

    def positions(self, obs):
        arms = [obs["left"], obs["right"]] if self.benchmark == "robodojo" else [obs]
        return np.stack([state["position"] for state in arms])

    def act(self, observation, *, control_step):
        # A distant target is executed only for a short prefix. Replan at the next observation.
        if self.initial is None:
            self.initial = self.positions(observation)
        names = ["head", "left_wrist", "right_wrist"] if self.benchmark == "robodojo" else ["exterior", "wrist"]
        for name in names:
            rgb = observation[name + "_image"]
            depth = observation[name + "_depth"]
            if rgb.shape[:2] != depth.shape or not np.ptp(rgb) or not np.isfinite(depth).any():
                raise ValueError(f"Missing RGB-D rendering in {name}")
            if not np.isfinite(observation[name + "_pose"]).all():
                raise ValueError(f"Invalid camera pose in {name}")

        def target(state):
            return dict(position=(state["position"] + [0.03, 0, 0]).tolist(),
                        quaternion=state["quaternion"].tolist(), gripper=0)

        if self.benchmark == "robodojo":
            return {side: target(observation[side]) for side in ("left", "right")}
        return target(observation)

    def end_episode(self, observation, *, control_step, reason):
        motion = np.linalg.norm(self.positions(observation) - self.initial, axis=1)
        if control_step != 4 or not np.all(motion > 1e-6):
            raise RuntimeError(f"Expected four steps with measured movement, got {control_step}, {motion}")
        return {"motion_m": motion.tolist()}

    def abort(self):
        pass

    close = abort


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.evaluation.robolab_bench.harness_policy import HarnessPolicy
    from src.evaluation.robolab_bench.websocket_server import WebsocketPolicyServer

    policy = HarnessPolicy(Feedback(sys.argv[1]), Path(sys.argv[3]) / "feedback.jsonl", image_size=256)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=int(sys.argv[2])).serve_forever()
