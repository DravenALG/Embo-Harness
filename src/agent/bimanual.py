"""Synchronized dual X5 targets. The wire order is left then right."""

import numpy as np

from src.agent import executor as arm

SIDES = ("left", "right")


def robot_state(observation):
    result = {}
    for side in SIDES:
        state = observation[side]
        grip = float(arm.finite_vector([state["gripper"]], 1, "gripper")[0])
        if not 0 <= grip <= 1:
            raise ValueError("Observed gripper must be in [0, 1]")
        result[side] = dict(position=arm.finite_vector(state["position"], 3, "position").tolist(),
                            quaternion=arm.unit_quaternion(state["quaternion"]).tolist(),
                            joint_positions=arm.finite_vector(state["joint_positions"], 6, "joint_positions").tolist(),
                            gripper=grip)
    return result


def action_schema(action_format, *, adaptive_action_chunk):
    schema = arm.action_schema(action_format, adaptive_action_chunk=False)
    if action_format.startswith("joint_"):
        field = next(iter(arm.ACTION_FIELDS[action_format]))
        schema["properties"][field].update(minItems=6, maxItems=6)
    props = {side: schema for side in SIDES}
    if adaptive_action_chunk:
        props["steps"] = {"type": "integer", "minimum": 1}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _frame(target, action_format):
    if not isinstance(target, dict) or set(target) != set(SIDES):
        raise ValueError("An action requires exactly left and right")
    fields = arm.ACTION_FIELDS[arm.validate_action_format(action_format)]
    result = {}
    for side in SIDES:
        item = target[side]
        if not isinstance(item, dict) or set(item) != {*fields, "gripper"}:
            raise ValueError(f"{side} requires {', '.join(fields)} and gripper")
        if type(item["gripper"]) is not int or item["gripper"] not in (0, 1):
            raise ValueError("Each gripper must be 0 (open) or 1 (closed)")
        if action_format.startswith("joint_"):
            key = next(iter(fields))
            result[side] = {key: arm.finite_vector(item[key], 6, key).tolist(), "gripper": item["gripper"]}
        else:
            result[side] = arm.validate_action_chunk([item], action_chunk_size=1, action_format=action_format)[0]
    return result


def validate_fixed_target(target, *, action_format, action_chunk_size):
    arm.positive_int(action_chunk_size, "action_chunk_size")
    result = _frame(target, action_format)
    if action_format != "eef_destination":
        result["steps"] = action_chunk_size
    return result


def validate_target(target, *, remaining_steps=None, action_format):
    if not isinstance(target, dict) or "steps" not in target:
        raise ValueError("Both arms share one steps field")
    steps = arm.positive_int(target["steps"], "steps")
    if remaining_steps is not None and steps > remaining_steps:
        raise ValueError("Motion exceeds remaining steps")
    return {**_frame({k: v for k, v in target.items() if k != "steps"}, action_format), "steps": steps}


def validate_actions(actions, *, remaining_steps, adaptive_action_chunk, action_format, action_chunk_size):
    if not isinstance(actions, list) or not actions or action_format == "eef_destination":
        raise ValueError("Expected a nonempty list of non-destination actions")
    targets = [validate_target(t, action_format=action_format) if adaptive_action_chunk else
               validate_fixed_target(t, action_format=action_format, action_chunk_size=action_chunk_size)
               for t in actions]
    if adaptive_action_chunk and remaining_steps is not None and sum(t["steps"] for t in targets) > remaining_steps:
        raise ValueError("Motion exceeds remaining steps")
    return targets


def _joint_frames(observation, items, fmt, steps=None):
    start = arm.finite_vector(observation["joint_positions"], 6, "joint_positions")
    values = np.array([item[next(iter(arm.ACTION_FIELDS[fmt]))] for item in items])
    if fmt == "joint_delta":
        values = start + np.cumsum(values, axis=0)
    if steps is not None:
        values = start + (values[0] - start) * (np.arange(1, steps + 1) / steps)[:, None]
    grips = np.broadcast_to([item["gripper"] for item in items], len(values))
    rows = np.column_stack([values, grips]).astype(np.float32)
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite joint frame")
    return rows


def prepare_action_chunk(observation, actions, *, action_chunk_size, action_format):
    if not isinstance(actions, list) or len(actions) != action_chunk_size:
        raise ValueError(f"Expected {action_chunk_size} dual-arm frames")
    targets = [_frame(t, action_format) for t in actions]
    frames = []
    for side in SIDES:
        items = [t[side] for t in targets]
        if action_format.startswith("joint_"):
            frames.append(_joint_frames(observation[side], items, action_format))
        else:
            frames.append(arm.prepare_action_chunk(observation[side], items, action_chunk_size=action_chunk_size,
                                                   action_format=action_format)[1])
    return targets, np.column_stack(frames)


def prepare_actions(observation, target, *, action_format):
    steps = target["steps"]
    resolved, frames = {"steps": steps}, []
    for side in SIDES:
        if action_format.startswith("joint_"):
            rows = _joint_frames(observation[side], [target[side]], action_format, steps)
            resolved[side] = dict(joint_positions=rows[-1, :6].tolist(), gripper=target[side]["gripper"])
        else:
            endpoint, rows = arm.prepare_actions(observation[side], {**target[side], "steps": steps},
                                                 action_format=action_format)
            resolved[side] = {k: v for k, v in endpoint.items() if k != "steps"}
        frames.append(rows)
    return resolved, np.column_stack(frames)


def prepare_eef_destination_actions(observation, target, *, control_dt, action_chunk_size,
                                    translation_speed, rotation_speed, remaining_steps):
    arm.positive_int(remaining_steps, "remaining_steps")
    arm.positive_float(control_dt, "control_dt")
    arm.positive_float(translation_speed, "translation_speed")
    arm.positive_float(rotation_speed, "rotation_speed")
    target = validate_fixed_target(target, action_format="eef_destination", action_chunk_size=action_chunk_size)
    steps = max(arm.destination_steps(observation[s], target[s], control_dt, translation_speed, rotation_speed)
                for s in SIDES)
    limit = min(steps, action_chunk_size, remaining_steps)
    frames = [arm.interpolate_actions(observation[s]["position"], observation[s]["quaternion"],
                                      {**target[s], "steps": steps}, limit=limit) for s in SIDES]
    return {**target, "steps": steps}, np.column_stack(frames)
