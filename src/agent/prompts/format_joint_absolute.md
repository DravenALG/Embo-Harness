moves to {{JOINT_COUNT}} absolute joint_positions in radians,
  ordered {{JOINT_ORDER}}, matching robot_state.joint_positions.
  Joint angles are linearly interpolated from the measured joints at actual
  execution start, without angle wrapping. Gripper is a separate absolute command.
