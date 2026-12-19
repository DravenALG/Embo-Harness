moves toward an absolute {{CONTROL_POINT}} pose in the robot-root frame: position is xyz meters
  and quaternion is wxyz. Position uses linear interpolation; orientation uses
  shortest-path SLERP from the measured pose at execution start.
