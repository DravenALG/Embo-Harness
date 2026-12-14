## End-effector frame

In the robot-root frame, +X points forward, +Y left, and +Z up.

In the gripper frame (Robotiq base_link), +X points toward the
fingertips, and the fingers close along the local Y axis.

The EEF quaternion [w, x, y, z] represents the rotation
from the gripper frame to the robot-root frame.

The gripper points straight down when its local +X
points along the robot-root -Z.
