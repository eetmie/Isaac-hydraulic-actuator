"""Learned-hydraulics bucket velocity control; importing this package does not start Isaac.

- ``core``: the learned machine, its disturbances and the policy observations.
- ``kinematics``: planar kinematics read from the USD, collision table and the command governor.
- ``env``: training environment (no simulator).
- ``gradient``: trains the policy by differentiating the reward through the learned machine.
- ``policy``: checkpoint loading and the run-time loop; also the robot's PID as a baseline.
- ``benchmark``: constant-speed circles.
- ``sensors``: IMU conventions shared with the robot.
- ``trajectory``, ``draw_ui``, ``scene``: the drawing demo in Isaac Sim.
"""
