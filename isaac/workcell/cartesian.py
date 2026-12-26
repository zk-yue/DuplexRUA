"""Shared single-workcell Cartesian action and differential IK for the UR5."""

import torch
from isaaclab.utils.math import apply_delta_pose, compute_pose_error, quat_apply, skew_symmetric_matrix

from .geometry import ARM_JOINT_NAMES, PAD_X, PAD_Y, POSITION_STEP_M, ROTATION_STEP_RAD


class CartesianControl:
    """Isaac Lab action hooks shared by the empty workcell and manipulation tasks."""

    def _init_cartesian_control(self):
        robot = self.robot
        self.arm = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)[0]
        self.gripper = robot.find_joints("finger_joint")[0]
        self.wrist = robot.find_bodies("wrist_3_link")[0][0]
        self.fingers = robot.find_bodies(["left_inner_finger", "right_inner_finger"], preserve_order=True)[0]
        self.pad_offsets = robot.data.joint_pos.new_tensor([[PAD_X, PAD_Y, 0], [PAD_X, -PAD_Y, 0]])
        self._ik_damping = 0.001 * torch.eye(6, device=self.device)

    @property
    def surfaces(self) -> torch.Tensor:
        poses = self.robot.data.body_state_w[0, self.fingers]
        return poses[:, :3] + quat_apply(poses[:, 3:7], self.pad_offsets)

    @property
    def tcp(self) -> torch.Tensor:
        return self.surfaces.mean(0)

    @property
    def wrist_q(self) -> torch.Tensor:
        return self.robot.data.body_state_w[0, self.wrist, 3:7]

    def _pre_physics_step(self, actions: torch.Tensor):
        if actions.shape != (1, 7) or not torch.isfinite(actions).all().item():
            raise ValueError("Expected a finite (1, 7) Cartesian action for one workcell")
        cmd = actions.clamp(-1.0, 1.0)
        delta = torch.cat([cmd[:, :3] * POSITION_STEP_M, cmd[:, 3:6] * ROTATION_STEP_RAD], dim=1)
        self.goal_pos, self.goal_q = apply_delta_pose(self.tcp[None], self.wrist_q[None], delta)
        # The opposing pads meet at ~0.8 rad, before the USD joint's mechanical stop.
        self.grip_target = (cmd[:, 6:] + 1.0) * 0.4

    def _apply_action(self):
        tcp = self.tcp
        wrist = self.robot.data.body_state_w[0, self.wrist, :3]
        # The fixed base has no Jacobian row. Shift wrist linear velocity to the live pad midpoint.
        jacobian = self.robot.root_physx_view.get_jacobians()[0, self.wrist - 1, :, self.arm].clone()
        jacobian[:3] -= skew_symmetric_matrix((tcp - wrist)[None])[0] @ jacobian[3:]
        pos_err, rot_err = compute_pose_error(tcp[None], self.wrist_q[None], self.goal_pos, self.goal_q)
        error = torch.cat((pos_err, rot_err), dim=1).T
        delta_joints = jacobian.T @ torch.linalg.solve(jacobian @ jacobian.T + self._ik_damping, error)
        # Bound both the PD setpoint offset and the absolute angle. PhysX enforces joint speeds.
        targets = self.robot.data.joint_pos[:, self.arm] + delta_joints.T.clamp(-0.12, 0.12)
        limits = self.robot.data.joint_pos_limits[:, self.arm]
        targets = targets.clamp(min=limits[..., 0], max=limits[..., 1])
        self.robot.set_joint_position_target(targets, joint_ids=self.arm)
        self.robot.set_joint_position_target(self.grip_target, joint_ids=self.gripper)
