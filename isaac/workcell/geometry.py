"""Shared metric layout. Isaac and Blender both use Z up and the same world origin."""

import math

from .t_stand import GROUND_Z, SEAT_Z

# World-frame action scale per control tick, shared by the environments and servos.
POSITION_STEP_M = 0.012
ROTATION_STEP_RAD = 0.06

ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
ARM_HOME_DEG = (-154.077, -116.680, -127.680, -49.253, -129.491, 145.495)
# At these joint angles the midpoint of the two pads is 350 mm below the seat.
HOME_TCP = (0.45, 0.20, SEAT_Z - 0.350)
PAD_X, PAD_Y = 0.1301, 0.0425
# The edge next to the robot stays at x=0.15 m. z=0 is the contact plane.
TABLE_SIZE = (0.60, 0.90, 0.028)
TABLE_CENTER = (0.15 + TABLE_SIZE[0] / 2, 0.0, -TABLE_SIZE[2] / 2)

# Square legs, with the centreline 65 mm in from each adjacent edge.
LEG_INSET = 0.065
LEG_SIZE = (0.055, 0.055, TABLE_CENTER[2] - TABLE_SIZE[2] / 2 - GROUND_Z)
LEG_CENTERS = {
    f"TableLeg{edge}{side}": (
        TABLE_CENTER[0] + dx * (TABLE_SIZE[0] / 2 - LEG_INSET),
        TABLE_CENTER[1] + dy * (TABLE_SIZE[1] / 2 - LEG_INSET),
        GROUND_Z + LEG_SIZE[2] / 2,
    )
    for edge, dx in (("Front", 1), ("Back", -1))
    for side, dy in (("Left", -1), ("Right", 1))
}
LEG_WHITE = (0.865, 0.852, 0.805)

# The foot stays under the middle of the front edge, clear of the work area.
FRONT_EDGE = TABLE_CENTER[0] + TABLE_SIZE[0] / 2
MAST_XY = (FRONT_EDGE + 0.15, TABLE_CENTER[1])

# Optical centre, not the tilt axis, is 520 mm above the desk. The 59 mm
# coupler now runs directly from the mast head to the back of the D435.
CAMERA_HEIGHT = 0.52
CAMERA_PITCH = math.radians(45.0)  # downward from horizontal
COUPLER_LENGTH = 0.059
HEAD_CENTER = (*MAST_XY, CAMERA_HEIGHT + COUPLER_LENGTH * math.sin(CAMERA_PITCH))
CAMERA_POSITION = (HEAD_CENTER[0] - COUPLER_LENGTH * math.cos(CAMERA_PITCH), HEAD_CENTER[1], CAMERA_HEIGHT)
CAMERA_TARGET = (CAMERA_POSITION[0] - CAMERA_HEIGHT / math.tan(CAMERA_PITCH), CAMERA_POSITION[1], 0.0)

# D435 colour stream. Symmetric rectilinear lens, square pixels, no distortion.
CAMERA_SIZE = (1280, 720)
CAMERA_HFOV_DEG = 69.4
CAMERA_APERTURE_MM = 3.84
CAMERA_FOCAL_MM = CAMERA_APERTURE_MM / (2 * math.tan(math.radians(CAMERA_HFOV_DEG) / 2))
CAMERA_CLIP = (0.05, 3.0)
# ROS optical axes right +Y, down (+X,-Z), forward (-X,-Z).
_half = (math.pi / 2 + CAMERA_PITCH) / 2
CAMERA_ROS_WXYZ = tuple(
    v / math.sqrt(2) for v in (math.cos(_half), -math.sin(_half), -math.sin(_half), math.cos(_half))
)

# Inspection view only. Never part of the policy inputs.
EYE, AIM = (2.10, -2.17, 1.45), (0.49, 0.0, 0.33)
OVERVIEW_SIZE = (1920, 1080)
# Alternate framing for inspection only. The D435 and saved overview stay fixed.
FULL_EYE, FULL_AIM = (3.27, -3.13, 1.62), (0.405, 0.0, -0.125)
