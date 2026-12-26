"""Shared stand dimensions in metres, in the Isaac world frame (Z up).

The UR5 mounting face is the workcell datum. The white tube and plate
dimensions are estimated from the reference photo. Rebuild the visual USD
with assets/build_t_stand.py when changing them.
"""

import math
from pathlib import Path

STAND_USD = Path(__file__).resolve().parents[2] / "assets" / "t_stand.usdc"
# Keep the tabletop at z=0, including the camera and arm calibration.
GROUND_Z = -0.90
TUBE_RADIUS = 0.040
FLANGE_RADIUS = 0.075
FLANGE_THICKNESS = 0.009

# The 45-degree seat sets the height of the whole upper assembly relative
# to the tabletop. The mounting surface is 20 mm along the seat normal.
SEAT_Z = 0.60
_FACE_OFFSET = 0.020 / math.sqrt(2)
LEFT_MOUNT_POS = (0.0, 0.20 + _FACE_OFFSET, SEAT_Z - _FACE_OFFSET)
_HALF_ANGLE = 3 * math.pi / 8
LEFT_MOUNT_ROT = (math.cos(_HALF_ANGLE), -math.sin(_HALF_ANGLE), 0.0, 0.0)
RIGHT_MOUNT_ROT = (math.cos(_HALF_ANGLE), math.sin(_HALF_ANGLE), 0.0, 0.0)

# The tube's axis intersects each plate at the centre of its inboard face.
_HALF_PLATE_OFFSET = 0.5 * FLANGE_THICKNESS / math.sqrt(2)
LEFT_FLANGE_POS = (0.0, LEFT_MOUNT_POS[1] - _HALF_PLATE_OFFSET, LEFT_MOUNT_POS[2] + _HALF_PLATE_OFFSET)
RIGHT_FLANGE_POS = (0.0, -LEFT_FLANGE_POS[1], LEFT_FLANGE_POS[2])
CROSSBAR_Z = LEFT_FLANGE_POS[2] + _HALF_PLATE_OFFSET
CROSSBAR_HALF_SPAN = LEFT_FLANGE_POS[1] - _HALF_PLATE_OFFSET
PILLAR_TOP = CROSSBAR_Z - TUBE_RADIUS  # upper limit of simplified collision shape
