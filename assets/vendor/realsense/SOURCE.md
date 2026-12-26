# Intel RealSense D435 visual mesh

`d435_official_mesh.usdc` is a visual-only conversion of the official D435
COLLADA mesh from the RealSense ROS repository:

- Repository: <https://github.com/realsenseai/realsense-ros>
- Revision: `60c850958d651130fc2cc3d10efb37ff5be93da5`
- Source path: `realsense2_description/meshes/d435.dae`
- Source SHA-256: `42f3b66f47a1f8f425a2e4dc07c1d9c283183167d8441f520a15623d98f9bf78`
- Converted USDC SHA-256: `88f90743d329c1b3845d05048a14e3149c29380d4d7bc487f9c040a1589a85a1`

The source is licensed under Apache License 2.0; see `LICENSE` in this
directory. It was converted from COLLADA to binary USD without intentional
geometry edits. The wrapper outside this directory rotates the appearance into
the task's ROS optical-frame convention.

This asset supplies only the housing geometry and its source material. The
task continues to use one generic Isaac Lab pinhole camera per housing; it does
not reproduce the D435 RGB/left-infrared/right-infrared baseline or calibrated
intrinsics.
