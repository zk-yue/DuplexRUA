"""Extract the actual display geometry and joint frames from the workcell USD assets."""

import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

project = Path(__file__).resolve().parents[1]
out = Path(os.environ["WORKCELL_OUT"])
robot = Usd.Stage.Open(str(project / "assets/ur5_robotiq_2f_85.usda"))
cache = UsdGeom.XformCache()
joints = {}
parts = {}
arrays = {}


def xform(prim):
    return np.array(cache.GetLocalToWorldTransform(prim)).T


def frame(joint, index):
    rot = joint.GetAttribute("physics:localRot" + str(index)).Get()
    pos = joint.GetAttribute("physics:localPos" + str(index)).Get()
    return np.array(Gf.Matrix4d().SetRotate(Gf.Quatd(rot).GetNormalized()).SetTranslateOnly(Gf.Vec3d(pos))).T


def export_mesh(prim, parent, transform):
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get())
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    split = (
        np.arange(len(corners)).reshape(-1, 3)
        if (counts == 3).all()
        else np.array(
            [
                [idx, idx + j, idx + j + 1]
                for idx, count in zip(np.cumsum(counts) - counts, counts, strict=True)
                for j in range(1, count - 1)
            ]
        )
    )
    tris = corners[split]
    normals = np.asarray(mesh.GetNormalsAttr().Get()) @ np.linalg.inv(transform[:3, :3])
    normals /= np.maximum(1e-9, np.linalg.norm(normals, axis=1, keepdims=True))
    assert mesh.GetNormalsInterpolation() == "faceVarying"
    normals = normals[split].reshape(-1, 3)
    if np.linalg.det(transform[:3, :3]) < 0:
        tris = tris[:, ::-1]
        normals = normals.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
    groups = [c for c in prim.GetChildren() if c.IsA(UsdGeom.Subset)]
    ids = np.zeros(len(tris), dtype="i4")
    if groups:
        for i, group in enumerate(groups):
            ids[np.asarray(UsdGeom.Subset(group).GetIndicesAttr().Get())] = i
        materials = [g.GetName() for g in groups]
    else:
        materials = [UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim().GetName()]
    key = parent + "_" + str(len(parts))
    # CAD exports contain coincident vertices per triangle. Preserve split face normals.
    xyz, indexes = np.unique(xyz.round(8), axis=0, return_inverse=True)
    tris = indexes[tris]
    keep = (np.diff(np.sort(tris, axis=1), axis=1) != 0).all(axis=1)
    arrays[key + "xyz"] = xyz.astype("f4")
    arrays[key + "tris"] = tris[keep].astype("i4")
    arrays[key + "normals"] = normals.reshape(-1, 3, 3)[keep].reshape(-1, 3).astype("f4")
    arrays[key + "ids"] = ids[keep]
    parts[key] = dict(parent=parent, materials=materials, is_pad=prim.GetName().endswith("_fingertipsstep"))
    print(parent, np.round(1000 * xyz.min(0), 1), np.round(1000 * xyz.max(0), 1), materials, flush=True)


links = {}
for prim in Usd.PrimRange.Stage(robot, Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdPhysics.Joint):
        joint = UsdPhysics.Joint(prim)
        if not joint.GetBody0Rel().GetTargets():
            continue
        parent = joint.GetBody0Rel().GetTargets()[0].name
        child = joint.GetBody1Rel().GetTargets()[0].name
        joints[prim.GetName()] = dict(
            base=parent, link=child, pre=frame(prim, 0).tolist(), post=np.linalg.inv(frame(prim, 1)).tolist()
        )
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        links[prim.GetName()] = prim

for prim in Usd.PrimRange.Stage(robot, Usd.TraverseInstanceProxies()):
    if not prim.IsA(UsdGeom.Mesh):
        continue
    shape = UsdGeom.Imageable(prim)
    if shape.ComputeVisibility() == "invisible" or shape.ComputePurpose() in ["guide", "proxy"]:
        continue
    body = prim
    while body and body.GetName() not in links:
        body = body.GetParent()
    export_mesh(prim, body.GetName(), np.linalg.inv(xform(body)) @ xform(prim))


np.savez(out / "cad.npz", **arrays)
(out / "joints.json").write_text(json.dumps(joints, indent=2))
(out / "parts.json").write_text(json.dumps(parts, indent=2))
