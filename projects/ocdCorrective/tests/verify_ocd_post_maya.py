"""Run with Maya 2024 mayapy: tests/verify_ocd_post_maya.py build/Release/ocdCorrective.mll."""

import argparse
from pathlib import Path
import sys


def check(plugin):
    from maya import cmds
    from maya.api import OpenMaya as om

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ocd_corrective

    cmds.file(new=True, force=True)
    cmds.currentUnit(angle="deg", linear="cm")
    cmds.loadPlugin(str(plugin), quiet=True)
    probe = cmds.createNode(ocd_corrective.NODE, name="ocdBindArrayProbe")
    selection = om.MSelectionList()
    selection.add(probe)
    plug = om.MFnDependencyNode(selection.getDependNode(0)).findPlug("bindSamples", False)
    for vertices in (2640, 3722):
        payload = [i * 0.125 for i in range(14 + vertices * 5)]
        ocd_corrective._set_bind_samples(probe, payload)
        if list(om.MFnDoubleArrayData(plug.asMObject()).array()) != payload:
            raise AssertionError(f"{len(payload)}-element bind array did not round-trip")
        print(f"[OCD POST] bind array {len(payload)} doubles PASS")
    cmds.delete(probe)

    cmds.select(clear=True)
    root = cmds.joint(name="fixtureRoot", position=(-6, 0, 0))
    hinge = cmds.joint(name="fixtureHinge", position=(0, 0, 0))
    tip = cmds.joint(name="fixtureTip", position=(6, 0, 0))
    mesh = cmds.polyCylinder(axis=(1, 0, 0), height=12, radius=1.6, subdivisionsAxis=16,
                            subdivisionsHeight=24, constructionHistory=False)[0]

    def points():
        shape = cmds.listRelatives(mesh, shapes=True, noIntermediate=True, fullPath=True)[0]
        sel = om.MSelectionList()
        sel.add(shape)
        return list(om.MFnMesh(sel.getDagPath(0)).getPoints(om.MSpace.kWorld))

    bind = points()
    skin = cmds.skinCluster(root, hinge, tip, mesh, toSelectedBones=True, skinMethod=0)[0]
    selected_weights = []
    for v, p in enumerate(bind):
        w = max(0.0, 1.0 - abs(p.x) / 4.0)
        selected_weights.append(w)
        side = root if p.x < 0.0 else tip
        other = tip if side == root else root
        cmds.skinPercent(skin, f"{mesh}.vtx[{v}]", transformValue=[(hinge, w), (side, 1-w), (other, 0)])

    cmds.select(mesh, hinge)
    node, guide = ocd_corrective.create()
    if max((a-b).length() for a, b in zip(bind, points())) > 1e-6:
        raise AssertionError("OCD changed the bind pose")

    def run(channel, angle):
        for attr in ("rotateX", "rotateZ"):
            cmds.setAttr(f"{hinge}.{attr}", angle if attr == channel else 0)
        cmds.setAttr(node + ".envelope", 0.0)
        base = points()
        cmds.setAttr(node + ".envelope", 1.0)
        out = points()
        moves = [(a-b).length() for a, b in zip(out, base)]
        if max(moves) <= 1e-5:
            raise AssertionError(f"No correction at {channel}={angle}")
        if max(d for d, weight in zip(moves, selected_weights) if weight == 0) > 1e-7:
            raise AssertionError("OCD moved a vertex with zero selected-bone weight")
        cmds.setAttr(node + ".envelope", 0.0)
        if max((a-b).length() for a, b in zip(base, points())) > 1e-7:
            raise AssertionError("Envelope did not restore the upstream skin")
        cmds.setAttr(node + ".envelope", 1.0)
        print(f"[OCD POST] {channel}={angle} maxCorrection={max(moves):.6g} PASS")

    for channel, amount in (("rotateZ", 90), ("rotateZ", 140), ("rotateX", 60)):
        run(channel, amount)
    tip_pos = cmds.xform(tip, query=True, worldSpace=True, translation=True)
    cv_pos = cmds.xform(guide + ".cv[2]", query=True, worldSpace=True, translation=True)
    if om.MVector(tip_pos[0]-cv_pos[0], tip_pos[1]-cv_pos[1], tip_pos[2]-cv_pos[2]).length() > 1e-6:
        raise AssertionError("Guide endpoint does not follow the child joint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path)
    args = parser.parse_args()
    import maya.standalone
    maya.standalone.initialize()
    try:
        check(args.plugin.resolve())
    finally:
        maya.standalone.uninitialize()
