# -*- coding: utf-8 -*-
r"""Angle sweep: 0 -> 150 -> 0 with capture at every sampled angle.

One Maya process, one scene load.  For each angle it evaluates ArmA's bending
axis, exports a per-frame mesh dump with BM matrix records, and records the
world position of vertex 894 for each requested angle.

Sampling: 5 degrees over the full range, densified to 1 degree around 70, 90
and 130..150 where the fold is most likely to overshoot.

Run:
    Set SWEEP_OUT to the desired parent directory, then run:
    mayapy tests/sweep_arm_curve.py
Each run writes to a fresh subdirectory.
Output: one pair (mesh, ch) per frame plus sweep_index.txt
"""
import os
import sys
import tempfile
from pathlib import Path

SCENE = (r"D:\maya2024\scenes\ndj\character\phsm_rat_girl_c\01_skin"
         r"\phsm_rat_girl_c.rig.rigging.v011.ma")
SK = "optimizedSkinCluster1"
JOINT = "L_ArmA_01_jnt"


def angles():
    """(requested_angle, label) in evaluation order: 0 -> 150 -> 0.

    The 1-degree sampling already showed the largest centroid step landing
    somewhere in 148..150 depending on sweep direction, which cannot be told
    apart from a real acceleration without finer samples.  The 145..150
    range is therefore sampled at 0.25 degrees; every finer sample must
    appear in both directions so forward and backward stay comparable.
    """
    dense = set()
    for a in (66, 67, 68, 69, 70, 71, 72, 73, 74):
        dense.add(float(a))
    for a in (86, 87, 88, 89, 90, 91, 92, 93, 94):
        dense.add(float(a))
    for a in range(130, 151):
        dense.add(float(a))
    steps = int(round((150 - 145) / 0.25))
    for i in range(steps + 1):
        dense.add(145.0 + 0.25 * i)
    coarse = set(float(a) for a in range(0, 151, 5))
    every = sorted(coarse | dense)
    up = [(a, "up") for a in every]
    down = [(a, "down") for a in reversed(every[:-1])]
    return up + down


def main():
    output_root = Path(os.environ.get("SWEEP_OUT", Path(os.environ.get("TEMP", ".")) / "ocd_sweep"))
    output_root.mkdir(parents=True, exist_ok=True)
    outdir = Path(tempfile.mkdtemp(prefix="run-", dir=output_root.resolve()))
    print("[SW] outdir = %s" % outdir, flush=True)

    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as mc
    import maya.api.OpenMaya as om

    try:
        mc.loadPlugin("mtoa", quiet=True)
    except Exception:                              # noqa: BLE001
        pass
    mc.loadPlugin("optimizedSkinningPlugin")
    print("[SW] loading scene ...", flush=True)
    mc.file(SCENE, open=True, force=True, loadReferenceDepth="none",
            ignoreVersion=True)
    print("[SW] scene loaded", flush=True)

    os.environ.pop("OCD_MESH_DUMP", None)
    os.environ.pop("OCD_CHAIN_TRACE_FILE", None)
    for j in mc.ls(type="joint"):
        for a in ("rotateX", "rotateY", "rotateZ"):
            try:
                mc.setAttr("%s.%s" % (j, a), 0.0)
            except Exception:                  # noqa: BLE001
                pass
    mc.setAttr(SK + ".algorithmType", 3)

    sel = om.MSelectionList()
    sel.add(SK)
    fn = om.MFnDependencyNode(sel.getDependNode(0))
    out_plug = fn.findPlug("outputGeometry", False).elementByLogicalIndex(0)

    index = []
    for n, (angle, direction) in enumerate(angles()):
        # fractional angles need a unique tag, otherwise 145.25 and 145.75
        # collapse onto the same filename
        tag = "%07.2f_%s" % (float(angle), direction)
        mesh_path = outdir / ("mesh_%s.log" % tag)
        ch_path = outdir / ("ch_%s.log" % tag)
        os.environ["OCD_MESH_DUMP"] = str(mesh_path)
        os.environ["OCD_CHAIN_TRACE_FILE"] = str(ch_path)

        mc.setAttr("%s.rotateZ" % JOINT, float(angle))
        mc.refresh(force=True)
        pts = om.MFnMesh(out_plug.asMObject()).getPoints(om.MSpace.kWorld)
        for path in (mesh_path, ch_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing evaluation output for {tag}: {path}")
        index.append("%.2f %s %.17g %.17g %.17g" %
                     (angle, direction, pts[894].x, pts[894].y, pts[894].z))
        if n % 20 == 0:
            print("[SW] %7.2f %-4s v894=(%.6f, %.6f, %.6f)"
                  % (angle, direction, pts[894].x, pts[894].y, pts[894].z),
                  flush=True)

    (outdir / "sweep_index.txt").write_text("\n".join(index) + "\n",
                                            encoding="utf-8")
    print("[SW] frames = %d" % len(index), flush=True)
    maya.standalone.uninitialize()
    print("[SW] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
