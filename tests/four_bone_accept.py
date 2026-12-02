# -*- coding: utf-8 -*-
r"""Four-bone blend acceptance, all in one Maya process (one scene load).

Vertex 894 sits inside the analytic window of the elbow hinge 17->18 and is
on chain 0->22, so it is the sample the earlier weight audit already used.
This script rewrites its influence weights to exactly four ids and runs the
already-verified ArmA rotateZ=60 pose.

Case A: 7=0.10  17=0.20  18=0.30  22=0.40   -> W_c~1, downstream~0.70
Case B: 7=0.10  17=0.15  18=0.30  22=0.45   -> W_c~1, downstream~0.75

For each case it exports the mesh dump, [CH]/[CW] trace and edited raw
weight row. Pass that case's JSON to the verifier with --weights-json.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

SCENE = (r"D:\maya2024\scenes\ndj\character\phsm_rat_girl_c\01_skin"
         r"\phsm_rat_girl_c.rig.rigging.v011.ma")
SK = "optimizedSkinCluster1"
VERT = 894
CHAIN = [0, 3, 4, 5, 6, 7, 17, 18, 22]
HINGE_SLOT = 7                      # chain index whose bone is id 18
CASES = {
    "A": {7: 0.10, 17: 0.20, 18: 0.30, 22: 0.40},
    "B": {7: 0.10, 17: 0.15, 18: 0.30, 22: 0.45},
}


def write_weight_snapshot(mesh_path, snapshot_path, skin, vertex_id, row):
    payload = {
        "mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        "skin": skin,
        "vertices": {vertex_id: row},
    }
    snapshot_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")


def main():
    output_root = Path(os.environ.get("FOURBONE_OUT", os.environ.get("TEMP", ".")))
    output_root.mkdir(parents=True, exist_ok=True)
    outdir = Path(tempfile.mkdtemp(prefix="ocd-four-bone-", dir=output_root.resolve()))
    print("[4B] output dir = %s" % outdir, flush=True)

    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as mc
    import maya.api.OpenMaya as om

    try:
        mc.loadPlugin("mtoa", quiet=True)
    except Exception:                              # noqa: BLE001
        pass
    mc.loadPlugin("optimizedSkinningPlugin")
    print("[4B] loading scene ...", flush=True)
    mc.file(SCENE, open=True, force=True, loadReferenceDepth="none",
            ignoreVersion=True)
    print("[4B] scene loaded", flush=True)

    # ---- inspect the weight plug layout once -------------------------
    wl = f"{SK}.weightList"
    stored = mc.getAttr(wl, multiIndices=True) or []
    print("[4B] stored weight rows = %d  (first %s)"
          % (len(stored), stored[:5]), flush=True)
    plug = f"{wl}[{VERT}].weights"
    ids = mc.getAttr(plug, multiIndices=True) or []
    print("[4B] vertex %d weight ids = %s" % (VERT, ids), flush=True)
    matrix_ids = sorted(mc.getAttr(f"{SK}.matrix", multiIndices=True) or [])
    print("[4B] matrix ids count = %d" % len(matrix_ids), flush=True)
    n_slots = (max(matrix_ids) + 1) if matrix_ids else 0
    print("[4B] weight array width = %d" % n_slots, flush=True)

    for name, weights in CASES.items():
        # Keep the previous case's files out of any intermediate evaluations.
        os.environ.pop("OCD_MESH_DUMP", None)
        os.environ.pop("OCD_CHAIN_TRACE_FILE", None)
        # weights is a TdataCompound array, so reset element by element
        for idx in (mc.getAttr(plug, multiIndices=True) or []):
            mc.setAttr("%s[%d]" % (plug, idx), 0.0)
        for idx, weight in weights.items():
            mc.setAttr("%s[%d]" % (plug, idx), weight)
        # pose: the verified single-hinge arm case
        for j in mc.ls(type="joint"):
            for a in ("rotateX", "rotateY", "rotateZ"):
                try:
                    mc.setAttr("%s.%s" % (j, a), 0.0)
                except Exception:              # noqa: BLE001
                    pass
        mc.setAttr("L_ArmA_01_jnt.rotateZ", 60.0)
        mc.setAttr(SK + ".algorithmType", 3)

        mesh_path = outdir / f"four_{name}_mesh.log"
        snapshot_path = outdir / f"four_{name}_weights.json"
        os.environ["OCD_MESH_DUMP"] = str(mesh_path)
        os.environ["OCD_CHAIN_TRACE_FILE"] = str(outdir / f"four_{name}_ch.log")
        os.environ["OCD_VERTEX_DETAIL"] = "1"
        mc.refresh(force=True)
        sel = om.MSelectionList()
        sel.add(SK)
        fn = om.MFnDependencyNode(sel.getDependNode(0))
        out = fn.findPlug("outputGeometry", False).elementByLogicalIndex(0)
        pts = om.MFnMesh(out.asMObject()).getPoints(om.MSpace.kWorld)
        print("[4B] %s v%d world = (%.9f, %.9f, %.9f)"
              % (name, VERT, pts[VERT].x, pts[VERT].y, pts[VERT].z), flush=True)
        row = {idx: float(mc.getAttr(f"{plug}[{idx}]"))
               for idx in (mc.getAttr(plug, multiIndices=True) or [])}
        row = {idx: value for idx, value in row.items() if value != 0.0}
        if row.keys() != weights.keys() or any(
            abs(row[idx] - value) > 1e-8 for idx, value in weights.items()
        ):
            raise RuntimeError(f"{name}: expected weights {weights}, read {row}")
        write_weight_snapshot(mesh_path, snapshot_path, SK, VERT, row)
        print(f"[4B] {name} read weights={row} snapshot={snapshot_path}", flush=True)

    maya.standalone.uninitialize()
    print("[4B] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
