"""Capture one OCD pose with paired mesh/BM, chain, and hinge traces.

Run in Maya standalone (mayapy). The scene is opened for testing and the
captured pose is written only to logs. Rotation inputs are degrees.
"""

import argparse
import math
import os
from pathlib import Path
import re
import tempfile


DEFAULT_SCENE = (
    r"D:\maya2024\scenes\ndj\character\phsm_rat_girl_c\01_skin"
    r"\phsm_rat_girl_c.rig.rigging.v011.ma"
)
SKIN = "optimizedSkinCluster1"


def parse_rotations(values):
    rotations = {}
    for plug, raw in values:
        if not plug.endswith((".rotateX", ".rotateY", ".rotateZ")) or plug in rotations:
            raise ValueError(f"Expected a unique joint rotation plug: {plug}")
        degrees = float(raw)
        if not math.isfinite(degrees):
            raise ValueError(f"Expected finite rotation for {plug}")
        rotations[plug] = degrees
    return rotations


def report_capture(files, directory):
    for path in files.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing capture output: {path}")
    mesh = files["OCD_MESH_DUMP"]
    with mesh.open(encoding="utf-8-sig") as stream:
        header = stream.readline()
        call = re.search(r"\bcall=(\d+)\b", header)
        if call is None:
            raise RuntimeError(f"Mesh dump has no call ID: {mesh}")
        call_id = int(call[1])
        matrices = 0
        for line in stream:
            if line.startswith("BM "):
                fields = line.split()
                if len(fields) != 35 or int(fields[1]) != call_id:
                    raise RuntimeError(f"Malformed or mixed-call BM row in {mesh}")
                matrices += 1
    if matrices == 0:
        raise RuntimeError(f"Mesh dump has no same-call BM rows: {mesh}")
    for key, prefixes in (
        ("OCD_CHAIN_TRACE_FILE", ("[CH]", "[CW]")),
        ("OCD_CHAINS_TRACE_FILE", ("[SAMPLE]",)),
    ):
        path = files[key]
        found = set()
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                fields = line.split(maxsplit=2)
                if len(fields) >= 2 and fields[1] == f"call={call_id}":
                    found.add(fields[0])
        if missing := set(prefixes) - found:
            raise RuntimeError(f"Missing call={call_id} rows {sorted(missing)} in {path}")
    print(f"[POSE] output={directory} call={call_id} BM={matrices}", flush=True)


def capture(args, rotations):
    import maya.cmds as cmds
    import maya.api.OpenMaya as om

    try:
        cmds.loadPlugin("mtoa", quiet=True)
    except RuntimeError:
        pass
    cmds.loadPlugin("optimizedSkinningPlugin")
    cmds.file(args.scene, open=True, force=True, loadReferenceDepth="none",
              ignoreVersion=True)

    for joint in cmds.ls(type="joint", long=True) or []:
        for axis in "XYZ":
            plug = f"{joint}.rotate{axis}"
            if cmds.getAttr(plug, settable=True):
                cmds.setAttr(plug, 0.0)
    cmds.setAttr(f"{SKIN}.algorithmType", 3)

    # Resolve targets uniquely before enabling traces on the evaluation.
    resolved = {}
    for plug, degrees in rotations.items():
        name, attr = plug.rsplit(".", 1)
        matches = cmds.ls(name, long=True, type="joint") or []
        if len(matches) != 1:
            raise ValueError(f"Expected one joint for {name!r}, got {matches!r}")
        full = f"{matches[0]}.{attr}"
        if full in resolved:
            raise ValueError(f"Repeated resolved plug: {full}")
        resolved[full] = degrees

    selection = om.MSelectionList()
    selection.add(SKIN)
    skin = om.MFnDependencyNode(selection.getDependNode(0))
    output = skin.findPlug("outputGeometry", False).elementByLogicalIndex(0)

    args.outdir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"{args.label}-", dir=args.outdir.resolve()))
    files = {
        "OCD_MESH_DUMP": directory / "mesh.log",
        "OCD_CHAIN_TRACE_FILE": directory / "ch.log",
        "OCD_CHAINS_TRACE_FILE": directory / "hinges.log",
    }
    for key, path in files.items():
        os.environ[key] = str(path)

    is_radians = cmds.currentUnit(query=True, angle=True) == "rad"
    for plug, degrees in resolved.items():
        cmds.setAttr(plug, math.radians(degrees) if is_radians else degrees)
    cmds.refresh(force=True)
    output.asMObject()

    for plug, degrees in resolved.items():
        current = cmds.getAttr(plug)
        read_degrees = math.degrees(current) if is_radians else current
        print(f"[POSE] {plug} set={degrees:.9g} read={read_degrees:.9g}", flush=True)
        if not math.isclose(read_degrees, degrees, rel_tol=0.0, abs_tol=1e-5):
            raise RuntimeError(f"{plug} changed during evaluation; capture discarded: {directory}")

    report_capture(files, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="prefix for this capture's output directory")
    parser.add_argument("--rotate", action="append", nargs=2, required=True,
                        metavar=("JOINT.rotateX", "DEGREES"))
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--outdir", type=Path,
                        default=Path(tempfile.gettempdir()) / "ocd_pose_capture")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("label must use letters, digits, underscores or hyphens")
    try:
        rotations = parse_rotations(args.rotate)
    except ValueError as error:
        parser.error(str(error))

    import maya.standalone
    os.environ["OCD_CHAIN_MULTI"] = "1"
    for key in ("OCD_MESH_DUMP", "OCD_CHAIN_TRACE_FILE", "OCD_CHAINS_TRACE_FILE"):
        os.environ.pop(key, None)
    maya.standalone.initialize(name="python")
    try:
        capture(args, rotations)
    finally:
        maya.standalone.uninitialize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
