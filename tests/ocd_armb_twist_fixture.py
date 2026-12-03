"""Build and test an isolated four-joint OCD forearm rig with Maya 2024 mayapy."""

import argparse
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np


JOINTS = ("ocd_fixture_root", "ocd_fixture_ArmA", "ocd_fixture_ArmB", "ocd_fixture_wrist")
PIVOT_X = (-6.0, 0.0, 6.0, 12.0)
RADIUS = 2.5
RING = ((5, 0), (4, 3), (3, 4), (0, 5), (-3, 4), (-4, 3),
        (-5, 0), (-4, -3), (-3, -4), (0, -5), (3, -4), (4, -3))
TRACE_ENV = {"OCD_MESH_DUMP": "mesh.log", "OCD_CHAIN_TRACE_FILE": "ch.log",
             "OCD_CHAINS_TRACE_FILE": "hinges.log"}
TRACE_ATOL = 1e-8
MESH_ATOL = 3e-6
NONZERO = 1e-6


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_close(label, actual, expected, atol=TRACE_ATOL):
    error = np.abs(np.asarray(actual) - np.asarray(expected))
    require(np.isfinite(error).all() and error.max() <= atol,
            f"{label}: max error {error.max():.9g} at {np.unravel_index(error.argmax(), error.shape)}")
    return float(error.max())


def fixture_data():
    # Half-unit axial spacing and exact radius-2.5 cross-sections in float32.
    xs = np.arange(-6.0, 12.25, 0.5)
    points = np.array([(x, y / 2, z / 2) for x in xs for y, z in RING])
    t = np.clip((xs[:, None] - np.array([-6.0, -2.0, 4.0])) / 8.0, 0.0, 1.0)
    cumulative = t * t * (3.0 - 2.0 * t)
    weights = -np.diff(np.column_stack([np.ones_like(xs), cumulative, np.zeros_like(xs)]), axis=1)
    weights = np.repeat(weights, len(RING), axis=0)

    faces = []
    for ring in range(len(xs) - 1):
        for side in range(len(RING)):
            a = ring * len(RING) + side
            b = ring * len(RING) + (side + 1) % len(RING)
            faces.append((a, b, b + len(RING), a + len(RING)))
    return points, weights, faces


def row_rotation(axis, angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def reference(points, weights, bend, twist, preview):
    arm_a = row_rotation("Z", bend)
    arm_b = row_rotation("X", twist) @ arm_a
    pivot_b = np.array([6.0, 0.0, 0.0]) @ arm_a
    delta = {}
    for h, angles, parent, child, pivot in (
        (1, (bend, 0.0, 0.0), np.eye(3), arm_a, np.zeros(3)),
        (2, (0.0, twist, 0.0), arm_a, arm_b, pivot_b),
    ):
        if not (angles[0] or angles[1]):
            continue
        offset = points - np.array([PIVOT_X[h], 0.0, 0.0])
        local = offset / RADIUS
        require(np.abs(local[:, 0]).max() < preview["HALF"], "Fixture left the analytic window")
        downstream = weights[:, h:].sum(axis=1)
        rigid0 = offset @ parent + pivot
        rigid1 = offset @ child + pivot
        base_h = rigid0 + downstream[:, None] * (rigid1 - rigid0)
        shaped = np.asarray(preview["Elbow"](*angles).mesh(local))
        pos = (shaped * RADIUS) @ parent + pivot
        def smoothstep(value):
            t = np.clip(value, 0.0, 1.0)
            return t*t*(3.0-2.0*t)
        extent = min(6.0, preview["HALF"] * RADIUS)
        local_weight = weights[:, h-1:h+2].sum(axis=1)
        support = smoothstep((1.0 - np.abs(offset[:, 0]) / extent) / 0.4)
        support *= smoothstep(local_weight)
        applied = (pos - base_h) * support[:, None]
        delta[h] = (downstream, base_h, base_h + applied, applied, angles)
    pivot_wrist = pivot_b + np.array([6.0, 0.0, 0.0]) @ arm_b
    baseline = np.zeros_like(points)
    for i, (rotation, pivot) in enumerate(zip(
        (np.eye(3), arm_a, arm_b, arm_b),
        (np.array([-6.0, 0.0, 0.0]), np.zeros(3), pivot_b, pivot_wrist),
    )):
        offset = points - np.array([PIVOT_X[i], 0.0, 0.0])
        baseline += weights[:, i, None] * (offset @ rotation + pivot)
    return baseline, delta


def load_preview(path):
    # Use the reference's math and Elbow class without launching the Maya UI.
    source = path.read_text(encoding="utf-8-sig")
    start = source.index("from math import ")
    end = source.index("def smooth_array", start)
    scope = {"__name__": "ocd_fixture_reference"}
    exec(compile(source[start:end], str(path), "exec"), scope)
    return scope


def make_scene(cmds, om, points, weights, faces):
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm", angle="deg")
    cmds.evaluationManager(mode="off")
    for index, name in enumerate(JOINTS):
        options = {"parent": JOINTS[index - 1]} if index else {}
        cmds.createNode("joint", name=name, **options)
        translation = PIVOT_X[index] - PIVOT_X[index - 1] if index else PIVOT_X[0]
        cmds.setAttr(f"{name}.translateX", translation)

    mesh = cmds.createNode("transform", name="ocd_fixture_tube")
    selection = om.MSelectionList()
    selection.add(mesh)
    om.MFnMesh().create(
        [om.MPoint(*p) for p in points], [4] * len(faces),
        [v for face in faces for v in face], parent=selection.getDependNode(0),
    )
    cmds.sets(mesh, edit=True, forceElement="initialShadingGroup")
    skin = cmds.deformer(mesh, type="optimizedSkinCluster", name="ocd_fixture_skin")[0]
    cmds.setAttr(f"{skin}.algorithmType", 3)
    for i, joint in enumerate(JOINTS):
        cmds.connectAttr(f"{joint}.worldMatrix[0]", f"{skin}.matrix[{i}]")
        bind_inverse = np.eye(4)
        bind_inverse[3, 0] = -PIVOT_X[i]
        # Maya's setAttr needs plain Python floats, not numpy scalars
        cmds.setAttr(f"{skin}.bindPreMatrix[{i}]",
                     *[float(x) for x in bind_inverse.ravel()], type="matrix")
    for v, row in enumerate(weights):
        for i in np.flatnonzero(row):
            cmds.setAttr(f"{skin}.weightList[{v}].weights[{i}]", float(row[i]))

    selection = om.MSelectionList()
    selection.add(skin)
    node = om.MFnDependencyNode(selection.getDependNode(0))
    indices = cmds.deformer(skin, query=True, geometryIndices=True)
    require(len(indices or []) == 1, f"Unexpected deformer geometry indices: {indices}")
    return node.findPlug("outputGeometry", False).elementByLogicalIndex(indices[0])


def fields(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def vector(record, name):
    return [float(item) for item in record[name].strip("()").split(",")]


def read_records(path, tag, call):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith(tag + " "):
            record = fields(line)
            if int(record["call"]) == call:
                yield record


def captured_mesh(path, points):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = fields(lines[0])
    call = int(header["call"])
    require(header.get("baseline") == "lbs" and header.get("rotation") == "maya"
            and header.get("support") == "local", "Expected the local-support OCD path")
    require(int(header["chains"]) == 1 and int(header["vertices"]) == len(points),
            f"Unexpected mesh dump header: {lines[0]}")
    order = [int(fields(line)["id"]) for line in lines if line.startswith("#   bone slot=")]
    require(order == list(range(len(JOINTS))), f"Unexpected dump chain order: {order}")
    matrices = [line.split() for line in lines if line.startswith("BM ")]
    require(len(matrices) == 4 and {int(row[2]) for row in matrices} == set(order)
            and all(len(row) == 35 and int(row[1]) == call for row in matrices),
            "Expected one complete BM row per bone in the same call")
    rows = {}
    for line in lines:
        if line.startswith("V "):
            _, call_raw, vertex, *data = line.split()
            v = int(vertex)
            require(int(call_raw) == call and len(data) == 10 and v not in rows,
                    f"Invalid vertex row: {line}")
            rows[v] = [float(value) for value in data]
    require(set(rows) == set(range(len(points))), "Mesh dump vertex coverage differs")
    data = np.array([rows[v] for v in range(len(points))])
    check_close("bind mesh", data[:, :3], points)
    check_close("vertex chain weight total", data[:, 6], np.ones(len(points)))
    return call, data[:, 3:6], data[:, 7:10]


def read_points(om, output):
    mesh = om.MFnMesh(output.asMObject())
    return np.array([(p.x, p.y, p.z) for p in mesh.getPoints(om.MSpace.kObject)])


def check_pose(cmds, om, output, directory, points, weights, preview, bend, twist):
    directory.mkdir()
    paths = {key: directory / name for key, name in TRACE_ENV.items()}
    for key, path in paths.items():
        os.environ[key] = str(path)
    try:
        cmds.setAttr(f"{JOINTS[1]}.rotateZ", bend)
        cmds.setAttr(f"{JOINTS[2]}.rotateX", twist)
        out_points = read_points(om, output)
    finally:
        for key in paths:
            os.environ.pop(key, None)
    for joint, channel, angle in ((JOINTS[1], "rotateZ", bend), (JOINTS[2], "rotateX", twist),
                                  (JOINTS[3], "rotateX", 0.0)):
        check_close(f"{joint}.{channel}", cmds.getAttr(f"{joint}.{channel}"), angle)
    for path in paths.values():
        require(path.is_file() and path.stat().st_size > 0, f"No plugin trace: {path}")

    call, captured_baseline, final = captured_mesh(paths["OCD_MESH_DUMP"], points)
    baseline, expected = reference(points, weights, bend, twist, preview)
    baseline_error = check_close("independent LBS baseline", captured_baseline, baseline)
    cpp = {}
    for row in read_records(paths["OCD_CHAIN_TRACE_FILE"], "[CH]", call):
        key = (int(row["v"]), int(row["h"]))
        require(key not in cpp and (int(row["chainHead"]), int(row["chainTail"])) == (0, 3),
                f"Duplicate or unexpected [CH] group {key}")
        cpp[key] = row
    require(set(cpp) == {(v, h) for v in range(len(points)) for h in expected},
            f"Unexpected active hinge IDs: {sorted({h for _, h in cpp})}")
    samples = list(read_records(paths["OCD_CHAINS_TRACE_FILE"], "[SAMPLE]", call))
    require(len(samples) == 2 and {int(row["h"]) for row in samples} == {1, 2},
            "Expected both hinge pose samples on the test chain")
    for row in samples:
        h = int(row["h"])
        require((int(row["parentId"]), int(row["childId"])) == (h - 1, h),
                f"Unexpected hinge influences for h={h}: {row}")
        angles = expected[h][4] if h in expected else (0.0, 0.0, 0.0)
        check_close(f"h={h} bend/twist/dir", [float(row[k]) for k in ("bend", "twist", "dir")],
                    angles, atol=1e-6)

    dsum = np.zeros_like(points)
    contributors = np.ones(len(points), dtype=bool)
    for h, (downstream, base_h, pos, delta, angles) in expected.items():
        rows = [cpp[v, h] for v in range(len(points))]
        check_close(f"h={h} baseH", [vector(r, "baseH") for r in rows], base_h)
        check_close(f"h={h} pos", [vector(r, "pos") for r in rows], pos)
        check_close(f"h={h} downstream", [float(r["downstream"]) for r in rows], downstream)
        cpp_delta = np.array([vector(r, "delta") for r in rows])
        error = check_close(f"h={h} signed delta", cpp_delta, delta)
        remote = np.abs(points[:, 0] - PIVOT_X[h]) >= 6.0
        require(np.all(cpp_delta[remote] == 0.0), f"h={h} moved vertices past an adjacent pivot")
        contributors &= (np.abs(cpp_delta).max(axis=1) > NONZERO) & (downstream > 0) & (downstream < 1)
        dsum += delta
        print(f"[FIX] h={h} bend={angles[0]:.1f} twist={angles[1]:.1f} signed_delta_error={error:.3e}")

    mixed = np.flatnonzero(contributors)
    require(len(mixed) > 0, "No mixed-weight vertex has the required nonzero hinge corrections")
    v = mixed[len(mixed) // 2]
    stations = (points[v, 0] - np.asarray(PIVOT_X)[list(expected)]) / RADIUS
    downstream = [round(float(block[0][v]), 9) for block in expected.values()]
    print(f"[FIX] sample v={v} Lx={stations.tolist()} downstream={downstream} "
          f"mixed_contributors={len(mixed)}")

    rows = list(read_records(paths["OCD_CHAIN_TRACE_FILE"], "[CW]", call))
    require(len(rows) == len(points) and {int(r["v"]) for r in rows} == set(range(len(points)))
            and all((int(r["chainHead"]), int(r["chainTail"])) == (0, 3) for r in rows),
            "Unexpected [CW] vertex or chain coverage")
    rows.sort(key=lambda r: int(r["v"]))
    check_close("chain weights", [float(r["W"]) for r in rows], np.ones(len(points)))
    chain_error = check_close("chain dsum", [vector(r, "dsum") for r in rows], dsum)
    final_error = check_close("world output", final, baseline + dsum)
    readback_error = check_close("Maya mesh writeback", out_points, final, atol=MESH_ATOL)
    print(f"[FIX] {directory.name} PASS call={call} vertices={len(points)} "
          f"baseline_error={baseline_error:.3e} dsum_error={chain_error:.3e} "
          f"final_error={final_error:.3e} readback_error={readback_error:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", required=True, help="Path to the traced optimizedSkinningPlugin.mll")
    parser.add_argument("--preview", type=Path, required=True, help="Path to ocd_skin_support_preview.py")
    parser.add_argument("--outdir", type=Path, default=Path(tempfile.gettempdir()) / "ocd_armb_fixture")
    args = parser.parse_args()
    preview = load_preview(args.preview)
    points, weights, faces = fixture_data()
    args.outdir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="armb-", dir=args.outdir.resolve()))
    print(f"[FIX] output={run}", flush=True)
    os.environ.pop("OCD_CHAIN_MULTI", None)
    for key in TRACE_ENV:
        os.environ.pop(key, None)

    import maya.standalone
    maya.standalone.initialize(name="python")
    try:
        import maya.cmds as cmds
        import maya.api.OpenMaya as om

        cmds.loadPlugin(args.plugin, quiet=True)
        output = make_scene(cmds, om, points, weights, faces)
        check_close("bind output", read_points(om, output), points, atol=MESH_ATOL)
        cmds.file(rename=str(run / "armb_fixture.ma"))
        cmds.file(save=True, type="mayaAscii")
        check_pose(cmds, om, output, run / "twist", points, weights, preview, 0.0, 60.0)
        check_pose(cmds, om, output, run / "bend_twist", points, weights, preview, 45.0, 60.0)
    finally:
        maya.standalone.uninitialize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
