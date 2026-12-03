# -*- coding: utf-8 -*-
r"""Independent Python end-to-end evaluation of the multi-chain OCD path.

The independent evaluation uses the accepted preview as the reference.
Optional [CH]/[CW] records are used only to compare results:

  chains      : weighted tails -> walk up weighted ancestry -> ordered bones
  hinges      : internal bones; F from the outgoing segment; radius from the
                weighted-median kernel; L / downstream / true-ref cached
  evaluation  : T = bindPre @ matrix, rel = F C inv(P) F^T, read_rotation,
                Elbow.point, shapedBind, analytic, branch correction
  baseline    : baseH = rigid0 + downstream (rigid1 - rigid0)
  mixing      : out = src + sum_c(W_c * dsum_c) / max(1, total)

The mesh dump supplies reference vertex positions, the skinning baseline and
the expected output. Full BM rows provide the exact bind-pre and pose
matrices. Legacy dumps are checked against a replayed Maya pose.

Run: mayapy tests/verify_py_endtoend_dual.py <mesh.log> <call>
     [--rotate JOINT.rotateX DEGREES ...] [--ch-log <ch.log>] [--require-double]
With --ch-log, compare independently evaluated hinge deltas and chain sums.
--require-double requires a same-chain vertex with two nonzero hinge deltas.
Use --trace-vertex VID [--trace-chain-tail ID] for detailed per-hinge logs.
Use --weights-json to replace edited raw weight rows with a paired snapshot.
Repeat --set-attr PLUG VALUE when replaying a legacy dump. Use
--matrix-source dump to require full matrix snapshots, with no scene pose replay.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

HALF = 6.0
PREVIEW = r"D:\tmp\ocd_skin_support_preview.py"


def load_preview():
    src = open(PREVIEW, encoding="utf-8").read()
    body = src[:src.index("lab = Lab()")]
    ns = {"__name__": "preview", "__file__": PREVIEW}
    exec(compile(body, PREVIEW, "exec"), ns)
    return ns


def read_chain_trace(path, call):
    from verify_full_mesh import parse_fields, vec

    if call is None:
        raise ValueError("The mesh dump must identify the call for trace matching.")
    hinges = {}
    chains = {}
    with open(path, encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.startswith(("[CH]", "[CW]")):
                continue
            fields = parse_fields(line)
            if int(fields["call"]) != call:
                continue
            group = tuple(int(fields[key]) for key in ("v", "chainHead", "chainTail"))
            if line.startswith("[CH]"):
                key = (*group, int(fields["h"]))
                records = hinges
                value = vec(fields["delta"])
            else:
                key = group
                records = chains
                value = (float(fields["W"]), *vec(fields["dsum"]))
            if key in records:
                raise ValueError(f"Duplicate {line[:4]} for call={call}, key={key}")
            records[key] = value
    if not hinges or not chains:
        raise ValueError(f"Expected both [CH] and [CW] for call={call}")
    return hinges, chains


def compare_trace(python_hinges, python_chains, cpp_hinges, cpp_chains,
                  analytic_hinges, required_pair_by_chain, atol):
    import numpy as np

    def compare_records(label, actual, expected):
        extra = actual.keys() - expected.keys()
        missing = expected.keys() - actual.keys()
        if extra or missing:
            print(f"[D] {label} extra={len(extra)} missing={len(missing)} "
                  f"example_extra={min(extra, default=None)} "
                  f"example_missing={min(missing, default=None)}")
        worst_key = None
        worst = 0.0
        for key in actual.keys() & expected.keys():
            diff = np.asarray(actual[key]) - np.asarray(expected[key])
            error = float(np.abs(diff).max()) if np.isfinite(diff).all() else math.inf
            if worst_key is None or error > worst:
                worst_key, worst = key, error
        print(f"[D] {label} max={worst:.6e} key={worst_key}")
        if worst > atol:
            print(f"[D]   py={actual[worst_key]} cpp={expected[worst_key]}")
        return not extra and not missing and worst <= atol

    hinges_passed = compare_records("hinge delta", python_hinges, cpp_hinges)
    chains_passed = compare_records("chain W and dsum", python_chains, cpp_chains)
    contributing = defaultdict(list)
    for key, delta in cpp_hinges.items():
        if key in python_hinges and np.abs(delta).max() > 1e-9 and np.abs(python_hinges[key]).max() > 1e-9:
            contributing[key[:3]].append(key[3])
    doubled = []
    for group, hs in contributing.items():
        if len(hs) < 2:
            continue
        if required_pair_by_chain is not None:
            pair = required_pair_by_chain.get(group[1:])
            if pair is None or not pair.issubset(hs):
                continue
        doubled.append((group, sorted(hs)))
    doubled.sort()
    analytic_count = sum(
        sum((*group, h) in analytic_hinges for h in hs) >= 2 for group, hs in doubled
    )
    print(f"[D] same-chain vertex groups with >=2 nonzero hinges: {len(doubled)} "
          f"(>=2 analytic in Python: {analytic_count})")
    if doubled:
        group, hs = doubled[0]
        print(f"[D] sample (vertex,head,tail)={group} hinges={hs}")
        for h in hs:
            key = (*group, h)
            print(f"[D]   h={h} py_delta={python_hinges[key]} cpp_delta={cpp_hinges[key]}")
        if group in python_chains and group in cpp_chains:
            print(f"[D]   (W,dsum) py={python_chains[group]} cpp={cpp_chains[group]}")
    return hinges_passed and chains_passed and (required_pair_by_chain is None or bool(doubled))


def load_weight_overrides(snapshot_path, mesh_path, skin, vertex_ids, influence_ids):
    with open(snapshot_path, encoding="utf-8-sig") as stream:
        snapshot = json.load(stream)
    if snapshot["skin"] != skin:
        raise ValueError(f"Weight snapshot is for {snapshot['skin']}, expected {skin}")
    digest = hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest()
    if snapshot["mesh_sha256"] != digest:
        raise ValueError("Weight snapshot and mesh dump are from different exports")
    overrides = {}
    for vertex, raw_row in snapshot["vertices"].items():
        vertex_id = int(vertex)
        if vertex_id not in vertex_ids or vertex_id in overrides:
            raise ValueError(f"Invalid or repeated snapshot vertex ID {vertex}")
        row = {}
        for influence, raw_weight in raw_row.items():
            influence_id = int(influence)
            weight = float(raw_weight)
            if influence_id not in influence_ids or influence_id in row:
                raise ValueError(f"Invalid or repeated influence {influence} at v={vertex_id}")
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"Invalid weight for v={vertex_id}, influence {influence}")
            row[influence_id] = weight
        overrides[vertex_id] = row
    if not overrides:
        raise ValueError("Weight snapshot contains no rows")
    return overrides


def parse_bm_row(line):
    import numpy as np

    fields = line.split()
    if len(fields) != 35 or fields[0] != "BM":
        raise ValueError("Expected BM, call, logical influence ID and 32 values")
    call, bone_id = map(int, fields[1:3])
    if call < 0 or bone_id < 0:
        raise ValueError("BM call and influence ID must be nonnegative")
    matrices = np.array([float(x) for x in fields[3:]], dtype=np.float64).reshape(2, 4, 4)
    if not np.isfinite(matrices).all():
        raise ValueError(f"Nonfinite BM matrix for call={call} bone={bone_id}")
    return call, bone_id, matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_log")
    parser.add_argument("call", nargs="?", type=int)
    parser.add_argument("--rotate", action="append", nargs=2, metavar=("PLUG", "DEGREES"),
                        help="repeat for each joint; replaces the default ArmA pose")
    parser.add_argument("--set-attr", action="append", nargs=2, metavar=("PLUG", "VALUE"),
                        help="repeat for scale and shear channels used in the dump")
    parser.add_argument("--matrix-source", choices=("auto", "dump", "scene"), default="auto",
                        help="use BM rows when available, or replay a legacy dump")
    parser.add_argument("--ch-log")
    parser.add_argument("--weights-json", type=Path,
                        help="raw weight snapshot exported with this mesh dump")
    parser.add_argument("--require-double", action="store_true")
    parser.add_argument("--trace-vertex", action="append", type=int,
                        help="repeat to trace specific vertices at full precision")
    parser.add_argument("--trace-chain-tail", type=int,
                        help="restrict detailed traces to one chain tail logical ID")
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.require_double and (not args.ch_log or len(args.rotate or []) != 2):
        parser.error("--require-double requires --ch-log and two --rotate arguments")
    if not math.isfinite(args.atol) or args.atol <= 0:
        parser.error("--atol must be finite and positive")
    attributes = []
    for plug, raw in args.set_attr or ():
        try:
            value = float(raw)
        except ValueError:
            parser.error(f"--set-attr {plug} requires a numeric value")
        if not math.isfinite(value):
            parser.error(f"--set-attr {plug} requires a finite value")
        attributes.append((plug, value))
    mesh_path, want_call = args.mesh_log, args.call
    rotations = args.rotate or [("L_ArmA_01_jnt.rotateZ", "60.0")]
    trace_vertices = set(args.trace_vertex or (894, 1646))

    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as mc
    import maya.api.OpenMaya as om
    import numpy as np
    np.set_printoptions(precision=9, suppress=True)

    ns = load_preview()
    Elbow = ns["Elbow"]
    read_rotation = ns["read_rotation"]

    # ---------- read the plugin dump ---------------------------------
    # The dump supplies the bind mesh, source baseline and expected output.
    # Chain structure and vertex corrections are rebuilt below.
    verts = {}
    bones = {}
    matrix_rows = {}
    matrix_calls = set()
    dump_call = None
    preview_parity = False
    local_support = False
    vertex_calls = set()
    for line in open(mesh_path, encoding="utf-8-sig"):
        if line.startswith("# vertices="):
            import re
            m = re.search(r"call=(\d+)", line)
            if m:
                if dump_call is not None:
                    print("[E] Use a mesh dump containing a single call.")
                    return 1
                dump_call = int(m.group(1))
                preview_parity = "rotation=maya" in line.split()
                local_support = "support=local" in line.split()
        elif line.startswith("V "):
            p = line.split()
            vertex_calls.add(int(p[1]))
            vid = int(p[2])
            if vid in verts:
                print(f"[E] duplicate V row for vertex {vid}")
                return 1
            verts[vid] = {
                "bind": np.array([float(p[3]), float(p[4]), float(p[5])]),
                "base": np.array([float(p[6]), float(p[7]), float(p[8])]),
                "point": np.array([float(p[10]), float(p[11]),
                                   float(p[12])]),
            }
        elif line.startswith("BM "):
            try:
                call, bone_id, matrices = parse_bm_row(line)
            except ValueError as error:
                print(f"[E] Invalid BM row: {error}")
                return 1
            matrix_calls.add(call)
            if bone_id in matrix_rows:
                print(f"[E] duplicate BM row for bone {bone_id}")
                return 1
            matrix_rows[bone_id] = matrices
        elif line.startswith("B "):
            p = line.split()
            v = [float(x) for x in p[2:]]
            bones[int(p[1])] = {
                "B": np.array(v[0:9]).reshape(3, 3),
                "M": np.array(v[9:18]).reshape(3, 3),
            }

    print("[E] dump call=%s vertices=%d bones=%d fullMatrixBones=%d"
          % (dump_call, len(verts), len(bones), len(matrix_rows)))
    if want_call is not None and dump_call != want_call:
        print("[E] dump belongs to call=%s, not %d" % (dump_call, want_call))
        return 1
    if not verts or vertex_calls != {dump_call}:
        print(f"[E] missing or mixed V records: header={dump_call} rows={vertex_calls}")
        return 1
    if matrix_calls and matrix_calls != {dump_call}:
        print(f"[E] BM records don't match mesh call={dump_call}: {matrix_calls}")
        return 1
    use_dump_matrices = args.matrix_source == "dump" or (
        args.matrix_source == "auto" and bool(matrix_rows)
    )
    if use_dump_matrices and not matrix_rows:
        print("[E] --matrix-source dump requires full BM records")
        return 1
    print(f"[E] matrix source={'dump BM' if use_dump_matrices else 'scene replay'}")
    cpp_trace = read_chain_trace(args.ch_log, dump_call) if args.ch_log else None

    # ---------- open the scene for weights and hierarchy --------------
    CHAR = (r"D:\maya2024\scenes\ndj\character\phsm_rat_girl_c\01_skin"
            r"\phsm_rat_girl_c.rig.rigging.v011.ma")
    try:
        mc.loadPlugin("mtoa", quiet=True)
    except Exception:                              # noqa: BLE001
        pass
    mc.loadPlugin("optimizedSkinningPlugin")
    mc.file(CHAR, open=True, force=True, loadReferenceDepth="none",
            ignoreVersion=True)
    if not use_dump_matrices:
        for j in mc.ls(type="joint"):
            for a in ("rotateX", "rotateY", "rotateZ"):
                try:
                    mc.setAttr("%s.%s" % (j, a), 0.0)
                except Exception:                  # noqa: BLE001
                    pass
        for plug, degrees in rotations:
            mc.setAttr(plug, float(degrees))
            print(f"[E] pose {plug}={mc.getAttr(plug):.17g}")
        for plug, value in attributes:
            mc.setAttr(plug, value)
            print(f"[E] pose {plug}={mc.getAttr(plug):.17g}")
        mc.setAttr("optimizedSkinCluster1.algorithmType", 3)
        mc.refresh(force=True)

    # ---------- rebuild skin weights and bind pivots ------------------
    skin = "optimizedSkinCluster1"
    if not mc.objExists(skin):
        print("[E] %s not found" % skin)
        return 1
    # find the shape through originalGeometry, which exists without evaluation
    src_shapes = mc.listConnections(skin + ".originalGeometry[0]", d=True,
                                    type="mesh")
    if not src_shapes:
        print("[E] no input mesh on %s" % skin)
        return 1
    shape = src_shapes[0]
    sel = om.MSelectionList()
    sel.add(shape)
    dag = sel.getDagPath(0)
    skin_sel = om.MSelectionList()
    skin_sel.add(skin)
    import maya.api.OpenMayaAnim as oma
    skin_fn = oma.MFnSkinCluster(skin_sel.getDependNode(0))
    influences = [i.fullPathName() for i in skin_fn.influenceObjects()]
    ninf = len(influences)

    # Weights come from the weightList plugs, not MFnSkinCluster::getWeights,
    # because this node derives from THskinCluster and the MFn path returns
    # zeros.  The cached rows replay rebuildVtxCache: drop w<=1e-12, normalise
    # the whole row, drop normalised<=1e-9, then round-trip through float32.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ocd_read_skin_weights import read_ocd_weights, ocd_cached_weight_rows

    nVerts = len(verts)
    raw_rows, influences_map = read_ocd_weights(skin,
                                                vertices=range(nVerts))
    if args.weights_json:
        try:
            overrides = load_weight_overrides(
                args.weights_json, mesh_path, skin, verts, influences_map
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            print(f"[E] Invalid weight snapshot: {error}")
            return 1
        # Replace whole rows: influences cleared by the fixture default to zero.
        raw_rows.update(overrides)
        print(f"[E] weight snapshot overrides vertices={sorted(overrides)}")
    cached_rows = ocd_cached_weight_rows(raw_rows)
    if args.weights_json:
        for vertex_id in sorted(overrides):
            print(f"[E]   v={vertex_id} cached weights={cached_rows[vertex_id]}")
    # dense matrix over logical influence ids, missing -> 0
    max_id = max(influences_map) if influences_map else -1
    w = np.zeros((nVerts, max_id + 1), dtype=np.float64)
    for vid, row in cached_rows.items():
        for idx, val in row.items():
            if idx <= max_id:
                w[vid, idx] = val

    print("[E] influences=%d weight rows=%d nonzero_cols=%d"
          % (ninf, nVerts, int((w.sum(axis=0) > 1e-6).sum())))

    source = {v: verts[v]["base"] for v in verts}
    if preview_parity:
        if not use_dump_matrices:
            print("[E] Preview-parity dumps require BM records for independent LBS.")
            return 1
        positions = np.array([verts[v]["bind"] for v in range(nVerts)])
        homogeneous = np.column_stack((positions, np.ones(nVerts)))
        blended = np.zeros_like(positions)
        weight_sum = np.zeros(nVerts)
        for b, (pre, posed) in matrix_rows.items():
            if b < w.shape[1]:
                blended += ((homogeneous @ (pre @ posed))[:, :3] * w[:, b, None])
                weight_sum += w[:, b]
        active = weight_sum > 1e-9
        positions[active] = blended[active] / weight_sum[active, None]
        recorded = np.array([source[v] for v in range(nVerts)])
        base_error = float(np.abs(positions - recorded).max())
        print(f"[E] independent LBS baseline max={base_error:.6e}")
        if not math.isfinite(base_error) or base_error > args.atol:
            return 1
        source = positions

    # logical influence id -> joint path (strip the .worldMatrix[n] suffix)
    names_by_id = {}
    for idx, src in influences_map.items():
        if src:
            names_by_id[idx] = src.split(".worldMatrix")[0]
    print("[E] logical ids with a source: %d (max id %d)"
          % (len(names_by_id), max_id))

    # ---------- chain selection (same rule as the plugin) -------------
    # Everything below is indexed by logical influence id, matching w's columns.
    boneWeight = w.sum(axis=0)
    # Resolve every influence to its full DAG path; connectionInfo only gives
    # the short name, while listRelatives returns long paths.
    full_by_id = {}
    for idx, name in names_by_id.items():
        found = mc.ls(name, long=True)
        if found:
            full_by_id[idx] = found[0]
    id_by_full = {full: idx for idx, full in full_by_id.items()}
    parents = {}
    for b, full in full_by_id.items():
        par = mc.listRelatives(full, parent=True, type="joint", fullPath=True)
        if par and par[0] in id_by_full:
            parents[b] = id_by_full[par[0]]

    order_limit = max_id + 1
    tails = []
    for b in range(order_limit):
        if b >= len(boneWeight) or boneWeight[b] <= 1e-6:
            continue
        if any(parents.get(o) == b and o < len(boneWeight)
               and boneWeight[o] > 1e-6 for o in range(order_limit)):
            continue
        tails.append(b)

    print("[E] parents=%d weighted=%d tails=%d"
          % (len(parents), int((boneWeight > 1e-6).sum()), len(tails)))
    print("[E] tails=%r" % tails)
    for t in tails[:6]:
        print("[E]   tail %d (%s) parent=%r"
              % (t, names_by_id.get(t, "?"), parents.get(t)))

    chains = []
    for tail in tails:
        order = []
        cur = tail
        guard = 0
        while cur is not None and guard < 64:
            guard += 1
            order.append(cur)
            nxt = parents.get(cur)
            if nxt is None or boneWeight[nxt] <= 1e-6:
                break
            cur = nxt
        order.reverse()
        if len(order) < 3:
            continue
        chains.append(order)
    print("[E] chains=%d  sizes=%s"
          % (len(chains), [len(c) for c in chains]))
    for c in chains:
        print("[E]   chain ids=%s" % [names_by_id.get(b, str(b)) for b in c])

    required_pair_by_chain = None
    if args.require_double:
        child_ids = set()
        for plug, _ in rotations:
            matches = mc.ls(plug.rsplit(".", 1)[0], long=True) or []
            if len(matches) != 1 or matches[0] not in id_by_full:
                print(f"[E] Required hinge has no unique influence ID: {plug}")
                return 1
            child_ids.add(id_by_full[matches[0]])
        required_pair_by_chain = {
            (order[0], order[-1]): {order.index(child) for child in child_ids}
            for order in chains if len(child_ids) == 2 and child_ids.issubset(order[1:-1])
        }
        if not required_pair_by_chain:
            print(f"[E] Expected both children {sorted(child_ids)} internal to one chain.")
            return 1
        print(f"[D] required hinges by (head,tail): {required_pair_by_chain}")

    # Bind origins and current pivots must come from the same matrix source.
    chain_bones = {b for chain in chains for b in chain}
    missing = chain_bones - (matrix_rows.keys() if use_dump_matrices else bones.keys())
    if missing:
        print(f"[E] missing matrix records for logical influence IDs {sorted(missing)}")
        return 1
    for bone_id in sorted(chain_bones):
        if use_dump_matrices:
            pre, posed = matrix_rows[bone_id]
            bone = bones.setdefault(bone_id, {})
            bone["linear"] = (pre @ posed)[:3, :3]
        else:
            pre = np.asarray(mc.getAttr(f"{skin}.bindPreMatrix[{bone_id}]")).reshape(4, 4)
            posed = np.asarray(mc.getAttr(f"{skin}.matrix[{bone_id}]")).reshape(4, 4)
            bone = bones[bone_id]
            pre_error = float(np.abs(pre[:3, :3] - bone["B"]).max())
            pose_error = float(np.abs(posed[:3, :3] - bone["M"]).max())
            if (not all(map(math.isfinite, (pre_error, pose_error))) or
                    max(pre_error, pose_error) > args.atol):
                print(f"[E] matrix disagrees with call {dump_call}: bone={bone_id} "
                      f"bindPreError={pre_error:.6e} poseError={pose_error:.6e}")
                return 1
            bone["linear"] = bone["B"] @ bone["M"]
        bone["bind_pivot"] = np.linalg.inv(pre)[3, :3]
        bone["pose_pivot"] = posed[3, :3]

    # ---------- build chain caches ------------------------------------
    CACHE = []
    for order in chains:
        pivots = np.array([bones[b]["bind_pivot"] for b in order])
        cum = np.zeros(len(order))
        for i in range(1, len(order)):
            cum[i] = cum[i - 1] + np.linalg.norm(pivots[i] - pivots[i - 1])
        if cum[-1] < 1e-9:
            continue

        # vertices owned by this chain
        idx = [v for v in verts if w[v, order].sum() > 1e-6]
        if not idx:
            continue
        ids = np.array(idx)
        Wc = w[ids][:, order].sum(axis=1)
        pts = np.array([verts[v]["bind"] for v in idx])

        hinges = []
        for h in range(1, len(order) - 1):
            seg_in = pivots[h] - pivots[h - 1]
            seg_out = pivots[h + 1] - pivots[h]
            lin = np.linalg.norm(seg_in)
            lout = np.linalg.norm(seg_out)
            if lin < 1e-7 or lout < 1e-7:
                continue
            axis = seg_out / lout
            scale = min(lin, lout)

            # radius: weighted median of the radial (perpendicular) distance
            radial = np.cross(pts - pivots[h], axis)
            dist = np.linalg.norm(radial, axis=1)
            along = (pts - pivots[h]) @ axis
            infl = w[ids, order[h]]
            k = infl / (1.0 + (along / scale) ** 2)
            ok = (infl > 1e-8) & (k > 1e-12)
            if not ok.any():
                continue
            d = dist[ok]
            kk = np.maximum(k[ok], 0.0)          # kernel weights are nonnegative
            o = np.argsort(d)
            d, kk = d[o], kk[o]
            c = np.cumsum(kk)
            if float(c[-1]) <= 0.0:
                continue
            target = float(c[-1]) * 0.5
            pos = int(np.searchsorted(c, target, side="left"))
            pos = min(max(pos, 0), len(d) - 1)
            radius = float(d[pos])
            if radius < 1e-8:
                continue

            # frame: axis, least-aligned world basis, cross
            least = int(np.argmin(np.abs(axis)))
            ref = np.zeros(3)
            ref[least] = 1.0
            y = ref - axis * (ref @ axis)
            y /= np.linalg.norm(y)
            z = np.cross(axis, y)
            F = np.array([axis, y, z])

            # L / downstream / true-ref per vertex
            best_d = np.full(len(ids), np.inf)
            best_arc = np.zeros(len(ids))
            for s in range(1, len(order)):
                a, b = pivots[s - 1], pivots[s]
                ab = b - a
                l2 = ab @ ab
                t = np.clip(((pts - a) @ ab) / l2, 0.0, 1.0) if l2 > 1e-18 else 0.0
                proj = a + t[:, None] * ab
                d2 = ((pts - proj) ** 2).sum(axis=1)
                better = d2 < best_d
                best_d[better] = d2[better]
                best_arc[better] = cum[s - 1] + (cum[s] - cum[s - 1]) * t[better]

            s_coord = best_arc - cum[h]
            off = pts - pivots[h]
            ly = off @ y
            lz = off @ z
            L = np.stack([s_coord / radius, ly / radius, lz / radius], axis=1)

            # downstream includes the hinge's own bone
            down_w = w[ids][:, order[h:]].sum(axis=1)
            downstream = np.clip(down_w / np.maximum(Wc, 1e-12), 0.0, 1.0)

            refvec = s_coord[:, None] * axis + ly[:, None] * y + lz[:, None] * z
            truevec = off
            diff = truevec - refvec
            support = np.ones(len(ids))
            if local_support:
                def smoothstep(value):
                    t = np.clip(value, 0.0, 1.0)
                    return t*t*(3.0-2.0*t)
                extent = np.minimum(np.where(s_coord < 0, lin, lout), HALF * radius)
                local_weight = w[ids][:, order[h-1:h+2]].sum(axis=1)
                support = (smoothstep((1.0 - np.abs(s_coord) / extent) / 0.4)
                           * smoothstep(2.5 - np.sqrt(best_d) / radius)
                           * smoothstep(local_weight / Wc))

            hinges.append({
                "h": h, "parent": order[h - 1], "child": order[h],
                "R": radius, "F": F, "L": L, "downstream": downstream,
                "positive": s_coord >= 0.0, "diff": diff, "support": support,
            })

        CACHE.append({"order": order, "ids": ids, "Wc": Wc, "hinges": hinges})
        print("[E] chain %s: vertices=%d hinges=%d"
              % ([names_by_id.get(b, str(b)) for b in order], len(ids), len(hinges)))

    # ---------- evaluate ----------------------------------------------
    acc = np.zeros((len(verts), 3))
    total = np.zeros(len(verts))
    vert_list = sorted(verts)
    pos_of = {v: i for i, v in enumerate(vert_list)}
    hinge_deltas = []
    python_hinges, python_chains = {}, {}
    analytic_hinges = set()

    for ch in CACHE:
        head, tail = ch["order"][0], ch["order"][-1]
        ids = ch["ids"]
        Wc = ch["Wc"]
        dsum = np.zeros((len(ids), 3))
        trace_rows = [
            j for j, vertex in enumerate(ids)
            if vertex in trace_vertices
            and (args.trace_chain_tail is None or tail == args.trace_chain_tail)
        ]
        for hg in ch["hinges"]:
            pb, cb = hg["parent"], hg["child"]
            P = bones[pb]["linear"]
            C = bones[cb]["linear"]
            try:
                Pinv = np.linalg.inv(P)
            except np.linalg.LinAlgError:
                continue
            F = hg["F"]
            rel = F @ C @ Pinv @ F.T
            u, singular_values, vt = np.linalg.svd(rel)
            rot = u @ vt
            if preview_parity:
                maya_rotation = np.eye(4)
                maya_rotation[:3, :3] = rot
                quat = om.MTransformationMatrix(
                    om.MMatrix(maya_rotation.ravel().tolist())
                ).rotation(asQuaternion=True)
                q = (quat.x, quat.y, quat.z, quat.w)
            else:
                q = quat_from_matrix(rot)
            bend, twist, direction = read_rotation(q, 0.0, 0.0)
            active = max(abs(bend), abs(twist)) >= 1e-8
            if args.trace_vertex and trace_rows:
                rel_from_old_order = (F @ C.T @ P @ F.T).T
                rel_from_transpose_inverse = F @ C @ P.T @ F.T
                parent_ortho_error = float(np.abs(P @ P.T - np.eye(3)).max())
                order_error = float(np.abs(rel - rel_from_old_order).max())
                inverse_error = float(np.abs(rel - rel_from_transpose_inverse).max())
                projection_error = float(np.abs(rel - rot).max())
                print(f"[RH] call={dump_call} chain={head}->{tail} h={hg['h']} "
                      f"parentId={pb} childId={cb} active={int(active)} "
                      f"parentOrthoError={parent_ortho_error:.17g} "
                      f"rowOrderError={order_error:.17g} "
                      f"transposeInverseError={inverse_error:.17g} "
                      f"rotationProjectionError={projection_error:.17g} "
                      f"detP={np.linalg.det(P):.17g} detRel={np.linalg.det(rel):.17g} "
                      f"bend={bend:.17g} twist={twist:.17g} dir={direction:.17g}")
                print("[RH]   relativeSingularValues=(%.17g,%.17g,%.17g)" % tuple(singular_values))
                for name, matrix in (("P_row", P), ("C_row", C), ("F", F),
                                     ("rel_row", rel), ("rot_row", rot),
                                     ("transpose_inverse_as_row", rel_from_transpose_inverse),
                                     ("old_cpp_order_as_row", rel_from_old_order)):
                    values = ",".join(format(x, ".17g") for x in matrix.flat)
                    print(f"[RH]   {name}=({values})")
                print("[RH]   q=(%.17g,%.17g,%.17g,%.17g)" % q)
            if not active:
                continue

            R = hg["R"]
            L = hg["L"]
            inside = (np.abs(L[:, 0]) < HALF) & (hg["support"] > 0.0)

            shaped = np.zeros((len(ids), 3))
            if inside.any():
                elbow = Elbow(bend, twist, direction)
            for i in np.flatnonzero(inside):
                shaped[i] = np.asarray(elbow.point(np.array(L[i])),
                                       dtype=float).ravel()[:3]

            # shapedBind = (shaped * R) @ F      (F's rows are the basis)
            shapedBind = (shaped * R) @ F
            o = bones[cb]["pose_pivot"]
            analytic = shapedBind @ P + o

            # branch correction: (true - ref) taken through the parent or the
            # child linear part, depending on which side of the hinge the
            # vertex sits on
            diff = hg["diff"]                      # already true - ref
            corr = np.where(hg["positive"][:, None],
                            diff @ C, diff @ P)
            pos = analytic + corr

            # baseH = rigid0 + downstream * (rigid1 - rigid0)
            #   truevec = vertex - hinge bind pivot
            truevec = diff + (L[:, 0] * R)[:, None] * F[0] + \
                              (L[:, 1] * R)[:, None] * F[1] + \
                              (L[:, 2] * R)[:, None] * F[2]
            r0 = truevec @ P + o
            r1 = truevec @ C + o
            baseH = r0 + hg["downstream"][:, None] * (r1 - r0)

            # outside the analytic window the rigid branch point is used
            rigid = np.where(hg["positive"][:, None], r1, r0)
            analytic_pos = pos                     # keep the analytic candidate
            pos = np.where(inside[:, None], analytic_pos, rigid)

            delta = (pos - baseH) * hg["support"][:, None]
            if local_support:
                pos = baseH + delta
            hinge_deltas.append((ch["order"][0], hg["h"], bend, twist,
                                 float(np.abs(delta).max())))

            # per-vertex trace for the two diagnostic vertices
            for j in trace_rows:
                v = ids[j]
                print(f"[P] call={dump_call} v={v} chain={head}->{tail} h={hg['h']} "
                      f"parentId={pb} childId={cb} R={R:.17g}")
                if inside[j]:
                    print("[P]   shaped=(%.17g,%.17g,%.17g)" % tuple(shaped[j]))
                else:
                    print("[P]   shaped=skipped (rigid branch)")
                print("[P]   L=(%+.12g, %+.12g, %+.12g) downstream=%.12g"
                      % (L[j][0], L[j][1], L[j][2], hg["downstream"][j]))
                print("[P]   bend=%+.9f twist=%+.9f dir=%+.9f inside=%s pos=%s"
                      % (bend, twist, direction, bool(inside[j]),
                         bool(hg["positive"][j])))
                print("[P]   shapedBind=(%+.12g, %+.12g, %+.12g)"
                      % tuple(shapedBind[j]))
                print("[P]   analytic  =(%+.12g, %+.12g, %+.12g)"
                      % tuple(analytic[j]))
                print("[P]   corr      =(%+.12g, %+.12g, %+.12g)"
                      % tuple(corr[j]))
                print("[P]   pos       =(%+.12g, %+.12g, %+.12g)"
                      % tuple(pos[j]))
                print("[P]   analyticCand=(%+.12g, %+.12g, %+.12g) rigid=(%+.12g, %+.12g, %+.12g) selected=%s"
                      % (analytic_pos[j][0], analytic_pos[j][1],
                         analytic_pos[j][2], rigid[j][0], rigid[j][1],
                         rigid[j][2],
                         "analytic" if inside[j] else "rigid"))
                print("[P]   rigid0    =(%+.12g, %+.12g, %+.12g)" % tuple(r0[j]))
                print("[P]   rigid1    =(%+.12g, %+.12g, %+.12g)" % tuple(r1[j]))
                print("[P]   baseH     =(%+.12g, %+.12g, %+.12g)"
                      % tuple(baseH[j]))
                print("[P]   delta     =(%+.12g, %+.12g, %+.12g)"
                      % tuple(delta[j]))

            if cpp_trace is not None:
                for j, v in enumerate(ids):
                    key = (int(v), head, tail, hg["h"])
                    python_hinges[key] = delta[j]
                    if inside[j]:
                        analytic_hinges.add(key)
            dsum += delta

        for j, v in enumerate(ids):
            if cpp_trace is not None:
                python_chains[(int(v), head, tail)] = (Wc[j], *dsum[j])
            acc[pos_of[v]] += Wc[j] * dsum[j]
            total[pos_of[v]] += Wc[j]

    # ---------- compose and compare -----------------------------------
    errs = []
    worst = None
    for v in vert_list:
        i = pos_of[v]
        rec = source[v] + acc[i] / max(1.0, total[i])
        e = float(np.abs(rec - verts[v]["point"]).max())
        errs.append(e)
        if worst is None or e > worst[0]:
            worst = (e, v, rec, verts[v]["point"], total[i])
    errs = np.array(errs)

    print("[E] ---- final comparison ----")
    e, v, rec, cpp, tot = worst
    print("[E] worst vertex=%d  max=|py-cpp|=%.6e  total=%.9f" % (v, e, tot))
    print("[E]   py   = (%+.15g, %+.15g, %+.15g)" % tuple(rec))
    print("[E]   cpp  = (%+.15g, %+.15g, %+.15g)" % tuple(cpp))
    print("[E]   delta= (%+.3e, %+.3e, %+.3e)" % tuple(rec - cpp))
    print("[E] errors: max=%.3e p99=%.3e median=%.3e zero(<1e-9)=%d/%d"
          % (errs.max(), np.percentile(errs, 99), np.median(errs),
             int((errs < 1e-9).sum()), len(errs)))
    print("[E] hinges evaluated: %d" % len(hinge_deltas))
    passed = bool(np.isfinite(errs).all()) and e <= args.atol
    if cpp_trace is not None:
        trace_passed = compare_trace(python_hinges, python_chains, *cpp_trace,
                                     analytic_hinges, required_pair_by_chain, args.atol)
        passed = passed and trace_passed
    print("[E] %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


def quat_from_matrix(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s, 0.25 * s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s,
                (m[2][1] - m[1][2]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s,
                (m[0][2] - m[2][0]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s,
            (m[1][0] - m[0][1]) / s)


if __name__ == "__main__":
    sys.exit(main())
