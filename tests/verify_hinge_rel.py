# -*- coding: utf-8 -*-
r"""Compare the single executed hinge (chain 0->22, parent 17, child 18).

Inputs come from the plugin dump B records, so both sides use the same
matrices.  The accepted preview works in row-vector convention, therefore:

    P_row = (B_parent @ M_parent)[:3,:3]
    C_row = (B_child  @ M_child )[:3,:3]
    rel_row = F @ C_row @ inv(P_row) @ F.T

and, as a cross-check, the column-vector form must be its transpose:

    rel_col = F @ inv(P_col) @ C_col @ F.T  ==  rel_row.T

Run: mayapy tests/verify_hinge_rel.py <mesh.log>
"""
import re
import sys

import numpy as np


def main():
    mesh_path = sys.argv[1]

    import maya.standalone
    maya.standalone.initialize(name="python")
    np.set_printoptions(precision=9, suppress=True)

    PREVIEW = r"D:\tmp\ocd_skin_support_preview.py"
    src = open(PREVIEW, encoding="utf-8").read()
    body = src[:src.index("lab = Lab()")]
    ns = {"__name__": "preview", "__file__": PREVIEW}
    exec(compile(body, PREVIEW, "exec"), ns)
    read_rotation = ns["read_rotation"]

    bones = {}
    hingeF = {}
    for line in open(mesh_path, encoding="utf-8", errors="replace"):
        if line.startswith("B "):
            p = line.split()
            v = [float(x) for x in p[2:]]
            bones[int(p[1])] = {
                "B": np.array(v[0:9]).reshape(3, 3),
                "M": np.array(v[9:18]).reshape(3, 3),
                "o": np.array(v[18:21]),
            }
        elif line.startswith("#   hinge slot=") and "child=18" in line:
            m = {}
            for key in ("parent", "child", "R"):
                g = re.search(key + r"=(-?[0-9.eE+]+)", line)
                if g:
                    m[key] = float(g.group(1))
            for key in ("axis", "y", "z"):
                g = re.search(key + r"=\(([^)]*)\)", line)
                if g:
                    m[key] = np.array([float(v) for v in g.group(1).split(",")])
            hingeF["child=18"] = m

    pb, cb = 17, 18
    P_row = (bones[pb]["B"] @ bones[pb]["M"])[:3, :3]
    C_row = (bones[cb]["B"] @ bones[cb]["M"])[:3, :3]
    h = hingeF["child=18"]
    R = h["R"]
    F = np.array([h["axis"], h["y"], h["z"]])

    print("[H] hinge %d -> %d  R=%.12g" % (pb, cb, R))
    print("[H] P_row = %s" % P_row.round(9).tolist())
    print("[H] C_row = %s" % C_row.round(9).tolist())
    print("[H] F     = %s" % F.round(9).tolist())

    rel_row = F @ C_row @ np.linalg.inv(P_row) @ F.T
    print("[H] rel_row = %s" % rel_row.round(9).tolist())

    # cross-check the column form must be the transpose
    P_col, C_col = P_row.T, C_row.T
    rel_col = F @ np.linalg.inv(P_col) @ C_col @ F.T
    print("[H] |rel_col - rel_row.T| max = %.3e"
          % np.abs(rel_col - rel_row.T).max())

    localX_row = rel_row @ np.array([1.0, 0.0, 0.0])       # row: e0 @ rel
    localX_col = np.array([1.0, 0.0, 0.0]) @ rel_col       # col: rel @ e0
    print("[H] row: rel_row @ e0 = %s" % localX_row.round(9).tolist())
    print("[H] col: e0 @ rel_col = %s" % localX_col.round(9).tolist())

    # The 3x3 that actually goes to the quaternion conversion.
    u, _, vt = np.linalg.svd(rel_row)
    rot_row = u @ vt
    print("[H] det(rot_row) = %+.12f" % np.linalg.det(rot_row))
    print("[H] rot_row (sent to quat, transposed) = %s"
          % rot_row.T.round(9).tolist())
    q_row = quat_from_matrix(rot_row.T)
    print("[H] (A) quat_from_matrix(rot_row.T) = "
          "(%.12f, %.12f, %.12f, %.12f)" % q_row)

    # alternative: do not transpose before converting
    q_alt = quat_from_matrix(rot_row)
    print("[H] (B) quat_from_matrix(rot_row)   = "
          "(%.12f, %.12f, %.12f, %.12f)" % q_alt)

    for label, q in (("A", q_row), ("B", q_alt)):
        qa = q
        if qa[3] < 0:
            qa = tuple(-c for c in qa)
        print("[H] %s w-positive  = (%.12f, %.12f, %.12f, %.12f)" % ((label,) + qa))
        print("[H] %s read_rotation -> bend=%.10f twist=%.10f dir=%.10f"
              % ((label,) + read_rotation(qa, 0.0, 0.0)))

    localX = rel_row @ np.array([1.0, 0.0, 0.0])
    print("[H] rel_row @ (1,0,0) = %s" % localX.round(9).tolist())

    q = q_row
    print("[H] read_rotation(A) -> bend=%.10f twist=%.10f dir=%.10f"
          % read_rotation(q, 0.0, 0.0))

    maya.standalone.uninitialize()
    return 0


def quat_from_matrix(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = pow(tr + 1.0, 0.5) * 2
        return ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s, 0.25 * s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = pow(1.0 + m[0][0] - m[1][1] - m[2][2], 0.5) * 2
        return (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s,
                (m[2][1] - m[1][2]) / s)
    if m[1][1] > m[2][2]:
        s = pow(1.0 + m[1][1] - m[0][0] - m[2][2], 0.5) * 2
        return ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s,
                (m[0][2] - m[2][0]) / s)
    s = pow(1.0 + m[2][2] - m[0][0] - m[1][1], 0.5) * 2
    return ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s,
            (m[1][0] - m[0][1]) / s)


if __name__ == "__main__":
    sys.exit(main())
