# -*- coding: utf-8 -*-
r"""Fit the longitudinal compression ratio against a signed depth.

For each of the six longitudinal edge groups (97-98 ... 102-103) and each of the
80 columns, measure

    ratio = target length / bind length

where the target length comes from the preview. Then compute, for each bind
edge, a signed depth: how far its midpoint sits from the cross-section's neutral
layer, measured toward the elbow pit and normalised by the local section radius.

Check whether that single variable explains the ratio, at 140 degrees first and
then at 118 and 147 to see whether the relation holds across bend.

    mayapy tests/ratio_fit.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import redline_shape as rs  # noqa: E402

SCENE = r"D:\maya2024\scenes\ndj\test09.ma"
CASE = r"D:\tmp\ocd_case3.json"
SKIN = "optimizedSkinCluster1"
CHILD = "L_Ankle_jnt"
SIDES, RINGS = 80, 201
LO_RING, HI_RING = 97, 103
ANGLES = (118.0, 140.0, 147.0)


def main():
    import maya.standalone
    maya.standalone.initialize(name="python")
    try:
        import maya.cmds as mc
        import maya.api.OpenMaya as om

        mc.loadPlugin("optimizedSkinningPlugin.mll", quiet=True)
        mc.file(SCENE, open=True, force=True)

        with open(CASE, encoding="utf-8") as fh:
            case = json.load(fh)
        bind = np.asarray(case["mesh"]["bindPoints"], float)
        n = len(bind)
        src = mc.listRelatives("pCylinderTarget", shapes=True,
                               noIntermediate=True, fullPath=True)[0]
        prev = mc.listRelatives("case3LiveOutlinePreview1", shapes=True,
                                noIntermediate=True, fullPath=True)[0]

        def read(sh):
            for _ in range(2):
                mc.dgeval(sh)
                mc.refresh(force=True)
            s = om.MSelectionList()
            s.add(sh)
            return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
                s.getDagPath(0)).getPoints(om.MSpace.kObject)])

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned
        ring_st = bind[aligned, 0].mean(axis=1)

        # ---- geometry of one ring in bind space ----
        # neutral layer = centroid of the ring; pit direction = away from it
        # toward the vertex with max y (the pit side); radius = mean norm
        def ring_frame(k):
            ids = aligned[k]
            pts = bind[ids, :2]
            center = pts.mean(axis=0)
            rad = np.linalg.norm(pts - center, axis=1)
            return ids, center, float(rad.mean()), float(rad.max())

        # collect: for each edge group g and column c,
        #   depth = signed distance of the edge midpoint from the neutral axis
        #           along the pit normal, normalised by ring radius
        #   ratio = preview length / bind length
        rows = []
        for ang in ANGLES:
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            pv = read(prev)
            for g in range(HI_RING - LO_RING - 1):     # 5 inner edge groups
                k = LO_RING + g
                ids0, c0, r0, rmax0 = ring_frame(k)
                ids1, c1, r1, rmax1 = ring_frame(k + 1)
                for c in range(SIDES):
                    a = int(aligned[k, c])
                    b = int(aligned[k + 1, c])
                    l_bind = np.linalg.norm(bind[b, :2] - bind[a, :2])
                    l_tgt = np.linalg.norm(pv[b, :2] - pv[a, :2])
                    if l_bind < 1e-9:
                        continue
                    mid = 0.5 * (bind[a, :2] + bind[b, :2])
                    ctr = 0.5 * (c0 + c1)
                    rad = 0.5 * (r0 + r1)
                    # pit normal: from centroid toward the pit vertex
                    pit = bind[ids0[np.argmax(bind[ids0, 1])], :2]
                    nrm = pit - c0
                    nn = np.linalg.norm(nrm)
                    if nn < 1e-9:
                        continue
                    nrm /= nn
                    depth = float((mid - ctr) @ nrm) / max(rad, 1e-9)
                    rows.append((ang, k, c, depth, l_tgt / l_bind, l_bind,
                                 l_tgt))

        data = np.array(rows, dtype=float)
        print("samples %d  (angles x edge groups x columns)" % len(data))

        for ang in ANGLES:
            sel = data[data[:, 0] == ang]
            print("\n" + "=" * 70)
            print("angle %.0f   samples %d" % (ang, len(sel)))
            d = sel[:, 3]
            r = sel[:, 4]
            print("  depth range %.3f .. %.3f   ratio range %.3f .. %.3f"
                  % (d.min(), d.max(), r.min(), r.max()))
            # correlation
            if len(sel) > 3:
                cc = np.corrcoef(d, r)[0, 1]
                print("  corr(depth, ratio) = %+.4f" % cc)
            # fit a quadratic in depth weighted by bind length
            w = sel[:, 5]
            A = np.column_stack([np.ones_like(d), d, d * d])
            Wm = np.diag(w)
            coef, *_ = np.linalg.lstsq(A * w[:, None] ** 0.5,
                                       r * w ** 0.5, rcond=None)
            pred = A @ coef
            resid = r - pred
            print("  fit  ratio = %.4f + %.4f d + %.4f d^2"
                  % (coef[0], coef[1], coef[2]))
            print("  residual rms %.4f  max %.4f" % (
                float(np.sqrt(np.average(resid ** 2, weights=w))),
                float(np.abs(resid).max())))

            # per edge group: does one depth explain both sides?
            print("  per edge group: depth vs ratio at symmetric columns")
            for g in range(HI_RING - LO_RING - 1):
                k = LO_RING + g
                gs = sel[sel[:, 1] == k]
                if len(gs) == 0:
                    continue
                # split by depth sign
                near = gs[gs[:, 3] > 0.2]
                side = gs[np.abs(gs[:, 3]) < 0.2]
                far = gs[gs[:, 3] < -0.2]
                def stat(x):
                    if len(x) == 0:
                        return "   n/a"
                    return ("n=%2d ratio %.3f d %.2f"
                            % (len(x), x[:, 4].mean(), x[:, 3].mean()))
                print("    %d->%d  pit[%s]  side[%s]  far[%s]"
                      % (k, k + 1, stat(near), stat(side), stat(far)))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())
