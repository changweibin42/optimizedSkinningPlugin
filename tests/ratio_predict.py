# -*- coding: utf-8 -*-
r"""Can the fitted ratio law predict another angle?

Fit on 140 degrees, evaluate on 118 and 147 (and interpolated 130), reporting the
prediction error on the ratio itself and on the resulting edge length. Also fits
the coefficients as linear functions of the bend angle and reports the same, so
it is clear which form is usable.

    mayapy tests/ratio_predict.py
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
FIT_ON = 140.0
TEST_ON = (118.0, 130.0, 147.0)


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

        def read(sh):
            for _ in range(2):
                mc.dgeval(sh)
                mc.refresh(force=True)
            s = om.MSelectionList()
            s.add(sh)
            return np.asarray([[p.x, p.y, p.z] for p in om.MFnMesh(
                s.getDagPath(0)).getPoints(om.MSpace.kObject)])

        def inject(offsets):
            mc.setAttr(SKIN + ".algorithmType", 8)
            mc.setAttr(SKIN + ".corFitOffsets",
                       [float(v) for v in offsets.reshape(-1)],
                       type="doubleArray")
            mc.refresh(force=True)
            return read(src)

        shape = rs.RedlineShape(bind)
        aligned = shape.aligned

        def ring_frame(k):
            ids = aligned[k]
            pts = bind[ids, :2]
            center = pts.mean(axis=0)
            rad = np.linalg.norm(pts - center, axis=1)
            pit_id = ids[int(np.argmax(bind[ids, 1]))]
            nrm = bind[pit_id, :2] - center
            nn = np.linalg.norm(nrm)
            return ids, center, float(rad.mean()), (nrm / nn if nn > 1e-9
                                                    else np.array([0.0, 1.0]))

        frames = {k: ring_frame(k) for k in range(LO_RING, HI_RING + 1)}

        def collect(ang):
            mc.setAttr(CHILD + ".rotateZ", ang)
            mc.refresh(force=True)
            mc.setAttr(SKIN + ".algorithmType", 0)
            mc.refresh(force=True)
            p0 = read(src)
            mc.setAttr(SKIN + ".algorithmType", 5)
            mc.refresh(force=True)
            p5 = read(src)
            star = shape(p5, p0, ang)
            out = []
            for g in range(HI_RING - LO_RING - 1):
                k = LO_RING + g
                ids0, c0, r0, nrm = frames[k]
                ids1, c1, r1, _ = frames[k + 1]
                ctr = 0.5 * (c0 + c1)
                rad = 0.5 * (r0 + r1)
                for c in range(SIDES):
                    a = int(aligned[k, c])
                    b = int(aligned[k + 1, c])
                    l_bind = np.linalg.norm(bind[b, :2] - bind[a, :2])
                    if l_bind < 1e-9:
                        continue
                    l_tgt = np.linalg.norm(star[b, :2] - star[a, :2])
                    mid = 0.5 * (bind[a, :2] + bind[b, :2])
                    depth = float((mid - ctr) @ nrm) / max(rad, 1e-9)
                    out.append((depth, l_tgt / l_bind, l_bind, l_tgt))
            return np.array(out)

        data = {ang: collect(ang) for ang in (FIT_ON,) + TEST_ON}

        def fit(d):
            A = np.column_stack([np.ones(len(d)), d[:, 0], d[:, 0] ** 2])
            w = d[:, 2]
            coef, *_ = np.linalg.lstsq(A * w[:, None] ** 0.5,
                                       d[:, 1] * w ** 0.5, rcond=None)
            return coef

        def evaluate(coef, d):
            A = np.column_stack([np.ones(len(d)), d[:, 0], d[:, 0] ** 2])
            pred = A @ coef
            err = d[:, 1] - pred
            w = d[:, 2]
            rms = float(np.sqrt(np.average(err ** 2, weights=w)))
            len_err = float(np.sqrt(np.average((err * d[:, 2]) ** 2, weights=w)))
            return rms, len_err, float(np.abs(err).max())

        base = data[FIT_ON]
        coef140 = fit(base)
        print("fit on %.0f deg: a %.4f  b %.4f  c %.4f"
              % (FIT_ON, coef140[0], coef140[1], coef140[2]))
        print("\nA) apply the 140 deg law directly to other angles "
              "(assumes the ratio is pose independent)")
        print("%7s %10s %10s %10s" % ("angle", "ratio_rms", "len_rms", "ratio_max"))
        for ang in TEST_ON:
            rms, len_rms, mx = evaluate(coef140, data[ang])
            print("%7.1f %10.4f %10.4f %10.4f" % (ang, rms, len_rms, mx))

        # B) coefficients as a linear function of the bend angle
        print("\nB) fit coefficients linearly in the bend angle")
        angs = sorted(data.keys())
        coefs = np.array([fit(data[a]) for a in angs])
        deg = np.array(angs, float)
        lin = [np.polyfit(deg, coefs[:, i], 1) for i in range(3)]
        for i in range(3):
            print("  coef[%d](deg) = %.6f * deg %+.4f  (per-degree %.2e)"
                  % (i, lin[i][0], lin[i][1], lin[i][0]))
        # leave-one-out: predict the held-out angle from the other two
        print("\n  leave-one-out prediction")
        print("%7s %10s %10s %10s" % ("held", "ratio_rms", "len_rms", "ratio_max"))
        for hold in angs:
            train = [a for a in angs if a != hold]
            cf = np.array([fit(data[a]) for a in train])
            dg = np.array(train, float)
            cpred = [np.polyval(np.polyfit(dg, cf[:, i], 1), hold)
                     for i in range(3)]
            rms, len_rms, mx = evaluate(np.array(cpred), data[hold])
            print("%7.1f %10.4f %10.4f %10.4f" % (hold, rms, len_rms, mx))

        # C) what do the raw lengths look like vs the prediction
        print("\nC) edge length check at the pit column, group 99->100")
        for ang in angs:
            d = data[ang]
            sel = (d[:, 0] > 0.9) & (d[:, 2] > 0.045)
            if not sel.any():
                continue
            print("  %5.0f deg  n=%2d  bind %.5f  target %.5f  ratio %.4f"
                  % (ang, int(sel.sum()), d[sel, 2].mean(),
                     d[sel, 3].mean(), d[sel, 1].mean()))
        return 0
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    sys.exit(main())
