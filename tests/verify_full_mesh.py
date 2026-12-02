# -*- coding: utf-8 -*-
r"""Full-mesh verification of the C++ composition using its own [CH] records.

The plugin logs, per (call, vertex, chain, hinge):
    W, downstream, pos, baseH, rigid0, rigid1, delta
Python regroups them exactly like the plugin:
    d_sum_c = sum_h (pos_h - baseH_h)          per chain
    acc     = sum_c W_c * d_sum_c
    total   = sum_c W_c                        (once per chain)
    out     = src + acc / max(1, total)         src = V.base (DLB baseline)

Two checks are reported:
  A. per-hinge closure:  (pos - baseH) == delta
  B. final world point:  out vs V.point for every vertex

Run: mayapy tests/verify_full_mesh.py <ch.log> <mesh.log>
"""
import re
import sys
from collections import defaultdict

import numpy as np


def vec(text):
    return np.array([float(v) for v in text.strip("()").split(",")])


def parse_fields(line):
    fields = {}
    for m in re.finditer(r"(\w+)=(\([^)]*\)|\S+)", line):
        fields[m.group(1)] = m.group(2)
    return fields


def main():
    ch_path = sys.argv[1]
    mesh_path = sys.argv[2]

    # ---- V records ------------------------------------------------------
    verts = {}
    dump_call = None
    for line in open(mesh_path, encoding="utf-8", errors="replace"):
        if line.startswith("# vertices="):
            m = re.search(r"call=(\d+)", line)
            if m:
                dump_call = int(m.group(1))
            continue
        if not line.startswith("V "):
            continue
        p = line.split()
        verts[int(p[2])] = {
            "bind": vec("(" + p[3] + "," + p[4] + "," + p[5] + ")"),
            "base": vec("(" + p[6] + "," + p[7] + "," + p[8] + ")"),
            "total": float(p[9]),
            "point": vec("(" + p[10] + "," + p[11] + "," + p[12] + ")"),
        }
    print("[M] dump call=%s vertices=%d" % (dump_call, len(verts)))

    # ---- [CW] chain summaries (authoritative for total and d_sum) ------
    cw_acc = defaultdict(lambda: np.zeros(3))
    cw_total = defaultdict(float)
    cw_pairs = 0
    calls_seen = set()
    for line in open(ch_path, encoding="utf-8", errors="replace"):
        if not line.startswith("[CW]"):
            continue
        f = parse_fields(line)
        call = int(f["call"])
        if dump_call is not None and call != dump_call:
            continue
        calls_seen.add(call)
        v = int(f["v"])
        W = float(f["W"])
        dsum = vec(f["dsum"])
        cw_acc[v] += W * dsum
        cw_total[v] += W
        cw_pairs += 1

    print("[M] [CW] pairs=%d calls=%s" % (cw_pairs, sorted(calls_seen)))

    # ---- [CH] per-hinge closure (audit only) ---------------------------
    closure_bad = 0
    closure_worst = 0.0
    ch_hinges = 0
    for line in open(ch_path, encoding="utf-8", errors="replace"):
        if not line.startswith("[CH]"):
            continue
        f = parse_fields(line)
        call = int(f["call"])
        if dump_call is not None and call != dump_call:
            continue
        ch_hinges += 1
        residual = (vec(f["pos"]) - vec(f["baseH"])) - vec(f["delta"])
        err = float(np.abs(residual).max())
        if err > 1e-9:
            closure_bad += 1
            closure_worst = max(closure_worst, err)

    print("[M] closure A: (pos-baseH)==delta over %d hinges  bad=%d worst=%.3e"
          % (ch_hinges, closure_bad, closure_worst))

    # ---- compose --------------------------------------------------------
    worst = None
    for v, info in verts.items():
        rec = info["base"] + cw_acc[v] / max(1.0, cw_total[v])
        err = float(np.abs(rec - info["point"]).max())
        if worst is None or err > worst[0]:
            worst = (err, v, rec, info["point"], cw_total[v])

    err, v, rec, cpp, tot = worst
    print("[M] closure B: out == V.point")
    print("[M]   worst vertex=%d  max=|py-cpp|=%.6e  total=%.9f"
          % (v, err, tot))
    print("[M]   py   = (%+.15g, %+.15g, %+.15g)" % tuple(rec))
    print("[M]   cpp  = (%+.15g, %+.15g, %+.15g)" % tuple(cpp))
    print("[M]   delta= (%+.3e, %+.3e, %+.3e)" % tuple(rec - cpp))

    # distribution
    errors = []
    for v, info in verts.items():
        r = info["base"] + cw_acc[v] / max(1.0, cw_total[v])
        errors.append(float(np.abs(r - info["point"]).max()))
    errors = np.array(errors)
    print("[M] errors: max=%.3e  p99=%.3e  median=%.3e  zero(<1e-9)=%d/%d"
          % (errors.max(), np.percentile(errors, 99), np.median(errors),
             int((errors < 1e-9).sum()), len(errors)))
    passed = err < 1e-6
    print("[M] %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
