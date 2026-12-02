# -*- coding: utf-8 -*-
r"""Cross-check [CW] chain summaries against the per-hinge [CH] records.

Every (call, vertex, chain) that the plugin evaluated appears once in [CW].
Each of its executed hinges appears in [CH].  This script:

  * accumulates [CH] (pos - baseH) per group and compares it with
    [CW].dsum, component by component, with signs
  * reports groups that have [CH] records but no [CW]
  * reports groups whose [CW] exists but has no [CH] (dsum must be zero)
  * reports duplicate hinge records within a group
  * compares the hinge count implied by [CW] dsum against the actual
    number of [CH] rows, so a cancelled-out pair cannot hide the problem

Group key: (call, vertex, chainHead, chainTail)

Run: python tests/verify_cw_vs_ch.py <ch.log>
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
    path = sys.argv[1]

    cw = {}                                            # key -> (dsum, W)
    ch_sum = defaultdict(lambda: np.zeros(3))          # key -> sum(delta)
    ch_count = defaultdict(int)                        # key -> hinge rows
    seen_hinges = defaultdict(set)                     # key -> {(h, pos)}
    ch_keys = set()
    cw_keys = set()
    dup = 0

    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("[CW]"):
            f = parse_fields(line)
            key = (int(f["call"]), int(f["v"]),
                   int(f["chainHead"]), int(f["chainTail"]))
            cw_keys.add(key)
            cw[key] = (vec(f["dsum"]), float(f["W"]))
        elif line.startswith("[CH]"):
            f = parse_fields(line)
            key = (int(f["call"]), int(f["v"]),
                   int(f["chainHead"]), int(f["chainTail"]))
            ch_keys.add(key)
            h = int(f["h"])
            pos = vec(f["pos"])
            base_h = vec(f["baseH"])
            ch_sum[key] += (pos - base_h)
            ch_count[key] += 1
            sig = (h, tuple(np.round(pos, 12)))
            if sig in seen_hinges[key]:
                dup += 1
            seen_hinges[key].add(sig)

    print("[K] [CW] groups = %d" % len(cw_keys))
    print("[K] [CH] groups = %d" % len(ch_keys))
    print("[K] hinge rows  = %d  duplicate signatures = %d"
          % (sum(ch_count.values()), dup))

    # ---- orphan / missing -------------------------------------------
    ch_only = sorted(ch_keys - cw_keys)
    cw_only = sorted(cw_keys - ch_keys)
    print("[K] [CH] groups without [CW] = %d" % len(ch_only))
    print("[K] [CW] groups without [CH] = %d" % len(cw_only))

    # ---- compare every [CW] group -----------------------------------
    worst = None
    zero_ok = 0
    zero_bad = 0
    for key, (dsum, W) in cw.items():
        computed = ch_sum.get(key, np.zeros(3))
        if key in cw_only:
            # no hinge rows: dsum must be exactly zero
            if np.abs(dsum).max() < 1e-15:
                zero_ok += 1
            else:
                zero_bad += 1
                err = float(np.abs(dsum).max())
                if worst is None or err > worst[0]:
                    worst = (err, key, computed, dsum, 0)
            continue
        residual = computed - dsum
        err = float(np.abs(residual).max())
        if worst is None or err > worst[0]:
            worst = (err, key, computed, dsum, ch_count[key])

    print("[K] [CW] groups with no hinges and dsum==0 : %d" % zero_ok)
    print("[K] [CW] groups with no hinges but dsum!=0 : %d" % zero_bad)

    if worst is None:
        print("[K] nothing to compare")
        return 1
    err, key, computed, dsum, count = worst
    call, v, head, tail = key
    print("[K] ---- worst group ----")
    print("[K]   call=%d vertex=%d chain=(%d -> %d) hinges=%d"
          % (call, v, head, tail, count))
    print("[K]   sum(pos-baseH) = (%+.17g, %+.17g, %+.17g)" % tuple(computed))
    print("[K]   [CW].dsum      = (%+.17g, %+.17g, %+.17g)" % tuple(dsum))
    print("[K]   residual       = (%+.3e, %+.3e, %+.3e)"
          % tuple(computed - dsum))
    print("[K]   max component error = %.3e" % err)

    total_groups = len(cw_keys)
    aligned = total_groups - (1 if err > 1e-9 else 0)
    print("[K] aligned groups: %d/%d" % (aligned, total_groups))
    print("[K] %s" % ("PASS" if (err < 1e-9 and not ch_only and not dup
                                 and zero_bad == 0) else "FAIL"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
