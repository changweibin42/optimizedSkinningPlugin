# -*- coding: utf-8 -*-
r"""Verify the C++ composition from its own [CH] records, one call at a time.

Correct order (matches the plugin):
    src = vertex base (the full-mesh DLB baseline)
    acc = sum over chains of  W_c * d_sum_c
    d_sum_c = sum over applied hinges of  (pos_h - baseH_h)
    out = src + acc / max(1, total)          <-- only acc is divided

Pairing key: callId + vertexId.  Chain grouping uses chainHead (the first
bone id of the chain), which is stable within one call.

Run: mayapy tests/verify_ch_composition.py <ch.log> <v.log> [vertex]
"""
import re
import sys
from collections import defaultdict

import numpy as np


def vec(text):
    return np.array([float(v) for v in text.strip("()").split(",")])


def main():
    ch_path = sys.argv[1]
    only_vertex = int(sys.argv[3]) if len(sys.argv) > 3 else None

    # ---- [CH] records ---------------------------------------------------
    chains = defaultdict(lambda: defaultdict(lambda: {
        "d_sum": np.zeros(3), "W": None, "hinges": 0}))
    for line in open(ch_path, encoding="utf-8", errors="replace"):
        if not line.startswith("[CH]"):
            continue
        fields = {}
        for m in re.finditer(r"(\w+)=(\([^)]*\)|[^ ]+)", line):
            fields[m.group(1)] = m.group(2)
        call = int(fields["call"])
        v = int(fields["v"])
        if only_vertex is not None and v != only_vertex:
            continue
        head = int(fields["chainHead"])
        W = float(fields["W"])
        pos = vec(fields["pos"])
        base_h = vec(fields["baseH"])
        delta = vec(fields["delta"])
        entry = chains[(call, v)][head]
        entry["W"] = W
        entry["d_sum"] = entry["d_sum"] + (pos - base_h)
        entry["hinges"] += 1
        # per-hinge closure: pos - baseH must equal the logged delta
        residual = (pos - base_h) - delta
        if np.abs(residual).max() > 1e-9:
            print("[X] call=%d v=%d h-chain=%d pos-baseH != delta  max=%.3e"
                  % (call, v, head, np.abs(residual).max()))

    print("[CH] (call, vertex) pairs: %d" % len(chains))

    for (call, v), per_chain in sorted(chains.items()):
        total = 0.0
        acc = np.zeros(3)
        print("[CH] ---- call=%d vertex=%d ----" % (call, v))
        for head, entry in sorted(per_chain.items()):
            total += entry["W"]
            acc += entry["W"] * entry["d_sum"]
            print("[CH]   chainHead=%-4d hinges=%d W=%.17g d_sum=(%+.12g,%+.12g,%+.12g)"
                  % (head, entry["hinges"], entry["W"],
                     entry["d_sum"][0], entry["d_sum"][1], entry["d_sum"][2]))
            print("[CH]     W*d_sum=(%+.12g,%+.12g,%+.12g)"
                  % tuple(entry["W"] * entry["d_sum"]))
        print("[CH]   total   = %.17g" % total)
        print("[CH]   acc     = (%+.12g, %+.12g, %+.12g)" % tuple(acc))
        print("[CH]   acc/max(1,total) = (%+.12g, %+.12g, %+.12g)"
              % tuple(acc / max(1.0, total)))

    return 0


if __name__ == "__main__":
    sys.exit(main())
