# -*- coding: utf-8 -*-
r"""Compare Elbow.point with compensation channels against the preview.

Compiles src/ocd_hinge.cpp directly (standard library only) and drives both
implementations with the same (bend, twist, direction, station, y, z, values)
samples.  The purpose is to confirm each of the 11 channels reaches the
cross-section maths with the right sign and magnitude.

Run:
    python tests/verify_ocd_channels.py src/ocd_hinge.cpp \
        "D:\tmp\ocd_skin_support_preview.py" --cxx cl
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

NCHAN = 11
NAMES = ("ci", "co", "ip", "inn", "op", "on", "nip", "nin", "nop", "non",
         "bulge")


def python_elbow(preview_path):
    try:
        import maya.standalone
        maya.standalone.initialize(name="python")
    except Exception:                              # noqa: BLE001
        pass
    src = Path(preview_path).read_text(encoding="utf-8")
    body = src[:src.index("lab = Lab()")]
    ns = {"__name__": "preview", "__file__": preview_path}
    exec(compile(body, preview_path, "exec"), ns)
    # _safe_edit_scale reads _CHECK_MESH, which the preview only assigns when
    # it is driven from Maya with a real mesh.  A tiny empty guard mesh keeps
    # the channel maths reachable without one.
    ns["_CHECK_MESH"] = ([], [])
    return ns["Elbow"]


DRIVER = r"""
#include "ocd_hinge.h"
#include <iomanip>
#include <iostream>

int main() {
    double bend, twist, direction, station, y, z;
    while (std::cin >> bend >> twist >> direction >> station >> y >> z) {
        ocd_hinge::Pose pose;
        pose.bend = bend;
        pose.twist = twist;
        pose.direction = direction;
        for (int k = 0; k < 11; ++k) std::cin >> pose.values[k];
        ocd_hinge::Elbow elbow(pose);
        const ocd_hinge::Vec3 p = elbow.point(station, y, z);
        std::cout << std::setprecision(17)
                  << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
}
"""


def build(compiler, source_path):
    source_path = Path(source_path)
    directory = tempfile.mkdtemp()
    src = Path(directory) / "channels.cpp"
    src.write_text(DRIVER, encoding="utf-8")
    exe = Path(directory) / ("channels.exe" if os.name == "nt" else "channels")
    inc = str(Path(source_path).resolve().parent)
    obj = Path(directory) / "ocd_hinge.obj"
    if Path(compiler).stem.lower() in {"cl", "clang-cl"}:
        subprocess.run([compiler, "/nologo", "/std:c++17", "/EHsc", "/utf-8",
                        f"/I{inc}", "/c", str(source_path.resolve()),
                        f"/Fo:{obj}"], check=True, capture_output=True)
        subprocess.run([compiler, "/nologo", "/std:c++17", "/EHsc", "/utf-8",
                        f"/I{inc}", str(src), str(obj), f"/Fe:{exe}"],
                       check=True, capture_output=True)
    else:
        subprocess.run([compiler, "-std=c++17", f"-I{inc}", str(src),
                        str(source_path.resolve()), "-o", str(exe)],
                       check=True, capture_output=True)
    return exe


def cases():
    """(label, bend, twist, direction, values)"""
    station, y, z = 2.0, 1.0, 0.5
    out = []
    for k in range(NCHAN):
        for amp in (0.3, -0.3):
            values = [0.0] * NCHAN
            values[k] = amp
            out.append(("%s=%+.1f" % (NAMES[k], amp), -60.0, 0.0, -90.0,
                        station, y, z, values))
    out.append(("all zero", -60.0, 0.0, -90.0, station, y, z, [0.0] * NCHAN))
    for amp in (0.3, -0.3):
        out.append(("ci+co=%+.1f" % amp, -60.0, 0.0, -90.0, station, y, z,
                    [amp, amp] + [0.0] * 9))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cpp")
    ap.add_argument("preview")
    ap.add_argument("--cxx", default="cl")
    ap.add_argument("--atol", type=float, default=1e-9)
    args = ap.parse_args()

    Elbow = python_elbow(args.preview)
    exe = build(args.cxx, args.cpp)
    items = cases()
    stdin = "\n".join(
        "%.17g %.17g %.17g %.17g %.17g %.17g %s"
        % (b, t, d, s, y, z, " ".join("%.17g" % v for v in vals))
        for _, b, t, d, s, y, z, vals in items)
    out = subprocess.run([str(exe)], input=stdin, text=True,
                         capture_output=True, check=True).stdout
    rows = [line.split() for line in out.strip().splitlines()]
    if len(rows) != len(items):
        print("[C] FAIL: got %d rows for %d cases" % (len(rows), len(items)))
        return 1

    failures = 0
    worst = (0.0, None)
    for (label, b, t, d, s, y, z, vals), row in zip(items, rows):
        cpp = [float(v) for v in row]
        py = Elbow(b, t, d, values=tuple(vals)).point(
            __import__("numpy").array([s, y, z]))
        py = [float(v) for v in __import__("numpy").asarray(py).ravel()[:3]]
        err = max(abs(a - b2) for a, b2 in zip(cpp, py))
        if err > worst[0]:
            worst = (err, label)
        if err > args.atol:
            failures += 1
            print("[C] MISMATCH %-14s cpp=(%.9g,%.9g,%.9g) py=(%.9g,%.9g,%.9g) err=%.3e"
                  % (label, cpp[0], cpp[1], cpp[2], py[0], py[1], py[2], err))

    print("[C] cases=%d failures=%d worst=%.3e (%s)"
          % (len(items), failures, worst[0], worst[1]))
    print("[C] %s" % ("PASS" if failures == 0 else "FAIL"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
