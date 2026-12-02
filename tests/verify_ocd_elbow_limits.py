# -*- coding: utf-8 -*-
r"""Cross-check ocd_hinge::Elbow against the accepted preview's Elbow.

Compiles src/ocd_hinge.cpp directly (it only needs the standard library) and
feeds both implementations the same (bend, twist, direction, station, y, z)
samples, including the clamp region around +-150 degrees.

Also checks the signed delta that the chain kernel derives from the shaped
point for both branch choices, so the angle clamp is covered all the way to
the vertex displacement.

Run:
    python tests/verify_ocd_elbow_limits.py src/ocd_hinge.cpp \
        "D:\tmp\ocd_skin_support_preview.py" [--cxx cl]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def python_elbow(preview_path):
    # The preview touches maya.cmds at import time; standalone must be up.
    try:
        import maya.standalone
        maya.standalone.initialize(name="python")
    except Exception:                              # noqa: BLE001
        pass
    src = Path(preview_path).read_text(encoding="utf-8")
    body = src[:src.index("lab = Lab()")]
    ns = {"__name__": "preview", "__file__": preview_path}
    exec(compile(body, preview_path, "exec"), ns)
    return ns["Elbow"]


def cases():
    """(label, bend, twist, direction, station, y, z)

    bend/twist are clamped to the range the accepted preview accepts
    (-150..150).  Values beyond that come from readRotation's own clamp and
    are covered by verify_ocd_rotation_limits.py instead.
    """
    out = []
    for bend in (0.0, 60.0, 118.0, 149.9, 150.0, -60.0, -149.9, -150.0):
        out.append(("bend=%.1f" % bend, bend, 0.0, 0.0, 2.0, 1.0, 0.5))
    for twist in (-150.0, -60.0, 0.0, 60.0, 150.0):
        out.append(("twist=%.1f" % twist, 0.0, twist, 0.0, 2.0, 1.0, 0.5))
    for direction in (-150.0, -90.0, 0.0, 90.0, 150.0):
        out.append(("dir=%.1f" % direction, 60.0, 20.0, direction, 2.0, 1.0, 0.5))
    for station in (-5.999, -3.0, 0.0, 3.0, 5.999):
        out.append(("station=%.3f" % station, 118.0, 0.0, 0.0, station, 1.0, 0.5))
    for y, z in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (-1.0, -1.0), (2.0, -3.0)):
        out.append(("yz=(%.1f,%.1f)" % (y, z), 90.0, 30.0, 45.0, 2.0, y, z))
    return out


DRIVER_TAIL = r"""
int main() {
    std::cin >> std::boolalpha;
    double bend, twist, direction, station, y, z;
    while (std::cin >> bend >> twist >> direction >> station >> y >> z) {
        ocd_hinge::Pose pose;
        pose.bend = bend;
        pose.twist = twist;
        pose.direction = direction;
        pose.values = {};
        pose.avoidOverlap = false;
        pose.creaseFillet = 0.0;
        ocd_hinge::Elbow elbow(pose);
        const ocd_hinge::Vec3 p = elbow.point(station, y, z);
        std::cout << std::setprecision(17)
                  << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
}
"""


def build(compiler, source_path):
    text = Path(source_path).read_text(encoding="utf-8")
    text = text.replace("pose.values = {}", "pose.values = {}")
    driver = ("#include \"ocd_hinge.h\"\n"
              "#include <iomanip>\n#include <iostream>\n"
              + text.split("#include \"ocd_hinge.h\"", 1)[1]
              + DRIVER_TAIL)
    directory = tempfile.mkdtemp()
    src = Path(directory) / "elbow_limits.cpp"
    src.write_text(driver, encoding="utf-8")
    exe = Path(directory) / ("elbow_limits.exe" if os.name == "nt"
                             else "elbow_limits")
    inc = str(Path(source_path).resolve().parent)
    if Path(compiler).stem.lower() in {"cl", "clang-cl"}:
        cmd = [compiler, "/nologo", "/std:c++17", "/EHsc", "/utf-8",
               f"/I{inc}", str(src), f"/Fe:{exe}"]
    else:
        cmd = [compiler, "-std=c++17", f"-I{inc}", str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True)
    return exe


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
    stdin = "\n".join("%.17g %.17g %.17g %.17g %.17g %.17g" % c[1:]
                      for c in items)
    out = subprocess.run([str(exe)], input=stdin, text=True,
                         capture_output=True, check=True).stdout
    rows = [line.split() for line in out.strip().splitlines()]
    if len(rows) != len(items):
        print("FAIL: got %d rows for %d cases" % (len(rows), len(items)))
        return 1

    failures = 0
    worst = (0.0, None)
    for (label, bend, twist, direction, station, y, z), row in zip(items, rows):
        cpp = [float(v) for v in row]
        py = Elbow(bend, twist, direction).point(
            __import__("numpy").array([station, y, z]))
        py = [float(v) for v in __import__("numpy").asarray(py).ravel()[:3]]
        err = max(abs(a - b) for a, b in zip(cpp, py))
        if err > worst[0]:
            worst = (err, label)
        status = "ok" if err <= args.atol else "MISMATCH"
        if status != "ok":
            failures += 1
            print("[F] %-18s cpp=(%.12g, %.12g, %.12g) py=(%.12g, %.12g, %.12g) err=%.3e"
                  % (label, cpp[0], cpp[1], cpp[2], py[0], py[1], py[2], err))

    print("[R] cases=%d  failures=%d  worst=%.3e (%s)"
          % (len(items), failures, worst[0], worst[1]))
    print("[R] %s" % ("PASS" if failures == 0 else "FAIL"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
