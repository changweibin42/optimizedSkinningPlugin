"""Run the production C++ readRotation against the accepted Python reference.

No Maya runtime is needed. From a VS Developer shell or a compiler-enabled shell:
    python verify_ocd_rotation_limits.py src/ocd_chains.cpp path/to/ocd_skin_support_preview.py

The test compiles the exact C++ function body with a four-component Quat
fixture, and loads only the Python reference function. Both are checked
against expected angles with the chain path's zero history arguments.
"""

import argparse
import ast
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


def python_reference(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    function, = (
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "read_rotation"
    )
    namespace = {name: getattr(math, name) for name in ("hypot", "atan2", "degrees")}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["read_rotation"]


def cpp_source(path):
    source = path.read_text(encoding="utf-8-sig")
    pi = re.search(r"constexpr double kPi\s*=[^;]+;", source)
    function = re.search(r"\bvoid\s+readRotation\s*\([^{}]*\)\s*\{", source)
    if not pi or not function:
        raise ValueError(f"Cannot find kPi and readRotation in {path}")
    depth = 1
    for pos in range(function.end(), len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return pi.group(), source[function.start():pos + 1]
    raise ValueError(f"Unclosed readRotation in {path}")


def quat_for_angles(swing_deg, direction_deg, twist_deg=0.0):
    swing = math.radians(swing_deg) * 0.5
    twist = math.radians(twist_deg) * 0.5
    azimuth = math.radians(direction_deg) - twist
    axial, radial = math.cos(swing), math.sin(swing)
    return (
        axial * math.sin(twist),
        -radial * math.sin(azimuth),
        radial * math.cos(azimuth),
        axial * math.cos(twist),
    )


def test_cases():
    for angle in (149.9, 150.0, 150.1):
        limit = min(angle, 150.0)
        yield f"positive swing {angle}", quat_for_angles(angle, 0.0), (limit, 0.0, 0.0)
        yield f"negative swing {angle}", quat_for_angles(angle, 120.0), (-limit, 0.0, -60.0)
    for raw_dir, bend, folded in (
        (89.9, 60.0, 89.9), (90.0, 60.0, 90.0), (90.1, -60.0, -89.9),
        (-89.9, 60.0, -89.9), (-90.0, 60.0, -90.0), (-90.1, -60.0, 89.9),
    ):
        yield f"direction {raw_dir:+g}", quat_for_angles(60.0, raw_dir), (bend, 0.0, folded)
    # Use an azimuth that would fold in the ordinary path. This makes the
    # near-180 fallback observable, independently of the 150 degree cap.
    for axial, bend, direction in ((0.0, 150.0, 0.0), (0.5e-9, 150.0, 0.0), (2e-9, -150.0, -60.0)):
        radial = math.sqrt(1.0 - axial * axial)
        q = (0.0, -radial * math.sin(math.radians(120)), -0.5 * radial, axial)
        yield f"axial {axial:g}", q, (bend, 0.0, direction)
    for name, angles, expected in (
        ("mixed", (150.1, 120.0, -37.0), (-150.0, -37.0, -60.0)),
        ("pure twist", (0.0, 0.0, -60.0), (0.0, -60.0, 0.0)),
    ):
        q = quat_for_angles(*angles)
        yield name, q, expected
        yield f"{name} negated quaternion", tuple(-v for v in q), expected


def run_cpp(compiler, source_path, cases):
    pi, function = cpp_source(source_path)
    driver = """#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
struct Quat { double x, y, z, w; };
""" + pi + "\n" + function + """
int main() {
    Quat q{};
    while (std::cin >> q.x >> q.y >> q.z >> q.w) {
        double bend = 0.0, twist = 0.0, direction = 0.0;
        readRotation(q, bend, twist, direction);
        std::cout << std::setprecision(17) << bend << ' ' << twist << ' '
                  << direction << '\\n';
    }
}
"""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "rotation_limits.cpp"
        source.write_text(driver, encoding="utf-8")
        exe = root / ("rotation_limits.exe" if os.name == "nt" else "rotation_limits")
        is_msvc = Path(compiler).stem.lower() in {"cl", "clang-cl"}
        if is_msvc:
            command = [compiler, "/nologo", "/std:c++17", "/EHsc", "/W4", "/WX",
                       "/utf-8", str(source), f"/Fe:{exe}"]
        else:
            command = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                       str(source), "-o", str(exe)]
        subprocess.run(command, cwd=root, check=True)
        data = "".join(" ".join(format(value, ".17g") for value in q) + "\n"
                       for _, q, _ in cases)
        result = subprocess.run([str(exe)], input=data, text=True, capture_output=True, check=True)
    rows = [tuple(map(float, row.split())) for row in result.stdout.splitlines()]
    if len(rows) != len(cases) or any(len(row) != 3 for row in rows):
        raise ValueError("Unexpected C++ test output")
    return rows


def max_error(actual, expected):
    if not all(math.isfinite(value) for value in actual):
        return math.inf
    return max(abs(a - b) for a, b in zip(actual, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpp", type=Path)
    parser.add_argument("preview", type=Path)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "cl" if os.name == "nt" else "c++"))
    args = parser.parse_args()
    cases = list(test_cases())
    reference = python_reference(args.preview)
    cpp_rows = run_cpp(args.cxx, args.cpp, cases)
    worst = 0.0
    passed = True
    for (label, q, expected), cpp in zip(cases, cpp_rows):
        py = reference(q, 0.0, 0.0)
        parity = max_error(cpp, py)
        error = max(parity, max_error(cpp, expected), max_error(py, expected))
        worst = max(worst, parity)
        passed = passed and error < 1e-9
        print(f"{label:29} cpp=({cpp[0]:+.9f}, {cpp[1]:+.9f}, {cpp[2]:+.9f}) "
              f"maxErr={error:.3e}")
    print(f"{'PASS' if passed else 'FAIL'} {len(cases)} cases, C++/Python max={worst:.3e} deg")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
