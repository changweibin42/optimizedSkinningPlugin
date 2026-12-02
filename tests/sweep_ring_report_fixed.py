# -*- coding: utf-8 -*-
r"""Track fixed bind-station vertex cohorts in the final OCD mesh.

Groups are station bins on chain 0->22, hinge slot 7. Selected bins contain
at least four mixed-weight vertices; the centroid uses the full fixed bin.

Reports object-space centroid X/Y displacement, distance between the
centroids on either side of station zero, and mean 3D distance to the
central cohort centroid. The 1-degree step check can flag large jumps.

Run:
    python tests/sweep_ring_report.py <sweep_dir> [--backward]
"""
import math
from statistics import median
import sys
from pathlib import Path


def read_rows(path):
    return Path(path).read_text(encoding="utf-8",
                                errors="replace").splitlines()


def read_positions(path):
    """Read final object-space positions from V call vid bind base total point."""
    out = {}
    calls = set()
    for line in read_rows(path):
        if not line.startswith("V "):
            continue
        p = line.split()
        if len(p) < 13:
            raise ValueError(f"{path}: incomplete V row")
        call, vertex = int(p[1]), int(p[2])
        if vertex in out:
            raise ValueError(f"{path}: repeated V row for vertex {vertex}")
        point = tuple(float(value) for value in p[10:13])
        if not all(map(math.isfinite, point)):
            raise ValueError(f"{path}: nonfinite final point for vertex {vertex}")
        calls.add(call)
        out[vertex] = point
    if len(calls) != 1:
        raise ValueError(f"{path}: expected V rows from one call, got {calls}")
    return out

def read_stations(path):
    """{vertex: (Lx, downstream)} for chain 0->22, hinge slot 7."""
    out = {}
    for line in read_rows(path):
        if not line.startswith("H "):
            continue
        p = line.split()
        try:
            if int(p[3]) != 1 or int(p[4]) != 7:
                continue
            out[int(p[2])] = (float(p[5]), float(p[8]))
        except (IndexError, ValueError):
            continue
    return out


def centroids(path, rings):
    pts = read_positions(path)
    out = {}
    for lx, vs in rings.items():
        missing = [v for v in vs if v not in pts]
        if missing:
            raise ValueError(f"{path}: missing fixed vertex {missing[0]} at station {lx}")
        n = float(len(vs))
        cx = sum(pts[v][0] for v in vs) / n
        cy = sum(pts[v][1] for v in vs) / n
        cz = sum(pts[v][2] for v in vs) / n
        r = sum(math.dist(pts[v], (cx, cy, cz)) for v in vs) / n
        out[lx] = (cx, cy, cz, r)
    return out


def main():
    sweep = Path(sys.argv[1])
    direction = "down" if "--backward" in sys.argv else "up"
    frames = sorted(sweep.glob("mesh_*_%s.log" % direction),
                    key=lambda p: float(p.stem.split("_")[1]))
    if not frames:
        print("[R] no %s frames in %s" % (direction, sweep))
        return 1

    stations = read_stations(frames[0])
    pos0 = read_positions(frames[0])
    rings = {}
    mixed = {}
    for v, (lx, downstream) in stations.items():
        if v not in pos0:
            continue
        rings.setdefault(round(lx, 3), []).append(v)
        if 0.02 < downstream < 0.98:
            mixed.setdefault(round(lx, 3), []).append(v)
    usable = {lx: vs for lx, vs in rings.items()
              if len(vs) >= 6 and len(mixed.get(lx, [])) >= 4}
    if not usable:
        print("[R] no station bin with at least four mixed-weight vertices")
        return 1
    center = min(usable, key=abs)
    lo = max((lx for lx in usable if lx < 0), default=None)
    hi = min((lx for lx in usable if lx > 0), default=None)
    picked = sorted(set(sorted(usable, key=abs)[:8] + sorted(usable)[:2]
                        + sorted(usable)[-2:] + [lx for lx in (lo, hi) if lx is not None]))
    print(f"[R] direction={direction} frames={len(frames)} bins={len(usable)} "
          f"tracked={len(picked)} center={center} lo={lo} hi={hi}")
    print("[R] source=V.point coordinate_space=object")

    groups = {lx: usable[lx] for lx in picked}
    series = {float(frame.stem.split("_")[1]): centroids(frame, groups)
              for frame in frames}
    base = series[min(series)][center]
    print("[R] %7s %11s %11s %11s %11s" %
          ("angle", "center_dx", "center_dy", "spacing", "mean_radius"))
    for angle, cur in sorted(series.items()):
        inner = cur[center]
        spacing = math.dist(cur[lo][:3], cur[hi][:3]) if lo is not None and hi is not None else math.nan
        if angle % 15 == 0 or angle >= 145 or angle <= 5:
            print("[R] %7.2f %11.6f %11.6f %11.6f %11.6f"
                  % (angle, inner[0]-base[0], inner[1]-base[1], spacing, inner[3]))

    centroid_steps, radius_steps = [], []
    angles = sorted(series)
    # compare every adjacent captured pair; with the 0.25 degree sampling in
    # 145..150 the gap is not always exactly 1 degree, so normalise the step
    # by the angle gap to keep the ratio meaningful
    for a0, a1 in zip(angles, angles[1:]):
        gap = a1 - a0
        if gap <= 0 or gap > 1.001:
            continue
        for lx in picked:
            p0, p1 = series[a0][lx], series[a1][lx]
            label = f"{a0:.2f}->{a1:.2f} @ {lx:.3f}"
            centroid_steps.append((math.dist(p0[:3], p1[:3]) / gap, label))
            radius_steps.append((abs(p1[3]-p0[3]) / gap, label))
    if not centroid_steps:
        print("[R] no adjacent pairs for the step check")
        return 1
    worst_d, worst_r = max(centroid_steps), max(radius_steps)
    median_step = median(value for value, _ in centroid_steps)
    ratio = (worst_d[0] / median_step if median_step else
             (math.inf if worst_d[0] > 0 else 1.0))
    print("[R] max 1-degree centroid step = %.6f at %s (median %.6f)"
          % (worst_d[0], worst_d[1], median_step))
    print("[R] max 1-degree radius change = %.6e at %s" % worst_r)
    print("[R] max/median step ratio = %.2f" % ratio)
    ok = ratio < 3.0
    print("[R] %s" % ("STEP CHECK PASS" if ok else "STEP CHECK: possible jump"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
