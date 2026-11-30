# -*- coding: utf-8 -*-
r"""红线造型逻辑的共享实现（UI 与 mayapy 共用同一份）。

从用户脚本 case3 live 抽取，保持逐行等价：

  p_star = original + amount * (correct(original, cor, bend) - original)
  amount = smoothstep(abs(bend) / 45.0)

correct() 内部还有 115°–140° 的启用区间（close_crease_gap），
两层都要保留。

预计算（strips / kernel / terms / 环线对齐）只依赖绑定点，构造一次。
"""
import numpy as np

SIDES, RINGS = 80, 201
HALF = 6.0
STEP = 0.12            # 绑定站距
START, END = 12, 40    # 预览窗口（环索引）


def smoothstep(value):
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class RedlineShape:
    """红线造型。绑定网格构造一次，之后逐帧调用 __call__。"""

    def __init__(self, bind, faces=None, close_gap=False):
        """close_gap=False 是基线：与 test09.ma 保存的 140° 预览一致。

        close_gap=True 才在管线末尾接上 close_crease_gap()。
        注意：用户原始脚本里 close_crease_gap 只被定义、没有被调用，
        所以保存场景的实际造型 = close_gap=False。
        """
        bind = np.asarray(bind, dtype=float)
        if bind.shape != (SIDES * RINGS, 3):
            raise ValueError("需要 80x201 的绑定网格，得到 %s" % (bind.shape,))
        self.bind = bind
        self.close_gap = bool(close_gap)

        # ---- 环线：按 station 分组并按角度对齐 ----
        rings = []
        for row in range(-100, 101):
            ids = np.flatnonzero(np.abs(bind[:, 0] - row * STEP) < 0.05)
            if len(ids) != SIDES:
                raise ValueError("绑定环 %d 的点数与 %d 不一致。" % (row, SIDES))
            angle = np.arctan2(bind[ids, 2], bind[ids, 1])
            rings.append(ids[np.argsort(angle)])
        rings = np.asarray(rings)

        aligned = rings.copy()
        reference = bind[aligned[100], 1:3]
        for row, ids in enumerate(aligned):
            radial = bind[ids, 1:3]
            shift = min(
                range(len(ids)),
                key=lambda k: np.sum((np.roll(radial, k, axis=0) - reference) ** 2),
            )
            aligned[row] = np.roll(ids, shift)
        self.rings = rings
        self.aligned = aligned

        # ---- 截面中心柔化核 ----
        station = bind[aligned, 0].mean(axis=1)
        self.station_ring = station
        self.center_fade = 0.65 * smoothstep(1.0 - np.abs(station) / 0.72)
        sigma = 0.24 / STEP
        half = int(4.0 * sigma + 0.5)
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
        self.kernel = kernel / kernel.sum()
        self.half = half

        # ---- Hermite 项与窗口 ----
        start, end = START, END
        self.start, self.end = start, end
        count = end - start
        self.count = count
        u = np.linspace(0.0, 1.0, 1025)[:, None]
        self.terms = (
            2 * u ** 3 - 3 * u ** 2 + 1,
            u ** 3 - 2 * u ** 2 + u,
            -2 * u ** 3 + 3 * u ** 2,
            u ** 3 - u ** 2,
        )
        gap_t = np.linspace(0.0, 1.0, count)
        self.gap_blend = smoothstep(gap_t)
        self.gap_window = 16.0 * gap_t ** 2 * (1.0 - gap_t) ** 2
        patch_rows = np.arange(count + 1)
        self.section_blend = smoothstep(
            np.minimum(patch_rows, patch_rows[::-1]) / 4.0
        )[:, None, None]

        strips = []
        for side in (rings[100:], rings[100::-1]):
            line = side[np.arange(len(side)), np.argmax(bind[side, 1], axis=1)]
            patch = side[start:end + 1]
            depth = bind[patch, 1]
            low = depth.min(axis=1, keepdims=True)
            high = depth.max(axis=1, keepdims=True)
            fraction = ((depth - low) / np.maximum(high - low, 1e-12))[..., None]
            inner = patch[patch_rows, np.argmax(depth, axis=1)]
            outer = patch[patch_rows, np.argmin(depth, axis=1)]
            strips.append((line, patch, fraction, inner, outer))
        self.strips = strips

        # 两条内轮廓，从肘窝中线向远端排列
        lower_rings = aligned[100::-1]
        upper_rings = aligned[100:]
        self.lower_rings = lower_rings
        self.upper_rings = upper_rings
        self.lower_inner = np.argmax(bind[lower_rings, 1], axis=1)
        self.upper_inner = np.argmax(bind[upper_rings, 1], axis=1)

    # ------------------------------------------------------------------
    def affected_rings(self, extra=2):
        """造型实际改动到的环号。

        实测（140 度，|star - p_alg5| > 1e-4）：rings 61..139 被改动，
        即 |station| <= 4.68，是围绕 station=0 的【单一连续区】。

        它由两部分叠加而成：
          - strips 的 patch（side[START:END+1]）覆盖 |station| 1.44..4.80
          - 中线柔化（center_fade 高斯核）把 station=0 附近也带动了，
            实测 ring 100（station 0）有 0.05111 的位移

        所以窗口就是 |station| <= END*STEP，两端各扩 extra 环。
        """
        st = self.station_ring
        band = END * STEP
        idx = np.nonzero(np.abs(st) <= band + 1e-6)[0]
        if len(idx) == 0:
            return idx
        a, b = int(idx.min()), int(idx.max())
        return np.arange(max(0, a - extra),
                         min(len(st), b + 1 + extra))

    # ------------------------------------------------------------------
    def close_crease_gap(self, points, bend):
        """肘窝内轨的一段单向外弧重建。115°–140° 逐渐启用。"""
        bind = self.bind
        start, end = 2, 16
        amount = float(smoothstep((bend - 115.0) / 25.0))
        if amount <= 0.0:
            return

        lower_rings = self.lower_rings
        lower_inner = self.lower_inner
        rows = np.arange(len(lower_rings))
        ids = lower_rings[rows, lower_inner]
        rail = points[ids, :2].copy()

        p0, p1 = rail[start], rail[end]
        chord = p1 - p0
        length = np.linalg.norm(chord)
        if length <= 1e-10:
            return

        axis = chord / length
        normal = np.array([-axis[1], axis[0]])

        patch = lower_rings[start:end + 1]
        current = rail[start:end + 1] - p0
        st = current @ axis
        if np.any(np.diff(st) <= 1e-8):
            return

        incoming = rail[start] - rail[start - 1]
        outgoing = rail[end + 1] - rail[end]
        speed0 = float(incoming @ axis)
        speed1 = float(outgoing @ axis)
        if min(speed0, speed1) <= 1e-8:
            return

        middle = (start + end) // 2
        middle_ring = lower_rings[middle]
        outer_id = middle_ring[np.argmin(bind[middle_ring, 1])]
        inward = rail[middle] - points[outer_id, :2]
        if np.dot(normal, inward) < 0.0:
            normal = -normal

        rise = float(incoming @ normal) / speed0
        fall = -float(outgoing @ normal) / speed1
        slope_floor = 0.12
        rise = max(rise, slope_floor)
        fall = max(fall, slope_floor)
        rise, fall = min(rise, 2.0 * fall), min(fall, 2.0 * rise)

        t = np.clip(st / length, 0.0, 1.0)
        height = length * t * (1.0 - t) * (rise * (1.0 - t) + fall * t)

        displacement = amount * (height - current @ normal)
        displacement[[0, -1]] = 0.0

        depth = bind[patch, 1]
        low = depth.min(axis=1, keepdims=True)
        high = depth.max(axis=1, keepdims=True)
        fraction = (depth - low) / np.maximum(high - low, 1e-12)
        points[patch, :2] += (
            fraction[..., None] * displacement[:, None, None] * normal
        )

    # ------------------------------------------------------------------
    def correct(self, original, cor, bend):
        """用户脚本的 correct()，加上了 bend 与 close_crease_gap。"""
        start, end = self.start, self.end
        count = self.count
        terms = self.terms
        points = original.copy()
        for line, patch, fraction, inner, outer in self.strips:
            rail = original[line, :2]
            p0, p1 = rail[start], rail[end]
            incoming = rail[start] - rail[start - 1]
            outgoing = rail[end + 1] - rail[end]
            h00, h10, h01, h11 = terms
            curve = (
                h00 * p0 + h10 * (count * incoming)
                + h01 * p1 + h11 * (count * outgoing)
            )
            arc = np.r_[0.0, np.cumsum(
                np.linalg.norm(np.diff(curve, axis=0), axis=1)
            )]
            entry, exit_ = np.linalg.norm(incoming), np.linalg.norm(outgoing)

            if min(entry, exit_) <= 1e-10 or arc[-1] <= entry + exit_:
                samples = np.linspace(0.0, arc[-1], count + 1)
            else:
                gaps = entry + (exit_ - entry) * self.gap_blend
                low, high = -64.0, 64.0
                for _ in range(40):
                    mid = 0.5 * (low + high)
                    if np.sum(gaps * np.exp(mid * self.gap_window)) < arc[-1]:
                        low = mid
                    else:
                        high = mid
                gaps *= np.exp(0.5 * (low + high) * self.gap_window)
                samples = np.r_[0.0, np.cumsum(gaps)]
                samples[-1] = arc[-1]

            target = np.column_stack([
                np.interp(samples, arc, curve[:, axis]) for axis in (0, 1)
            ])
            delta = target - rail[start:end + 1]
            points[patch, :2] += fraction * delta[:, None, :]

            inner_offset = points[inner] - cor[inner]
            outer_offset = points[outer] - cor[outer]
            section = (
                cor[patch]
                + (1.0 - fraction) * outer_offset[:, None, :]
                + fraction * inner_offset[:, None, :]
            )
            points[patch] += self.section_blend * (section - points[patch])

        band = points[self.aligned].copy()
        padded = np.pad(band, ((self.half, self.half), (0, 0), (0, 0)),
                        mode="symmetric")
        softened = sum(
            weight * padded[i:i + len(band)]
            for i, weight in enumerate(self.kernel)
        )
        points[self.aligned] = band + self.center_fade[:, None, None] * (
            softened - band)

        # close_crease_gap 是可选步骤，默认不执行 —— 用户保存的 140° 预览
        # 就是不含它的版本（对拍差 1.51e-06）。
        if self.close_gap:
            self.close_crease_gap(points, bend)
        return points

    # ------------------------------------------------------------------
    def __call__(self, original, cor, bend):
        """最外层：角度混合。"""
        amount = float(smoothstep(abs(bend) / 45.0))
        if amount <= 0.0:
            return original.copy()
        return original + amount * (self.correct(original, cor, bend) - original)
