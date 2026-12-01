#include "ocd_chain.h"

#include <algorithm>
#include <cmath>

namespace ocd_chain {

using mathcore::Vec3;
using mathcore::v3_add;
using mathcore::v3_dot;
using mathcore::v3_len;
using mathcore::v3_scale;
using mathcore::v3_sub;

namespace {

inline double smoothStep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// 把点投影到线段 [a,b]，返回参数 t ∈ [0,1] 与到线段的距离平方。
double projectOnSegment(const Vec3& point, const Vec3& a, const Vec3& b,
                        double& t) {
    const Vec3 ab = v3_sub(b, a);
    const double length2 = v3_dot(ab, ab);
    if (length2 <= 1e-18) {
        t = 0.0;
        const Vec3 d = v3_sub(point, a);
        return v3_dot(d, d);
    }
    t = std::clamp(v3_dot(v3_sub(point, a), ab) / length2, 0.0, 1.0);
    const Vec3 closest = v3_add(a, v3_scale(ab, t));
    const Vec3 d = v3_sub(point, closest);
    return v3_dot(d, d);
}

} // namespace

Chain buildChain(const std::vector<int>& order, const std::vector<Vec3>& pivots) {
    Chain chain;
    chain.bones = order;
    if (order.size() < 2) return chain;

    chain.pivots.reserve(order.size());
    for (int bone : order) {
        if (bone < 0 || static_cast<size_t>(bone) >= pivots.size()) {
            chain.bones.clear();
            return chain;
        }
        chain.pivots.push_back(pivots[static_cast<size_t>(bone)]);
    }

    chain.cumulative.resize(chain.pivots.size(), 0.0);
    for (size_t i = 1; i < chain.pivots.size(); ++i) {
        const double segment = v3_len(v3_sub(chain.pivots[i], chain.pivots[i - 1]));
        chain.cumulative[i] = chain.cumulative[i - 1] + segment;
    }
    chain.total = chain.cumulative.back();

    chain.firstHinge = 1;
    chain.lastHinge = static_cast<int>(chain.pivots.size()) - 2;
    return chain;
}

std::vector<VertexBind> assignVertices(const Chain& chain,
    const std::vector<Vec3>& rest) {
    std::vector<VertexBind> out(rest.size());
    if (!chain.usable()) return out;

    // 内部关节的弧长位置，键是**关节下标**（chain.cumulative 的下标），
    // 这样 bind.hingeA/hingeB 直接就是关节下标，不存在二次换算。
    std::vector<std::pair<int, double>> hingeArc;
    for (int hinge = chain.firstHinge; hinge <= chain.lastHinge; ++hinge)
        hingeArc.emplace_back(hinge, chain.cumulative[static_cast<size_t>(hinge)]);

    for (size_t v = 0; v < rest.size(); ++v) {
        const Vec3& point = rest[v];

        // ---- 1. 投影到最近的线段，得到沿链弧长 ------------------------
        double bestDistance = 1e300;
        double bestArc = 0.0;
        for (size_t i = 1; i < chain.pivots.size(); ++i) {
            double t = 0.0;
            const double distance2 = projectOnSegment(point, chain.pivots[i - 1],
                                                      chain.pivots[i], t);
            if (distance2 < bestDistance) {
                bestDistance = distance2;
                bestArc = chain.cumulative[i - 1] +
                    (chain.cumulative[i] - chain.cumulative[i - 1]) * t;
            }
        }

        VertexBind bind;
        bind.arc = bestArc;

        // ---- 2. 找相邻的两个内部关节，按弧长做平滑交接 ----------------
        // 以「相邻铰链的中点」为界：顶点落在哪个区间就归哪个铰链，
        // 在区间边界附近用 smoothstep 在两个铰链之间过渡，避免接缝。
        if (hingeArc.empty()) {
            out[v] = bind;
            continue;
        }

        size_t best = 0;
        double bestGap = 1e300;
        for (size_t i = 0; i < hingeArc.size(); ++i) {
            const double gap = std::abs(bestArc - hingeArc[i].second);
            if (gap < bestGap) {
                bestGap = gap;
                best = i;
            }
        }

        // 主铰链直接用关节下标，避免 +firstHinge 的二次换算错位。
        bind.hingeA = hingeArc[best].first;

        // 次铰链：只在数组上相邻的铰链里取更近的一个。
        int secondarySlot = -1;
        double secondaryGap = 1e300;
        for (size_t i = 0; i < hingeArc.size(); ++i) {
            if (i == best) continue;
            if (i + 1 != best && best + 1 != i) continue;
            const double gap = std::abs(bestArc - hingeArc[i].second);
            if (gap < secondaryGap) {
                secondaryGap = gap;
                secondarySlot = static_cast<int>(i);
            }
        }

        if (secondarySlot >= 0) {
            const double arcA = hingeArc[best].second;
            const double arcB = hingeArc[static_cast<size_t>(secondarySlot)].second;
            const double lo = std::min(arcA, arcB);
            const double hi = std::max(arcA, arcB);
            const double span = hi - lo;
            if (span > 1e-9) {
                // 先化成骨段参数 t∈[0,1]
                const double t = std::clamp((bestArc - lo) / span, 0.0, 1.0);
                // 再裁到 0.25/0.75 的交叠带，带内 smoothstep。
                const double band = std::clamp((t - 0.25) / 0.5, 0.0, 1.0);
                const double toHi = smoothStep(band);
                // toHi 是「靠近 hi 那一端的程度」。权重分给对应铰链。
                const bool bestIsHi = arcA > arcB;
                bind.hingeB = hingeArc[static_cast<size_t>(secondarySlot)].first;
                // weightB 是次铰链权重；主铰链拿 1 - weightB，两者和恒为 1。
                bind.weightB = bestIsHi ? (1.0 - toHi) : toHi;
            }
        }
        bind.valid = bind.hingeA >= 0;
        out[v] = bind;
    }
    return out;
}

} // namespace ocd_chain
