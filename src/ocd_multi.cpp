#include "ocd_multi.h"

#include <algorithm>
#include <cmath>

namespace ocd_multi {

using mathcore::Vec3;
using mathcore::v3_len;
using mathcore::v3_sub;

namespace {

// 权重低于这个值就认为该骨骼对这个顶点没有作用。
constexpr double epsilon = 1e-6;

double weightOf(const std::vector<std::pair<unsigned int, float>>& row, int bone) {
    if (bone < 0) return 0.0;
    for (const auto& kv : row) {
        if (static_cast<int>(kv.first) == bone) return static_cast<double>(kv.second);
    }
    return 0.0;
}

} // namespace

std::vector<VertexHinge> selectHinges(const Selector& selector) {
    const size_t count = selector.weights.size();
    std::vector<VertexHinge> out(count);
    if (count == 0) return out;

    const Hierarchy& hierarchy = selector.hierarchy;

    // [DIAG] 临时开关：OCD_MULTI_DISABLE 强制所有顶点使用根铰链，
    // 用来确认多骨骼分派本身是否改变了主路径的输出。
    if (selector.disableMulti) {
        for (size_t i = 0; i < count; ++i) {
            out[i].parent = selector.rootParent;
            out[i].child = selector.rootChild;
            out[i].helper = -1;
            out[i].weight = 0.0;
            out[i].blend = 0.0;
        }
        return out;
    }

    for (size_t i = 0; i < count; ++i) {
        const auto& row = selector.weights[i];
        VertexHinge hinge;
        hinge.parent = selector.rootParent;
        hinge.child = selector.rootChild;
        hinge.weight = 0.0;
        // 顶点只受一根骨骼影响时没有铰链可言：按刚体搬运。
        if (row.size() < 2) {
            hinge.parent = -1;
            hinge.child = -1;
            hinge.helper = -1;
            hinge.blend = 0.0;
            out[i] = hinge;
            continue;
        }

        // ---- 1/2. 在「有正权重的骨骼」里找权重和最大的父子对 ----------
        //
        // 注意不能只认严格层级：一个顶点常常挂在「子骨 + 若干孙骨」上，
        // 而它真正的父骨权重为 0（例如腕部顶点只受 L_ArmB_01 与
        // L_wrist_sec_0x 影响）。若坚持两端都必须有正权重，这类顶点会
        // 全部落到 root 铰链上，用错的骨骼轴去解，网格被拉走。
        //
        // 因此分两级：
        //   a) 优先找两端都有权重的直接父子对（语义最干净）；
        //   b) 找不到时，用该顶点权重最高的两根骨，按它们在层级里的
        //      上下顺序构成铰链——这正是 curveDeformer 的选择关节的思路。
        double bestScore = -1.0;
        int bestParent = -1;
        int bestChild = -1;
        for (const auto& childKv : row) {
            const int child = static_cast<int>(childKv.first);
            if (childKv.second <= epsilon) continue;
            if (static_cast<size_t>(child) >= hierarchy.parent.size()) continue;
            const int parent = hierarchy.parent[child];
            if (parent < 0) continue;
            // 只接受**直接**父子关系（中间跨了未蒙皮关节的配对不可靠）。
            if (static_cast<size_t>(child) < hierarchy.parentSteps.size() &&
                hierarchy.parentSteps[child] > 1) continue;
            const double wParent = weightOf(row, parent);
            const double wChild = static_cast<double>(childKv.second);
            if (wParent <= epsilon) continue;
            const double score = std::min(wParent, wChild);
            if (score > bestScore) {
                bestScore = score;
                bestParent = parent;
                bestChild = child;
            }
        }

        // 几何一致性：层级上相邻不代表空间上是一条肢体。本例的
        // L_wrist_sec_01..04 都是腕点的子骨，但彼此朝不同方向散开，
        // 按它们建铰链会得到没有物理意义的轴向。要求这一对的距离不超过
        // 该父骨自身骨长的一定倍数，才认为它们构成同一条肢体。
        if (bestParent >= 0 && bestChild >= 0 &&
            static_cast<size_t>(bestParent) < hierarchy.pivot.size() &&
            static_cast<size_t>(bestChild) < hierarchy.pivot.size()) {
            const double span = v3_len(v3_sub(hierarchy.pivot[bestChild],
                                              hierarchy.pivot[bestParent]));
            const double scale = hierarchy.boneLength.empty() ||
                static_cast<size_t>(bestParent) >= hierarchy.boneLength.size()
                ? 0.0 : hierarchy.boneLength[bestParent];
            if (scale > 1e-9 && span > 2.5 * scale) {
                bestParent = -1;
                bestChild = -1;
            }
        }

        // 第三根骨必须「够轻」。若该顶点有大量权重落在铰链两端以外的骨上
        // （例如锁骨 L_Clavicle_UD 主导的肩部顶点），用这对铰链的解析形状
        // 去驱动它们会与相邻区域打架，表现为表面互相穿过。
        // 这类顶点留给 DLB，OCD 只处理真正由这条肢体支配的区域。
        if (bestParent >= 0 && bestChild >= 0) {
            const double pair = weightOf(row, bestParent) + weightOf(row, bestChild);
            if (pair < selector.minPairWeight) {
                bestParent = -1;
                bestChild = -1;
            }
        }

        if (bestParent < 0 || bestChild < 0) {
            // b) 没有直接父子对的顶点：**不再**随手凑一对权重最高的骨。
            //    实测这类骨往往是散布在同一高度、朝不同方向的辅助骨
            //    （本例的 L_wrist_sec_01..04 彼此并不构成骨链），
            //    按它们建铰链会得到没有物理意义的轴向，把网格拉走。
            //    保持原行为：沿用主铰链。
            bestParent = selector.rootParent;
            bestChild = selector.rootChild;
        }

        // ---- 3. helper：该顶点上除铰链两端外最重的骨骼 -----------------
        int helper = -1;
        double helperWeight = epsilon;
        for (const auto& kv : row) {
            const int bone = static_cast<int>(kv.first);
            if (bone == bestParent || bone == bestChild) continue;
            if (kv.second > helperWeight) {
                helperWeight = static_cast<double>(kv.second);
                helper = bone;
            }
        }

        // ---- 4. 归属强度：两端权重和，用于和刚体区域平滑过渡 ------------
        const double pair = weightOf(row, bestParent) + weightOf(row, bestChild);
        hinge.parent = bestParent;
        hinge.child = bestChild;
        hinge.helper = helper;
        hinge.weight = pair;
        // pair 越接近 1，该顶点越完全由这一对铰链支配；不足 minPairWeight 时
        // 直接置 0，表示这个顶点不交给 OCD（上层保持 DLB）。
        hinge.blend = pair < selector.minPairWeight ? 0.0
            : std::clamp((pair - selector.minPairWeight) /
                         (1.0 - selector.minPairWeight), 0.0, 1.0);
        out[i] = hinge;
    }
    return out;
}

} // namespace ocd_multi
