#pragma once
#include "math_core.h"

#include <vector>

// ================================================================
// OCD 链绑定：一条骨链上的多个内部铰链。
//
// 现有的解析肘部（ocd_hinge::Elbow）描述的是「一段肢体、一个关节」：
// 两段骨 + 一根 helper。对 joint1..joint13 这样的长链，把整张网格塞进
// 同一个肘部坐标系是错的，即使关节坐标算对也一样——因为每个关节需要
// 自己的 bend/twist/direction 和局部半径。
//
// 这里提供两件事：
//   · Chain：按顺序排列的关节、绑定位姿下的枢轴与累计弧长；
//   · 绑定期把每个顶点投影到链上，得到弧长，并分配「相邻一到两个」
//     内部铰链及其平滑权重。
// 归属完全由绑定数据决定，不随姿态变化——长链折起来后不相邻的段可能
// 在空间上贴得很近，按当前距离选关节会选错。
// ================================================================
namespace ocd_chain {

using mathcore::Vec3;

/// 一条有序的骨链。bones[0] 是近端，bones.back() 是远端。
/// 内部铰链对应 bones[1] .. bones[n-2]，共 n-2 个。
struct Chain {
    std::vector<int> bones;          // influence 索引，按链顺序
    std::vector<Vec3> pivots;        // 绑定位姿下的关节位置
    std::vector<double> cumulative;  // 到每个关节的累计弧长（cumulative[0] = 0）
    double total = 0.0;              // 全链长度
    int firstHinge = 0;              // 第一个内部关节下标
    int lastHinge = 0;               // 最后一个内部关节下标

    bool usable() const { return bones.size() >= 3 && total > 1e-9; }
};

/// 顶点的链上归属。
struct VertexBind {
    double arc = 0.0;      // 沿链的绑定弧长
    int hingeA = -1;       // 主铰链（关节下标）
    int hingeB = -1;       // 次铰链，-1 表示无
    double weightB = 0.0;  // 次铰链权重；主铰链为 1 - weightB
    bool valid = false;
};

/// 由关节顺序与绑定位姿构造链。
Chain buildChain(const std::vector<int>& order, const std::vector<Vec3>& pivots);

/// 把每个绑定点投影到链上，分配铰链与权重。
/// 相邻内部铰链之间用 smoothstep 交接，因此一个顶点最多评估两个铰链。
std::vector<VertexBind> assignVertices(const Chain& chain,
    const std::vector<Vec3>& rest);

} // namespace ocd_chain
