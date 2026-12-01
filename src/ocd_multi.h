#pragma once
#include "math_core.h"
#include "ocd_hinge.h"

#include <array>
#include <vector>

// ================================================================
// OCD 的多骨骼支撑：逐顶点三关节选择。
//
// 背景：ocd_hinge::Elbow / hingeSection 的解析形状是「两段肢体 + 一根
// helper」的正规化模型（半径 1、轴向 ±HALF）。真实角色上一条肢体常被
// 多根骨骼（肩/上臂/前臂/腕……）共同驱动，deformOCD 原来要求"主铰链之外
// 最多一根带权重的骨骼"，否则整条路径退回 DLB，11 个补偿通道随之失效。
//
// 参考实现 laifuyu/curveDeformer 用逐顶点选三关节解决同一问题：
//   get_3_closest_jts_per_vertex() 取离顶点最近的关节 O，再沿层级取
//   P（父）与 Q（子），并处理「无子 / 无父 / 越界」三种兜底。
// 这里做同样的事，但输入换成插件已有的 influence 表与骨骼层级缓存，
// 输出每个顶点的 (parent, child) 对，供上层把顶点分派到各自的铰链局部系。
// ================================================================
namespace ocd_multi {

/// 单个顶点的局部铰链归属。
struct VertexHinge {
    int parent = -1;   // 入射骨（近端）
    int child = -1;    // 出射骨（远端）
    int helper = -1;   // 该顶点上除这两根之外最重的骨骼；无则 -1
    double weight = 0.0;  // 该顶点落在 parent/child 上的权重和
    double blend = 1.0;   // >0 表示交给 OCD；0 表示保持 DLB
};

/// 骨骼层级视图（由 OptimizedSkinCluster::BoneInfo 投影而来，避免耦合）。
struct Hierarchy {
    std::vector<int> parent;        // 每个 influence 的最近已蒙皮祖先，-1 表示没有
    std::vector<int> parentSteps;   // 到那个祖先之间隔了几层关节（1 = 直接父骨）
    std::vector<int> depth;         // 层级深度，0 = 根，用来定父子顺序
    std::vector<int> soleChild;     // 唯一的关节子骨，-1 表示没有/不唯一
    std::vector<mathcore::Vec3> pivot;      // bind 位置
    std::vector<mathcore::Vec3> axisRest;   // bind 时指向子骨的轴向
    std::vector<double> boneLength;         // 到其唯一子骨的距离；无子骨为 0
    std::vector<char> hasChild;     // 是否还有关节子骨
};

/// 逐顶点挑铰链。
///
/// 规则（与 curveDeformer 保持一致，但按「权重」而非纯距离排序，权重为 0 的
/// 骨骼不参与，这样一根没有蒙皮的 helper 不会被误选成铰链）：
///   1. 只看该顶点上有正权重的骨骼。
///   2. 在其中找「既是某骨的已蒙皮父亲、又与某骨构成父子」的对，
///      取两骨权重和最大的一对，并要求几何上真的相邻。
///   3. helper = 该顶点上除这两根之外最重的骨骼。
///   4. 没有合适配对时返回 parent=-1，上层按 DLB 处理。
struct Selector {
    /// 顶点 → 每根骨骼的权重（稀疏）。与 OptimizedSkinCluster::VtxCache 一致。
    std::vector<std::vector<std::pair<unsigned int, float>>> weights;
    Hierarchy hierarchy;
    /// 主铰链（全局最大的一对），没有则为 (-1, -1)。
    int rootParent = -1;
    int rootChild = -1;
    /// 关闭逐顶点分派（所有顶点都用根铰链）。用于 A/B 对照与回退。
    bool disableMulti = false;
    /// 顶点落在铰链两端上的权重和低于此值时不参与 OCD，保持 DLB。
    ///
    /// 实测：取 0.75 时，锁骨 L_Clavicle_UD 主导的肩部顶点仍会被手臂铰链
    /// 推开，与相邻区域打架（30° 时 26 个翻转面）。提高到 0.98 相当于要求
    /// 顶点几乎完全由这对骨骼支配，OCD 只作用在真正属于该肢体的表面上，
    /// 过渡区域全部交给 DLB，由蒙皮权重本身负责混合。
    double minPairWeight = 0.98;
};

std::vector<VertexHinge> selectHinges(const Selector& selector);

} // namespace ocd_multi
