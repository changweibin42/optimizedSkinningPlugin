#pragma once

// 多链 OCD 求值：按参考实现（ocd_skin_support_preview.py）的结构重写。
//
// 参考实现能同时驱动多条链，关键在它的 tick()：
//
//     total  = zeros(n)
//     target = zeros(n)
//     for c in chains:                      // 每条链独立求值
//         total[c.ids]  += c.weights        // 该链在顶点上的蒙皮权重
//         target[c.ids] += c.weights * c.evaluate(...)
//     p = src*(1-min(total,1)) + target/max(total,1)
//
// 也就是说：链之间不做「二选一」，而是各自只处理自己有权重的顶点子集，
// 最后按权重加权混合。这样手臂链和躯干链可以同时存在于同一张网格上。
//
// 本文件只做几何与权重部分，实际求值仍复用 ocd_hinge::Elbow。

#include "math_core.h"
#include "ocd_hinge.h"
#include "ocd_matrix_trace.h"

#include <array>
#include <vector>

namespace ocd_chains {

using mathcore::Quat;
using mathcore::RigidTransform;
using mathcore::Vec3;

// 一条链上的一个内部铰链（对应参考实现的 Curve.hinges 一项）。
//
// 绑定期缓存（笔记 §3）：F 的三行、R、L=(s,localY,localZ)/R、downstream、
// 参考枢轴、分支符号。这些在拖动关节时必须固定。
struct Hinge {
    int parent = -1;          // 驱动骨对：parent（= 路径第 i-1 根）
    int child = -1;           // 驱动骨对：child （= 路径第 i 根，铰链本身）
    Vec3 pivotBind;           // o₀：该关节的参考世界枢轴
    Vec3 axis;                // F 的第 0 行（出段单位向量）
    Vec3 basisY;              // F 的第 1 行
    Vec3 basisZ;              // F 的第 2 行
    double radius = 1.0;      // R，权重加权中位径向距离
    double segmentLength = 1.0;
    bool usable = false;

    // 顶点缓存（与 Chain::vertices 顺序一致）
    std::vector<double> localX;      // L.x = s / R
    std::vector<double> localY;      // L.y
    std::vector<double> localZ;      // L.z
    std::vector<double> downstream;  // sum(w[i:]) / W
    std::vector<double> support;     // 绑定期单铰链影响范围，独立于整链权重
    std::vector<double> bindDiffX;   // (true - ref) 在 F 下的局部 x
    std::vector<double> bindDiffY;
    std::vector<double> bindDiffZ;
    std::vector<char> positive;      // s >= 0
};

// 一条链：有序骨序列 + 每个内部铰链的缓存 + 该链负责的顶点。
struct Chain {
    std::vector<int> bones;                 // 绑定期的骨（influence 索引）
    std::vector<Vec3> pivots;               // 各关节参考世界枢轴 o₀
    std::vector<Vec3> bindPivots;           // 同 pivots（明确命名）
    std::vector<double> cumulative;         // 沿链的累计弧长
    double total = 0.0;

    std::vector<Hinge> hinges;              // 下标与 bones 对齐；只有内部位置有效

    // 该链负责的顶点：weights 精确对应 vertices 的同一顺序。
    std::vector<unsigned int> vertices;
    std::vector<double> weights;            // W_c：该链在这些顶点上的权重和
    std::vector<Vec3> bindPoints;           // p：参考顶点世界位置

    bool usable() const {
        return bones.size() >= 3 && !vertices.empty();
    }
    int firstHinge() const { return 1; }
    int lastHinge() const { return static_cast<int>(bones.size()) - 2; }
};

// 从绑定数据构建一条链。
//
// order            有序 influence 索引（首 -> 尾）
// pivots           每个 influence 的绑定世界坐标
// bindWorld        网格顶点的绑定世界坐标
// vertexBoneWeight 取某顶点在某骨上的权重
// minChainWeight   顶点被该链接管所需的最小链权重
Chain buildChain(const std::vector<int>& order, const std::vector<Vec3>& pivots,
                 const std::vector<Vec3>& bindWorld,
                 const std::vector<std::vector<std::pair<int, double>>>& vertexWeights,
                 double minChainWeight);

// 参考实现的半径估计：以「该关节自身的权重 × 轴向衰减」为核，
// 取加权中位的径向距离。不是包络最大值。
double estimateRadius(const Chain& chain, int hingeIndex,
                      const std::vector<Vec3>& bindWorld,
                      const std::vector<std::vector<std::pair<int, double>>>& vertexWeights);

// 求值结果：每条链给出自己的修正量与权重，由调用方混合。
struct ChainResult {
    // 与 chain.vertices 对齐的修正量：evaluate(pose) - baseline。
    std::vector<Vec3> correction;
};

// 单帧求值所需的外部状态（避免把大对象塞进参数表）。
struct EvalContext {
    const std::vector<RigidTransform>* rest = nullptr;      // 绑定逆变换
    const std::vector<RigidTransform>* pose = nullptr;      // Cs = pose·bind
    const std::vector<std::vector<std::pair<int, double>>>* vertexWeights = nullptr;
    const std::vector<Vec3>* bindWorld = nullptr;
    // 各关节当前世界枢轴 o（与 rest/pose 同下标）。缺省时跳过该铰链。
    const std::vector<Vec3>* pivotNow = nullptr;
    // 对应的有效位：与 pivotNow 同长度，1 表示该逻辑索引确有 matrix 插头。
    const std::vector<char>* pivotKnown = nullptr;
    std::array<double, 11> channelValues{};                 // 11 个补偿通道
    double twistWeight = 1.0;
    bool avoidOverlap = false;
    double creaseFillet = 0.0;
    // 原始 4×4 矩阵（Maya 行向量约定）。提供时链内核按笔记 §4 直接用
    // T = bindPre * matrix 求线性部分，避免四元数乘序歧义。
    const std::vector<MMatrix>* poseMatrix = nullptr;      // .matrix[i]
    const std::vector<MMatrix>* bindPreMatrix = nullptr;   // .bindPreMatrix[i]
    // [P3] 与生产端 [P2] 关联的调用编号。
    unsigned long long boneReadCall = 0;
    // 临时诊断（logicalId=18）；为空表示不追踪。
    ocd_diagnostic::Trace* trace = nullptr;
};

// 对一条链求值，返回该链在 chain.vertices 上的修正量（已含链权重）。
//
// 对应参考实现的 Curve.evaluate + tick() 中单条链的部分：
//   · 每个内部铰链用「出段方向」建局部基，取相对父骨的姿态
//   · 只把 |station| < HALF*radius 的顶点送进 Elbow
//   · 基线用 downstream 权重混合父骨/子骨刚体
//   · 修正量 = Elbow 结果 - 基线
ChainResult evaluateChain(const Chain& chain, const EvalContext& context);

} // namespace ocd_chains

