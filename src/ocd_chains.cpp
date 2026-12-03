#include "ocd_chains.h"

#include "ocd_math.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>

#include <maya/MGlobal.h>
#include <maya/MQuaternion.h>
#include <maya/MTransformationMatrix.h>

namespace ocd_chains {

namespace {

// 临时诊断：把铰链的完整输入/中间量写入文件，供 Python 用同一份数据复算。
// 由 OCD_CHAINS_TRACE_FILE 指定路径；未设置时不写。
void traceLine(const std::string& line) {
    const char* path = std::getenv("OCD_CHAINS_TRACE_FILE");
    if (path == nullptr || path[0] == '\0') return;
    static std::mutex fileMutex;
    const std::lock_guard<std::mutex> lock(fileMutex);
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file << line << '\n';
}

// 逐顶点诊断走独立文件，避免与 [SAMPLE] 混在一起。
void traceVertex(const std::string& line) {
    const char* path = std::getenv("OCD_VERTEX_TRACE_FILE");
    if (path == nullptr || path[0] == '\0') return;
    static std::mutex fileMutex;
    const std::lock_guard<std::mutex> lock(fileMutex);
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file << line << '\n';
}

// [ELBOW]：Elbow.point 的原始局部返回值。
void traceElbow(const std::string& line) {
    const char* path = std::getenv("OCD_ELBOW_TRACE_FILE");
    if (path == nullptr || path[0] == '\0') return;
    static std::mutex fileMutex;
    const std::lock_guard<std::mutex> lock(fileMutex);
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file << line << '\n';
}

// [RECON]：世界重建所需的全部中间量。
void traceRecon(const std::string& line) {
    const char* path = std::getenv("OCD_RECON_TRACE_FILE");
    if (path == nullptr || path[0] == '\0') return;
    static std::mutex fileMutex;
    const std::lock_guard<std::mutex> lock(fileMutex);
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file << line << '\n';
}

// [CH]：逐顶点 × 逐铰链的 pos / base_h / rigid / delta。
void traceChain(const std::string& line) {
    const char* path = std::getenv("OCD_CHAIN_TRACE_FILE");
    if (path == nullptr || path[0] == '\0') return;
    static std::mutex fileMutex;
    const std::lock_guard<std::mutex> lock(fileMutex);
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file << line << '\n';
}

void appendMat(std::string& out, const ocd_math::Mat3& m) {
    char buf[512];
    snprintf(buf, sizeof(buf),
        "[%.17g,%.17g,%.17g|%.17g,%.17g,%.17g|%.17g,%.17g,%.17g]",
        m.m[0], m.m[1], m.m[2], m.m[3], m.m[4], m.m[5], m.m[6], m.m[7], m.m[8]);
    out += buf;
}

void appendMMatrix(std::string& out, const MMatrix& m) {
    char buf[768];
    snprintf(buf, sizeof(buf),
        "[%.17g,%.17g,%.17g,%.17g|%.17g,%.17g,%.17g,%.17g|"
        "%.17g,%.17g,%.17g,%.17g|%.17g,%.17g,%.17g,%.17g]",
        m[0][0], m[0][1], m[0][2], m[0][3],
        m[1][0], m[1][1], m[1][2], m[1][3],
        m[2][0], m[2][1], m[2][2], m[2][3],
        m[3][0], m[3][1], m[3][2], m[3][3]);
    out += buf;
}

} // namespace

using mathcore::v3_add;
using mathcore::v3_cross;
using mathcore::v3_dot;
using mathcore::v3_len;
using mathcore::v3_norm;
using mathcore::v3_scale;
using mathcore::v3_sub;

namespace {

constexpr double kPi = 3.14159265358979323846;

// 参考实现的 HALF / REACH 定义在「半径归一化」的局部空间里。
constexpr double kHalf = ocd_hinge::halfSpan;   // 6.0

double weightOn(const std::vector<std::pair<int, double>>& w, int bone) {
    for (const auto& kv : w)
        if (kv.first == bone) return kv.second;
    return 0.0;
}

// 点投影到有限线段，返回最近距离平方与参数 t。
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

// 参考实现的 read_rotation(quat, old_bend=0, old_direction=0)。
void readRotation(const Quat& in, double& bend, double& twist, double& direction) {
    // 四个分量同时变号才代表同一旋转的另一表示。
    Quat q = in;
    if (q.w < 0.0) {
        q.x = -q.x; q.y = -q.y; q.z = -q.z; q.w = -q.w;
    }
    const double axial = std::hypot(q.w, q.x);
    const double swing = std::hypot(q.y, q.z);
    twist = 2.0 * std::atan2(q.x, q.w) * 180.0 / kPi;
    direction = 0.0;
    if (swing < 1e-9 || axial < 1e-9) {
        bend = (swing < 1e-9) ? 0.0 : 150.0;
        return;
    }
    bend = std::min(150.0, 2.0 * std::atan2(swing, axial) * 180.0 / kPi);
    direction = std::atan2(q.z * q.x - q.y * q.w, q.z * q.w + q.y * q.x) *
        180.0 / kPi;
    // Python 的 % 对正模数返回非负值；C++ fmod 不是，需显式归正。
    double delta = std::fmod(direction + 180.0, 360.0);
    if (delta < 0.0) delta += 360.0;
    delta -= 180.0;
    if (std::abs(delta) > 90.0) {
        bend = -bend;
        double wrapped = std::fmod(direction, 360.0);
        if (wrapped < 0.0) wrapped += 360.0;
        direction = wrapped - 180.0;
    }
    if (!std::isfinite(bend)) bend = 0.0;
    if (!std::isfinite(twist)) twist = 0.0;
    if (!std::isfinite(direction)) direction = 0.0;
}

} // namespace

Chain buildChain(const std::vector<int>& order, const std::vector<Vec3>& pivots,
                 const std::vector<Vec3>& bindWorld,
                 const std::vector<std::vector<std::pair<int, double>>>& vertexWeights,
                 double minChainWeight) {
    Chain chain;
    if (order.size() < 3) return chain;
    for (int bone : order) {
        if (bone < 0 || static_cast<size_t>(bone) >= pivots.size()) return chain;
    }

    chain.bones = order;
    chain.pivots.reserve(order.size());
    for (int bone : order) chain.pivots.push_back(pivots[static_cast<size_t>(bone)]);
    chain.bindPivots = chain.pivots;

    chain.cumulative.assign(order.size(), 0.0);
    for (size_t i = 1; i < order.size(); ++i) {
        chain.cumulative[i] = chain.cumulative[i - 1] +
            v3_len(v3_sub(chain.pivots[i], chain.pivots[i - 1]));
    }
    chain.total = chain.cumulative.back();
    if (chain.total < 1e-9) return Chain{};

    // ---- 顶点归属（笔记 §3.3）：W = 路径各列之和，只缓存 W > 1e-8 ----
    for (size_t v = 0; v < bindWorld.size(); ++v) {
        double chainWeight = 0.0;
        for (int bone : order) chainWeight += weightOn(vertexWeights[v], bone);
        if (chainWeight <= minChainWeight) continue;
        chain.vertices.push_back(static_cast<unsigned int>(v));
        chain.weights.push_back(chainWeight);
        chain.bindPoints.push_back(bindWorld[v]);
    }
    if (chain.vertices.empty()) return Chain{};

    // ---- 内部铰链（笔记 §3.4）----
    chain.hinges.assign(order.size(), Hinge{});
    for (size_t h = 1; h + 1 < order.size(); ++h) {
        Hinge& hinge = chain.hinges[h];
        hinge.parent = order[h - 1];
        hinge.child = order[h];
        hinge.pivotBind = chain.pivots[h];

        const Vec3 in = v3_sub(chain.pivots[h], chain.pivots[h - 1]);
        const Vec3 out = v3_sub(chain.pivots[h + 1], chain.pivots[h]);
        const double inLen = v3_len(in);
        const double outLen = v3_len(out);
        // 入段或出段长度小于 1e-7 时跳过该铰链。
        if (inLen < 1e-7 || outLen < 1e-7) continue;

        hinge.axis = v3_scale(out, 1.0 / outLen);
        hinge.segmentLength = std::min(inLen, outLen);

        // 取与 X 最不平行的世界基轴；并列时复现 NumPy 首次命中。
        const double ax = std::abs(hinge.axis.x);
        const double ay = std::abs(hinge.axis.y);
        const double az = std::abs(hinge.axis.z);
        int smallest = 0;
        double best = ax;
        if (ay < best) { smallest = 1; best = ay; }
        if (az < best) { smallest = 2; best = az; }
        Vec3 reference{0.0, 0.0, 0.0};
        if (smallest == 0) reference.x = 1.0;
        else if (smallest == 1) reference.y = 1.0;
        else reference.z = 1.0;

        Vec3 y = v3_sub(reference, v3_scale(hinge.axis, v3_dot(reference, hinge.axis)));
        if (v3_len(y) < 1e-12) continue;
        hinge.basisY = v3_norm(y);
        hinge.basisZ = v3_norm(v3_cross(hinge.axis, hinge.basisY));
        hinge.usable = true;
    }

    // ---- 半径与逐顶点缓存（笔记 §3.5、§3.6）----
    const size_t n = chain.vertices.size();
    for (size_t h = 1; h + 1 < order.size(); ++h) {
        Hinge& hinge = chain.hinges[h];
        if (!hinge.usable) continue;

        const double scale = std::max(hinge.segmentLength, 1e-9);

        // 半径：核权 = 该关节权重 / (1 + (localX/scale)²)，按距离升序取
        // 累积核权首次过半处的距离。
        struct Sample { double distance; double kernel; };
        std::vector<Sample> samples;
        samples.reserve(n);
        for (size_t k = 0; k < n; ++k) {
            const unsigned int v = chain.vertices[k];
            const double influence = weightOn(vertexWeights[v], hinge.child);
            if (influence <= 1e-8) continue;
            const Vec3 offset = v3_sub(chain.bindPoints[k], hinge.pivotBind);
            const double along = v3_dot(offset, hinge.axis);
            const Vec3 radial = v3_sub(offset, v3_scale(hinge.axis, along));
            const double ratio = along / scale;
            const double kernel = influence / (1.0 + ratio * ratio);
            if (kernel > 1e-12) samples.push_back({v3_len(radial), kernel});
        }
        double radius = 0.0;
        if (samples.empty()) {
            // 回退：绑定轴向高斯 × W
            std::vector<Sample> fallback;
            for (size_t k = 0; k < n; ++k) {
                const Vec3 offset = v3_sub(chain.bindPoints[k], hinge.pivotBind);
                const double along = v3_dot(offset, hinge.axis);
                const Vec3 radial = v3_sub(offset, v3_scale(hinge.axis, along));
                const double gauss = std::exp(-(along / scale) * (along / scale));
                fallback.push_back({v3_len(radial), gauss * chain.weights[k]});
            }
            std::sort(fallback.begin(), fallback.end(),
                      [](const Sample& a, const Sample& b) {
                          return a.distance < b.distance;
                      });
            double total = 0.0;
            for (const auto& s : fallback) total += s.kernel;
            if (total <= 1e-12) continue;
            double run = 0.0;
            for (const auto& s : fallback) {
                run += s.kernel;
                if (run >= total * 0.5) { radius = s.distance; break; }
            }
        }
        else {
            std::sort(samples.begin(), samples.end(),
                      [](const Sample& a, const Sample& b) {
                          return a.distance < b.distance;
                      });
            double total = 0.0;
            for (const auto& s : samples) total += s.kernel;
            if (total <= 1e-12) continue;
            double run = 0.0;
            for (const auto& s : samples) {
                run += s.kernel;
                if (run >= total * 0.5) { radius = s.distance; break; }
            }
        }
        if (radius < 1e-8) continue;
        hinge.radius = radius;

        // 逐顶点：材料弧长 → s → L，以及 downstream 与 true-ref
        hinge.localX.assign(n, 0.0);
        hinge.localY.assign(n, 0.0);
        hinge.localZ.assign(n, 0.0);
        hinge.downstream.assign(n, 0.0);
        hinge.support.assign(n, 0.0);
        hinge.bindDiffX.assign(n, 0.0);
        hinge.bindDiffY.assign(n, 0.0);
        hinge.bindDiffZ.assign(n, 0.0);
        hinge.positive.assign(n, 0);

        const double hingeArc = chain.cumulative[h];
        const double incomingLength = hingeArc - chain.cumulative[h - 1];
        const double outgoingLength = chain.cumulative[h + 1] - hingeArc;
        for (size_t k = 0; k < n; ++k) {
            const Vec3 point = chain.bindPoints[k];

            // 投影到整条绑定折线，取最近段的弧长
            double bestDistance = 1e300;
            double bestArc = 0.0;
            for (size_t seg = 1; seg < order.size(); ++seg) {
                double t = 0.0;
                const double d2 = projectOnSegment(
                    point, chain.pivots[seg - 1], chain.pivots[seg], t);
                // 严格小于才更新：等距时保留较早段。
                if (d2 < bestDistance) {
                    bestDistance = d2;
                    bestArc = chain.cumulative[seg - 1] +
                        (chain.cumulative[seg] - chain.cumulative[seg - 1]) * t;
                }
            }
            const double s = bestArc - hingeArc;

            const Vec3 offset = v3_sub(point, hinge.pivotBind);
            const double localYraw = v3_dot(offset, hinge.basisY);
            const double localZraw = v3_dot(offset, hinge.basisZ);

            hinge.localX[k] = s / hinge.radius;
            hinge.localY[k] = localYraw / hinge.radius;
            hinge.localZ[k] = localZraw / hinge.radius;
            hinge.positive[k] = s >= 0.0 ? 1 : 0;

            // downstream 含关节 i 自己
            double downstreamWeight = 0.0;
            for (size_t b = h; b < order.size(); ++b)
                downstreamWeight += weightOn(vertexWeights[chain.vertices[k]],
                                             order[b]);
            const double W = chain.weights[k];
            hinge.downstream[k] = W > 1e-9
                ? std::clamp(downstreamWeight / W, 0.0, 1.0) : 0.0;

            // A chain can span several limbs. Only the neighboring segments
            // and their skin weights support this hinge's correction.
            const auto smooth = [](double x) {
                const double t = std::clamp(x, 0.0, 1.0);
                return t * t * (3.0 - 2.0 * t);
            };
            const double extent = std::min(s < 0.0 ? incomingLength : outgoingLength,
                                           kHalf * radius);
            const double along = std::abs(s) / extent;
            const double radial = std::sqrt(bestDistance) / radius;
            const auto& weights = vertexWeights[chain.vertices[k]];
            const double localWeight = weightOn(weights, order[h - 1])
                + weightOn(weights, order[h]) + weightOn(weights, order[h + 1]);
            hinge.support[k] = smooth((1.0 - along) / 0.4)
                * smooth(2.5 - radial) * smooth(localWeight / W);

            // true - ref：ref 用 L*R 经 F 转回绑定世界基
            const Vec3 trueVec = v3_sub(point, hinge.pivotBind);
            const Vec3 refVec = v3_add(
                v3_scale(hinge.axis, s),
                v3_add(v3_scale(hinge.basisY, localYraw),
                       v3_scale(hinge.basisZ, localZraw)));
            const Vec3 diff = v3_sub(trueVec, refVec);
            hinge.bindDiffX[k] = v3_dot(diff, hinge.axis);
            hinge.bindDiffY[k] = v3_dot(diff, hinge.basisY);
            hinge.bindDiffZ[k] = v3_dot(diff, hinge.basisZ);
        }
    }
    return chain;
}

double estimateRadius(const Chain& chain, int hingeIndex,
                      const std::vector<Vec3>& /*bindWorld*/,
                      const std::vector<std::vector<std::pair<int, double>>>& /*vertexWeights*/) {
    // 半径在 buildChain 内按参考实现的核权中位数算好并缓存。
    if (hingeIndex <= 0 || static_cast<size_t>(hingeIndex) >= chain.hinges.size())
        return 1.0;
    const Hinge& hinge = chain.hinges[static_cast<size_t>(hingeIndex)];
    return hinge.usable ? hinge.radius : 1.0;
}

ChainResult evaluateChain(const Chain& chain, const EvalContext& context) {
    ChainResult result;
    result.correction.assign(chain.vertices.size(), Vec3{0.0, 0.0, 0.0});
    if (!chain.usable() || context.rest == nullptr || context.pose == nullptr ||
        context.vertexWeights == nullptr || context.bindWorld == nullptr)
        return result;

    const auto& rest = *context.rest;
    const auto& Cs = *context.pose;
    const auto& bindWorld = *context.bindWorld;
    const size_t n = chain.vertices.size();

    // 蒙皮线性部分（笔记 §4）：T[j] = inverse(B[j]) * M[j]
    //
    // 本项目的 rest[] 存的就是 bindPreMatrix 的旋转，而 bindPreMatrix 本身
    // 已经是「绑定世界变换的逆」。所以：
    //     T = bindPreMatrix @ matrix = restQ · poseQ
    // 其中 poseQ = Cs · restQ⁻¹（生产端 Cs = poseQ·restQ）。
    //
    // 逐级对拍结论（ArmA 扭转 60°，parent=17 child=18）：
    //   · 只取 poseQ            → C 变成纯 Z 旋转，与参考的斜轴矩阵不符
    //   · restQ · poseQ         → 与 Python 的 bindPreMatrix @ matrix 一致
    const auto skinLinear = [&](int bone) -> Quat {
        const size_t b = static_cast<size_t>(bone);
        if (b >= rest.size()) return Quat{0.0, 0.0, 0.0, 1.0};
        const Quat bindPre = rest[b].q;                                  // B
        const Quat pose = mathcore::q_mul(Cs[b].q,
                                          mathcore::q_inverse(rest[b].q)); // M 的旋转
        return mathcore::q_mul(bindPre, pose);                           // B·M
    };

    for (size_t h = 1; h + 1 < chain.hinges.size(); ++h) {
        const Hinge& hinge = chain.hinges[h];
        if (!hinge.usable) continue;
        if (hinge.localX.size() != n) continue;
        const size_t pb = static_cast<size_t>(hinge.parent);
        const size_t cb = static_cast<size_t>(hinge.child);
        if (pb >= rest.size() || cb >= rest.size()) continue;

        // [打点 B] 从铰链到实际数组访问的完整映射链。
        if (std::getenv("OCD_PIVOT_TRACE")) {
            char line[400];
            snprintf(line, sizeof(line),
                "[CHAIN] h=%zu parentSlot=%d parentId=%d childSlot=%d childId=%d "
                "bones[h-1]=%d bones[h]=%d "
                "P.t=(%.6f,%.6f,%.6f) P.q=(%.4f,%.4f,%.4f,%.4f) "
                "C.t=(%.6f,%.6f,%.6f) C.q=(%.4f,%.4f,%.4f,%.4f)",
                h, static_cast<int>(h) - 1, hinge.parent,
                static_cast<int>(h), hinge.child,
                h >= 1 ? chain.bones[h - 1] : -1,
                h < chain.bones.size() ? chain.bones[h] : -1,
                Cs[pb].t.x, Cs[pb].t.y, Cs[pb].t.z,
                Cs[pb].q.x, Cs[pb].q.y, Cs[pb].q.z, Cs[pb].q.w,
                Cs[cb].t.x, Cs[cb].t.y, Cs[cb].t.z,
                Cs[cb].q.x, Cs[cb].q.y, Cs[cb].q.z, Cs[cb].q.w);
            MGlobal::displayInfo(line);
        }

        // [P2] 消费端：与生产端 [P3] 用同一 callId 关联。
        if (std::getenv("OCD_PIVOT_TRACE") && (hinge.parent == 18 ||
            hinge.child == 18 || hinge.parent == 22 || hinge.child == 22)) {
            char l1[256];
            snprintf(l1, sizeof(l1),
                "[P2a] call=%llu h=%zu role=P id=%d CsIdx=%zu q=%.5f %.5f %.5f %.5f",
                context.boneReadCall, h, hinge.parent, pb,
                Cs[pb].q.x, Cs[pb].q.y, Cs[pb].q.z, Cs[pb].q.w);
            MGlobal::displayInfo(l1);
            char l2[256];
            snprintf(l2, sizeof(l2),
                "[P2b] call=%llu h=%zu role=C id=%d CsIdx=%zu q=%.5f %.5f %.5f %.5f t=%.6f %.6f %.6f",
                context.boneReadCall, h, hinge.child, cb,
                Cs[cb].q.x, Cs[cb].q.y, Cs[cb].q.z, Cs[cb].q.w,
                Cs[cb].t.x, Cs[cb].t.y, Cs[cb].t.z);
            MGlobal::displayInfo(l2);
        }

        // In column-vector convention, the relative transform is F * inverse(P) * C * transpose(F).
        ocd_math::Mat3 F;
        F.m[0] = hinge.axis.x;   F.m[1] = hinge.axis.y;   F.m[2] = hinge.axis.z;
        F.m[3] = hinge.basisY.x; F.m[4] = hinge.basisY.y; F.m[5] = hinge.basisY.z;
        F.m[6] = hinge.basisZ.x; F.m[7] = hinge.basisZ.y; F.m[8] = hinge.basisZ.z;

        // 线性部分（笔记 §4）：T[j] = inverse(B[j]) * M[j]
        //
        // 直接乘完整 4×4 再取左上 3×3，不用四元数往返：
        // 日志实测 q_mul(pose,bindPre) 复现 T_raw，而当前的 q_mul(bindPre,pose)
        // 复现的是错误的 C_row，偏差 0.5855 就来自这次乘序。
        //
        // 约定：Maya 的 MMatrix 用行向量（v' = v·M），本文件的 Mat3 用列向量
        //（v' = M·v），所以取出 3×3 后整体转置一次再进内核。父子同路径。
        const auto skinLinearMatrix = [&](int bone, ocd_math::Mat3& out) {
            const size_t b = static_cast<size_t>(bone);
            if (context.poseMatrix == nullptr || context.bindPreMatrix == nullptr ||
                b >= context.poseMatrix->size() || b >= context.bindPreMatrix->size())
                return false;
            const MMatrix& M = (*context.poseMatrix)[b];
            const MMatrix& B = (*context.bindPreMatrix)[b];
            const MMatrix T = B * M;      // 行向量约定
            for (unsigned int r = 0; r < 3; ++r)
                for (unsigned int c = 0; c < 3; ++c)
                    out.m[c * 3 + r] = T[r][c];   // 转置成列向量语义
            return true;
        };

        ocd_math::Mat3 C;
        ocd_math::Mat3 P;
        if (!skinLinearMatrix(hinge.child, C) || !skinLinearMatrix(hinge.parent, P)) {
            // 没有原始矩阵时退回旧的四元数路径，保持可用性。
            C = ocd_math::mat3_from_quat(skinLinear(hinge.child));
            P = ocd_math::mat3_from_quat(skinLinear(hinge.parent));
        }
        ocd_math::Mat3 Pinv;
        if (!P.inverse(Pinv)) continue;
        const ocd_math::Mat3 rel = F * Pinv * C * F.transposed();
        // 行向量表示的正交极因子用于角度分解，完整 P/C 仍用于位置求值。
        const ocd_math::Mat3 rotRow = ocd_math::polar_rotation(rel.transposed());
        // Curve.evaluate in the preview extracts the quaternion from this
        // row-vector rotation with Maya's MTransformationMatrix.
        MMatrix mayaRotation;
        for (unsigned int r = 0; r < 3; ++r)
            for (unsigned int c = 0; c < 3; ++c)
                mayaRotation[r][c] = rotRow.m[r * 3 + c];
        const MQuaternion q = MTransformationMatrix(mayaRotation).rotation();
        const Quat relQuat = mathcore::q_normalize(Quat{q.x, q.y, q.z, q.w});


        // 临时诊断（logicalId=18）：把链内核实际使用的 C 报给 Trace。
        // 头文件要求 C_row 是「基向量在行」的 Maya 风格矩阵；
        // 本文件的 C 是列向量语义（apply 时 v' = C·v），故按行打包 C 的三列。
        //
        // 关键：第三个参数必须直接传 Cs[csIndex].q 这个原始左值
        //（不是临时四元数副本），这样日志里的 qAddress 才能判断
        // 生产端写入的 out_pose[i].q 与消费端读到的 Cs 是否是同一元素。
        if (context.trace != nullptr && context.trace->tracks(hinge.child)) {
            const ocd_math::Mat3 cRowT = C.transposed();
            MMatrix rowMatrix;
            for (unsigned int r = 0; r < 3; ++r)
                for (unsigned int c = 0; c < 3; ++c)
                    rowMatrix[r][c] = cRowT.m[r * 3 + c];
            context.trace->recordConsumed(hinge.child,
                                          static_cast<unsigned int>(cb),
                                          Cs[cb].q, rowMatrix);
        }

        // [LVL] 分级打点：与 Python 参考的 [L2]/[L3]/[L4] 逐层对齐。
        if (std::getenv("OCD_LEVEL_TRACE") && hinge.child == 18) {
            char l2[420];
            snprintf(l2, sizeof(l2),
                "[CP] P=[%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f]",
                P.m[0], P.m[1], P.m[2], P.m[3], P.m[4], P.m[5], P.m[6],
                P.m[7], P.m[8]);
            MGlobal::displayInfo(l2);
            snprintf(l2, sizeof(l2),
                "[CP] C=[%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f]",
                C.m[0], C.m[1], C.m[2], C.m[3], C.m[4], C.m[5], C.m[6],
                C.m[7], C.m[8]);
            MGlobal::displayInfo(l2);
            snprintf(l2, sizeof(l2),
                "[CP] F=[%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f]",
                F.m[0], F.m[1], F.m[2], F.m[3], F.m[4], F.m[5], F.m[6],
                F.m[7], F.m[8]);
            MGlobal::displayInfo(l2);
            snprintf(l2, sizeof(l2),
                "[CP] rel=[%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f]",
                rel.m[0], rel.m[1], rel.m[2], rel.m[3], rel.m[4], rel.m[5],
                rel.m[6], rel.m[7], rel.m[8]);
            MGlobal::displayInfo(l2);
        }

        double bend = 0.0, twist = 0.0, direction = 0.0;
        readRotation(relQuat, bend, twist, direction);

        // 临时诊断：写出一份完整样本，供 Python 用完全相同的输入复算。
        if (std::getenv("OCD_CHAINS_TRACE_FILE") != nullptr &&
            context.poseMatrix != nullptr && context.bindPreMatrix != nullptr &&
            pb < context.poseMatrix->size() && cb < context.poseMatrix->size() &&
            pb < context.bindPreMatrix->size() &&
            cb < context.bindPreMatrix->size()) {
            std::string line = "[SAMPLE] call=";
            char head[192];
            snprintf(head, sizeof(head), "%llu h=%zu parentId=%d childId=%d ",
                     context.boneReadCall, h, hinge.parent, hinge.child);
            line += head;
            line += "Bp=";
            appendMMatrix(line, (*context.bindPreMatrix)[pb]);
            line += " Mp=";
            appendMMatrix(line, (*context.poseMatrix)[pb]);
            line += " Bc=";
            appendMMatrix(line, (*context.bindPreMatrix)[cb]);
            line += " Mc=";
            appendMMatrix(line, (*context.poseMatrix)[cb]);
            line += " F=";
            appendMat(line, F);
            line += " P=";
            appendMat(line, P);
            line += " C=";
            appendMat(line, C);
            line += " Pinv=";
            appendMat(line, Pinv);
            line += " rel=";
            appendMat(line, rel);
            // rot 是传给四元数转换的行向量旋转矩阵。
            line += " rot=";
            appendMat(line, rotRow);
            char tail[256];
            snprintf(tail, sizeof(tail),
                " q=(%.17g,%.17g,%.17g,%.17g) bend=%.10f twist=%.10f dir=%.10f",
                relQuat.x, relQuat.y, relQuat.z, relQuat.w,
                bend, twist, direction);
            line += tail;
            traceLine(line);
        }
        if (std::getenv("OCD_LEVEL_TRACE") && hinge.child == 18) {
            char l2[256];
            snprintf(l2, sizeof(l2),
                "[CP] relQuat=(%.6f,%.6f,%.6f,%.6f) bend=%.4f twist=%.4f dir=%.4f",
                relQuat.x, relQuat.y, relQuat.z, relQuat.w,
                bend, twist, direction);
            MGlobal::displayInfo(l2);
        }
        // bend 与 twist 同时接近零才跳过；纯扭转要参与求值。
        if (std::max(std::abs(bend), std::abs(twist)) < 1e-8) continue;

        ocd_hinge::Pose pose;
        pose.bend = bend;
        pose.twist = twist;
        pose.direction = direction;
        pose.avoidOverlap = context.avoidOverlap;  // 旧版内侧避让
        // 二级补偿通道来自节点属性，经 EvalContext 传入；此前这里恒为零，
        // 导致 Maya 上的滑块值到不了多链 Elbow。
        pose.values = context.channelValues;
        pose.creaseFillet = context.creaseFillet;
        const ocd_hinge::Elbow elbow(pose);

        // 关节当前世界枢轴 o = poseT[childLogicalId]（即 .matrix[i] 的平移行）。
        //
        // 笔记 §4 里的 o 是该关节当前世界枢轴；父侧、子侧与解析点的世界重建
        // 共用同一个 o。ArmB 的绑定位置仍用于定义出骨方向（见 buildChain）。
        //
        // 不能用 Cs[i].t：那是刚性蒙皮变换的平移项（探针实测在手臂上差
        // 46.77 单位）。也不做缺省回退——没有 pivotNow 时宁可跳过该铰链，
        // 也不要悄悄用一个错误的枢轴继续算。
        if (context.pivotNow == nullptr || cb >= context.pivotNow->size())
            continue;
        if (context.pivotKnown != nullptr &&
            (cb >= context.pivotKnown->size() || !(*context.pivotKnown)[cb]))
            continue;
        const Vec3 o = (*context.pivotNow)[cb];

        // 打点：确认 o、相对旋转与 downstream，供三项验收对拍。
        if (std::getenv("OCD_CHAINS_TRACE")) {
            char line[320];
            snprintf(line, sizeof(line),
                "[HINGE] call=%llu h=%zu parentId=%d childId=%d "
                "bend=%.4f twist=%.4f dir=%.4f o=(%.6f,%.6f,%.6f)",
                context.boneReadCall, h, hinge.parent, hinge.child,
                bend, twist, direction, o.x, o.y, o.z);
            MGlobal::displayInfo(line);
        }

        const ocd_math::Mat3 hingeToBind = F.transposed();
        for (size_t k = 0; k < n; ++k) {
            const Vec3 p = chain.bindPoints[k];
            const Vec3 trueVec = v3_sub(p, hinge.pivotBind);

            const Vec3 rigid0 = v3_add(P.apply(trueVec), o);
            const Vec3 rigid1 = v3_add(C.apply(trueVec), o);
            const Vec3 base = v3_add(rigid0,
                v3_scale(v3_sub(rigid1, rigid0), hinge.downstream[k]));

            const bool positive = hinge.positive[k] != 0;
            const Vec3 branchPoint = positive ? rigid1 : rigid0;
            const Vec3 diffLocal{
                hinge.bindDiffX[k], hinge.bindDiffY[k], hinge.bindDiffZ[k]};

            const double support = hinge.support[k];
            Vec3 pos = branchPoint;
            // 解析分支里的中间量也用于 [RECON]。
            Vec3 shapedDbg{0.0, 0.0, 0.0};
            Vec3 shapedBindDbg{0.0, 0.0, 0.0};
            Vec3 analyticDbg{0.0, 0.0, 0.0};
            Vec3 diffWorldDbg{0.0, 0.0, 0.0};
            // 局部支持外回到蒙皮基线，避免刚性分支差量传至远端。
            const bool inside = support > 0.0 && std::abs(hinge.localX[k]) < kHalf;
            if (inside) {
                const Vec3 local{hinge.localX[k], hinge.localY[k], hinge.localZ[k]};
                const Vec3 shaped = elbow.point(local.x, local.y, local.z);
                shapedDbg = shaped;

                // [ELBOW] 刚返回的局部值，在乘 R / 转空间 / 加偏移之前。
                if (std::getenv("OCD_ELBOW_TRACE_FILE") != nullptr &&
                    ((chain.vertices[k] == 894 && hinge.child == 18) ||
                     (chain.vertices[k] == 3291 && hinge.child == 6))) {
                    std::string eline = "[ELBOW] ";
                    char ehead[512];
                    snprintf(ehead, sizeof(ehead),
                        "call=%llu h=%zu childId=%d vertex=%u "
                        "bend=%.17g twist=%.17g dir=%.17g "
                        "avoidOverlap=%d fillet=%.17g R=%.17g "
                        "L=(%.17g,%.17g,%.17g) "
                        "shaped=(%.17g,%.17g,%.17g)",
                        context.boneReadCall, h, hinge.child, chain.vertices[k],
                        bend, twist, direction,
                        pose.avoidOverlap ? 1 : 0, pose.creaseFillet,
                        hinge.radius,
                        local.x, local.y, local.z,
                        shaped.x, shaped.y, shaped.z);
                    eline += ehead;
                    traceElbow(eline);
                }


                // Elbow 输出回到绑定世界基：shaped*R 经 F，再由 P 变换
                const Vec3 shapedBind = v3_add(
                    v3_scale(hinge.axis, shaped.x * hinge.radius),
                    v3_add(v3_scale(hinge.basisY, shaped.y * hinge.radius),
                           v3_scale(hinge.basisZ, shaped.z * hinge.radius)));
                const Vec3 analytic = v3_add(P.apply(shapedBind), o);
                // 缓存保存 F 基下的分量，先回到绑定世界基，再按分支回填。
                const Vec3 diffBind = hingeToBind.apply(diffLocal);
                const ocd_math::Mat3& branchLinear = positive ? C : P;
                const Vec3 diffWorld = branchLinear.apply(diffBind);
                shapedBindDbg = shapedBind;
                analyticDbg = analytic;
                diffWorldDbg = diffWorld;
                pos = v3_add(analytic, diffWorld);
            }
            const Vec3 delta = v3_scale(v3_sub(pos, base), support);
            if (support < 1.0) pos = v3_add(base, delta);
            result.correction[k] = v3_add(result.correction[k], delta);

            // [CH] 逐顶点 × 逐铰链的完整量，供 Python 按链分组复算。
            // base_h 是**该铰链自己的**基线，不能用 V 行的最终 base 代替。
            if (std::getenv("OCD_CHAIN_TRACE_FILE") != nullptr) {
                const Vec3 baseH = base;
                const Vec3 deltaH = delta;
                std::string cline = "[CH] ";
                char chead[768];
                snprintf(chead, sizeof(chead),
                    "call=%llu v=%u chainHead=%d chainTail=%d nBones=%zu "
                    "h=%zu W=%.17g downstream=%.17g support=%.17g "
                    "pos=(%.17g,%.17g,%.17g) baseH=(%.17g,%.17g,%.17g) "
                    "rigid0=(%.17g,%.17g,%.17g) rigid1=(%.17g,%.17g,%.17g) "
                    "delta=(%.17g,%.17g,%.17g)",
                    context.boneReadCall, chain.vertices[k],
                    chain.bones.empty() ? -1 : chain.bones.front(),
                    chain.bones.empty() ? -1 : chain.bones.back(),
                    chain.bones.size(), h,
                    chain.weights[k], hinge.downstream[k], support,
                    pos.x, pos.y, pos.z,
                    baseH.x, baseH.y, baseH.z,
                    rigid0.x, rigid0.y, rigid0.z,
                    rigid1.x, rigid1.y, rigid1.z,
                    deltaH.x, deltaH.y, deltaH.z);
                cline += chead;
                traceChain(cline);
            }

            // [RECON] 世界重建的完整中间量。放在 pos / delta 定稿之后、
            // 链权重累加之前，因此日志里的 pos 与 delta 都是最终解析值。
            const bool reconArm = hinge.child == 18 &&
                (chain.vertices[k] == 894 || chain.vertices[k] == 1646);
            const bool reconTorso = chain.vertices[k] == 3291 &&
                hinge.child == 6 && h == 4 && !chain.bones.empty() &&
                chain.bones.front() == 0 && chain.bones.back() == 14;
            if (std::getenv("OCD_RECON_TRACE_FILE") != nullptr &&
                (reconArm || reconTorso)) {
                const Vec3 deltaFinal = v3_sub(pos, base);
                // refvec 和 trueVec 都在绑定世界基下。
                const Vec3 refvecDbg = v3_add(
                    v3_scale(hinge.axis, hinge.localX[k] * hinge.radius),
                    v3_add(v3_scale(hinge.basisY, hinge.localY[k] * hinge.radius),
                           v3_scale(hinge.basisZ, hinge.localZ[k] * hinge.radius)));
                const Vec3 diffBindDbg = hingeToBind.apply(diffLocal);
                std::string rline = "[RECON] ";
                char rhead[1280];
                snprintf(rhead, sizeof(rhead),
                    "call=%llu vertex=%u R=%.17g "
                    "chainHead=%d chainTail=%d h=%zu parentId=%d childId=%d inside=%d "
                    "bend=%.17g twist=%.17g dir=%.17g "
                    "F=(%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g) "
                    "P=(%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g) "
                    "C=(%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g) "
                    "o=(%.17g,%.17g,%.17g) ",
                    context.boneReadCall, chain.vertices[k], hinge.radius,
                    chain.bones.empty() ? -1 : chain.bones.front(),
                    chain.bones.empty() ? -1 : chain.bones.back(),
                    h, hinge.parent, hinge.child, inside ? 1 : 0,
                    bend, twist, direction,
                    F.m[0], F.m[1], F.m[2], F.m[3], F.m[4], F.m[5],
                    F.m[6], F.m[7], F.m[8],
                    P.m[0], P.m[1], P.m[2], P.m[3], P.m[4], P.m[5],
                    P.m[6], P.m[7], P.m[8],
                    C.m[0], C.m[1], C.m[2], C.m[3], C.m[4], C.m[5],
                    C.m[6], C.m[7], C.m[8],
                    o.x, o.y, o.z);
                rline += rhead;
                char rbody[2304];
                snprintf(rbody, sizeof(rbody),
                    "L=(%.17g,%.17g,%.17g) "
                    "bindPoint=(%.17g,%.17g,%.17g) pivotBind=(%.17g,%.17g,%.17g) "
                    "refvecBind=(%.17g,%.17g,%.17g) "
                    "truevecBind=(%.17g,%.17g,%.17g) "
                    "diffLocal=(%.17g,%.17g,%.17g) "
                    "diffBind=(%.17g,%.17g,%.17g) "
                    "shaped=(%.17g,%.17g,%.17g) "
                    "shapedBind=(%.17g,%.17g,%.17g) "
                    "analytic=(%.17g,%.17g,%.17g) "
                    "branchCorrection=(%.17g,%.17g,%.17g) "
                    "rigid0=(%.17g,%.17g,%.17g) "
                    "rigid1=(%.17g,%.17g,%.17g) "
                    "downstream=%.17g positive=%d "
                    "pos=(%.17g,%.17g,%.17g) base=(%.17g,%.17g,%.17g) "
                    "delta=(%.17g,%.17g,%.17g)",
                    hinge.localX[k], hinge.localY[k], hinge.localZ[k],
                    p.x, p.y, p.z,
                    hinge.pivotBind.x, hinge.pivotBind.y, hinge.pivotBind.z,
                    refvecDbg.x, refvecDbg.y, refvecDbg.z,
                    trueVec.x, trueVec.y, trueVec.z,
                    diffLocal.x, diffLocal.y, diffLocal.z,
                    diffBindDbg.x, diffBindDbg.y, diffBindDbg.z,
                    shapedDbg.x, shapedDbg.y, shapedDbg.z,
                    shapedBindDbg.x, shapedBindDbg.y, shapedBindDbg.z,
                    analyticDbg.x, analyticDbg.y, analyticDbg.z,
                    diffWorldDbg.x, diffWorldDbg.y, diffWorldDbg.z,
                    rigid0.x, rigid0.y, rigid0.z,
                    rigid1.x, rigid1.y, rigid1.z,
                    hinge.downstream[k], positive ? 1 : 0,
                    pos.x, pos.y, pos.z, base.x, base.y, base.z,
                    deltaFinal.x, deltaFinal.y, deltaFinal.z);
                rline += rbody;
                traceRecon(rline);
            }

            // 临时诊断：逐顶点写出一份完整样本，供 Python 同帧复算。
            // 只输出解析区内的点（abs(L.x) < HALF），并带上有符号的 delta。
            if (std::getenv("OCD_VERTEX_TRACE_FILE") != nullptr && inside) {
                const Vec3 delta = v3_sub(pos, base);
                std::string vline = "[VERT] call=";
                char vhead[320];
                snprintf(vhead, sizeof(vhead),
                    "%llu h=%zu childId=%d vertex=%u "
                    "L=(%.17g,%.17g,%.17g) downstream=%.17g positive=%d "
                    "abslx_lt_half=1 R=%.17g ",
                    context.boneReadCall, h, hinge.child,
                    chain.vertices[k],
                    hinge.localX[k], hinge.localY[k], hinge.localZ[k],
                    hinge.downstream[k], hinge.positive[k] ? 1 : 0,
                    hinge.radius);
                vline += vhead;
                char vbody[768];
                snprintf(vbody, sizeof(vbody),
                    "pos=(%.17g,%.17g,%.17g) base=(%.17g,%.17g,%.17g) "
                    "delta=(%.17g,%.17g,%.17g) "
                    "rigid0=(%.17g,%.17g,%.17g) rigid1=(%.17g,%.17g,%.17g) "
                    "o=(%.17g,%.17g,%.17g)",
                    pos.x, pos.y, pos.z, base.x, base.y, base.z,
                    delta.x, delta.y, delta.z,
                    rigid0.x, rigid0.y, rigid0.z,
                    rigid1.x, rigid1.y, rigid1.z,
                    o.x, o.y, o.z);
                vline += vbody;
                traceVertex(vline);
            }
        }
    }

    // [CW] 每条链对每个顶点的**链级**汇总：W_c 与 Σ(delta_h)。
    // 即使该顶点在本链上没有铰链贡献（d_sum = 0），也必须记录，
    // 否则调用方的 total = Σ W_c 无法从日志还原。
    if (std::getenv("OCD_CHAIN_TRACE_FILE") != nullptr) {
        for (size_t k = 0; k < n; ++k) {
            const Vec3 dsum = result.correction[k];
            std::string wline = "[CW] ";
            char whead[512];
            snprintf(whead, sizeof(whead),
                "call=%llu v=%u chainHead=%d chainTail=%d nBones=%zu "
                "W=%.17g dsum=(%.17g,%.17g,%.17g)",
                context.boneReadCall, chain.vertices[k],
                chain.bones.empty() ? -1 : chain.bones.front(),
                chain.bones.empty() ? -1 : chain.bones.back(),
                chain.bones.size(), chain.weights[k],
                dsum.x, dsum.y, dsum.z);
            wline += whead;
            traceChain(wline);
        }
    }
    return result;
}

} // namespace ocd_chains
