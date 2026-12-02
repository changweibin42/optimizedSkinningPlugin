#pragma once

// Temporary diagnostic for the ArmA 0 -> 60 -> 0 degree test.
// Set OCD_MATRIX_TRACE_FILE to a writable absolute path before launching Maya.
// When unset, records are appended to ocd_matrix_trace.log in the process cwd.
// Pass the original stored quaternion lvalues in steps 2 and 3 so their
// logged addresses identify the elements actually written and consumed.
//
// 1. Construct one Trace at the deformOCD entry and pass it by pointer into
//    readBoneTransforms and the chain context. Keep it local to this call.
// 2. After successfully reading each matrix array element, use its logical ID:
//      if (trace && trace->tracks(idx)) trace->recordPose(m, poseQ[idx]);
//    In the bindPreMatrix loop:
//      if (trace && trace->tracks(idx)) trace->recordBindPre(m);
//    Immediately after the actual out_pose write for the same logical ID:
//      if (trace && trace->tracks(i)) trace->recordProduced(out_pose[i].q);
// 3. Beside the actual skinLinear return/use for the child, log that result:
//      if (trace && trace->tracks(childLogicalId))
//          trace->recordConsumed(childLogicalId, csIndex, Cs[csIndex].q,
//                                cRowMatrix);
//    cRowMatrix is the 3x3 embedded in a Maya-style MMatrix with basis vectors
//    in rows. If the kernel applies C to column vectors, transpose its 3x3
//    when packing it, or place C*e_x, C*e_y, C*e_z in the three rows.
// 4. From Maya, keep the same node/geometry, set/read rotateX at 0, 60, 0,
//    and request the matching outputGeometry after each edit. Match logs by
//    call number and by the actual M captured for each step.

#include <maya/MMatrix.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

namespace ocd_diagnostic {

class Trace {
public:
    static constexpr unsigned int logicalId = 18;

    explicit Trace(bool enabled)
        : enabled_(enabled), call_(enabled ? nextCall() : 0),
          path_(enabled ? logPath() : std::string{}) {
        if (enabled_) {
            emit("ENTRY");
        }
    }

    bool tracks(unsigned int id) const { return enabled_ && id == logicalId; }

    template <typename Quaternion>
    void recordPose(const MMatrix& matrix, const Quaternion& pose) {
        pose_ = matrix;
        poseRead_ = true;
        std::ostringstream line;
        line << std::setprecision(17) << "M=";
        appendMatrix(line, matrix, 4);
        line << " poseQ=";
        appendQuat(line, pose);
        emit("POSE", line.str());
    }

    void recordBindPre(const MMatrix& matrix) {
        bindPre_ = matrix;
        bindPreRead_ = true;
        std::ostringstream line;
        line << std::setprecision(17) << "bindPre=";
        appendMatrix(line, matrix, 4);
        emit("BIND_PRE", line.str());
    }

    template <typename Quaternion>
    void recordProduced(const Quaternion& out) {
        std::ostringstream line;
        line << std::setprecision(17) << "out_pose.q=";
        appendQuat(line, out);
        producedQuat_ = {out.x, out.y, out.z, out.w};
        producedAddress_ = addressOf(out);
        producedReady_ = true;
        appendAddress(line, producedAddress_);
        if (poseRead_ && bindPreRead_) {
            raw_ = bindPre_ * pose_;
            rawReady_ = true;
            line << " T_raw=";
            appendMatrix(line, raw_, 3);
        } else {
            line << " T_raw=unavailable poseRead=" << poseRead_
                 << " bindPreRead=" << bindPreRead_;
        }
        emit("PRODUCED", line.str());
    }

    template <typename Quaternion>
    void recordConsumed(unsigned int childId, unsigned int csIndex,
                        const Quaternion& consumed, const MMatrix& rowMatrix) const {
        std::ostringstream line;
        line << std::setprecision(17) << "childId=" << childId
             << " csIndex=" << csIndex << " Cs.q=";
        appendQuat(line, consumed);
        const auto consumedAddress = addressOf(consumed);
        appendAddress(line, consumedAddress);
        if (producedReady_) {
            const std::array<double, 4> q{consumed.x, consumed.y, consumed.z, consumed.w};
            double direct = 0.0;
            double flipped = 0.0;
            bool finite = true;
            for (unsigned int i = 0; i < q.size(); ++i) {
                finite = finite && std::isfinite(q[i]) && std::isfinite(producedQuat_[i]);
                direct = std::max(direct, std::abs(q[i] - producedQuat_[i]));
                flipped = std::max(flipped, std::abs(q[i] + producedQuat_[i]));
            }
            line << " sameQuatAddress=" << (consumedAddress == producedAddress_);
            line << " maxQuatComponentError=";
            if (finite) {
                line << std::min(direct, flipped);
            } else {
                line << "nonfinite";
            }
        }
        line << " C_row=";
        appendMatrix(line, rowMatrix, 3);
        if (rawReady_) {
            double error = 0.0;
            for (unsigned int r = 0; r < 3; ++r) {
                for (unsigned int c = 0; c < 3; ++c) {
                    const double difference = std::abs(rowMatrix[r][c] - raw_[r][c]);
                    if (!std::isfinite(difference)) {
                        line << " maxBasisError=nonfinite";
                        emit("CONSUMED", line.str());
                        return;
                    }
                    if (difference > error) {
                        error = difference;
                    }
                }
            }
            line << " maxBasisError=" << error;
        } else {
            line << " maxBasisError=unavailable";
        }
        emit("CONSUMED", line.str());
    }

private:
    static std::uint64_t nextCall() {
        static std::atomic<std::uint64_t> count{0};
        return count.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    static void appendMatrix(std::ostream& line, const MMatrix& m, unsigned int size) {
        for (unsigned int r = 0; r < size; ++r) {
            line << (r == 0 ? '[' : '|');
            for (unsigned int c = 0; c < size; ++c) {
                if (c != 0) {
                    line << ',';
                }
                line << m[r][c];
            }
        }
        line << ']';
    }

    template <typename Quaternion>
    static void appendQuat(std::ostream& line, const Quaternion& q) {
        line << '(' << q.x << ',' << q.y << ',' << q.z << ',' << q.w << ')';
    }

    template <typename Quaternion>
    static std::uintptr_t addressOf(const Quaternion& q) {
        return reinterpret_cast<std::uintptr_t>(std::addressof(q));
    }

    static void appendAddress(std::ostream& line, std::uintptr_t address) {
        line << " qAddress=0x" << std::hex << address << std::dec;
    }

    static std::string logPath() {
        const char* path = std::getenv("OCD_MATRIX_TRACE_FILE");
        return path && *path ? path : "ocd_matrix_trace.log";
    }

    void emit(const char* stage, const std::string& fields = {}) const {
        std::ostringstream line;
        line << "[OCD-MATRIX] call=" << call_ << " id=" << logicalId
             << ' ' << stage << ' ' << fields << '\n';
        static std::mutex fileMutex;
        const std::lock_guard<std::mutex> lock(fileMutex);
        std::ofstream file(path_, std::ios::binary | std::ios::app);
        file << line.str();
        file.close();
        if (!file) {
            std::fprintf(stderr, "[OCD-MATRIX] call=%llu cannot write %s\n",
                         static_cast<unsigned long long>(call_), path_.c_str());
        }
    }

    bool enabled_;
    std::uint64_t call_;
    std::string path_;
    std::array<double, 4> producedQuat_{};
    std::uintptr_t producedAddress_ = 0;
    bool producedReady_ = false;
    MMatrix pose_;
    MMatrix bindPre_;
    MMatrix raw_;
    bool poseRead_ = false;
    bool bindPreRead_ = false;
    bool rawReady_ = false;
};

}  // namespace ocd_diagnostic
