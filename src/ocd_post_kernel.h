#pragma once

#include "ocd_hinge.h"
#include "ocd_math.h"
#include <algorithm>
#include <cmath>

namespace ocd_post {

inline constexpr double bindVersion = 1.0;
inline constexpr unsigned headerSize = 14;
inline constexpr unsigned sampleSize = 5;

inline ocd_hinge::Pose poseFromQuaternion(mathcore::Quat q) {
    constexpr double degrees = 57.2957795130823208768;
    if (q.w < 0.0) q = {-q.x, -q.y, -q.z, -q.w};
    const double axial = std::hypot(q.w, q.x);
    const double swing = std::hypot(q.y, q.z);
    ocd_hinge::Pose pose;
    pose.twist = 2.0 * std::atan2(q.x, q.w) * degrees;
    if (swing < 1e-9) return pose;
    if (axial < 1e-9) {
        pose.bend = 150.0;
        return pose;
    }
    pose.bend = std::min(150.0, 2.0 * std::atan2(swing, axial) * degrees);
    pose.direction = std::atan2(q.z*q.x - q.y*q.w, q.z*q.w + q.y*q.x) * degrees;
    if (std::abs(pose.direction) > 90.0) {
        pose.bend = -pose.bend;
        pose.direction += pose.direction < 0.0 ? 180.0 : -180.0;
    }
    return pose;
}

inline double endFalloff(double station, double radius, double incoming, double outgoing) {
    const double span = std::min(ocd_hinge::halfSpan,
        (station < 0.0 ? incoming : outgoing) / radius);
    const double t = std::clamp((1.0 - std::abs(station) / span) / 0.35, 0.0, 1.0);
    return t*t*(3.0 - 2.0*t);
}

inline mathcore::Vec3 correction(const ocd_hinge::Elbow& elbow,
    const ocd_math::Mat3& toBind, const ocd_math::Mat3& parent,
    const ocd_math::Mat3& hinge, double radius, double station, double trueX,
    double y, double z, double downstream) {
    using namespace mathcore;
    const Vec3 trueOffset = toBind.apply(v3_scale({trueX, y, z}, radius));
    const Vec3 rigid0 = parent.apply(trueOffset);
    const Vec3 rigid1 = hinge.apply(trueOffset);
    const Vec3 baseline = v3_add(rigid0, v3_scale(v3_sub(rigid1, rigid0), downstream));
    const Vec3 offset = toBind.apply({(trueX - station)*radius, 0.0, 0.0});
    const Vec3 shaped = parent.apply(toBind.apply(v3_scale(elbow.point(station, y, z), radius)));
    // The same moving pivot belongs to both positions, so it cancels in the delta.
    return v3_sub(v3_add(shaped, (station < 0.0 ? parent : hinge).apply(offset)), baseline);
}

} // namespace ocd_post
