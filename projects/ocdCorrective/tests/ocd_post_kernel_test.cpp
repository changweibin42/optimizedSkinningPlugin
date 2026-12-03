#include "ocd_post_kernel.h"
#include <cassert>

int main() {
    using namespace mathcore;
    using namespace ocd_post;
    constexpr double pi = 3.14159265358979323846;
    const auto identity = ocd_math::Mat3::identity();
    const auto twist = q_axis_angle({1,0,0}, pi / 3);
    const auto bend = q_axis_angle({0,0,1}, pi / 2);
    const auto twistPose = poseFromQuaternion(twist);
    assert(std::abs(twistPose.twist - 60.0) < 1e-10 && twistPose.bend == 0.0);
    const auto bendPose = poseFromQuaternion(bend);
    assert(std::abs(bendPose.bend - 90.0) < 1e-10 && bendPose.twist == 0.0);
    assert(std::abs(poseFromQuaternion(q_axis_angle({0,0,1}, pi)).bend - 150) < 1e-10);

    assert(endFalloff(-2.0, 2, 4, 8) == 0);
    assert(endFalloff(4.0, 2, 4, 8) == 0);
    assert(endFalloff(6.0, 1, 12, 12) == 0);
    assert(endFalloff(0, 2, 4, 8) == 1);
    assert(endFalloff(3.0, 2, 4, 8) > endFalloff(3.9, 2, 4, 8));

    const ocd_hinge::Elbow rest({});
    const auto neutral = correction(rest, identity, identity, identity, 2, 0.5, 0.8, 1, 0, 0.5);
    assert(v3_len(neutral) < 1e-12);
    const ocd_hinge::Elbow twisted(twistPose);
    const auto child = ocd_math::mat3_from_quat(twist);
    const auto delta = correction(twisted, identity, identity, child, 2, 0, 0, 1, 0, 0.5);
    // The middle section twists by 30 degrees; the two-bone local baseline
    // blends the 0 and 60 degree positions with equal weights.
    assert(std::abs(delta.x) < 1e-12);
    assert(std::abs(delta.y - (std::sqrt(3.0) - 1.5)) < 1e-12);
    assert(std::abs(delta.z - (1.0 - std::sqrt(3.0)/2.0)) < 1e-12);
}
