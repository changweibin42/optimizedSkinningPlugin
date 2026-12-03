#include "ocd_post_deformer.h"
#include "node_ids.h"
#include "ocd_post_kernel.h"

#include <maya/MDataBlock.h>
#include <maya/MDataHandle.h>
#include <maya/MDoubleArray.h>
#include <maya/MFnDoubleArrayData.h>
#include <maya/MFnMatrixAttribute.h>
#include <maya/MFnNumericAttribute.h>
#include <maya/MFnTypedAttribute.h>
#include <maya/MItGeometry.h>
#include <maya/MMatrix.h>
#include <maya/MPoint.h>
#include <maya/MQuaternion.h>
#include <maya/MTransformationMatrix.h>
#include <maya/MVector.h>

const MTypeId OcdPostDeformer::id(OCD_POST_DEFORMER_NODE_ID);
MObject OcdPostDeformer::bindSamples;
MObject OcdPostDeformer::parentBindInverse;
MObject OcdPostDeformer::hingeBindInverse;
MObject OcdPostDeformer::parentPose;
MObject OcdPostDeformer::hingePose;
MObject OcdPostDeformer::avoidOverlap;
MObject OcdPostDeformer::creaseFillet;
std::array<MObject, 11> OcdPostDeformer::channels;

void* OcdPostDeformer::creator() { return new OcdPostDeformer; }

MStatus OcdPostDeformer::initialize() {
    MStatus status;
    MFnTypedAttribute typed;
    bindSamples = typed.create("bindSamples", "bds", MFnData::kDoubleArray, MObject::kNullObj, &status);
    if (!status) return status;
    typed.setHidden(true);
    const auto addInput = [](const MObject& input) {
        const MStatus added = addAttribute(input);
        return added ? attributeAffects(input, outputGeom) : added;
    };
    if (!(status = addInput(bindSamples))) return status;

    MFnMatrixAttribute matrix;
    struct MatrixAttr { MObject* attr; const char* name; const char* shortName; bool storable; };
    const MatrixAttr matrices[] = {
        {&parentBindInverse, "parentBindInverse", "pbi", true},
        {&hingeBindInverse, "hingeBindInverse", "hbi", true},
        {&parentPose, "parentPose", "pp", false},
        {&hingePose, "hingePose", "hp", false},
    };
    for (const auto& entry : matrices) {
        *entry.attr = matrix.create(entry.name, entry.shortName, MFnMatrixAttribute::kDouble, &status);
        if (!status) return status;
        matrix.setStorable(entry.storable);
        matrix.setHidden(true);
        if (!(status = addInput(*entry.attr))) return status;
    }

    MFnNumericAttribute numeric;
    avoidOverlap = numeric.create("ocdAvoidOverlap", "oao", MFnNumericData::kBoolean, false, &status);
    if (!status) return status;
    numeric.setKeyable(true);
    if (!(status = addInput(avoidOverlap))) return status;
    creaseFillet = numeric.create("ocdCreaseFillet", "ocf", MFnNumericData::kDouble, 0.0, &status);
    if (!status) return status;
    numeric.setMin(0.0);
    numeric.setKeyable(true);
    if (!(status = addInput(creaseFillet))) return status;

    const char* names[] = {
        "ocdCenterSlideIn", "ocdCenterSlideOut", "ocdSlideInPrev", "ocdSlideInNext",
        "ocdSlideOutPrev", "ocdSlideOutNext", "ocdSlideOrthoInPrev", "ocdSlideOrthoInNext",
        "ocdSlideOrthoOutPrev", "ocdSlideOrthoOutNext", "ocdBulge"
    };
    const char* shortNames[] = {"oci","oco","oip","oin","oop","oon","oijp","oijn","oojp","oojn","obg"};
    for (size_t i = 0; i < channels.size(); ++i) {
        channels[i] = numeric.create(names[i], shortNames[i], MFnNumericData::kDouble, 0.0, &status);
        if (!status) return status;
        numeric.setMin(-1.0);
        numeric.setMax(1.0);
        numeric.setKeyable(true);
        if (!(status = addInput(channels[i]))) return status;
    }
    return MS::kSuccess;
}

namespace {
ocd_math::Mat3 linear(const MMatrix& matrix) {
    ocd_math::Mat3 result;
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            result.m[c*3+r] = matrix[r][c];
    return result;
}
} // namespace

MStatus OcdPostDeformer::deform(MDataBlock& block, MItGeometry& iter,
    const MMatrix& toWorld, unsigned int geometryIndex) {
    using namespace ocd_post;
    MStatus status;
    const double strength = block.inputValue(envelope, &status).asFloat();
    if (!status || strength == 0.0) return MS::kSuccess;
    const MObject data = block.inputValue(bindSamples, &status).data();
    if (!status || data.isNull()) return MS::kSuccess;
    const auto samples = MFnDoubleArrayData(data, &status).array(&status);
    if (!status || samples.length() < headerSize || samples[0] != bindVersion ||
        samples[1] != geometryIndex || (samples.length() - headerSize) % sampleSize != 0)
        return MS::kSuccess;

    const double radius = samples[2], incoming = samples[3], outgoing = samples[4];
    if (!(radius > 1e-8 && incoming > 1e-8 && outgoing > 1e-8))
        return MS::kSuccess;
    const unsigned n = (samples.length() - headerSize) / sampleSize;
    if (iter.exactCount() != n) return MS::kSuccess;

    ocd_math::Mat3 frame;
    for (unsigned i = 0; i < 9; ++i) frame.m[i] = samples[5+i];
    const auto toBind = frame.transposed();
    const auto parent = linear(block.inputValue(parentBindInverse).asMatrix() *
                               block.inputValue(parentPose).asMatrix());
    const auto hinge = linear(block.inputValue(hingeBindInverse).asMatrix() *
                              block.inputValue(hingePose).asMatrix());
    ocd_math::Mat3 inverseParent;
    if (!parent.inverse(inverseParent)) return MS::kSuccess;
    const auto rel = (frame * inverseParent * hinge * toBind).transposed();
    const auto rotation = ocd_math::polar_rotation(rel);
    MMatrix mayaRotation;
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            mayaRotation[r][c] = rotation.m[r*3+c];
    const MQuaternion q = MTransformationMatrix(mayaRotation).rotation();
    auto pose = poseFromQuaternion({q.x, q.y, q.z, q.w});
    if (std::max(std::abs(pose.bend), std::abs(pose.twist)) < 1e-8) return MS::kSuccess;
    pose.avoidOverlap = block.inputValue(avoidOverlap).asBool();
    pose.creaseFillet = block.inputValue(creaseFillet).asDouble();
    for (size_t i = 0; i < channels.size(); ++i)
        pose.values[i] = block.inputValue(channels[i]).asDouble();

    const ocd_hinge::Elbow elbow(pose);
    const MMatrix toObject = toWorld.inverse();
    for (; !iter.isDone(); iter.next()) {
        const unsigned v = iter.index();
        if (v >= n) continue;
        const double mask = weightValue(block, geometryIndex, v);
        if (mask <= 0.0) continue;
        const unsigned row = headerSize + sampleSize*v;
        const double station = samples[row];
        const double falloff = endFalloff(station, radius, incoming, outgoing);
        if (falloff <= 0.0) continue;
        const auto delta = correction(elbow, toBind, parent, hinge, radius, station,
            samples[row+1], samples[row+2], samples[row+3], samples[row+4]);
        const MVector localDelta = MVector(delta.x, delta.y, delta.z) * toObject;
        status = iter.setPosition(iter.position() + localDelta * (strength * mask * falloff));
        if (!status) return status;
    }
    return MS::kSuccess;
}
