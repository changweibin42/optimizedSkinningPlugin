#pragma once

#include <maya/MPxDeformerNode.h>
#include <maya/MTypeId.h>
#include <array>

class OcdPostDeformer final : public MPxDeformerNode {
public:
    static const MTypeId id;
    static void* creator();
    static MStatus initialize();
    MStatus deform(MDataBlock&, MItGeometry&, const MMatrix&, unsigned int) override;

private:
    static MObject bindSamples;
    static MObject parentBindInverse, hingeBindInverse, parentPose, hingePose;
    static MObject avoidOverlap, creaseFillet;
    static std::array<MObject, 11> channels;
};
