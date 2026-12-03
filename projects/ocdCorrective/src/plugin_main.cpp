#include <maya/MFnPlugin.h>
#include "ocd_post_deformer.h"

MStatus initializePlugin(MObject object) {
    MFnPlugin plugin(object, "changweibin", "1.0.0", "Any");
    return plugin.registerNode("ocdCorrective", OcdPostDeformer::id,
        OcdPostDeformer::creator, OcdPostDeformer::initialize, MPxNode::kDeformerNode);
}

MStatus uninitializePlugin(MObject object) {
    return MFnPlugin(object).deregisterNode(OcdPostDeformer::id);
}
