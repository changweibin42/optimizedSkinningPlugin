# OCD Corrective for Maya 2024

`ocdCorrective` is a post-skin deformer shipped in the existing
`optimizedSkinningPlugin.mll`. Each node corrects one explicitly selected hinge.
The existing skinCluster node and algorithm menu retain their current behavior.

## Create in Maya

1. Load the newly built Release plugin in Maya 2024. Return the skinned mesh and
   its skeleton to the supplied bind pose.
2. Select one mesh transform (or its visible shape) and one joint, for example
   `L_ArmA_01_jnt`.
3. In the Maya **Python** Script Editor, add the checkout's `scripts` directory
   to the module path, then create the node.

```python
import sys
sys.path.insert(0, r"D:\optimizedSkinningPlugin\ocd-post-deformer\scripts")
import ocd_corrective
node, guide = ocd_corrective.create()
```

A hinge with several direct joint children requires
`ocd_corrective.create(child="child_joint_name")`. The optional `radius`
override is in centimeters. The turquoise guide shows the three bound pivots
and follows the skeleton. Its CVs are driven by the joint matrices.

Use the node's `envelope` to A/B against the upstream mesh. Use **Paint Deformer
Weights** on `ocdCorrective` to tune its working area. The initial mask copies
only the selected joint's normalized skin weights. Its zero values are
explicitly stored. Editing the mask does not change skin weights. The 11
secondary channels start at zero, and inner avoidance starts off. Start with
one elbow, then add another node only when the first looks right.

## Algorithm and scope

- [US8400455B2](https://patents.google.com/patent/US8400455B2/en) motivates
  separating bind and deform, retaining a per-vertex curve parameter and
  offset, and evaluating the offset profile under the driver pose.
- [laifuyu/curveDeformer](https://github.com/laifuyu/curveDeformer) provides a
  reference for projecting a vertex onto an influence curve, saving its
  offset and parameter, and evaluating posed offsets. Its virtual offset-CV
  NURBS path is a different geometry solver. This first implementation
  uses the repository's tested analytic elbow profiles. It implements
  the video-style post-skin workflow and the elbow subset, with general
  B-spline control-point editing and the full MOS workflow outside this version.
- Bind projects onto the two adjacent bone segments and stores signed
  material arclength, local offsets and downstream influence. Deform computes
  the local parent/hinge difference, evaluates the bend/twist profile,
  subtracts the corresponding local rigid blend, and applies the resulting
  vector to the already skinned input. The two adjacent segment lengths and
  profile length bound the correction with a smooth taper. The outgoing
  guide endpoint comes from the child joint and defines the bind direction and
  extent. Animation should be rotational at the hinge. Independent child
  translation does not drive the profile.
- One unchanged-topology mesh per node. Recreate the node after changing
  topology, rest skeleton placement or the source weights used for binding.
  Bind when the input mesh is in the reference shape you want to correct.

## Verify

```bat
"C:\Program Files\Autodesk\Maya2024\bin\mayapy.exe" tests\verify_ocd_post_maya.py build\Release\optimizedSkinningPlugin.mll
```

The test uses native LBS and checks bind preservation, mask-zero preservation,
envelope A/B, guide tracking, 90 and 140 degree bend, and pure twist. For a
visual check, start with the same clothing pose that exposed torso and
far-sleeve takeover. Compare envelope 0 and 1 before trying the secondary
channels.
