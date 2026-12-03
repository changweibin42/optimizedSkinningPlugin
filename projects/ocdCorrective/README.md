# OCD Corrective · Maya 2024

Build this project from `projects/ocdCorrective` in the repository. Its build and plugin lifecycle are separate from the original root project.

Independent Maya deformer plugin for local post-skin correction. This project
ships one node, `ocdCorrective`, and the already validated analytic elbow kernel.
The upstream SkinCluster supplies the posed mesh. OCD adds a weighted
difference, with an explicit parent–hinge–child guide and a paintable mask
initialized from the selected hinge influence.

## Build on Windows

Run from the VS 2022 x64 Native Tools command prompt.

```bat
set "DEVKIT_LOCATION=C:\Users\changweibin\devkitBase"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\build.ps1" -Config Release
```

The result is `build\Release\ocdCorrective.mll`. Only the Maya DevKit is
required. If a Maya session has loaded the integrated prototype from the
`codex/ocd-post-deformer` branch, close that session before loading this build.
Both register the same node name and type ID. A build of the skinning plugin
without the prototype node can coexist with this one.

## Create in Maya

1. Load `ocdCorrective.mll`. Use a mesh with an upstream SkinCluster.
2. Return the mesh and skeleton to the reference bind pose. Select the visible
   mesh and one joint, for example `L_ArmA_01_jnt`.
3. In Maya's Python Script Editor, run the following with your checkout path.

```python
import sys
sys.path.insert(0, r"D:\optimizedSkinningPlugin\ocd-corrective-project\projects\ocdCorrective\scripts")
import ocd_corrective
node, guide = ocd_corrective.create()
```

Use `create(child="jointName")` at a branching hinge. The optional `radius`
override is in centimeters. Paint the new node's deformer weights to adjust
its mask. The editable secondary controls sit on the new node. Toggle
`envelope` between 0 and 1 for an A/B comparison with the upstream mesh.
The guide follows the three joints. The correction is intended for rotational
hinge poses. Recreate the node after changing topology or the reference bind.

## Tests

```bat
"C:\Program Files\Autodesk\Maya2024\bin\mayapy.exe" tests\verify_ocd_post_maya.py build\Release\ocdCorrective.mll
```

The Maya fixture verifies bind-array round trips for 2,640 and 3,722 vertices, then checks bind
preservation, zero-mask preservation, envelope bypass, guide tracking and
bend/twist on a native LBS fixture.

Without Maya, build the portable kernel test with
`cmake -S . -B build-kernel -DOCD_KERNEL_ONLY=ON`, then
`cmake --build build-kernel` and
`ctest --test-dir build-kernel --output-on-failure`.

## Geometry references

The implementation uses the explicit binding and per-vertex curve parameter
described in [US8400455B2](https://patents.google.com/patent/US8400455B2/en).
[laifuyu/curveDeformer](https://github.com/laifuyu/curveDeformer) informed the
bind-time parameter and offset representation. The current version uses the
existing analytic elbow profiles for post-skin correction. The general
offset-CV B-spline solver and full MOS control set are outside this version.
