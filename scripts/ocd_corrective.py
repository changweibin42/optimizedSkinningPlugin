"""Maya 2024. Load optimizedSkinningPlugin, select a mesh and a joint, then create()."""

import math

NODE = "ocdCorrective"


def _one(name, kind):
    from maya import cmds
    matches = cmds.ls(name, long=True, type=kind) or []
    if len(matches) != 1:
        raise ValueError(f"需要唯一的 {kind}，当前为 {name!r}")
    return matches[0]


def _selection(child):
    from maya import cmds
    items = cmds.ls(selection=True, long=True, objectsOnly=True) or []
    joints = [item for item in items if cmds.nodeType(item) == "joint"]
    meshes = []
    for item in items:
        kind = cmds.nodeType(item)
        if kind == "mesh" and not cmds.getAttr(item + ".intermediateObject"):
            meshes.append(item)
        elif kind == "transform":
            meshes.extend(cmds.listRelatives(item, shapes=True, noIntermediate=True,
                                            fullPath=True, type="mesh") or [])
    if len(meshes) != 1 or len(joints) != 1:
        raise ValueError("请选择一个蒙皮网格和一根作为铰链的关节。")
    hinge = joints[0]
    parents = cmds.listRelatives(hinge, parent=True, fullPath=True, type="joint") or []
    children = cmds.listRelatives(hinge, children=True, fullPath=True, type="joint") or []
    if len(parents) != 1:
        raise ValueError("所选铰链需要一个直接父关节。")
    if child is not None:
        child = _one(child, "joint")
        if child not in children:
            raise ValueError("child 必须是所选铰链的直接子关节。")
    elif len(children) == 1:
        child = children[0]
    else:
        raise ValueError(f"铰链需要唯一的出段方向。可用 create(child='关节名') 指定子关节。候选 {children}")
    return meshes[0], (parents[0], hinge, child)


def _matrix_attr(plug):
    from maya import cmds
    from maya.api import OpenMaya as om
    values = cmds.getAttr(plug)
    if len(values) == 1:
        values = values[0]
    return om.MMatrix(values)


def _bind_weights(shape, joints, count):
    from maya import cmds
    skins = [node for node in cmds.listHistory(shape, pruneDagObjects=True) or []
             if cmds.attributeQuery("bindPreMatrix", node=node, exists=True)
             and cmds.attributeQuery("weightList", node=node, exists=True)
             and cmds.attributeQuery("matrix", node=node, exists=True)]
    if len(skins) != 1:
        raise ValueError("网格历史中需要有唯一的上游 SkinCluster。")
    skin = skins[0]
    influences = {}
    for i in cmds.getAttr(skin + ".matrix", multiIndices=True) or []:
        source = cmds.connectionInfo(f"{skin}.matrix[{i}]", sourceFromDestination=True)
        if source:
            paths = cmds.ls(source.split(".", 1)[0], long=True) or []
            if len(paths) != 1:
                raise ValueError(f"无法唯一解析蒙皮 influence {source}")
            influences[i] = paths[0]
    hinge = joints[1]
    ids = [i for i, path in influences.items() if path == hinge]
    if len(ids) != 1:
        raise ValueError("所选关节必须是这个网格的蒙皮 influence。")
    selected = ids[0]
    for i, path in influences.items():
        # The recorded mesh offsets must be from this skin's bind state.
        bind_pre = _matrix_attr(f"{skin}.bindPreMatrix[{i}]")
        current = _matrix_attr(f"{skin}.matrix[{i}]")
        transform = tuple(bind_pre * current)
        if max(abs(value - float(j % 5 == 0)) for j, value in enumerate(transform)) > 1e-4:
            raise ValueError(f"请让网格回到蒙皮绑定姿态再创建。当前未归位 {path}")
    downstream_ids = {i for i, path in influences.items()
                      if path == hinge or path.startswith(hinge + "|")}
    stored = set(cmds.getAttr(skin + ".weightList", multiIndices=True) or [])
    mask, downstream = [], []
    for v in range(count):
        weights = {}
        if v in stored:
            plug = f"{skin}.weightList[{v}].weights"
            for i in cmds.getAttr(plug, multiIndices=True) or []:
                if i in influences:
                    weights[i] = max(0.0, cmds.getAttr(f"{plug}[{i}]"))
        total = sum(weights.values())
        selected_weight = weights.get(selected, 0.0)
        mask.append(min(1.0, selected_weight / total) if total > 1e-12 else 0.0)
        downstream.append(min(1.0, sum(weights.get(i, 0.0) for i in downstream_ids) / total)
                          if total > 1e-12 else 0.0)
    return mask, downstream


def _samples(points, pivots, mask, downstream, radius):
    from maya.api import OpenMaya as om
    p, o, q = pivots
    before, after = o - p, q - o
    incoming, outgoing = before.length(), after.length()
    if min(incoming, outgoing) < 1e-8:
        raise ValueError("父关节、铰链和子关节必须形成两个非零长度骨段。")
    axis = after / outgoing
    unit = [om.MVector(1, 0, 0), om.MVector(0, 1, 0), om.MVector(0, 0, 1)]
    ref = unit[min(range(3), key=lambda i: abs(axis[i]))]
    y = (ref - axis * (ref * axis)).normal()
    z = axis ^ y
    rows, radii = [], []
    for point, w, down in zip(points, mask, downstream):
        ta = max(0.0, min(1.0, ((point - p) * before) / (incoming ** 2)))
        tb = max(0.0, min(1.0, ((point - o) * after) / (outgoing ** 2)))
        da = (point - (p + before * ta)).length()
        db = (point - (o + after * tb)).length()
        s = (ta - 1.0) * incoming if da <= db else tb * outgoing
        off = point - o
        x, yy, zz = off * axis, off * y, off * z
        rows.append((s, x, yy, zz, down))
        if w > 1e-8:
            kernel = w / (1.0 + (x / min(incoming, outgoing)) ** 2)
            radii.append((math.hypot(yy, zz), kernel))
    if radius is None and radii:
        target, total = sum(w for _, w in radii) * 0.5, 0.0
        for distance, w in sorted(radii):
            total += w
            if total >= target:
                radius = distance
                break
    if radius is None or not math.isfinite(radius) or radius <= 1e-8:
        raise ValueError("无法测出正的截面半径。可使用 create(radius=...)，单位为厘米。")
    return radius, incoming, outgoing, (axis, y, z), rows


def _guide(node, joints, pivots, created):
    from maya import cmds
    curve = cmds.curve(name="ocdGuide#", degree=1, point=[(p.x, p.y, p.z) for p in pivots])
    created.append(curve)
    cmds.setAttr(curve + ".inheritsTransform", False)
    shape = cmds.listRelatives(curve, shapes=True, fullPath=True)[0]
    cmds.setAttr(shape + ".overrideEnabled", True)
    cmds.setAttr(shape + ".overrideColor", 18)
    cmds.addAttr(node, longName="guide", attributeType="message")
    cmds.connectAttr(curve + ".message", node + ".guide")
    for i, joint in enumerate(joints):
        point = cmds.createNode("pointMatrixMult", name="ocdGuidePoint#")
        created.append(point)
        cmds.connectAttr(joint + ".worldMatrix[0]", point + ".inMatrix")
        cmds.connectAttr(point + ".output", f"{shape}.controlPoints[{i}]")
    return curve


def _set_bind_samples(node, values):
    from maya.api import OpenMaya as om

    selection = om.MSelectionList()
    selection.add(node)
    plug = om.MFnDependencyNode(selection.getDependNode(0)).findPlug("bindSamples", False)
    # Maya's command parser can reject a long flattened doubleArray argument.
    # Assign one typed data object so no individual values pass through setAttr.
    array = om.MDoubleArray(values)
    plug.setMObject(om.MFnDoubleArrayData().create(array))


def create(child=None, radius=None):
    """Create one independent corrective deformer and its live skeletal guide.

    Select the skinned mesh and the hinge joint at bind pose. The optional child
    resolves a branch. The optional radius is in Maya internal centimeters.
    Returns (deformer, guide transform).
    """
    from maya import cmds
    from maya.api import OpenMaya as om
    if NODE not in (cmds.allNodeTypes() or []):
        raise RuntimeError("请先加载此分支编译出的 optimizedSkinningPlugin.mll。")
    shape, joints = _selection(child)
    sel = om.MSelectionList()
    sel.add(shape)
    mesh = om.MFnMesh(sel.getDagPath(0))
    points = mesh.getPoints(om.MSpace.kWorld)
    mask, downstream = _bind_weights(shape, joints, len(points))
    if not any(w > 1e-8 for w in mask):
        raise ValueError("所选骨骼在这个网格上没有有效权重。")
    rest = [_matrix_attr(joint + ".worldMatrix[0]") for joint in joints]
    pivots = [om.MPoint() * matrix for matrix in rest]
    radius, incoming, outgoing, basis, rows = _samples(points, pivots, mask, downstream, radius)

    created = []
    cmds.undoInfo(openChunk=True, chunkName="Create OCD Corrective")
    try:
        node = cmds.deformer(shape, type=NODE, after=True, name="ocdCorrective#")[0]
        created.append(node)
        indices = cmds.deformer(node, query=True, geometryIndices=True) or []
        if len(indices) != 1:
            raise RuntimeError(f"预期一个变形输入，Maya 返回 {indices}")
        geometry = indices[0]
        for name, matrix in zip(("parentBindInverse", "hingeBindInverse"), rest[:2]):
            cmds.setAttr(f"{node}.{name}", *tuple(matrix.inverse()), type="matrix")
        cmds.connectAttr(joints[0] + ".worldMatrix[0]", node + ".parentPose")
        cmds.connectAttr(joints[1] + ".worldMatrix[0]", node + ".hingePose")
        for v, weight in enumerate(mask):
            # Explicit zeros prevent the deformer weight's Maya default of one.
            cmds.setAttr(f"{node}.weightList[{geometry}].weights[{v}]", weight)
        bind = [1.0, float(geometry), radius, incoming, outgoing]
        bind.extend(v for vector in basis for v in (vector.x, vector.y, vector.z))
        for s, x, y, z, down in rows:
            bind.extend((s / radius, x / radius, y / radius, z / radius, down))
        _set_bind_samples(node, bind)
        curve = _guide(node, joints, pivots, created)
        cmds.makePaintable(NODE, "weights", attrType="multiFloat", shapeMode="deformer")
    except Exception:
        for item in reversed(created):
            if cmds.objExists(item):
                cmds.delete(item)
        raise
    finally:
        cmds.undoInfo(closeChunk=True)
    print(f"[OCD] {node} | guide={curve} | R={radius:.4f} | mask>0={sum(w > 0 for w in mask)}/{len(mask)}")
    return node, curve
