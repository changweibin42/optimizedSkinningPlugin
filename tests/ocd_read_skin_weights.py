"""Read raw Maya skin weights for the independent OCD comparison.

In Maya's Python Script Editor, load this file and call:
    rows, influences = read_ocd_weights("optimizedSkinCluster1", vertices=(894, 2341))
Then omit vertices to read all stored rows. Both dictionaries use logical IDs:
    rows[vertex_id][influence_id] -> stored weight
    influences[influence_id] -> matrix source plug, or None if unconnected

A missing row or influence weight defaults to zero. An influence may have a
stored weight without an existing matrix element; the raw weight is retained.
"""

from math import isfinite
from numbers import Integral
from struct import pack, unpack


def read_ocd_weights(node, *, vertices=None):
    """Read sparse plug values and their influence connections without edits."""
    import maya.cmds as cmds

    matches = cmds.ls(node, long=True) or []
    if len(matches) != 1:
        raise ValueError(f"Expected one Maya node for {node!r}, got {matches!r}")
    node = matches[0]
    for attribute in ("weightList", "matrix"):
        if not cmds.attributeQuery(attribute, node=node, exists=True):
            raise ValueError(f"{node} has no {attribute} attribute")

    weight_list = f"{node}.weightList"
    matrix_array = f"{node}.matrix"
    stored_vertices = set(cmds.getAttr(weight_list, multiIndices=True) or [])
    matrix_ids = sorted(cmds.getAttr(matrix_array, multiIndices=True) or [])
    influences = {
        idx: cmds.connectionInfo(
            f"{matrix_array}[{idx}]", sourceFromDestination=True
        ) or None
        for idx in matrix_ids
    }

    if vertices is None:
        vertices = sorted(stored_vertices)
    else:
        vertices = tuple(vertices)
        if any(not isinstance(v, Integral) or isinstance(v, bool) or v < 0 for v in vertices):
            raise ValueError("vertices must contain nonnegative mesh vertex IDs")

    rows = {}
    for vertex_id in vertices:
        row = {}
        rows[vertex_id] = row
        if vertex_id not in stored_vertices:
            continue
        weights_plug = f"{weight_list}[{vertex_id}].weights"
        weight_ids = cmds.getAttr(weights_plug, multiIndices=True) or []
        for influence_id in sorted(weight_ids):
            plug = f"{weights_plug}[{influence_id}]"
            value = float(cmds.getAttr(plug))
            if not isfinite(value):
                raise ValueError(f"Non-finite weight at {plug}")
            row[influence_id] = value
    return rows, influences


def ocd_cached_weight_rows(rows):
    """Replay the weight postprocessing in the inspected rebuildVtxCache.

    Vertex and influence IDs are retained. The float32 cache values are
    returned as Python floats so chain sums can use double precision.
    """
    cached = {}
    for vertex_id, row in rows.items():
        retained = {idx: w for idx, w in row.items() if idx <= 1024 and w > 1e-12}
        total = sum(retained.values())
        cached_row = {}
        for idx, weight in retained.items():
            normalized = weight / total
            if normalized > 1e-9:
                cached_row[idx] = unpack("=f", pack("=f", normalized))[0]
        cached[vertex_id] = cached_row
    return cached


def print_ocd_weight_audit(rows, influences):
    """Print influence IDs and raw weights before independent normalization."""
    for vertex_id, row in rows.items():
        print(f"v={vertex_id} entries={len(row)} rawSum={sum(row.values()):.17g}")
        for influence_id, weight in row.items():
            source = influences.get(influence_id)
            if influence_id not in influences:
                source = "(no matrix element)"
            elif source is None:
                source = "(matrix element is unconnected)"
            print(f"  id={influence_id} weight={weight:.17g} source={source}")
