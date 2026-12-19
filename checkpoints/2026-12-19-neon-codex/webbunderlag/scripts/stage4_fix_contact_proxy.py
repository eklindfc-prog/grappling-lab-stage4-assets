"""Grappling Lab Stage 4 - Pose-guided local ContactProxy corrector & diagnostics.

Source: Gemini return pasted by the owner on 2026-12-18 (unmodified logic; saved here for local execution).
Compatible with Blender 4.3.2 and 5.x Python APIs.
Strictly preserves visual mesh (SHA-256 digest), armature hierarchy/rest matrices, poses and thresholds.
Applies bounded (<= 6.0 mm) local crease weight tuning and inward relief ONLY to the ContactProxy.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


EDGE_RATIO_MIN = 0.18
EDGE_RATIO_MAX = 3.25
HARD_OFFSET_LIMIT_MM = 8.0
HEAD_PROTECT_Z_M = 1.45
CREASE_PIVOT_RADIUS_M = 0.110
MAX_VOLUME_DRIFT_FRACTION = 0.025


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    cli_args = list(argv[argv.index("--") + 1 :]) if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--poses", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--visual-name", type=str, default="Male1591_Reference")
    parser.add_argument("--proxy-name", type=str, default="Male1591_Reference_ContactProxy")
    parser.add_argument("--rig-name", type=str, default="Pilot_MPFBRig")
    parser.add_argument("--max-proxy-offset-mm", type=float, default=6.0)
    parser.add_argument("--max-iters", type=int, default=6)
    parser.add_argument("--relief-step-mm", type=float, default=1.2)
    parser.add_argument("--no-export-glb", action="store_true")
    parser.add_argument("--pareto", action="store_true")
    args = parser.parse_args(cli_args)
    if not (0.0 < args.max_proxy_offset_mm < HARD_OFFSET_LIMIT_MM):
        raise ValueError(f"--max-proxy-offset-mm must satisfy 0 < value < {HARD_OFFSET_LIMIT_MM}")
    if args.max_iters < 0 or args.max_iters > 20:
        raise ValueError("--max-iters must be in [0, 20]")
    if not (0.1 <= args.relief_step_mm <= 3.0):
        raise ValueError("--relief-step-mm must be in [0.1, 3.0]")
    if args.in_place and not args.overwrite:
        raise ValueError("--in-place requires --overwrite.")
    return args


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_visual_digest(mesh_obj):
    h = hashlib.sha256()
    mesh = mesh_obj.data
    h.update(mesh_obj.name.encode("utf-8"))
    for row in mesh_obj.matrix_world:
        for val in row:
            h.update(struct.pack("<d", float(val)))
    for mat in mesh.materials:
        h.update((mat.name if mat else "<NONE>").encode("utf-8"))
        h.update(b"\0")
    h.update(struct.pack("<II", len(mesh.vertices), len(mesh.polygons)))
    for v in mesh.vertices:
        h.update(struct.pack("<3d", float(v.co.x), float(v.co.y), float(v.co.z)))
        groups = sorted((g.group, float(g.weight)) for g in v.groups)
        h.update(struct.pack("<I", len(groups)))
        for gid, w in groups:
            h.update(struct.pack("<Id", gid, w))
    for p in mesh.polygons:
        h.update(struct.pack("<I", len(p.vertices)))
        for vi in p.vertices:
            h.update(struct.pack("<I", int(vi)))
    return h.hexdigest()


def capture_rig_signature(rig):
    bones = []
    for b in rig.data.bones:
        mat_vals = [float(v) for row in b.matrix_local for v in row]
        if not all(math.isfinite(x) for x in mat_vals):
            raise ValueError(f"Non-finite rest matrix on bone '{b.name}'.")
        bones.append({"name": b.name, "parent": b.parent.name if b.parent else None,
                      "use_deform": bool(b.use_deform), "matrix_local": mat_vals})
    return {"rig_name": rig.name, "matrix_world": [float(v) for row in rig.matrix_world for v in row], "bones": bones}


def assert_rig_signature_preserved(before, after, tol=1e-7):
    if len(before["bones"]) != len(after["bones"]):
        raise RuntimeError("Armature bone count changed.")
    for a, b in zip(before["matrix_world"], after["matrix_world"]):
        if abs(a - b) > tol:
            raise RuntimeError("Armature world matrix drifted.")
    for b1, b2 in zip(before["bones"], after["bones"]):
        if b1["name"] != b2["name"] or b1["parent"] != b2["parent"] or b1["use_deform"] != b2["use_deform"]:
            raise RuntimeError(f"Bone hierarchy or deform flag changed at '{b1['name']}'.")
        drift = max(abs(x - y) for x, y in zip(b1["matrix_local"], b2["matrix_local"]))
        if drift > tol:
            raise RuntimeError(f"Bone '{b1['name']}' rest matrix drifted by {drift:.3e}.")


def build_bone_graph(rig):
    parents = {b.name: (b.parent.name if b.parent else None) for b in rig.data.bones}
    adj = collections.defaultdict(list)
    for child, par in parents.items():
        if par is not None:
            adj[child].append(par)
            adj[par].append(child)
    hops = {}
    for src in parents:
        dist = {src: 0}
        queue = collections.deque([src])
        while queue:
            cur = queue.popleft()
            for nb in adj[cur]:
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        for dst, d in dist.items():
            hops[(src, dst)] = d
    return parents, hops


def shared_joint_pivot_world(rig, parents, b1, b2):
    mw = rig.matrix_world
    if parents.get(b2) == b1:
        return b2, mw @ rig.data.bones[b2].head_local
    if parents.get(b1) == b2:
        return b1, mw @ rig.data.bones[b1].head_local
    if b1 == b2 and b1 in rig.data.bones:
        return b1, mw @ rig.data.bones[b1].head_local
    return None


def classify_pose(pose_name, spec):
    if not spec:
        return "anatomical_plausible", 0.0
    max_angle = max(abs(float(item[2])) for item in spec)
    hinge_prefixes = ("lowerarm_", "calf_", "forearm_", "shin_")
    for bone_name, axis, _angle in spec:
        if str(bone_name).startswith(hinge_prefixes) and str(axis).upper() != "X":
            return "extreme_or_non_anatomical_stress", max_angle
    return "anatomical_plausible", max_angle


def get_deform_group_maps(mesh_obj, rig):
    deform_names = {b.name for b in rig.data.bones if b.use_deform}
    gid_to_name = {g.index: g.name for g in mesh_obj.vertex_groups if g.name in deform_names}
    name_to_gid = {name: gid for gid, name in gid_to_name.items()}
    if not gid_to_name:
        raise ValueError(f"Mesh '{mesh_obj.name}' has no deform vertex groups matching '{rig.name}'.")
    return gid_to_name, name_to_gid


def validate_weights_strict(mesh, deform_gids):
    stats = {"vertices": len(mesh.vertices), "without_deform_weight": 0, "over_four_influences": 0,
             "non_normalized": 0, "nonfinite": 0, "max_influences": 0}
    for v in mesh.vertices:
        ws = [float(g.weight) for g in v.groups if g.group in deform_gids]
        if any((not math.isfinite(w)) or w < 0.0 for w in ws):
            stats["nonfinite"] += 1
            continue
        active = [w for w in ws if w > 0.0]
        n = len(active)
        stats["max_influences"] = max(stats["max_influences"], n)
        if n == 0:
            stats["without_deform_weight"] += 1
        if n > 4:
            stats["over_four_influences"] += 1
        if abs(math.fsum(active) - 1.0) > 1e-4:
            stats["non_normalized"] += 1
    return stats


def snapshot_proxy_state(proxy_obj, deform_gids):
    mesh = proxy_obj.data
    coords = [v.co.copy() for v in mesh.vertices]
    weights = []
    for v in mesh.vertices:
        weights.append({g.group: float(g.weight) for g in v.groups
                        if g.group in deform_gids and math.isfinite(g.weight) and g.weight > 0.0})
    return coords, weights


def write_vertex_deform_weights(proxy_obj, v_idx, raw_weights, deform_gids):
    active = [(gid, float(w)) for gid, w in raw_weights.items() if gid in deform_gids and math.isfinite(w) and w > 0.0]
    if not active:
        raise RuntimeError(f"Attempted to assign empty deform weights to vertex {v_idx}.")
    top4 = sorted(active, key=lambda item: (-item[1], item[0]))[:4]
    total = math.fsum(w for _, w in top4)
    if total <= 0.0 or not math.isfinite(total):
        raise RuntimeError(f"Invalid total weight {total} on vertex {v_idx}.")
    normalized = {gid: w / total for gid, w in top4}
    v = proxy_obj.data.vertices[v_idx]
    existing_deform = [g.group for g in v.groups if g.group in deform_gids]
    vgroups = proxy_obj.vertex_groups
    for gid in existing_deform:
        if gid not in normalized:
            vgroups[gid].remove([v_idx])
    for gid, w in normalized.items():
        vgroups[gid].add([v_idx], w, "REPLACE")


def restore_proxy_state(proxy_obj, state, deform_gids):
    coords, weights = state
    mesh = proxy_obj.data
    for i, co in enumerate(coords):
        mesh.vertices[i].co = co
    for i, wmap in enumerate(weights):
        write_vertex_deform_weights(proxy_obj, i, wmap, deform_gids)
    mesh.update()


def build_rest_world_bvh(mesh_obj):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_obj.data)
        mw = mesh_obj.matrix_world
        orig_world = [mw @ v.co for v in bm.verts]
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        verts = [mw @ v.co for v in bm.verts]
        tris = [tuple(v.index for v in f.verts) for f in bm.faces if len(f.verts) == 3]
        return BVHTree.FromPolygons(verts, tris, all_triangles=True), orig_world
    finally:
        bm.free()


def compute_local_normals_and_topology(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        bm.normal_update()
        normals = [v.normal.copy() for v in bm.verts]
        adj = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
        boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        nonmanifold_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        return normals, adj, boundary_edges, nonmanifold_edges
    finally:
        bm.free()


def precompute_vertex_dominant_bones(mesh_obj, deform_gid_to_name):
    dom_bones, v_weight_maps = [], []
    for v in mesh_obj.data.vertices:
        wmap = {deform_gid_to_name[g.group]: float(g.weight) for g in v.groups
                if g.group in deform_gid_to_name and g.weight > 0.0}
        v_weight_maps.append(wmap)
        dom_bones.append(max(wmap.items(), key=lambda kv: (kv[1], kv[0]))[0] if wmap else "<UNWEIGHTED>")
    return dom_bones, v_weight_maps


def triangle_dominant_bone(tri, v_weight_maps):
    accum = collections.defaultdict(float)
    for vi in tri:
        for bname, w in v_weight_maps[vi].items():
            accum[bname] += w
    if not accum:
        return "<UNWEIGHTED>"
    return max(accum.items(), key=lambda kv: (kv[1], kv[0]))[0]


def measure_object(obj, rig, deform_gid_to_name, parents, bone_hops, rest_lengths=None, rest_vol=None, collect_details=True):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    m = ev.to_mesh()
    try:
        m.calc_loop_triangles()
        mw = ev.matrix_world
        p = [mw @ v.co for v in m.vertices]
        if not all(math.isfinite(x) for v in p for x in v):
            raise RuntimeError(f"Non-finite evaluated vertex coordinate on '{obj.name}'.")
        t = [tuple(int(vi) for vi in f.vertices) for f in m.loop_triangles]
        edges = collections.Counter((a, b) for face in t for a, b in zip(face, face[1:] + face[:1]))
        unmatched = sum(n for (a, b), n in edges.items() if n != 1 or edges[b, a] != 1)
        tree = BVHTree.FromPolygons(p, t, all_triangles=True)
        hits = [(i, j) for i, j in tree.overlap(tree) if i < j and not (set(t[i]) & set(t[j]))]
        vol = math.fsum(p[a].dot(p[b].cross(p[c])) for a, b, c in t) / 6.0
        vol_valid = None if (hits or unmatched) else vol
        lengths = [(p[e.vertices[0]] - p[e.vertices[1]]).length for e in m.edges]
        ref_len = lengths if rest_lengths is None else rest_lengths
        ref_v = vol_valid if rest_vol is None else rest_vol
        ratios_with_idx = [(idx, e.vertices[0], e.vertices[1], a, b, b / a)
                           for idx, (e, a, b) in enumerate(zip(m.edges, ref_len, lengths)) if a > 1e-8]
        failing_edges_raw = [it for it in ratios_with_idx if it[5] < EDGE_RATIO_MIN or it[5] > EDGE_RATIO_MAX]
        summary = {"unmatched": unmatched, "intersections": len(hits), "volume_m3": vol_valid,
                   "edge_failures": len(failing_edges_raw),
                   "volume_ratio": (vol_valid / ref_v) if (vol_valid and ref_v) else None}
        details = {}
        if collect_details:
            same_topo = len(m.vertices) == len(obj.data.vertices)
            dom_bones, v_wmaps = (precompute_vertex_dominant_bones(obj, deform_gid_to_name) if same_topo
                                  else (["<MISMATCH>"] * len(m.vertices), [{} for _ in range(len(m.vertices))]))
            class_counts = collections.Counter()
            pair_records = []
            local_crease_verts = set()
            local_crease_verts_by_joint = collections.defaultdict(set)
            for i, j in hits:
                ti, tj = t[i], t[j]
                dom_i = triangle_dominant_bone(ti, v_wmaps)
                dom_j = triangle_dominant_bone(tj, v_wmaps)
                ci = (p[ti[0]] + p[ti[1]] + p[ti[2]]) / 3.0
                cj = (p[tj[0]] + p[tj[1]] + p[tj[2]]) / 3.0
                mid = (ci + cj) * 0.5
                hops = bone_hops.get((dom_i, dom_j), 99)
                pivot_info = shared_joint_pivot_world(rig, parents, dom_i, dom_j) if hops <= 1 else None
                if hops == 0:
                    c_class = "local_joint_crease"
                    joint_label = dom_i
                    pivot_dist = (mid - pivot_info[1]).length if pivot_info else 0.0
                elif hops == 1 and pivot_info is not None:
                    joint_label, pivot_pos = pivot_info
                    pivot_dist = (mid - pivot_pos).length
                    c_class = "local_joint_crease" if pivot_dist <= CREASE_PIVOT_RADIUS_M else "same_limb_deep_flexion_contact"
                else:
                    c_class = "distal_cross_body"
                    joint_label = f"{min(dom_i, dom_j)}__vs__{max(dom_i, dom_j)}"
                    pivot_dist = None
                class_counts[c_class] += 1
                if c_class == "local_joint_crease" and same_topo:
                    for vi in ti + tj:
                        local_crease_verts.add(vi)
                        local_crease_verts_by_joint[joint_label].add(vi)
                pair_records.append({"tri_i": int(i), "tri_j": int(j), "dom_bone_i": dom_i, "dom_bone_j": dom_j,
                                     "bone_hops": int(hops), "joint_label": joint_label,
                                     "dist_to_joint_pivot_m": round(pivot_dist, 5) if pivot_dist is not None else None,
                                     "collision_class": c_class,
                                     "midpoint_world_m": [round(float(mid.x), 5), round(float(mid.y), 5), round(float(mid.z), 5)]})
            edge_records = []
            failing_edge_verts = set()
            for e_idx, v0, v1, r_len, p_len, ratio in failing_edges_raw:
                if same_topo:
                    failing_edge_verts.add(int(v0))
                    failing_edge_verts.add(int(v1))
                edge_records.append({"edge_index": int(e_idx), "verts": [int(v0), int(v1)],
                                     "dom_bone_v0": dom_bones[v0], "dom_bone_v1": dom_bones[v1],
                                     "rest_length_m": round(float(r_len), 6), "posed_length_m": round(float(p_len), 6),
                                     "edge_ratio": round(float(ratio), 5)})
            details = {"collision_class_counts": dict(class_counts),
                       "min_edge_ratio": round(float(min((x[5] for x in ratios_with_idx), default=1.0)), 5),
                       "max_edge_ratio": round(float(max((x[5] for x in ratios_with_idx), default=1.0)), 5),
                       "intersection_samples": pair_records, "failing_edges": edge_records,
                       "_local_crease_verts": local_crease_verts,
                       "_local_crease_verts_by_joint": local_crease_verts_by_joint,
                       "_failing_edge_verts": failing_edge_verts}
        return summary, lengths, details
    finally:
        ev.to_mesh_clear()


def apply_pose(rig, spec):
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    for bone_name, axis, angle in spec:
        pb = rig.pose.bones[str(bone_name)]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler["XYZ".index(str(axis).upper())] = math.radians(float(angle))
    bpy.context.view_layer.update()


def evaluate_suite(rig, visual_obj, proxy_obj, poses, gmap_vis, gmap_proxy, parents, bone_hops, pose_keys=None, collect_details=True):
    saved_modes = {pb.name: pb.rotation_mode for pb in rig.pose.bones}
    keys = list(poses.keys()) if pose_keys is None else list(pose_keys)
    if "neutral" not in keys:
        keys = ["neutral"] + keys
    pose_check_rows, diag_rows, rest_cache = [], [], {}
    try:
        for key in keys:
            spec = poses[key]
            apply_pose(rig, spec)
            category, max_angle = classify_pose(key, spec)
            row = {"pose": key}
            drow = {"pose": key, "pose_category": category, "max_angle_deg": max_angle, "spec": spec}
            targets = [("proxy", proxy_obj, gmap_proxy)]
            if visual_obj is not None and gmap_vis is not None:
                targets = [("visual", visual_obj, gmap_vis)] + targets
            for label, obj, gmap in targets:
                if key == "neutral":
                    summary, lengths, details = measure_object(obj, rig, gmap, parents, bone_hops, None, None, collect_details)
                    rest_cache[label] = (lengths, summary["volume_m3"])
                else:
                    ref_len, ref_vol = rest_cache[label]
                    summary, _l, details = measure_object(obj, rig, gmap, parents, bone_hops, ref_len, ref_vol, collect_details)
                row[label] = summary
                drow[label] = {"summary": summary, "diagnostics": details}
            pose_check_rows.append(row)
            diag_rows.append(drow)
    finally:
        for pb in rig.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
            pb.rotation_mode = saved_modes[pb.name]
        bpy.context.view_layer.update()
    return pose_check_rows, diag_rows


def strip_private_keys(diag_rows):
    cleaned = []
    for row in diag_rows:
        out = {k: v for k, v in row.items() if k not in ("visual", "proxy")}
        for label in ("visual", "proxy"):
            if label in row:
                d = row[label]["diagnostics"]
                out[label] = {"summary": row[label]["summary"],
                              "diagnostics": {k: v for k, v in d.items() if not k.startswith("_")}}
        cleaned.append(out)
    return cleaned


BAD = (999999, 999999, 999999, 999999)


def score_anatomical_eval(diag_rows, orig_rest_vol, proxy_mesh, deform_gids):
    _n, _a, b_edges, nm_edges = compute_local_normals_and_topology(proxy_mesh)
    w = validate_weights_strict(proxy_mesh, deform_gids)
    weights_ok = w["without_deform_weight"] == 0 and w["over_four_influences"] == 0 and w["non_normalized"] == 0 and w["nonfinite"] == 0
    if b_edges != 0 or nm_edges != 0 or not weights_ok:
        return False, BAD, {"reason": "topology_or_weight_guardrail_failed"}
    anat_edge_fails = anat_le90_local_crease = anat_le90_total_hits = anat_120_total_hits = 0
    per_pose = {}
    for row in diag_rows:
        pose = str(row["pose"])
        cat = str(row["pose_category"])
        max_ang = float(row["max_angle_deg"])
        s = row["proxy"]["summary"]
        cc = row["proxy"]["diagnostics"].get("collision_class_counts", {})
        if pose == "neutral":
            if s["unmatched"] != 0 or s["intersections"] != 0 or not s["volume_m3"] or s["volume_m3"] <= 0.0:
                return False, BAD, {"reason": "neutral_not_watertight"}
            drift = abs(float(s["volume_m3"]) - orig_rest_vol) / orig_rest_vol
            if drift > MAX_VOLUME_DRIFT_FRACTION:
                return False, BAD, {"reason": f"volume_drift_{drift:.4f}"}
            continue
        if cat != "anatomical_plausible":
            continue
        if max_ang <= 45.0 and not pose.startswith("combined"):
            if s["intersections"] != 0 or s["edge_failures"] != 0:
                return False, BAD, {"reason": f"regression_in_{pose}"}
        per_pose[pose] = (int(s["intersections"]), int(s["edge_failures"]))
        anat_edge_fails += int(s["edge_failures"])
        if max_ang <= 90.0:
            anat_le90_local_crease += int(cc.get("local_joint_crease", 0))
            anat_le90_total_hits += int(s["intersections"])
        else:
            anat_120_total_hits += int(s["intersections"])
    score = (anat_edge_fails, anat_le90_local_crease, anat_le90_total_hits, anat_120_total_hits)
    return True, score, {"anat_edge_failures": anat_edge_fails, "anat_le90_local_crease_hits": anat_le90_local_crease,
                         "anat_le90_total_hits": anat_le90_total_hits, "anat_120_total_hits": anat_120_total_hits,
                         "_per_pose": per_pose}


PARETO = "--pareto" in sys.argv


def accept(cand_score, cand_meta, best_score, best_meta):
    """Default: Gemini lexicographic rule. --pareto: no pose may get more hits or edge failures."""
    if not PARETO:
        return cand_score < best_score
    c, b = cand_meta["_per_pose"], best_meta["_per_pose"]
    if any(c[k][0] > b[k][0] or c[k][1] > b[k][1] for k in b):
        return False
    return sum(v[0] + 10 * v[1] for v in c.values()) < sum(v[0] + 10 * v[1] for v in b.values())


def collect_target_crease_vertices(diag_rows, protected_verts, include_120_crease=False):
    crease_hits, edge_fails = set(), set()
    by_joint = collections.defaultdict(set)
    for row in diag_rows:
        if row["pose"] == "neutral" or row["pose_category"] != "anatomical_plausible":
            continue
        if (not include_120_crease) and float(row["max_angle_deg"]) > 90.0:
            continue
        d = row["proxy"]["diagnostics"]
        crease_hits |= {vi for vi in d.get("_local_crease_verts", set()) if vi not in protected_verts}
        edge_fails |= {vi for vi in d.get("_failing_edge_verts", set()) if vi not in protected_verts}
        for jl, vset in d.get("_local_crease_verts_by_joint", {}).items():
            by_joint[jl] |= {vi for vi in vset if vi not in protected_verts}
    return crease_hits, edge_fails, by_joint


def optimize_contact_proxy(proxy_obj, rig, poses, gmap, parents, bone_hops, args):
    deform_gids = set(gmap.keys())
    mw = proxy_obj.matrix_world.copy()
    mw_inv = mw.inverted()
    sv = mw.to_scale()
    avg_scale = max(1e-6, (abs(sv.x) + abs(sv.y) + abs(sv.z)) / 3.0)
    max_offset_m = args.max_proxy_offset_mm / 1000.0
    orig_bvh, orig_world_coords = build_rest_world_bvh(proxy_obj)
    protected_verts = {i for i, pw in enumerate(orig_world_coords) if pw.z > HEAD_PROTECT_Z_M}
    anat_keys = [k for k, spec in poses.items() if classify_pose(k, spec)[0] == "anatomical_plausible"]

    def run_eval():
        _r, diag = evaluate_suite(rig, None, proxy_obj, poses, None, gmap, parents, bone_hops, pose_keys=anat_keys)
        return diag

    best_diag = run_eval()
    orig_rest_vol = float(best_diag[0]["proxy"]["summary"]["volume_m3"])
    ok_init, best_score, best_meta = score_anatomical_eval(best_diag, orig_rest_vol, proxy_obj.data, deform_gids)
    if not ok_init:
        raise RuntimeError(f"Baseline ContactProxy failed rest/45-deg guardrail before optimization: {best_meta}")
    best_state = snapshot_proxy_state(proxy_obj, deform_gids)
    history = [{"stage": "baseline_anatomical", "score": list(best_score), "metrics": best_meta}]

    _n, adj, _, _ = compute_local_normals_and_topology(proxy_obj.data)
    crease_verts, edge_verts, verts_by_joint = collect_target_crease_vertices(best_diag, protected_verts)

    def expand_ring(vset, rings=1):
        cur = set(vset)
        for _ in range(rings):
            nxt = set(cur)
            for vi in cur:
                nxt |= {nb for nb in adj[vi] if nb not in protected_verts}
            cur = nxt
        return cur

    for jlabel in sorted(verts_by_joint.keys()):
        j_verts = verts_by_joint[jlabel]
        if not j_verts:
            continue
        j_ring = expand_ring(j_verts, 1)
        j_edges = j_ring & edge_verts
        candidates = [("sharpen_1.15", "sharpen", 1.15, j_ring), ("sharpen_1.30", "sharpen", 1.30, j_ring),
                      ("sharpen_1.50", "sharpen", 1.50, j_ring),
                      ("blend_edges_0.25", "blend", 0.25, j_edges if j_edges else j_verts),
                      ("blend_edges_0.40", "blend", 0.40, j_edges if j_edges else j_verts),
                      ("hybrid_edge_blend_ring_sharpen", "hybrid", 1.25, j_ring)]
        for cname, mode, param, target_set in candidates:
            if not target_set:
                continue
            _bc, base_weights = best_state
            for vi in target_set:
                wmap = dict(base_weights[vi])
                if mode == "sharpen":
                    new_w = {gid: (w ** param) for gid, w in wmap.items()}
                elif mode == "blend":
                    nbs = adj[vi]
                    if not nbs:
                        continue
                    acc = collections.defaultdict(float)
                    for gid, w in wmap.items():
                        acc[gid] += (1.0 - param) * w
                    inv_n = param / float(len(nbs))
                    for nb in nbs:
                        for gid, w in base_weights[nb].items():
                            acc[gid] += inv_n * w
                    new_w = dict(acc)
                else:
                    if vi in j_edges and adj[vi]:
                        acc = collections.defaultdict(float)
                        for gid, w in wmap.items():
                            acc[gid] += 0.75 * w
                        inv_n = 0.25 / float(len(adj[vi]))
                        for nb in adj[vi]:
                            for gid, w in base_weights[nb].items():
                                acc[gid] += inv_n * w
                        new_w = dict(acc)
                    else:
                        new_w = {gid: (w ** param) for gid, w in wmap.items()}
                write_vertex_deform_weights(proxy_obj, vi, new_w, deform_gids)
            proxy_obj.data.update()
            cand_diag = run_eval()
            ok, cand_score, cand_meta = score_anatomical_eval(cand_diag, orig_rest_vol, proxy_obj.data, deform_gids)
            if ok and accept(cand_score, cand_meta, best_score, best_meta):
                best_score, best_diag, best_meta = cand_score, cand_diag, cand_meta
                best_state = snapshot_proxy_state(proxy_obj, deform_gids)
                history.append({"stage": f"phaseA_{jlabel}_{cname}", "vertices_touched": len(target_set),
                                "score": list(best_score), "metrics": best_meta})
                print(f"[fix] accepted phaseA {jlabel} {cname} score={best_score}", flush=True)
            else:
                restore_proxy_state(proxy_obj, best_state, deform_gids)

    step_mm = args.relief_step_mm
    for it in range(1, args.max_iters + 1):
        crease_verts, edge_verts, _ = collect_target_crease_vertices(best_diag, protected_verts)
        if best_score[0] == 0 and best_score[1] == 0:
            break
        active_core = crease_verts | edge_verts
        if not active_core:
            break
        normals_local, adj, _, _ = compute_local_normals_and_topology(proxy_obj.data)
        border_ring = {nb for vi in active_core for nb in adj[vi] if nb not in active_core and nb not in protected_verts}
        improved = False
        for scale_factor in (1.0, 0.5):
            step_local = ((step_mm * scale_factor) / 1000.0) / avg_scale
            cur = [v.co.copy() for v in proxy_obj.data.vertices]
            new_coords = {}
            for vi in active_core:
                co, n, nbs = cur[vi], normals_local[vi], adj[vi]
                lap = Vector((0.0, 0.0, 0.0))
                if nbs:
                    lap = sum((cur[nb] for nb in nbs), Vector((0.0, 0.0, 0.0))) / float(len(nbs)) - co
                tang = lap - n * lap.dot(n) if n.length > 1e-8 else lap
                delta = Vector((0.0, 0.0, 0.0))
                if vi in crease_verts:
                    delta += (-n * step_local) + (tang * 0.30)
                if vi in edge_verts:
                    delta += lap * 0.35
                new_coords[vi] = co + delta
            for vi in border_ring:
                co, n, nbs = cur[vi], normals_local[vi], adj[vi]
                if not nbs:
                    continue
                lap = sum((cur[nb] for nb in nbs), Vector((0.0, 0.0, 0.0))) / float(len(nbs)) - co
                tang = lap - n * lap.dot(n) if n.length > 1e-8 else lap
                new_coords[vi] = co + (-n * (step_local * 0.30)) + (tang * 0.15)
            clamped = 0
            for vi, cand_local in new_coords.items():
                pw = mw @ cand_local
                vo = pw - orig_world_coords[vi]
                if vo.length > max_offset_m:
                    pw = orig_world_coords[vi] + vo.normalized() * max_offset_m
                    clamped += 1
                loc, _sn, _i, dist = orig_bvh.find_nearest(pw)
                if loc is not None and dist is not None and dist > max_offset_m:
                    dv = pw - loc
                    if dv.length > 1e-12:
                        pw = loc + dv.normalized() * max_offset_m
                        clamped += 1
                proxy_obj.data.vertices[vi].co = mw_inv @ pw
            proxy_obj.data.update()
            cand_diag = run_eval()
            ok, cand_score, cand_meta = score_anatomical_eval(cand_diag, orig_rest_vol, proxy_obj.data, deform_gids)
            if ok and accept(cand_score, cand_meta, best_score, best_meta):
                best_score, best_diag, best_meta = cand_score, cand_diag, cand_meta
                best_state = snapshot_proxy_state(proxy_obj, deform_gids)
                history.append({"stage": f"phaseB_iter{it}_scale{scale_factor}", "core_vertices": len(active_core),
                                "border_vertices": len(border_ring), "clamped_vertices": clamped,
                                "score": list(best_score), "metrics": best_meta})
                print(f"[fix] accepted phaseB iter{it} x{scale_factor} score={best_score}", flush=True)
                improved = True
                break
            restore_proxy_state(proxy_obj, best_state, deform_gids)
        if not improved:
            break

    surf, shift, moved = [], [], 0
    for i, v in enumerate(proxy_obj.data.vertices):
        pw = mw @ v.co
        s = (pw - orig_world_coords[i]).length * 1000.0
        moved += 1 if s > 1e-4 else 0
        shift.append(s)
        _l, _n2, _i2, dist = orig_bvh.find_nearest(pw)
        surf.append(dist * 1000.0 if dist is not None else 0.0)
    if max(surf, default=0) > args.max_proxy_offset_mm + 1e-3 or max(shift, default=0) > args.max_proxy_offset_mm + 1e-3:
        raise RuntimeError("ContactProxy offset cap violated.")
    return {"moved_vertices": moved, "max_surface_deviation_vs_orig_proxy_mm": round(max(surf, default=0), 4),
            "max_vertex_shift_vs_orig_proxy_mm": round(max(shift, default=0), 4),
            "head_protected_vertices": len(protected_verts), "final_anatomical_score": list(best_score),
            "final_anatomical_metrics": {k: v for k, v in best_meta.items() if k != "_per_pose"},
            "optimization_history": [{k: ({a: b for a, b in v.items() if a != "_per_pose"} if isinstance(v, dict) else v) for k, v in h.items()} for h in history]}


def export_proxy_glb(proxy_obj, rig, scene, filepath):
    prev_hidden = {proxy_obj: proxy_obj.hide_viewport, rig: rig.hide_viewport}
    try:
        for o in scene.objects:
            o.select_set(False)
        for o in (proxy_obj, rig):
            o.hide_viewport = False
            o.select_set(True)
        bpy.context.view_layer.objects.active = proxy_obj
        rna_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
        kwargs = {"filepath": str(filepath), "export_format": "GLB", "use_selection": True,
                  "use_active_scene": True, "export_animations": False}
        for k, v in (("export_skins", True), ("export_all_influences", False), ("export_normals", True),
                     ("export_texcoords", True), ("export_materials", "EXPORT")):
            if k in rna_props:
                kwargs[k] = v
        bpy.ops.export_scene.gltf(**kwargs)
    finally:
        for o, was_hidden in prev_hidden.items():
            o.hide_viewport = was_hidden
    data = filepath.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"Exported file is not valid GLB: {filepath}")
    json_len, json_kind = struct.unpack_from("<I4s", data, 12)
    if json_kind != b"JSON":
        raise ValueError("Missing JSON chunk in GLB")
    doc = json.loads(data[20:20 + json_len].decode("utf-8"))
    lift = {"lifted": False, "reason": "No root lift required."}
    if len(doc.get("scenes", [])) == 1 and len(doc.get("skins", [])) == 1 and not any(a.get("channels") for a in doc.get("animations", [])):
        skinned = [i for i, n in enumerate(doc.get("nodes", [])) if "skin" in n and "mesh" in n]
        scene_nodes = doc["scenes"][0].get("nodes", [])
        if len(skinned) == 1 and skinned[0] not in scene_nodes:
            idx = skinned[0]
            pars = [i for i, n in enumerate(doc["nodes"]) if idx in n.get("children", [])]
            forbidden = ("matrix", "translation", "rotation", "scale", "mesh", "skin", "camera")
            if len(pars) == 1 and pars[0] in scene_nodes and not any(k in doc["nodes"][pars[0]] for k in forbidden):
                doc["nodes"][pars[0]]["children"].remove(idx)
                scene_nodes.append(idx)
                nj = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                nj += b" " * (-len(nj) % 4)
                tail = data[20 + json_len:]
                filepath.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(nj) + len(tail))
                                     + struct.pack("<I4s", len(nj), b"JSON") + nj + tail)
                lift = {"lifted": True, "reason": "Moved identity-parented skinned mesh node to scene root."}
    return {"contact_proxy_glb": str(filepath), "contact_proxy_glb_bytes": filepath.stat().st_size,
            "contact_proxy_glb_sha256": sha256_file(filepath), "contact_proxy_root_lift": lift}


def summarize_suite(diag_rows):
    by_cat = {}
    for r in diag_rows:
        e = by_cat.setdefault(str(r["pose_category"]), collections.Counter())
        s = r["proxy"]["summary"]
        cc = r["proxy"]["diagnostics"]["collision_class_counts"]
        e["poses"] += 1
        e["poses_with_intersections"] += 1 if s["intersections"] > 0 else 0
        e["poses_with_edge_failures"] += 1 if s["edge_failures"] > 0 else 0
        e["total_intersections"] += int(s["intersections"])
        e["total_local_joint_crease_hits"] += int(cc.get("local_joint_crease", 0))
        e["total_same_limb_deep_flexion_hits"] += int(cc.get("same_limb_deep_flexion_contact", 0))
        e["total_distal_cross_body_hits"] += int(cc.get("distal_cross_body", 0))
        e["total_edge_failures"] += int(s["edge_failures"])
    return {k: dict(v) for k, v in by_cat.items()}


def main():
    args = parse_args(sys.argv)
    if args.input is not None:
        bpy.ops.wm.open_mainfile(filepath=str(args.input.resolve()))
    if not bpy.data.filepath:
        raise RuntimeError("No .blend file loaded.")
    blend_path = Path(bpy.data.filepath).resolve()
    if "proxy-pilot" in blend_path.parts and args.in_place:
        raise RuntimeError("Refusing to write --in-place inside proxy-pilot.")
    poses_path = args.poses.resolve() if args.poses else (blend_path.parent.parent / "poses.json").resolve()
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    visual_obj = bpy.data.objects.get(args.visual_name)
    proxy_obj = bpy.data.objects.get(args.proxy_name)
    rig = bpy.data.objects.get(args.rig_name)
    if visual_obj is None or proxy_obj is None or rig is None:
        raise ValueError("Visual, proxy or rig object missing.")
    scene = proxy_obj.users_scene[0]
    vis_before = capture_visual_digest(visual_obj)
    rig_before = capture_rig_signature(rig)
    parents, bone_hops = build_bone_graph(rig)
    vis_gmap, _ = get_deform_group_maps(visual_obj, rig)
    proxy_gmap, _ = get_deform_group_maps(proxy_obj, rig)
    _bp, before_diag = evaluate_suite(rig, visual_obj, proxy_obj, poses, vis_gmap, proxy_gmap, parents, bone_hops)
    opt = optimize_contact_proxy(proxy_obj, rig, poses, proxy_gmap, parents, bone_hops, args)
    after_pc, after_diag = evaluate_suite(rig, visual_obj, proxy_obj, poses, vis_gmap, proxy_gmap, parents, bone_hops)
    vis_after = capture_visual_digest(visual_obj)
    if vis_before != vis_after:
        raise RuntimeError("Visual mesh changed during ContactProxy correction!")
    assert_rig_signature_preserved(rig_before, capture_rig_signature(rig))
    w_after = validate_weights_strict(proxy_obj.data, set(proxy_gmap.keys()))
    if w_after["without_deform_weight"] or w_after["over_four_influences"] or w_after["non_normalized"] or w_after["nonfinite"]:
        raise RuntimeError(f"ContactProxy weight invariant violated: {w_after}")
    neutral = after_pc[0]["proxy"]
    if neutral["unmatched"] or neutral["intersections"] or not neutral["volume_m3"]:
        raise RuntimeError(f"Post-fix ContactProxy not watertight: {neutral}")
    out_dir = blend_path.parent if args.in_place else (args.output_dir.resolve() if args.output_dir else blend_path.parent / "proxy_fix")
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_out = out_dir / blend_path.name
    glb_out = out_dir / blend_path.name.replace("_candidate.blend", "_contact_proxy.glb")
    for p in (blend_out, glb_out):
        if p.exists() and not args.overwrite:
            raise FileExistsError(str(p))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    glb = {} if args.no_export_glb else export_proxy_glb(proxy_obj, rig, scene, glb_out)
    (out_dir / "pose-check.json").write_text(json.dumps(after_pc, indent=2), encoding="utf-8")
    (out_dir / "pose-diagnostics-before.json").write_text(json.dumps(strip_private_keys(before_diag), indent=1), encoding="utf-8")
    (out_dir / "pose-diagnostics-after.json").write_text(json.dumps(strip_private_keys(after_diag), indent=1), encoding="utf-8")
    rep = {"status": "CONTACT_PROXY_LOCAL_FIX_APPLIED_NOT_V6_APPROVED", "blender_version": bpy.app.version_string,
           "input_blend": str(blend_path), "output_blend": str(blend_out), "pose_count": len(poses),
           "visual_mesh_sha256_before": vis_before, "visual_mesh_sha256_after": vis_after,
           "proxy_weights_after": w_after, "proxy_neutral_after": neutral, "optimization": opt,
           "suite_summary_before": summarize_suite(before_diag), "suite_summary_after": summarize_suite(after_diag),
           "glb_export": glb}
    (out_dir / "contact_proxy_fix_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("BEFORE_SUMMARY=" + json.dumps(rep["suite_summary_before"]), flush=True)
    print("AFTER_SUMMARY=" + json.dumps(rep["suite_summary_after"]), flush=True)
    print("OPT=" + json.dumps({k: v for k, v in opt.items() if k != "optimization_history"}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"STAGE4_PROXY_FIX_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)
