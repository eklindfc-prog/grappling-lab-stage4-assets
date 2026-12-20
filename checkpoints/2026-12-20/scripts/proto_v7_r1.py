#!/usr/bin/env python3
"""
proto_v7_r1.py — ONE-SHOT prototype (Owner Directive 2026-12-19) for Blender 5.3.1.

Key guarantees:
  - Never modifies j10.blend or any of the 42 V6 bone rest matrices/hierarchies.
  - Builds clean, symmetric, watertight athletic male meshes directly from P1/P2_rig.json
    (or imports optional CC0 external base meshes via --external-base-p1/p2).
  - Uses Object-Mode Voxel Remesh + gentle Clay Smooth + QuadriFlow (x10 precision trick)
    with adaptive symmetric Decimate fallback preserving head/shoulders/hands/knees/feet.
  - Assigns clean nearest-bone material bands (skin/rashguard/shorts) with majority-vote
    island cleanup and UV-texture reuse guard + explicit UVMap.
  - Synthesizes smooth 42-bone V6 weights (smoothstep gates, no hard spatial cutoffs)
    including all 12 *_bi_* bisector bones and forearm_twist_L/R, strictly top-4 normalized,
    auditing single-edge weight cliffs across all 42 bones.
  - Optional bounded clavicle/upper_arm pose optimizer (separate clavicle cap, quaternion
    hemisphere guard, hand-drift penalty, sparse-key warning, protects first & last frame
    of active action).
  - Optional deterministic inverse-LBS contact shape key baker using SEPARATE per-clip
    ShapeKey actions (SK_{tag}_{clip}, LINEAR interpolation) so morphs never contaminate
    other clips or the shared branch pose (4607 f19 == 4626 f1 == 4679 f1).
  - Moves old j10 meshes into excluded FROZEN_J10_REF collection before saving.
  - Renders side-by-side j10 | proto_r1 PNGs (Cycles CPU, identical unobstructed cameras).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True, help="Frozen j10.blend (read-only)")
    p.add_argument("--p1-rig", required=True)
    p.add_argument("--p2-rig", required=True)
    p.add_argument("--out-dir", default="v7/proto_r1")
    p.add_argument("--target-faces", type=int, default=2100, help="Target quads per athlete")
    p.add_argument("--voxel-size", type=float, default=0.0055, help="Voxel remesh size (m)")
    p.add_argument("--external-base-p1", default=None)
    p.add_argument("--external-base-p2", default=None)
    p.add_argument("--old-anchor-map", default=None)
    p.add_argument("--action-4626", default=None, help="Shared multi-slot action for 4626")
    p.add_argument("--action-4626-p1", default=None)
    p.add_argument("--action-4626-p2", default=None)
    p.add_argument("--action-4607", default=None, help="Shared multi-slot action for 4607")
    p.add_argument("--action-4607-p1", default=None)
    p.add_argument("--action-4607-p2", default=None)
    p.add_argument("--frame-4626", type=int, default=19)
    p.add_argument("--frame-4607", type=int, default=3)
    p.add_argument("--shared-branch-skip", type=int, nargs="*", default=[1])
    p.add_argument("--apply-pose-deltas", action="store_true")
    p.add_argument("--max-pose-deg", type=float, default=12.0)
    p.add_argument("--max-clavicle-deg", type=float, default=6.0)
    p.add_argument("--bake-shoulder-morphs", action="store_true")
    p.add_argument("--body-morph-cap-mm", type=float, default=22.0)
    p.add_argument("--shoulder-morph-cap-mm", type=float, default=42.0)
    p.add_argument("--force-template-mats", action="store_true",
                   help="Reuse j10 materials even if they contain TEX_IMAGE nodes")
    p.add_argument("--render-size", type=int, default=640)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--skip-render", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Rig JSON & Athletic Profiles (P1 leaner, P2 heavier)
# ---------------------------------------------------------------------------

def load_rig(path: str) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        k: {
            "parent": v["parent"],
            "head": Vector(v["head"]),
            "tail": Vector(v["tail"]),
        }
        for k, v in raw.items()
    }


PROFILES = {
    "P1": {  # Leaner athletic adult male (1.844 m); slim palm keeps >18 mm thumb gap
        "pelvis_rx": 0.116, "pelvis_ry": 0.087, "glute_r": (0.059, 0.065, 0.067),
        "waist_rx": 0.113, "waist_ry": 0.081,
        "chest_low_rx": 0.130, "chest_low_ry": 0.092,
        "chest_top_rx": 0.144, "chest_top_ry": 0.097,
        "collar_rx": 0.132, "collar_ry": 0.078,
        "pec_r": (0.064, 0.041, 0.045), "lat_r": (0.039, 0.055, 0.070),
        "trap_r": (0.052, 0.041, 0.039),
        "neck_r": (0.047, 0.048),
        "deltoid_r": (0.046, 0.049, 0.057),
        "uarm_r0": (0.042, 0.046), "uarm_r1": (0.035, 0.038),
        "farm_r0": (0.034, 0.037), "farm_r1": (0.023, 0.018),
        "palm_half": (0.013, 0.024), "finger_half": (0.011, 0.026), "thumb_r": 0.0105,
        "thigh_r0": (0.067, 0.075), "thigh_r1": (0.048, 0.051),
        "calf_r0": (0.046, 0.052), "ankle_r": (0.030, 0.034),
        "heel_r": (0.030, 0.038, 0.030), "forefoot_rx": 0.040,
    },
    "P2": {  # Slightly heavier athletic adult male (1.833 m); slim palm keeps >18 mm thumb gap
        "pelvis_rx": 0.123, "pelvis_ry": 0.094, "glute_r": (0.063, 0.069, 0.070),
        "waist_rx": 0.121, "waist_ry": 0.088,
        "chest_low_rx": 0.139, "chest_low_ry": 0.099,
        "chest_top_rx": 0.153, "chest_top_ry": 0.104,
        "collar_rx": 0.140, "collar_ry": 0.084,
        "pec_r": (0.068, 0.044, 0.047), "lat_r": (0.043, 0.059, 0.073),
        "trap_r": (0.056, 0.044, 0.041),
        "neck_r": (0.050, 0.051),
        "deltoid_r": (0.050, 0.052, 0.060),
        "uarm_r0": (0.046, 0.050), "uarm_r1": (0.038, 0.041),
        "farm_r0": (0.037, 0.040), "farm_r1": (0.024, 0.019),
        "palm_half": (0.014, 0.025), "finger_half": (0.012, 0.027), "thumb_r": 0.0110,
        "thigh_r0": (0.071, 0.079), "thigh_r1": (0.052, 0.055),
        "calf_r0": (0.050, 0.056), "ankle_r": (0.032, 0.036),
        "heel_r": (0.032, 0.040, 0.030), "forefoot_rx": 0.042,
    },
}

PRIMARY_AXIAL = ["pelvis", "spine_01", "spine_02", "spine_03", "neck", "head"]
BISECTOR_SPECS = [
    ("clavicle_L", "upper_arm_L", "shoulder_bi_L", 0.52),
    ("upper_arm_L", "forearm_L", "elbow_bi_L", 0.56),
    ("forearm_twist_L", "hand_L", "wrist_bi_L", 0.48),
    ("pelvis", "thigh_L", "hip_bi_L", 0.52),
    ("thigh_L", "shin_L", "knee_bi_L", 0.54),
    ("shin_L", "foot_L", "ankle_bi_L", 0.54),
    ("clavicle_R", "upper_arm_R", "shoulder_bi_R", 0.52),
    ("upper_arm_R", "forearm_R", "elbow_bi_R", 0.56),
    ("forearm_twist_R", "hand_R", "wrist_bi_R", 0.48),
    ("pelvis", "thigh_R", "hip_bi_R", 0.52),
    ("thigh_R", "shin_R", "knee_bi_R", 0.54),
    ("shin_R", "foot_R", "ankle_bi_R", 0.54),
]


# ---------------------------------------------------------------------------
# Blender 4.x / 5.x Action & F-Curve Helpers
# ---------------------------------------------------------------------------

def _iter_action_fcurves(act):
    """Yields FCurves safely on both legacy (<5.0) and layered slotted actions (5.0+)."""
    if act is None:
        return
    if hasattr(act, "fcurves"):
        for fc in act.fcurves:
            yield fc
        return
    for layer in getattr(act, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for cb in getattr(strip, "channelbags", ()):
                for fc in getattr(cb, "fcurves", ()):
                    yield fc


def _set_action_interp_linear(act, data_path_substr: str):
    for fc in _iter_action_fcurves(act):
        if data_path_substr in fc.data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _bone_key_frames(act, bone_name: str) -> set:
    frames = set()
    token = f'pose.bones["{bone_name}"]'
    for fc in _iter_action_fcurves(act):
        if token in fc.data_path:
            for kp in fc.keyframe_points:
                frames.add(int(round(kp.co.x)))
    return frames


def _action_has_object_slot(act) -> bool:
    slots = getattr(act, "slots", None)
    if not slots:
        return True
    return any(getattr(s, "target_id_type", "OBJECT") == "OBJECT" for s in slots)


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------

def _seg_dist_and_t(p: Vector, a: Vector, b: Vector):
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-10:
        return (p - a).length, 0.0
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + ab * t)).length, t


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _basis_from_segment(p0: Vector, p1: Vector, ref_y: Vector):
    z = (p1 - p0).normalized()
    y = ref_y - z * ref_y.dot(z)
    if y.length < 1e-5:
        alt = Vector((1.0, 0.0, 0.0)) if abs(z.x) < 0.8 else Vector((0.0, 0.0, 1.0))
        y = alt - z * alt.dot(z)
    y.normalize()
    x = y.cross(z).normalized()
    if x.cross(y).dot(z) < 0.0:
        x = -x
    return x, y, z


def _add_ellipsoid(bm, center: Vector, x_ax: Vector, y_ax: Vector, z_ax: Vector,
                   rx: float, ry: float, rz: float, u=14, v=8):
    if x_ax.cross(y_ax).dot(z_ax) < 0.0:
        x_ax = -x_ax
    mat = Matrix((
        (x_ax.x * rx, y_ax.x * ry, z_ax.x * rz, center.x),
        (x_ax.y * rx, y_ax.y * ry, z_ax.y * rz, center.y),
        (x_ax.z * rx, y_ax.z * ry, z_ax.z * rz, center.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0, matrix=mat)


def _add_capsule(bm, p0: Vector, p1: Vector, r0x: float, r0y: float, r1x: float, r1y: float,
                 segs=14, body_rings=4, ref_y=Vector((0.0, -1.0, 0.0)), cap0=None, cap1=None):
    tx, ty, tz = _basis_from_segment(p0, p1, ref_y)
    cap0 = 0.5 * (r0x + r0y) if cap0 is None else cap0
    cap1 = 0.5 * (r1x + r1y) if cap1 is None else cap1

    profile = []
    for k in (1, 2):
        ang = math.pi * 0.5 * (k / 3.0)
        profile.append((p0 - tz * (cap0 * math.cos(ang)), r0x * math.sin(ang), r0y * math.sin(ang)))
    for k in range(body_rings + 1):
        t = k / body_rings
        profile.append((p0.lerp(p1, t), r0x + (r1x - r0x) * t, r0y + (r1y - r0y) * t))
    for k in (1, 2):
        ang = math.pi * 0.5 * (k / 3.0)
        profile.append((p1 + tz * (cap1 * math.sin(ang)), r1x * math.cos(ang), r1y * math.cos(ang)))

    rings = [
        [bm.verts.new(ctr + tx * (rx * math.cos(2.0 * math.pi * i / segs))
                            + ty * (ry * math.sin(2.0 * math.pi * i / segs)))
         for i in range(segs)]
        for ctr, rx, ry in profile
    ]
    v_bot = bm.verts.new(p0 - tz * cap0)
    v_top = bm.verts.new(p1 + tz * cap1)

    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((v_bot, rings[0][j], rings[0][i]))
        bm.faces.new((v_top, rings[-1][i], rings[-1][j]))
    for r_idx in range(len(rings) - 1):
        ra, rb = rings[r_idx], rings[r_idx + 1]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((ra[i], ra[j], rb[j], rb[i]))


def _ensure_active(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _make_detail_vg(obj: bpy.types.Object, rig: dict, name="_detail_keep"):
    """Marks high-detail zones (head, neck, shoulders, hands/thumbs, knees, feet) = 1.0."""
    vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
    z_neck_bot = rig["neck"]["head"].z - 0.04
    pts_hi = [
        (rig["upper_arm_L"]["head"], 0.11),
        (rig["upper_arm_R"]["head"], 0.11),
        (rig["elbow_bi_L"]["head"], 0.09),
        (rig["elbow_bi_R"]["head"], 0.09),
        (rig["hand_L"]["head"], 0.12),
        (rig["hand_R"]["head"], 0.12),
        (rig["knee_bi_L"]["head"], 0.10),
        (rig["knee_bi_R"]["head"], 0.10),
        (rig["foot_L"]["head"], 0.13),
        (rig["foot_R"]["head"], 0.13),
    ]
    for v in obj.data.vertices:
        p = v.co
        w = 0.0
        if p.z > z_neck_bot:
            w = 1.0
        else:
            for c, r in pts_hi:
                d = (p - c).length
                if d < r:
                    w = max(w, 1.0 - _smoothstep(r * 0.4, r, d))
        vg.add([v.index], w, "REPLACE")
    return vg


def _count_uv_split_verts(obj: bpy.types.Object) -> int:
    me = obj.data
    if not me.uv_layers or me.uv_layers.active is None:
        return len(me.vertices)
    uv_data = me.uv_layers.active.data
    uniq = set()
    for loop in me.loops:
        uv = uv_data[loop.index].uv
        uniq.add((loop.vertex_index, round(uv.x, 5), round(uv.y, 5)))
    return len(uniq)


def _measure_rest_quality(obj: bpy.types.Object) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    non_mani = sum(1 for e in bm.edges if not e.is_manifold)
    vol = bm.calc_volume(signed=True)
    if vol < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        vol = bm.calc_volume(signed=True)
        bm.to_mesh(obj.data)
        obj.data.update()
    verts = [v.co.copy() for v in bm.verts]
    bm.free()

    # Exact X=0 symmetry check via KDTree
    kd = KDTree(len(verts))
    for i, p in enumerate(verts):
        kd.insert(p, i)
    kd.balance()
    dists = [kd.find(Vector((-p.x, p.y, p.z)))[2] * 1000.0 for p in verts]

    # Rest self-intersections & degenerate triangles
    me = obj.data
    me.calc_loop_triangles()
    tris = [tuple(lt.vertices) for lt in me.loop_triangles]
    degen = sum(
        1 for a, b, c in tris
        if (verts[b] - verts[a]).cross(verts[c] - verts[a]).length < 1e-10
    )
    t_sets = [frozenset(tr) for tr in tris]
    bvh = BVHTree.FromPolygons(verts, tris)
    self_pairs = sum(
        1 for i, j in bvh.overlap(bvh)
        if i < j and not (t_sets[i] & t_sets[j])
    )
    return {
        "verts": len(verts),
        "uv_split_verts": _count_uv_split_verts(obj),
        "polys": len(me.polygons),
        "tris": len(tris),
        "degen_tris": degen,
        "non_manifold_edges": non_mani,
        "rest_self_pairs": self_pairs,
        "rest_volume_l": round(vol * 1000.0, 2),
        "asym_rms_mm": round(float(np.sqrt(np.mean(np.square(dists)))), 3),
        "asym_max_mm": round(float(max(dists)), 3),
    }


# ---------------------------------------------------------------------------
# Procedural Symmetric Athletic Mesh Builder
# ---------------------------------------------------------------------------

def build_procedural_athlete(rig: dict, prof: dict, name: str,
                             voxel_size: float, target_faces: int):
    bm = bmesh.new()
    X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
    FWD = Vector((0, -1, 0))

    p_pel = rig["pelvis"]["head"]
    p_s1h, p_s1t = rig["spine_01"]["head"], rig["spine_01"]["tail"]
    p_s2h, p_s2t = rig["spine_02"]["head"], rig["spine_02"]["tail"]
    p_s3h, p_s3t = rig["spine_03"]["head"], rig["spine_03"]["tail"]
    p_nh, p_nt = rig["neck"]["head"], rig["neck"]["tail"]
    h_z = rig["head"]["head"].z

    # Torso V-taper
    _add_capsule(bm, p_pel - Z * 0.045, p_s1h, prof["pelvis_rx"], prof["pelvis_ry"],
                 prof["waist_rx"], prof["waist_ry"], cap0=0.062, cap1=0.048)
    _add_capsule(bm, p_s1h, p_s1t, prof["waist_rx"], prof["waist_ry"],
                 prof["chest_low_rx"] * 0.94, prof["chest_low_ry"] * 0.94, cap0=0.04, cap1=0.04)
    _add_capsule(bm, p_s2h, p_s2t, prof["chest_low_rx"] * 0.94, prof["chest_low_ry"] * 0.94,
                 prof["chest_top_rx"], prof["chest_top_ry"], cap0=0.04, cap1=0.04)
    _add_capsule(bm, p_s3h, p_s3t - Z * 0.025, prof["chest_top_rx"], prof["chest_top_ry"],
                 prof["collar_rx"], prof["collar_ry"], cap0=0.04, cap1=0.04)

    # Neck (slim hourglass — minimizes neck/neck self-overlap)
    _add_capsule(bm, p_nh - Z * 0.024, p_nt + Z * 0.032,
                 prof["neck_r"][0] * 1.04, prof["neck_r"][1] * 1.04,
                 prof["neck_r"][0] * 0.93, prof["neck_r"][1] * 0.93,
                 segs=16, body_rings=3, cap0=0.02, cap1=0.02)

    # Head: cranium + sculpted jaw/chin + brow/zygomatic + nose ridge
    _add_ellipsoid(bm, Vector((0.0, 0.015, h_z + 0.130)), X, Y, Z, 0.072, 0.094, 0.090, u=18, v=10)
    _add_capsule(bm, Vector((0.0, 0.008, h_z + 0.080)), Vector((0.0, -0.068, h_z + 0.019)),
                 0.053, 0.049, 0.028, 0.024, segs=16, body_rings=3, cap0=0.025, cap1=0.021)
    _add_ellipsoid(bm, Vector((0.0, -0.055, h_z + 0.124)), X, Y, Z, 0.061, 0.040, 0.024, u=14, v=8)
    _add_capsule(bm, Vector((0.0, -0.086, h_z + 0.120)), Vector((0.0, -0.106, h_z + 0.081)),
                 0.014, 0.014, 0.011, 0.012, segs=10, body_rings=2)

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        clav_h, clav_t = rig[f"clavicle_{side}"]["head"], rig[f"clavicle_{side}"]["tail"]
        sbi_t = rig[f"shoulder_bi_{side}"]["tail"]
        ua_h, ua_t = rig[f"upper_arm_{side}"]["head"], rig[f"upper_arm_{side}"]["tail"]
        fa_h, fa_t = rig[f"forearm_{side}"]["head"], rig[f"forearm_{side}"]["tail"]
        ha_h, ha_t = rig[f"hand_{side}"]["head"], rig[f"hand_{side}"]["tail"]
        fg_h, fg_t = rig[f"fingers_{side}"]["head"], rig[f"fingers_{side}"]["tail"]
        t1_h, t1_t = rig[f"thumb_01_{side}"]["head"], rig[f"thumb_01_{side}"]["tail"]
        t2_h, t2_t = rig[f"thumb_02_{side}"]["head"], rig[f"thumb_02_{side}"]["tail"]
        th_h, th_t = rig[f"thigh_{side}"]["head"], rig[f"thigh_{side}"]["tail"]
        sh_h, sh_t = rig[f"shin_{side}"]["head"], rig[f"shin_{side}"]["tail"]
        ft_h = rig[f"foot_{side}"]["head"]
        to_h, to_t = rig[f"toe_{side}"]["head"], rig[f"toe_{side}"]["tail"]

        # Pectoral, Lat, Trapezius, Ear
        _add_ellipsoid(bm, Vector((sgn * 0.068, -0.060, p_s3h.z + 0.062)), X, Y, Z, *prof["pec_r"])
        _add_ellipsoid(bm, Vector((sgn * 0.110, 0.036, p_s2t.z - 0.020)), X, Y, Z, *prof["lat_r"])
        _add_capsule(bm, Vector((sgn * 0.044, 0.018, p_nh.z + 0.020)),
                     clav_h.lerp(clav_t, 0.72) + Vector((0.0, 0.018, 0.004)),
                     prof["trap_r"][0] * 0.72, prof["trap_r"][1] * 0.72,
                     prof["trap_r"][0] * 0.85, prof["trap_r"][1] * 0.85, cap0=0.024, cap1=0.028)
        _add_ellipsoid(bm, Vector((sgn * 0.074, 0.010, h_z + 0.108)), X, Y, Z, 0.012, 0.018, 0.026, u=10, v=6)

        # Deltoid + Upper Arm + Tapered Forearm
        ux, uy, uz = _basis_from_segment(ua_h, ua_t, FWD)
        _add_ellipsoid(bm, ua_h.lerp(sbi_t, 0.35), ux, uy, uz, *prof["deltoid_r"])
        _add_capsule(bm, ua_h, ua_t, prof["uarm_r0"][0], prof["uarm_r0"][1],
                     prof["uarm_r1"][0], prof["uarm_r1"][1], segs=14, body_rings=4)
        fa_mid = fa_h.lerp(fa_t, 0.24)
        _add_capsule(bm, fa_h, fa_mid, prof["uarm_r1"][0] * 0.98, prof["uarm_r1"][1] * 0.98,
                     prof["farm_r0"][0], prof["farm_r0"][1], segs=14, body_rings=2)
        _add_capsule(bm, fa_mid, fa_t, prof["farm_r0"][0], prof["farm_r0"][1],
                     prof["farm_r1"][0], prof["farm_r1"][1], segs=14, body_rings=3)

        # Palm (>18 mm thumb gap), curled finger paddle, separated thumb
        _add_capsule(bm, ha_h, ha_t, prof["palm_half"][0], prof["palm_half"][1],
                     prof["palm_half"][0] * 0.90, prof["palm_half"][1] * 0.96,
                     segs=12, body_rings=2, ref_y=FWD, cap0=0.013, cap1=0.011)
        hx, _, _ = _basis_from_segment(ha_h, ha_t, FWD)
        curl_tip = fg_t - hx * (sgn * 0.017)
        _add_capsule(bm, fg_h, curl_tip, prof["finger_half"][0], prof["finger_half"][1],
                     prof["finger_half"][0] * 0.78, prof["finger_half"][1] * 0.78,
                     segs=12, body_rings=3, ref_y=FWD, cap0=0.010, cap1=0.009)
        _add_capsule(bm, ha_h.lerp(t1_h, 0.48), t1_t,
                     prof["thumb_r"] * 1.12, prof["thumb_r"] * 1.12,
                     prof["thumb_r"], prof["thumb_r"], segs=10, body_rings=2, cap0=0.010, cap1=0.009)
        _add_capsule(bm, t2_h, t2_t, prof["thumb_r"], prof["thumb_r"],
                     prof["thumb_r"] * 0.85, prof["thumb_r"] * 0.85,
                     segs=10, body_rings=2, cap0=0.0085, cap1=0.0085)

        # Glute, Thigh (clean inner thigh gap), Patella, Calf/Shin, Heel/Arch/Forefoot
        _add_ellipsoid(bm, Vector((sgn * 0.060, 0.038, p_pel.z - 0.018)), X, Y, Z, *prof["glute_r"])
        th_mid = th_h.lerp(th_t, 0.45)
        _add_capsule(bm, th_h + Vector((sgn * 0.005, 0.0, 0.0)), th_mid,
                     prof["thigh_r0"][0], prof["thigh_r0"][1],
                     prof["thigh_r0"][0] * 0.90, prof["thigh_r0"][1] * 0.92, segs=14, body_rings=3)
        _add_capsule(bm, th_mid, th_t,
                     prof["thigh_r0"][0] * 0.90, prof["thigh_r0"][1] * 0.92,
                     prof["thigh_r1"][0], prof["thigh_r1"][1], segs=14, body_rings=3)
        _add_ellipsoid(bm, th_t + Vector((0.0, -0.012, 0.004)),
                       X, Y, Z, prof["thigh_r1"][0] * 0.88, prof["thigh_r1"][1] * 0.90, 0.046)

        calf_pk = sh_h.lerp(sh_t, 0.28) + Vector((0.0, 0.010, 0.0))
        _add_capsule(bm, sh_h, calf_pk, prof["thigh_r1"][0] * 0.94, prof["thigh_r1"][1] * 0.94,
                     prof["calf_r0"][0], prof["calf_r0"][1], segs=14, body_rings=2)
        _add_capsule(bm, calf_pk, sh_t, prof["calf_r0"][0], prof["calf_r0"][1],
                     prof["ankle_r"][0], prof["ankle_r"][1], segs=14, body_rings=4)

        _add_ellipsoid(bm, Vector((ft_h.x, 0.026, prof["heel_r"][2])), X, Y, Z, *prof["heel_r"])
        _add_capsule(bm, Vector((ft_h.x, 0.012, 0.046)), Vector((ft_h.x, to_h.y, 0.032)),
                     0.029, 0.027, prof["forefoot_rx"] * 0.92, 0.023,
                     segs=12, body_rings=3, ref_y=Z, cap0=0.02, cap1=0.016)
        _add_capsule(bm, Vector((to_h.x, to_h.y, 0.022)), Vector((to_t.x, to_t.y - 0.006, 0.017)),
                     prof["forefoot_rx"], 0.022, prof["forefoot_rx"] * 0.86, 0.016,
                     segs=12, body_rings=2, ref_y=Z, cap0=0.015, cap1=0.013)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    _ensure_active(obj)

    # Object-Mode Voxel Remesh (avoids Sculpt Mode headless crash)
    m_vox = obj.modifiers.new("VoxRemesh", type="REMESH")
    m_vox.mode = "VOXEL"
    m_vox.voxel_size = voxel_size
    m_vox.adaptivity = 0.0
    m_vox.use_smooth_shade = True
    with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
        bpy.ops.object.modifier_apply(modifier=m_vox.name)

    # Gentle smooth preserves nose, ears, jaw & thumb gap better than 4x 0.5
    m_sm = obj.modifiers.new("ClaySmooth", type="SMOOTH")
    m_sm.factor = 0.40
    m_sm.iterations = 2
    with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
        bpy.ops.object.modifier_apply(modifier=m_sm.name)

    # Flatten sole before remesh to reduce post-remesh degenerate triangles
    for v in obj.data.vertices:
        if v.co.z < 0.0:
            v.co.z = 0.0
    obj.data.update()

    # QuadriFlow (x10 scale precision trick) with adaptive symmetric Decimate fallback
    fallback_mesh = obj.data.copy()
    qf_ok = False
    try:
        obj.scale = (10.0, 10.0, 10.0)
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            bpy.ops.object.quadriflow_remesh(
                mode="FACES",
                target_faces=target_faces,
                use_mesh_symmetry=True,
                use_preserve_sharp=False,
                use_preserve_boundary=False,
            )
        obj.scale = (0.1, 0.1, 0.1)
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        q_chk = _measure_rest_quality(obj)
        if (q_chk["non_manifold_edges"] == 0
                and q_chk["rest_self_pairs"] == 0
                and q_chk["degen_tris"] == 0
                and q_chk["asym_max_mm"] <= 6.0
                and 1200 <= q_chk["verts"] <= 4200):
            qf_ok = True
        else:
            print(f"[WARN] {name} QuadriFlow rejected: {q_chk}")
    except Exception as exc:
        print(f"[WARN] {name} QuadriFlow exception: {exc}")

    if not qf_ok:
        old_d = obj.data
        obj.data = fallback_mesh
        bpy.data.meshes.remove(old_d)
        obj.scale = (1.0, 1.0, 1.0)
        dvg = _make_detail_vg(obj, rig, "_detail_keep")
        m_dec = obj.modifiers.new("AdaptiveDec", type="DECIMATE")
        m_dec.decimate_type = "COLLAPSE"
        m_dec.ratio = min(1.0, (target_faces * 2.0) / max(1.0, float(len(obj.data.polygons))))
        m_dec.use_symmetry = True
        m_dec.symmetry_axis = "X"
        m_dec.vertex_group = dvg.name
        m_dec.invert_vertex_group = True
        m_dec.vertex_group_factor = 0.65
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
            bpy.ops.object.modifier_apply(modifier=m_dec.name)
        if dvg.name in obj.vertex_groups:
            obj.vertex_groups.remove(obj.vertex_groups[dvg.name])
        if len(obj.data.vertices) > 4200:
            print(f"[WARN] {name} AdaptiveDec kept {len(obj.data.vertices)} verts (>4200); consider lowering _detail_keep coverage.")
        _ensure_active(obj)
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.tris_convert_to_quads()
            bpy.ops.object.mode_set(mode="OBJECT")
    else:
        bpy.data.meshes.remove(fallback_mesh)

    for v in obj.data.vertices:
        if v.co.z < 0.0:
            v.co.z = 0.0
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.update()

    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    obj.data.uv_layers.active_index = 0
    _ensure_active(obj)
    with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")

    qual = _measure_rest_quality(obj)
    qual["remesh_mode"] = "quadriflow" if qf_ok else "adaptive_decimate"
    print(f"[BUILD] {name}: {qual}")
    return obj, qual


def import_external_athlete(path: str, rig: dict, name: str):
    before = set(bpy.data.objects)
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        raise ValueError(f"Unsupported external base format: {ext}")
    meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh imported from {path}")
    for m in meshes:
        m.modifiers.clear()
        if m.data.shape_keys is not None:
            m.shape_key_clear()
    obj = meshes[0]
    obj.name = name
    _ensure_active(obj)
    if len(meshes) > 1:
        for m in meshes:
            m.select_set(True)
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=meshes):
            bpy.ops.object.join()

    # Apply transforms, scale height to rig head.tail.z, center X=0 and seat sole z=0
    with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    xs = [v.co.x for v in obj.data.vertices]
    zs = [v.co.z for v in obj.data.vertices]
    x_mid = 0.5 * (min(xs) + max(xs))
    z_min, z_max = min(zs), max(zs)
    s = rig["head"]["tail"].z / max(1e-4, z_max - z_min)
    obj.location = (-x_mid * s, 0.0, -z_min * s)
    obj.scale = (s, s, s)
    with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    xs2 = [v.co.x for v in obj.data.vertices]
    ys2 = [v.co.y for v in obj.data.vertices]
    zs2 = [v.co.z for v in obj.data.vertices]
    span_x = max(xs2) - min(xs2)
    rig_hand_span = abs(rig["fingers_L"]["tail"].x - rig["fingers_R"]["tail"].x)
    print(f"[IMPORT] {name}: bbox X=[{min(xs2):.3f},{max(xs2):.3f}] (span {span_x:.3f} vs rig {rig_hand_span:.3f}), "
          f"Y=[{min(ys2):.3f},{max(ys2):.3f}], Z=[{min(zs2):.3f},{max(zs2):.3f}] — verify -Y forward & A-pose match!")

    for poly in obj.data.polygons:
        poly.use_smooth = True
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
        _ensure_active(obj)
        with bpy.context.temp_override(object=obj, active_object=obj, selected_editable_objects=[obj]):
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
            bpy.ops.object.mode_set(mode="OBJECT")
    qual = _measure_rest_quality(obj)
    qual["remesh_mode"] = "external"
    qual["bbox_x_span_vs_rig"] = round(span_x - rig_hand_span, 4)
    return obj, qual


# ---------------------------------------------------------------------------
# Clean Nearest-Bone Material Assignment + Majority-Vote Island Cleanup
# ---------------------------------------------------------------------------

def _has_image_texture(mat, _visited=None) -> bool:
    if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
        return False
    return _node_tree_has_image(mat.node_tree, set() if _visited is None else _visited)


def _node_tree_has_image(nt, visited: set) -> bool:
    if nt in visited:
        return False
    visited.add(nt)
    for n in nt.nodes:
        if n.type == "TEX_IMAGE":
            return True
        if n.type == "GROUP" and getattr(n, "node_tree", None) is not None:
            if _node_tree_has_image(n.node_tree, visited):
                return True
    return False


def _get_or_make_mat(name: str, rgba, roughness: float, sheen=0.0, sss=0.0):
    existing = bpy.data.materials.get(name)
    if existing:
        return existing
    mat = bpy.data.materials.new(name)
    if not mat.use_nodes:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.42
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = sss
    return mat


def assign_materials(obj: bpy.types.Object, rig: dict, tag: str,
                     template_mesh=None, force_template_mats: bool = False):
    mats = {}
    skipped_tex = []
    if template_mesh is not None:
        for slot in template_mesh.material_slots:
            mat = slot.material
            if not mat:
                continue
            low = mat.name.lower()
            for key in ("skin", "rashguard", "shorts"):
                if key in low and key not in mats:
                    if not force_template_mats and _has_image_texture(mat):
                        skipped_tex.append(mat.name)
                    else:
                        mats[key] = mat
    if skipped_tex:
        print(f"[MAT] {tag}: skipped template mats with TEX_IMAGE (old UV layout): {skipped_tex}")

    team_col = (0.09, 0.34, 0.78, 1.0) if tag == "P1" else (0.76, 0.14, 0.14, 1.0)
    skin_col = (0.72, 0.54, 0.42, 1.0) if tag == "P1" else (0.64, 0.46, 0.35, 1.0)
    mats.setdefault("skin", _get_or_make_mat(f"{tag}_skin_v7", skin_col, 0.56, sheen=0.22, sss=0.06))
    mats.setdefault("rashguard", _get_or_make_mat(f"{tag}_rashguard_v7", team_col, 0.70, sheen=0.55))
    mats.setdefault("shorts", _get_or_make_mat(f"{tag}_shorts_v7", (0.06, 0.07, 0.09, 1.0), 0.88))

    obj.data.materials.clear()
    for k in ("skin", "rashguard", "shorts"):
        obj.data.materials.append(mats[k])
    print(f"[MAT] {tag}: {[m.name for m in obj.data.materials]}")

    seg_names = PRIMARY_AXIAL + [
        f"{b}_{s}" for s in ("L", "R")
        for b in ("clavicle", "upper_arm", "forearm", "hand", "fingers",
                  "thumb_01", "thumb_02", "thigh", "shin", "foot", "toe")
    ]
    z_waist = rig["spine_01"]["head"].z + 0.055
    z_collar = rig["neck"]["head"].z - 0.008

    m_idx = []
    for poly in obj.data.polygons:
        c = poly.center
        best_b, best_d, best_t = "pelvis", 1e9, 0.0
        for b in seg_names:
            if b.endswith("_L") and c.x < -0.005:
                continue
            if b.endswith("_R") and c.x > 0.005:
                continue
            d, t = _seg_dist_and_t(c, rig[b]["head"], rig[b]["tail"])
            if d < best_d:
                best_b, best_d, best_t = b, d, t
        if best_b == "pelvis" or (best_b == "spine_01" and c.z <= z_waist) or (best_b.startswith("thigh_") and best_t <= 0.40):
            m_idx.append(2)  # shorts
        elif best_b in ("spine_01", "spine_02", "spine_03") or best_b.startswith(("clavicle_", "upper_arm_")):
            if c.z > z_collar - 0.022 * max(0.0, -c.y / 0.08) and abs(c.x) < 0.088 and not best_b.startswith("upper_arm_"):
                m_idx.append(0)
            else:
                m_idx.append(1)  # rashguard
        elif best_b.startswith("forearm_") and best_t <= 0.28:
            m_idx.append(1)  # elbow-length sleeve
        else:
            m_idx.append(0)  # skin

    # Majority-vote island cleanup (removes isolated faces AND 2-face jagged teeth)
    edge_faces = {}
    for fi, poly in enumerate(obj.data.polygons):
        vs = poly.vertices
        nv = len(vs)
        for k in range(nv):
            u, w = vs[k], vs[(k + 1) % nv]
            ek = (u, w) if u < w else (w, u)
            edge_faces.setdefault(ek, []).append(fi)
    poly_adj = [[] for _ in range(len(m_idx))]
    for fs in edge_faces.values():
        if len(fs) == 2:
            poly_adj[fs[0]].append(fs[1])
            poly_adj[fs[1]].append(fs[0])
    for _ in range(3):
        nxt = m_idx[:]
        for fi, nbs in enumerate(poly_adj):
            if not nbs:
                continue
            nb_vals = [m_idx[j] for j in nbs]
            cur = m_idx[fi]
            cur_cnt = nb_vals.count(cur)
            top_lbl, top_cnt = max(((lbl, nb_vals.count(lbl)) for lbl in set(nb_vals)), key=lambda kv: kv[1])
            if cur_cnt == 0 or (len(nb_vals) >= 3 and cur_cnt <= 1 and top_cnt >= 2 and top_cnt > cur_cnt):
                nxt[fi] = top_lbl
        m_idx = nxt

    for fi, poly in enumerate(obj.data.polygons):
        poly.material_index = m_idx[fi]


# ---------------------------------------------------------------------------
# Continuous 42-Bone V6 Skinning (Smoothstep Gates, Bisectors & Full Cliff Audit)
# ---------------------------------------------------------------------------

def assign_v6_weights(obj: bpy.types.Object, rig: dict, tag: str):
    mesh = obj.data
    n_v = len(mesh.vertices)
    adj = [set() for _ in range(n_v)]
    for e in mesh.edges:
        a, b = e.vertices
        adj[a].add(b)
        adj[b].add(a)

    primary_params = {
        "head": (0.068, 0.048), "neck": (0.042, 0.036), "pelvis": (0.088, 0.062),
        "spine_01": (0.082, 0.062), "spine_02": (0.082, 0.062), "spine_03": (0.082, 0.062),
    }
    for s in ("L", "R"):
        primary_params[f"clavicle_{s}"] = (0.048, 0.052)
        primary_params[f"upper_arm_{s}"] = (0.038, 0.044)
        primary_params[f"forearm_{s}"] = (0.028, 0.042)
        primary_params[f"hand_{s}"] = (0.017, 0.028)
        primary_params[f"fingers_{s}"] = (0.014, 0.026)
        primary_params[f"thumb_01_{s}"] = (0.010, 0.019)
        primary_params[f"thumb_02_{s}"] = (0.009, 0.019)
        primary_params[f"thigh_{s}"] = (0.058, 0.056)
        primary_params[f"shin_{s}"] = (0.038, 0.048)
        primary_params[f"foot_{s}"] = (0.025, 0.036)
        primary_params[f"toe_{s}"] = (0.020, 0.030)

    weights = [{} for _ in range(n_v)]
    z_neck_top = rig["neck"]["tail"].z
    sh_x = abs(rig["upper_arm_L"]["head"].x)

    for vi, v in enumerate(mesh.vertices):
        p = v.co
        head_dom = _smoothstep(z_neck_top + 0.015, z_neck_top + 0.080, p.z)
        scores = {}
        for b, (rad, sig) in primary_params.items():
            gate = 1.0
            if b != "head":
                gate *= (1.0 - head_dom)
            if b.endswith("_L"):
                gate *= _smoothstep(-0.012, 0.012, p.x)
            elif b.endswith("_R"):
                gate *= _smoothstep(-0.012, 0.012, -p.x)
            if b.startswith("upper_arm_"):
                gate *= _smoothstep(sh_x - 0.065, sh_x - 0.015, abs(p.x))
            elif b.startswith("forearm_"):
                gate *= _smoothstep(0.26, 0.34, abs(p.x))
            elif b.startswith(("hand_", "fingers_", "thumb_")):
                gate *= _smoothstep(0.42, 0.50, abs(p.x))
            elif b.startswith("clavicle_"):
                gate *= (1.0 - _smoothstep(z_neck_top - 0.025, z_neck_top + 0.025, p.z))
            if gate <= 1e-5:
                continue
            d, _ = _seg_dist_and_t(p, rig[b]["head"], rig[b]["tail"])
            if b.startswith("thumb_"):
                gate *= (1.0 - _smoothstep(0.038, 0.068, d))
            if gate <= 1e-5:
                continue
            d_eff = max(0.0, d - rad)
            scores[b] = gate * math.exp(-((d_eff / sig) ** 2))

        if not scores:
            scores["head" if head_dom > 0.5 else "pelvis"] = 1.0
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:6]
        s = sum(w for _, w in top)
        weights[vi] = {b: w / s for b, w in top if w / s > 1e-4}

    def smooth_pass(iters: int, alpha: float):
        nonlocal weights
        for _ in range(iters):
            nxt = []
            for vi in range(n_v):
                p = mesh.vertices[vi].co
                head_dom = _smoothstep(z_neck_top + 0.015, z_neck_top + 0.080, p.z)
                acc = {b: (1.0 - alpha) * w for b, w in weights[vi].items()}
                nb = adj[vi]
                if nb:
                    inv = alpha / len(nb)
                    for nj in nb:
                        for b, w in weights[nj].items():
                            if b.endswith("_L") and p.x < -0.015:
                                continue
                            if b.endswith("_R") and p.x > 0.015:
                                continue
                            wf = w * (1.0 - head_dom) if b != "head" else w
                            if wf > 1e-6:
                                acc[b] = acc.get(b, 0.0) + inv * wf
                s = sum(acc.values())
                nxt.append({b: w / s for b, w in acc.items() if w / s > 1e-4} if s > 0 else {"pelvis": 1.0})
            weights = nxt

    smooth_pass(4, 0.50)

    # Distal forearm -> forearm_twist_L/R
    for vi in range(n_v):
        p, wd = mesh.vertices[vi].co, weights[vi]
        for s in ("L", "R"):
            fb, tb = f"forearm_{s}", f"forearm_twist_{s}"
            wf = wd.get(fb, 0.0)
            if wf > 1e-4:
                _, t_fa = _seg_dist_and_t(p, rig[fb]["head"], rig[fb]["tail"])
                frac = _smoothstep(0.25, 0.85, t_fa) * 0.78
                if frac > 1e-3:
                    wd[fb] = wf * (1.0 - frac)
                    wd[tb] = wd.get(tb, 0.0) + wf * frac

    # Synthesize all 12 V6 *_bi_* bisector bones
    for vi in range(n_v):
        wd = weights[vi]
        for pb, cb, bi, k in BISECTOR_SPECS:
            wp, wc = wd.get(pb, 0.0), wd.get(cb, 0.0)
            if bi.startswith("shoulder_bi_"):
                ws3 = wd.get("spine_03", 0.0)
                w_eff_p = wp + 0.55 * ws3
                if w_eff_p > 1e-3 and wc > 1e-3:
                    w_bi = min(0.30 * (w_eff_p + wc), k * min(w_eff_p, wc))
                    frac_cl = wp / w_eff_p
                    wd[pb] = max(0.0, wp - 0.5 * w_bi * frac_cl)
                    if "spine_03" in wd:
                        wd["spine_03"] = max(0.0, ws3 - 0.5 * w_bi * (1.0 - frac_cl))
                    wd[cb] = max(0.0, wc - 0.5 * w_bi)
                    wd[bi] = wd.get(bi, 0.0) + w_bi
            elif wp > 1e-3 and wc > 1e-3:
                w_bi = min(0.32 * (wp + wc), k * min(wp, wc))
                wd[pb] = max(0.0, wp - 0.5 * w_bi)
                wd[cb] = max(0.0, wc - 0.5 * w_bi)
                wd[bi] = wd.get(bi, 0.0) + w_bi

    smooth_pass(2, 0.35)

    obj.vertex_groups.clear()
    vgroups = {bname: obj.vertex_groups.new(name=bname) for bname in rig.keys()}
    max_inf, zero_verts = 0, 0
    final_w = [{} for _ in range(n_v)]

    for vi, wd in enumerate(weights):
        top4 = sorted(((b, w) for b, w in wd.items() if w > 1e-5 and b in vgroups), key=lambda kv: -kv[1])[:4]
        s = sum(w for _, w in top4)
        if not top4 or s <= 1e-6:
            zero_verts += 1
            top4, s = [("pelvis", 1.0)], 1.0
        max_inf = max(max_inf, len(top4))
        d_norm = {b: w / s for b, w in top4}
        final_w[vi] = d_norm
        for b, w in d_norm.items():
            vgroups[b].add([vi], w, "REPLACE")

    # Audit ALL 42 bones for single-edge weight cliffs
    max_jump = {b: 0.0 for b in rig.keys()}
    for e in mesh.edges:
        a, b = e.vertices
        wa, wb = final_w[a], final_w[b]
        for bn in (set(wa.keys()) | set(wb.keys())):
            dlt = abs(wa.get(bn, 0.0) - wb.get(bn, 0.0))
            if dlt > max_jump[bn]:
                max_jump[bn] = dlt

    ranked_jumps = sorted(max_jump.items(), key=lambda kv: -kv[1])
    worst_bone, worst_val = ranked_jumps[0]
    cliffs_gt35 = {k: round(v, 4) for k, v in ranked_jumps if v > 0.35}
    if cliffs_gt35:
        print(f"[WARN] {tag} weight cliffs >0.35: {cliffs_gt35}")

    stats = {
        "max_influences": max_inf,
        "zero_weight_verts": zero_verts,
        "worst_weight_jump_bone": worst_bone,
        "worst_weight_jump": round(worst_val, 4),
        "cliffs_gt_0_35": cliffs_gt35,
        "top10_edge_weight_delta": {k: round(v, 4) for k, v in ranked_jumps[:10]},
    }
    print(f"[WEIGHTS] {tag}: max_inf={max_inf}, zero={zero_verts}, "
          f"worst={worst_bone}:{worst_val:.4f}, "
          f"ua_L={max_jump.get('upper_arm_L', 0):.4f}, ua_R={max_jump.get('upper_arm_R', 0):.4f}, "
          f"neck={max_jump.get('neck', 0):.4f}")
    return stats


def verify_rig_untouched(arm: bpy.types.Object, rig: dict, tag: str) -> dict:
    bones = arm.data.bones
    missing = [b for b in rig if b not in bones]
    extra = [b.name for b in bones if b.name not in rig]
    max_head_mm = max(((bones[b].head_local - rig[b]["head"]).length * 1000.0 for b in rig if b in bones), default=0.0)
    max_tail_mm = max(((bones[b].tail_local - rig[b]["tail"]).length * 1000.0 for b in rig if b in bones), default=0.0)
    out = {
        "bone_count": len(bones),
        "missing": missing,
        "extra": extra,
        "max_head_diff_mm": round(max_head_mm, 5),
        "max_tail_diff_mm": round(max_tail_mm, 5),
    }
    print(f"[RIG] {tag}: {out}")
    return out


def project_anchor_map(old_path: str, old_p1, old_p2, new_p1, new_p2, out_path: str):
    """Recursive nearest-vertex remap of anchor-map.json with collision reporting."""
    raw = json.loads(Path(old_path).read_text(encoding="utf-8"))
    out = {}
    for tag, old_obj, new_obj in (("P1", old_p1, new_p1), ("P2", old_p2, new_p2)):
        src_key = next((k for k in raw if k.lower() == tag.lower()), None)
        if old_obj is None or src_key is None:
            continue
        kd = KDTree(len(new_obj.data.vertices))
        for i, v in enumerate(new_obj.data.vertices):
            kd.insert(v.co, i)
        kd.balance()
        n_old = len(old_obj.data.vertices)
        dists = []
        mapped_seen = []

        def _remap(val):
            if isinstance(val, int) and not isinstance(val, bool) and 0 <= val < n_old:
                _, ni, dist = kd.find(old_obj.data.vertices[val].co)
                dists.append(dist * 1000.0)
                mapped_seen.append(ni)
                return ni
            if isinstance(val, list):
                res = [_remap(x) for x in val]
                if all(isinstance(x, int) and not isinstance(x, bool) for x in val):
                    return sorted(set(res))
                return res
            if isinstance(val, dict):
                return {k: _remap(v) for k, v in val.items()}
            return val

        out[src_key] = _remap(raw[src_key])
        uniq_cnt = len(set(mapped_seen))
        collisions = len(mapped_seen) - uniq_cnt
        mean_d = float(np.mean(dists)) if dists else 0.0
        max_d = max(dists) if dists else 0.0
        print(f"[ANCHOR] {tag}: mapped={len(mapped_seen)}, unique={uniq_cnt}, "
              f"collisions={collisions}, mean_dist={mean_d:.2f} mm, max_dist={max_d:.2f} mm")
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Scene Discovery, Slotted Actions & Fast Cached BVH Diagnostics
# ---------------------------------------------------------------------------

def discover_athletes():
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    p1_arm = next((a for a in arms if "p1" in a.name.lower()), None)
    p2_arm = next((a for a in arms if "p2" in a.name.lower()), None)
    if (p1_arm is None or p2_arm is None) and len(arms) >= 2:
        scored = sorted(
            ((a.data.bones["pelvis"].head_local.z, a) for a in arms if "pelvis" in a.data.bones),
            key=lambda x: x[0],
        )
        if len(scored) >= 2:
            p1_arm, p2_arm = scored[0][1], scored[1][1]
    if p1_arm is None or p2_arm is None:
        raise RuntimeError(f"Could not find P1/P2 armatures among {[a.name for a in arms]}")

    def find_mesh_for(arm):
        cands = [m for m in meshes if any(mod.type == "ARMATURE" and mod.object == arm for mod in m.modifiers)]
        return max(cands, key=lambda m: len(m.data.vertices)) if cands else None

    return p1_arm, p2_arm, find_mesh_for(p1_arm), find_mesh_for(p2_arm)


def _bind_action_and_slot(owner, act, tag: str = "") -> str | None:
    """Blender 4.4+/5.3 slotted-action safe binding for Armatures and ShapeKeys."""
    if act is None:
        if owner.animation_data:
            owner.animation_data.action = None
        return None
    if owner.animation_data is None:
        owner.animation_data_create()
    ad = owner.animation_data
    ad.action = act
    if hasattr(ad, "action_suitable_slots") and hasattr(ad, "action_slot"):
        slots = list(ad.action_suitable_slots)
        if slots:
            nm = owner.name.lower()
            t = tag.lower()
            preferred = next(
                (s for s in slots if nm in s.identifier.lower() or (t and t in s.identifier.lower())),
                slots[0],
            )
            ad.action_slot = preferred
            return preferred.identifier
    return None


def _find_action(substr: str, explicit_common: str | None, explicit_one: str | None, tag: str):
    if explicit_one:
        act = bpy.data.actions.get(explicit_one)
        if not act:
            raise RuntimeError(f"Action '{explicit_one}' not found. Available: {[a.name for a in bpy.data.actions]}")
        return act
    if explicit_common:
        act = bpy.data.actions.get(explicit_common)
        if not act:
            raise RuntimeError(f"Action '{explicit_common}' not found. Available: {[a.name for a in bpy.data.actions]}")
        return act

    pat = re.compile(rf"(^|[^0-9]){re.escape(substr)}([^0-9]|$)")
    pool = [
        a for a in bpy.data.actions
        if pat.search(a.name)
        and not a.name.startswith("SK_")
        and _action_has_object_slot(a)
    ]
    if not pool:
        raise RuntimeError(
            f"No action matching clip '{substr}' for {tag}. "
            f"Available: {[a.name for a in bpy.data.actions]}"
        )

    def rank(a):
        low = a.name.lower()
        has_tag = 0 if tag.lower() in low else 1
        is_bak = 1 if any(k in low for k in ("old", "bak", "backup", "tmp", "copy")) else 0
        return (has_tag, is_bak, len(a.name), a.name)

    tagged = [a for a in pool if tag.lower() in a.name.lower()]
    chosen_pool = tagged if tagged else pool
    chosen_pool.sort(key=rank)
    if len(chosen_pool) > 1:
        print(f"[WARN] Multiple actions matched clip '{substr}' ({tag}): {[a.name for a in chosen_pool]} -> using '{chosen_pool[0].name}'")
    return chosen_pool[0]


def set_clip_frame(arm1, arm2, act_substr: str, explicit_common: str | None,
                   explicit_p1: str | None, explicit_p2: str | None, frame: int,
                   new_p1=None, new_p2=None, sk_actions: dict | None = None,
                   clip_label: str | None = None) -> dict:
    resolved = {}
    for tag, arm, exp_one in (("P1", arm1, explicit_p1), ("P2", arm2, explicit_p2)):
        act = _find_action(act_substr, explicit_common, exp_one, tag)
        slot_id = _bind_action_and_slot(arm, act, tag)
        resolved[tag] = {"action": act.name, "slot": slot_id}

    # Switch per-clip ShapeKey actions in sync so morphs never contaminate other clips
    for tag, mobj in (("P1", new_p1), ("P2", new_p2)):
        if mobj is None or mobj.data.shape_keys is None:
            continue
        sk_data = mobj.data.shape_keys
        for kb in sk_data.key_blocks:
            if kb.name != "Basis":
                kb.value = 0.0
        sk_act = sk_actions.get((mobj.name, clip_label)) if (sk_actions and clip_label) else None
        _bind_action_and_slot(sk_data, sk_act, tag)

    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    return resolved


def _protected_frames_for(arm, user_skip: list) -> set:
    skip = set(int(f) for f in user_skip)
    act = arm.animation_data.action if arm.animation_data else None
    if act is not None:
        f0, f1 = act.frame_range
        skip.add(int(round(f0)))
        skip.add(int(round(f1)))
    return skip


def _build_topo_cache(obj: bpy.types.Object) -> dict:
    """Precomputes world-space rest edge lengths, triangle adjacency sets & shoulder verts."""
    me = obj.data
    m3 = obj.matrix_world.to_3x3()
    rest_lens = [(m3 @ (me.vertices[e.vertices[1]].co - me.vertices[e.vertices[0]].co)).length
                 for e in me.edges]
    me.calc_loop_triangles()
    t_sets = [frozenset(lt.vertices) for lt in me.loop_triangles]
    names = {"clavicle_L", "clavicle_R", "shoulder_bi_L", "shoulder_bi_R", "upper_arm_L", "upper_arm_R"}
    gi = {vg.index for vg in obj.vertex_groups if vg.name in names}
    sh_verts = {v.index for v in me.vertices if sum(g.weight for g in v.groups if g.group in gi) > 0.15}
    return {"rest_lens": rest_lens, "t_sets": t_sets, "shoulder_verts": sh_verts}


def eval_world_mesh(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    try:
        mw = eo.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        me.calc_loop_triangles()
        tris = [tuple(lt.vertices) for lt in me.loop_triangles]
        edges = [(e.vertices[0], e.vertices[1]) for e in me.edges]
        return verts, tris, edges
    finally:
        eo.to_mesh_clear()


def _aabb(verts: list, margin: float = 1e-4):
    xs = [p.x for p in verts]
    ys = [p.y for p in verts]
    zs = [p.z for p in verts]
    return (
        Vector((min(xs) - margin, min(ys) - margin, min(zs) - margin)),
        Vector((max(xs) + margin, max(ys) + margin, max(zs) + margin)),
    )


def _inside_bvh(p: Vector, bvh: BVHTree, max_hits: int = 32) -> bool:
    dirs = (
        Vector((0.713, 0.521, 0.469)).normalized(),
        Vector((-0.431, 0.812, -0.394)).normalized(),
        Vector((0.289, -0.447, 0.847)).normalized(),
    )
    eps = 1e-5
    hits_odd = 0
    for d in dirs:
        cnt = 0
        orig = p + d * eps
        for _ in range(max_hits):
            loc, _, idx, _ = bvh.ray_cast(orig, d)
            if idx is None:
                break
            cnt += 1
            orig = loc + d * eps
        if cnt % 2 == 1:
            hits_odd += 1
    return hits_odd >= 2


def measure_frame(obj1, obj2, cache1: dict, cache2: dict) -> dict:
    v1, t1, e1 = eval_world_mesh(obj1)
    v2, t2, e2 = eval_world_mesh(obj2)
    bvh1 = BVHTree.FromPolygons(v1, t1)
    bvh2 = BVHTree.FromPolygons(v2, t2)
    min1, max1 = _aabb(v1)
    min2, max2 = _aabb(v2)

    ratios = [
        (verts[b] - verts[a]).length / rl
        for verts, edges, rlens in ((v1, e1, cache1["rest_lens"]), (v2, e2, cache2["rest_lens"]))
        for (a, b), rl in zip(edges, rlens)
        if rl > 1e-6
    ]

    def count_self(t_sets, bvh):
        return sum(1 for i, j in bvh.overlap(bvh) if i < j and not (t_sets[i] & t_sets[j]))

    def measure_pen(verts, opp_bvh, omin, omax):
        depths = []
        for p in verts:
            if (omin.x <= p.x <= omax.x
                    and omin.y <= p.y <= omax.y
                    and omin.z <= p.z <= omax.z
                    and _inside_bvh(p, opp_bvh)):
                _, _, _, d = opp_bvh.find_nearest(p)
                depths.append((d or 0.0) * 1000.0)
        return {
            "verts": len(depths),
            "pct": round(100.0 * len(depths) / max(1, len(verts)), 2),
            "gt20": sum(1 for d in depths if d > 20.0),
            "mean_mm": round(float(np.mean(depths)), 2) if depths else 0.0,
            "max_mm": round(max(depths), 2) if depths else 0.0,
        }

    def measure_creases(verts, tris, watch_set):
        n_v = len(verts)
        vn = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
        edge_to_n = {}
        degen = 0
        for a, b, c in tris:
            fn = (verts[b] - verts[a]).cross(verts[c] - verts[a])
            if fn.length < 1e-10:
                degen += 1
                continue
            vn[a] += fn
            vn[b] += fn
            vn[c] += fn
            fnn = fn.normalized()
            for u, w in ((a, b), (b, c), (c, a)):
                ek = (u, w) if u < w else (w, u)
                edge_to_n.setdefault(ek, []).append((fnn, (a, b, c)))
        for i in range(n_v):
            if vn[i].length > 1e-10:
                vn[i].normalize()

        h115 = h145 = sh145 = 0
        worst_ang = 0.0
        min_vdot = 1.0
        for (u, w), entries in edge_to_n.items():
            if len(entries) == 2:
                n0, t0 = entries[0]
                n1, t1_ = entries[1]
                ang = math.degrees(math.atan2(n0.cross(n1).length, n0.dot(n1)))
                worst_ang = max(worst_ang, ang)
                if ang > 115.0:
                    h115 += 1
                    for vid in t0:
                        min_vdot = min(min_vdot, n0.dot(vn[vid]))
                    for vid in t1_:
                        min_vdot = min(min_vdot, n1.dot(vn[vid]))
                if ang > 145.0:
                    h145 += 1
                    if watch_set and (u in watch_set or w in watch_set):
                        sh145 += 1
        return degen, h115, h145, sh145, worst_ang, min_vdot

    ts1 = cache1["t_sets"] if len(cache1["t_sets"]) == len(t1) else [frozenset(tr) for tr in t1]
    ts2 = cache2["t_sets"] if len(cache2["t_sets"]) == len(t2) else [frozenset(tr) for tr in t2]
    pen1 = measure_pen(v1, bvh2, min2, max2)
    pen2 = measure_pen(v2, bvh1, min1, max1)
    d1, c1_115, c1_145, s1_145, w1, vd1 = measure_creases(v1, t1, cache1["shoulder_verts"])
    d2, c2_115, c2_145, s2_145, w2, vd2 = measure_creases(v2, t2, cache2["shoulder_verts"])

    return {
        "tri_count_P1": len(t1),
        "tri_count_P2": len(t2),
        "degen_tris_P1": d1,
        "degen_tris_P2": d2,
        "edge_ratio_min": round(min(ratios), 4),
        "edge_ratio_max": round(max(ratios), 4),
        "self_pairs_P1": count_self(ts1, bvh1),
        "self_pairs_P2": count_self(ts2, bvh2),
        "cross_pairs": len(set(bvh1.overlap(bvh2))),
        "pen_verts_P1": pen1["verts"],
        "pen_pct_P1": pen1["pct"],
        "pen_gt20_P1": pen1["gt20"],
        "pen_mean_mm_P1": pen1["mean_mm"],
        "pen_max_mm_P1": pen1["max_mm"],
        "pen_verts_P2": pen2["verts"],
        "pen_pct_P2": pen2["pct"],
        "pen_gt20_P2": pen2["gt20"],
        "pen_mean_mm_P2": pen2["mean_mm"],
        "pen_max_mm_P2": pen2["max_mm"],
        "dihedral_gt115_P1": c1_115,
        "dihedral_gt115_P2": c2_115,
        "dihedral_gt145_P1": c1_145,
        "dihedral_gt145_P2": c2_145,
        "shoulder_gt145_P1": s1_145,
        "shoulder_gt145_P2": s2_145,
        "worst_dihedral_deg": round(max(w1, w2), 2),
        "min_vnorm_dot": round(min(vd1, vd2), 3),
    }


# ---------------------------------------------------------------------------
# Bounded Local Pose Optimizer (per-bone reset, hemisphere & hand-drift guard)
# ---------------------------------------------------------------------------

def _get_bone_quat(pb) -> Quaternion:
    m = pb.rotation_mode
    if m == "QUATERNION":
        return pb.rotation_quaternion.copy()
    if m == "AXIS_ANGLE":
        aa = pb.rotation_axis_angle
        return Quaternion(Vector((aa[1], aa[2], aa[3])), aa[0])
    return pb.rotation_euler.to_quaternion()


def _set_bone_quat(pb, q: Quaternion, ref_euler: Euler | None = None,
                   ref_quat: Quaternion | None = None) -> str:
    m = pb.rotation_mode
    if m == "QUATERNION":
        qq = q.copy()
        if ref_quat is not None and ref_quat.dot(qq) < 0.0:
            qq.negate()
        pb.rotation_quaternion = qq
        return "rotation_quaternion"
    if m == "AXIS_ANGLE":
        ax, ang = q.to_axis_angle()
        pb.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
        return "rotation_axis_angle"
    pb.rotation_euler = q.to_euler(m, ref_euler) if ref_euler is not None else q.to_euler(m)
    return "rotation_euler"


def _hand_world_positions(arm1, arm2) -> dict:
    out = {}
    for tag, arm in (("P1", arm1), ("P2", arm2)):
        for hn in ("hand_L", "hand_R"):
            pb = arm.pose.bones.get(hn)
            if pb is not None:
                out[f"{tag}.{hn}"] = arm.matrix_world @ pb.head
    return out


def optimize_shoulder_pose_on_frame(arm1, arm2, obj1, obj2, cache1: dict, cache2: dict,
                                    max_deg: float, max_clavicle_deg: float,
                                    frame: int, user_skip: list):
    skip = _protected_frames_for(arm1, user_skip) | _protected_frames_for(arm2, user_skip)
    if frame in skip:
        print(f"[POSE] skipping protected/branch frame {frame} (protected={sorted(skip)})")
        return []

    bones = ["clavicle_L", "clavicle_R", "upper_arm_L", "upper_arm_R"]
    ref_hands = _hand_world_positions(arm1, arm2)
    applied = []

    def max_hand_drift_mm() -> float:
        cur = _hand_world_positions(arm1, arm2)
        return max(((cur[k] - ref_hands[k]).length * 1000.0 for k in ref_hands if k in cur), default=0.0)

    def score_of(m):
        edge_pen = 0.0
        if m["edge_ratio_min"] < 0.22:
            edge_pen += 50.0 * (0.22 - m["edge_ratio_min"])
        if m["edge_ratio_max"] > 3.00:
            edge_pen += 50.0 * (m["edge_ratio_max"] - 3.00)
        drift_mm = max_hand_drift_mm()
        grip_pen = 0.25 * max(0.0, drift_mm - 15.0)
        # Resolution-normalized penetration + >20 mm focus
        return (
            1.8 * (m["pen_pct_P1"] + m["pen_pct_P2"])
            + 1.2 * (m["pen_gt20_P1"] + m["pen_gt20_P2"]) * (1053.0 / max(1053.0, 0.5 * (m["tri_count_P1"] + m["tri_count_P2"]) * 0.5))
            + 0.08 * (m["pen_max_mm_P1"] + m["pen_max_mm_P2"])
            + 1.6 * (m["shoulder_gt145_P1"] + m["shoulder_gt145_P2"])
            + 0.02 * (m["self_pairs_P1"] + m["self_pairs_P2"])
            + 10.0 * (m["degen_tris_P1"] + m["degen_tris_P2"])
            + edge_pen
            + grip_pen
        )

    best_m = measure_frame(obj1, obj2, cache1, cache2)
    coarse_steps = (-9.0, -6.0, -3.0, 3.0, 6.0, 9.0)
    fine_offsets = (-2.0, -1.0, 1.0, 2.0)

    for tag, arm in (("P1", arm1), ("P2", arm2)):
        act = arm.animation_data.action if arm.animation_data else None
        for bn in bones:
            pb = arm.pose.bones.get(bn)
            if pb is None:
                continue
            bone_cap = min(max_deg, max_clavicle_deg) if bn.startswith("clavicle_") else max_deg
            # Reset best_s per bone so prior bone's angle cost never leaks forward
            best_s = score_of(best_m)
            q0 = _get_bone_quat(pb)
            e0 = pb.rotation_euler.copy() if pb.rotation_mode not in ("QUATERNION", "AXIS_ANGLE") else None
            best_q = q0.copy()
            best_dp = None

            for ax in (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))):
                for deg in coarse_steps:
                    if abs(deg) > bone_cap:
                        continue
                    q_try = q0 @ Quaternion(ax, math.radians(deg))
                    dp = _set_bone_quat(pb, q_try, e0, q0)
                    bpy.context.view_layer.update()
                    m = measure_frame(obj1, obj2, cache1, cache2)
                    s = score_of(m) + 0.05 * abs(deg)
                    if s < best_s - 0.15:
                        best_s, best_m, best_q, best_dp = s, m, q_try.copy(), dp

            if best_dp is not None:
                q_anchor = best_q.copy()
                for ax in (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))):
                    for fd in fine_offsets:
                        q_try = q_anchor @ Quaternion(ax, math.radians(fd))
                        tot_deg = math.degrees(q0.rotation_difference(q_try).angle)
                        if tot_deg > bone_cap:
                            continue
                        dp = _set_bone_quat(pb, q_try, e0, q0)
                        bpy.context.view_layer.update()
                        m = measure_frame(obj1, obj2, cache1, cache2)
                        s = score_of(m) + 0.05 * tot_deg
                        if s < best_s - 0.05:
                            best_s, best_m, best_q, best_dp = s, m, q_try.copy(), dp

            dp_final = _set_bone_quat(pb, best_q, e0, q0)
            tot_ang = math.degrees(q0.rotation_difference(best_q).angle)
            if tot_ang > 0.05:
                kfs = _bone_key_frames(act, bn)
                if kfs and ((frame - 1) not in kfs or (frame + 1) not in kfs):
                    print(f"[WARN] {tag}.{bn} has sparse keyframes near f{frame}; neighbors may shift on interpolation.")
                pb.keyframe_insert(data_path=dp_final, frame=frame)
                drift_mm = max_hand_drift_mm()
                applied.append({
                    "athlete": tag, "bone": bn, "frame": frame,
                    "rotation_mode": pb.rotation_mode,
                    "total_angle_deg": round(tot_ang, 2),
                    "bone_cap_deg": round(bone_cap, 2),
                    "max_hand_drift_mm": round(drift_mm, 2),
                })
                print(f"[POSE] {tag}.{bn} f{frame}: delta={tot_ang:.2f} deg (drift={drift_mm:.1f} mm) -> "
                      f"pen={best_m['pen_verts_P1']}+{best_m['pen_verts_P2']} "
                      f"(>20mm: {best_m['pen_gt20_P1']}+{best_m['pen_gt20_P2']}), "
                      f"max={best_m['pen_max_mm_P1']}/{best_m['pen_max_mm_P2']} mm")
    bpy.context.view_layer.update()
    return applied


# ---------------------------------------------------------------------------
# Deterministic 3-Pass Inverse-LBS Contact Shape Key Baker (Per-Clip Actions)
# ---------------------------------------------------------------------------

def _ensure_shape_key(obj, key_name: str):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    sk_data = obj.data.shape_keys
    sk = sk_data.key_blocks.get(key_name) or obj.shape_key_add(name=key_name, from_mix=False)
    sk.slider_min = 0.0
    sk.slider_max = 1.0
    return sk


def _ensure_clip_sk_action(obj, tag: str, clip_label: str, sk_actions: dict):
    key = (obj.name, clip_label)
    if key in sk_actions:
        return sk_actions[key]
    act_name = f"SK_{tag}_{clip_label}"
    old = bpy.data.actions.get(act_name)
    if old is not None:
        bpy.data.actions.remove(old)
    act = bpy.data.actions.new(name=act_name)
    act.use_fake_user = True
    sk_actions[key] = act
    return act


def _apply_inverse_lbs_pass(obj, arm, opp_obj, sk, sh_set: set,
                            body_cap_mm: float, sh_cap_mm: float,
                            share: float, additive: bool):
    v_self, t_self, e_self = eval_world_mesh(obj)
    v_opp, t_opp, _ = eval_world_mesh(opp_obj)
    bvh_opp = BVHTree.FromPolygons(v_opp, t_opp)
    omin, omax = _aabb(v_opp)

    n_v = len(v_self)
    vn = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
    adj = [set() for _ in range(n_v)]
    for a, b in e_self:
        adj[a].add(b)
        adj[b].add(a)
    for a, b, c in t_self:
        fn = (v_self[b] - v_self[a]).cross(v_self[c] - v_self[a])
        vn[a] += fn
        vn[b] += fn
        vn[c] += fn
    for i in range(n_v):
        if vn[i].length > 1e-10:
            vn[i].normalize()

    push_vecs = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
    push_mag = [0.0] * n_v
    for i, p in enumerate(v_self):
        if not (omin.x <= p.x <= omax.x and omin.y <= p.y <= omax.y and omin.z <= p.z <= omax.z):
            continue
        if _inside_bvh(p, bvh_opp):
            loc, opp_n, idx, d = bvh_opp.find_nearest(p)
            if idx is None:
                continue
            out_dir = loc - p
            if out_dir.length > 1e-5:
                out_dir.normalize()
            elif opp_n is not None and opp_n.length > 1e-6:
                out_dir = opp_n.normalized()
            else:
                out_dir = -vn[i]
            cap = (sh_cap_mm if i in sh_set else body_cap_mm) * 0.001
            mag = min(cap, ((d or 0.0) + 0.002) * share)
            push_vecs[i] = out_dir * mag
            push_mag[i] = mag

    if max(push_mag) < 1e-4:
        return

    # Peak-preserving smoothing: bleeds outward onto neighbors without shrinking deep peaks
    for _ in range(2):
        nxt = []
        for i in range(n_v):
            if adj[i]:
                nb_avg = sum((push_vecs[j] for j in adj[i]), Vector((0.0, 0.0, 0.0))) / len(adj[i])
                blended = push_vecs[i] * 0.5 + nb_avg * 0.5
                if push_mag[i] > 1e-5:
                    if blended.length > 1e-6 and blended.dot(push_vecs[i]) > 0.2 * push_mag[i]:
                        nxt.append(blended.normalized() * max(push_mag[i], blended.length))
                    else:
                        nxt.append(push_vecs[i].copy())
                else:
                    nxt.append(blended)
            else:
                nxt.append(push_vecs[i].copy())
        push_vecs = nxt
        push_mag = [v.length for v in push_vecs]

    m_obj_to_arm = arm.matrix_world.inverted_safe() @ obj.matrix_world
    m_arm_to_world = arm.matrix_world
    vg_names = {vg.index: vg.name for vg in obj.vertex_groups}
    bone_mats = {}
    for bn, pb in arm.pose.bones.items():
        rest_b = arm.data.bones.get(bn)
        if rest_b is not None:
            bone_mats[bn] = pb.matrix @ rest_b.matrix_local.inverted_safe()

    I3 = np.eye(3, dtype=np.float64)
    m_o2a_3 = np.array(m_obj_to_arm.to_3x3(), dtype=np.float64)
    m_a2w_3 = np.array(m_arm_to_world.to_3x3(), dtype=np.float64)

    for i, pv in enumerate(push_vecs):
        if push_mag[i] <= 1e-4:
            if not additive:
                sk.data[i].co = obj.data.vertices[i].co.copy()
            continue
        skin_3 = np.zeros((3, 3), dtype=np.float64)
        wsum = 0.0
        for g in obj.data.vertices[i].groups:
            bn = vg_names.get(g.group)
            bm_mat = bone_mats.get(bn)
            if bm_mat is not None and g.weight > 1e-6:
                skin_3 += g.weight * np.array(bm_mat.to_3x3(), dtype=np.float64)
                wsum += g.weight
        if wsum > 1e-6:
            skin_3 /= wsum
        else:
            skin_3 = I3
        J = m_a2w_3 @ skin_3 @ m_o2a_3
        d_world = np.array([pv.x, pv.y, pv.z], dtype=np.float64)
        jtj = J.T @ J
        lam = max(1e-3, 1e-2 * float(np.trace(jtj)) / 3.0)
        dl = np.linalg.solve(jtj + lam * I3, J.T @ d_world)
        # Never push backwards under ill-conditioned opposing joint weights
        if float(np.dot(J @ dl, d_world)) <= 0.0:
            if not additive:
                sk.data[i].co = obj.data.vertices[i].co.copy()
            continue
        basis_co = obj.data.vertices[i].co
        prev = (sk.data[i].co - basis_co) if additive else Vector((0.0, 0.0, 0.0))
        new_delta = prev + Vector((dl[0], dl[1], dl[2]))
        cap = (sh_cap_mm if i in sh_set else body_cap_mm) * 0.001
        if new_delta.length > cap:
            new_delta *= cap / new_delta.length
        sk.data[i].co = basis_co + new_delta


def _sk_stats(obj, sk) -> dict:
    max_mm = 0.0
    active_cnt = 0
    for i, v in enumerate(obj.data.vertices):
        dmm = (sk.data[i].co - v.co).length * 1000.0
        if dmm > 0.25:
            active_cnt += 1
        max_mm = max(max_mm, dmm)
    return {"peak_mm": round(max_mm, 2), "active_verts": active_cnt}


def bake_frame_contact_pair(p1_obj, arm1, cache1: dict,
                            p2_obj, arm2, cache2: dict,
                            clip_label: str, frame: int,
                            body_cap_mm: float, sh_cap_mm: float,
                            sk_actions: dict) -> dict:
    key_name = f"corr_{clip_label}"
    sk1 = _ensure_shape_key(p1_obj, key_name)
    sk2 = _ensure_shape_key(p2_obj, key_name)
    act1 = _ensure_clip_sk_action(p1_obj, "P1", clip_label, sk_actions)
    act2 = _ensure_clip_sk_action(p2_obj, "P2", clip_label, sk_actions)
    _bind_action_and_slot(p1_obj.data.shape_keys, act1, "P1")
    _bind_action_and_slot(p2_obj.data.shape_keys, act2, "P2")

    # Start clean from Basis before 3-step deterministic split
    for obj, sk in ((p1_obj, sk1), (p2_obj, sk2)):
        for i, v in enumerate(obj.data.vertices):
            sk.data[i].co = v.co.copy()
        sk.value = 0.0
    bpy.context.view_layer.update()

    # Pass 1: P1 takes 55% push
    _apply_inverse_lbs_pass(p1_obj, arm1, p2_obj, sk1, cache1["shoulder_verts"],
                            body_cap_mm, sh_cap_mm, share=0.55, additive=False)
    sk1.value = 1.0
    bpy.context.view_layer.update()

    # Pass 2: P2 clears remaining overlap against updated P1
    _apply_inverse_lbs_pass(p2_obj, arm2, p1_obj, sk2, cache2["shoulder_verts"],
                            body_cap_mm, sh_cap_mm, share=1.0, additive=False)
    sk2.value = 1.0
    bpy.context.view_layer.update()

    # Pass 3: P1 clears any thin-limb/capped residual against updated P2
    _apply_inverse_lbs_pass(p1_obj, arm1, p2_obj, sk1, cache1["shoulder_verts"],
                            body_cap_mm, sh_cap_mm, share=1.0, additive=True)
    bpy.context.view_layer.update()

    # Edge-ratio safety check (auto-damps uniformly if [0.18, 3.25] is exceeded)
    raw1 = [sk1.data[i].co - p1_obj.data.vertices[i].co for i in range(len(p1_obj.data.vertices))]
    raw2 = [sk2.data[i].co - p2_obj.data.vertices[i].co for i in range(len(p2_obj.data.vertices))]
    applied_scale = 1.0
    chk = measure_frame(p1_obj, p2_obj, cache1, cache2)
    if chk["edge_ratio_min"] < 0.18 or chk["edge_ratio_max"] > 3.25:
        print(f"[WARN] {clip_label} morph exceeded edge limits ({chk['edge_ratio_min']}..{chk['edge_ratio_max']}); damping...")
        for sc in (0.85, 0.70, 0.55, 0.40, 0.25, 0.0):
            for i, v in enumerate(p1_obj.data.vertices):
                sk1.data[i].co = v.co + raw1[i] * sc
            for i, v in enumerate(p2_obj.data.vertices):
                sk2.data[i].co = v.co + raw2[i] * sc
            bpy.context.view_layer.update()
            chk = measure_frame(p1_obj, p2_obj, cache1, cache2)
            applied_scale = sc
            if 0.18 <= chk["edge_ratio_min"] and chk["edge_ratio_max"] <= 3.25:
                break

    if chk["degen_tris_P1"] > 0 or chk["degen_tris_P2"] > 0:
        print(f"[WARN] {clip_label} morph produced degenerate tris: P1={chk['degen_tris_P1']}, P2={chk['degen_tris_P2']}")

    st1 = _sk_stats(p1_obj, sk1)
    st2 = _sk_stats(p2_obj, sk2)
    st1["applied_scale"] = applied_scale
    st2["applied_scale"] = applied_scale

    # Keyframe per-clip ShapeKey actions strictly 0 -> 1 -> 0 with LINEAR interpolation
    for sk, act, st in ((sk1, act1, st1), (sk2, act2, st2)):
        if st["peak_mm"] > 0.0:
            sk.value = 0.0
            sk.keyframe_insert(data_path="value", frame=frame - 1)
            sk.keyframe_insert(data_path="value", frame=frame + 1)
            sk.value = 1.0
            sk.keyframe_insert(data_path="value", frame=frame)
            _set_action_interp_linear(act, key_name)
        else:
            sk.value = 0.0
        st["shape_key_action"] = act.name

    print(f"[MORPH] {clip_label} (f{frame}) scale={applied_scale}: P1={st1} | P2={st2}")
    return {"P1": st1, "P2": st2}


# ---------------------------------------------------------------------------
# Headless Cycles CPU Side-by-Side Renderer (unobstructed identical cameras)
# ---------------------------------------------------------------------------

def _setup_cycles_and_lights(size: int, samples: int):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.render.resolution_x = size
    sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    if sc.world is None:
        sc.world = bpy.data.worlds.new("ProtoWorld")
    if not sc.world.use_nodes:
        sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.09, 0.10, 0.12, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    for o in [o for o in bpy.data.objects if o.name.startswith("_proto_tmp_")]:
        bpy.data.objects.remove(o, do_unlink=True)

    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3.5)
    fme = bpy.data.meshes.new("_proto_tmp_floor_me")
    bm.to_mesh(fme)
    bm.free()
    fobj = bpy.data.objects.new("_proto_tmp_floor", fme)
    fobj.data.materials.append(_get_or_make_mat("_proto_tmp_mat", (0.14, 0.16, 0.19, 1.0), 0.90))
    sc.collection.objects.link(fobj)

    specs = [
        ("_proto_tmp_key", (2.4, -2.8, 3.0), 190.0, (1.0, 0.96, 0.90), 1.8),
        ("_proto_tmp_fill", (-2.6, -1.6, 1.8), 70.0, (0.86, 0.92, 1.0), 2.2),
        ("_proto_tmp_rim", (0.2, 2.8, 2.5), 115.0, (0.68, 0.84, 1.0), 1.6),
    ]
    for nm, loc, power, col, sz in specs:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy, ld.color, ld.size = power, col, sz
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (Vector((0.0, 0.0, 0.85)) - lo.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(lo)


def _cleanup_render_helpers():
    for o in [o for o in bpy.data.objects if o.name.startswith("_proto_tmp_")]:
        data = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if data and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
    tm = bpy.data.materials.get("_proto_tmp_mat")
    if tm and tm.users == 0:
        bpy.data.materials.remove(tm)


def _pick_clear_camera(tgt: Vector, candidates: list, occluder_bvhs: list) -> tuple:
    best_pos = candidates[0]
    best_clear = -1.0
    for cpos in candidates:
        vec = tgt - cpos
        dist = vec.length
        if dist < 1e-4:
            continue
        d = vec / dist
        min_hit = dist
        for bvh in occluder_bvhs:
            _, _, idx, hdist = bvh.ray_cast(cpos, d, dist)
            if idx is not None and hdist is not None and hdist < min_hit:
                min_hit = hdist
        clear_ratio = min_hit / dist
        if clear_ratio > 0.88:
            return cpos, round(clear_ratio, 3)
        if clear_ratio > best_clear:
            best_clear = clear_ratio
            best_pos = cpos
    return best_pos, round(max(0.0, best_clear), 3)


def _aim_camera(target: Vector, cam_pos: Vector, lens_mm=50.0):
    cam = bpy.data.objects.get("_proto_tmp_cam")
    if cam is None:
        cd = bpy.data.cameras.new("_proto_tmp_cam")
        cam = bpy.data.objects.new("_proto_tmp_cam", cd)
        bpy.context.scene.collection.objects.link(cam)
    cam.data.lens = lens_mm
    cam.location = cam_pos
    cam.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam


def _stitch_side_by_side(left_png: Path, right_png: Path, out_png: Path):
    il = bpy.data.images.load(str(left_png))
    ir = bpy.data.images.load(str(right_png))
    il.colorspace_settings.name = "Non-Color"
    ir.colorspace_settings.name = "Non-Color"
    w, h = il.size[0], il.size[1]
    div = 4
    al = np.empty(w * h * 4, dtype=np.float32)
    ar = np.empty(w * h * 4, dtype=np.float32)
    il.pixels.foreach_get(al)
    ir.pixels.foreach_get(ar)
    al = al.reshape((h, w, 4))
    ar = ar.reshape((h, w, 4))
    bar = np.ones((h, div, 4), dtype=np.float32)
    combo = np.concatenate([al, bar, ar], axis=1)
    io = bpy.data.images.new("_sbs_tmp", width=w * 2 + div, height=h, alpha=True)
    io.colorspace_settings.name = "Non-Color"
    io.pixels.foreach_set(combo.ravel())
    io.filepath_raw = str(out_png)
    io.file_format = "PNG"
    io.save()
    for im in (il, ir, io):
        bpy.data.images.remove(im)


def _archive_frozen_meshes(old_objs):
    """Moves frozen j10 meshes to an excluded collection so GLB exporters ignore them."""
    col = bpy.data.collections.get("FROZEN_J10_REF") or bpy.data.collections.new("FROZEN_J10_REF")
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    for o in old_objs:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        o.hide_render = True
        o.hide_set(True)
    col.hide_render = True
    col.hide_viewport = True
    for lc in bpy.context.view_layer.layer_collection.children:
        if lc.name == col.name:
            lc.exclude = True


# ---------------------------------------------------------------------------
# Main (Single Attempt)
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_rig = load_rig(args.p1_rig)
    p2_rig = load_rig(args.p2_rig)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args.baseline).resolve()))
    arm1, arm2, old_p1, old_p2 = discover_athletes()
    orig_state = [
        (arm1, arm1.animation_data.action if arm1.animation_data else None,
         getattr(arm1.animation_data, "action_slot", None) if arm1.animation_data else None),
        (arm2, arm2.animation_data.action if arm2.animation_data else None,
         getattr(arm2.animation_data, "action_slot", None) if arm2.animation_data else None),
    ]
    orig_frame = bpy.context.scene.frame_current

    rig_chk = {
        "P1": verify_rig_untouched(arm1, p1_rig, "P1"),
        "P2": verify_rig_untouched(arm2, p2_rig, "P2"),
    }

    if args.external_base_p1:
        new_p1, qual1 = import_external_athlete(args.external_base_p1, p1_rig, "P1_v7_proto")
    else:
        new_p1, qual1 = build_procedural_athlete(p1_rig, PROFILES["P1"], "P1_v7_proto",
                                                 args.voxel_size, args.target_faces)
    if args.external_base_p2:
        new_p2, qual2 = import_external_athlete(args.external_base_p2, p2_rig, "P2_v7_proto")
    else:
        new_p2, qual2 = build_procedural_athlete(p2_rig, PROFILES["P2"], "P2_v7_proto",
                                                 args.voxel_size, args.target_faces)

    assign_materials(new_p1, p1_rig, "P1", old_p1, args.force_template_mats)
    assign_materials(new_p2, p2_rig, "P2", old_p2, args.force_template_mats)
    w_stats_p1 = assign_v6_weights(new_p1, p1_rig, "P1")
    w_stats_p2 = assign_v6_weights(new_p2, p2_rig, "P2")

    for mobj, arm in ((new_p1, arm1), (new_p2, arm2)):
        mod = mobj.modifiers.new("Armature", type="ARMATURE")
        mod.object = arm
        mod.use_vertex_groups = True
        mobj.parent = arm
        mobj.matrix_parent_inverse = arm.matrix_world.inverted_safe()

    if args.old_anchor_map:
        project_anchor_map(args.old_anchor_map, old_p1, old_p2, new_p1, new_p2,
                           str(out_dir / "anchor-map-projected.json"))

    old_c1 = _build_topo_cache(old_p1) if old_p1 else None
    old_c2 = _build_topo_cache(old_p2) if old_p2 else None
    new_c1 = _build_topo_cache(new_p1)
    new_c2 = _build_topo_cache(new_p2)

    tot_v = qual1["verts"] + qual2["verts"]
    tot_uv_v = qual1["uv_split_verts"] + qual2["uv_split_verts"]
    report = {
        "attempt": "proto_v7_r1",
        "baseline": str(args.baseline),
        "rig_verification": rig_chk,
        "rest_quality": {"P1": qual1, "P2": qual2},
        "weights": {"P1": w_stats_p1, "P2": w_stats_p2},
        "estimated_glb_budget_note": {
            "label": "EXPECTED",
            "mesh_verts_total": tot_v,
            "uv_split_verts_total": tot_uv_v,
            "est_base_mesh_bytes_uv_split": tot_uv_v * 56,
            "est_dense_69f_morph_bytes_uv_split": tot_uv_v * 12 * 69,
            "warning": (
                "smart_project UV seams split exported glTF vertices. "
                "Dense 69-frame morphs will exceed 2,097,152 B; use sparse/quantized morph accessors "
                "and/or seam-minimal UVs for mobile GLB."
            ),
        },
        "resolved_actions": {},
        "shape_key_actions": [],
        "morph_export_note": (
            "Contact morphs are stored on separate per-clip actions (SK_{tag}_{clip}, LINEAR) "
            "to prevent cross-clip contamination on shared branch pose (4607 f19 == 4626 f1 == 4679 f1). "
            "Bind/export SK_* actions per clip in stage4_export_skinned_glb_v3.py."
        ),
        "cameras": {},
        "frames": {},
        "pose_deltas": [],
        "morphs": {},
    }

    frames_spec = [
        ("4626_f19", "4626", args.action_4626, args.action_4626_p1, args.action_4626_p2, args.frame_4626),
        ("4607_f3", "4607", args.action_4607, args.action_4607_p1, args.action_4607_p2, args.frame_4607),
    ]
    old_objs = [o for o in (old_p1, old_p2) if o is not None]
    new_objs = [new_p1, new_p2]
    sk_actions = {}

    # Measure & render j10 baseline panels FIRST (before any pose/morph changes)
    cam_cache = {}
    if not args.skip_render and old_objs:
        _setup_cycles_and_lights(args.render_size, args.samples)

    for label, sub, exp_c, exp_1, exp_2, fr in frames_spec:
        resolved = set_clip_frame(arm1, arm2, sub, exp_c, exp_1, exp_2, fr,
                                  new_p1, new_p2, sk_actions, label)
        report["resolved_actions"][label] = resolved
        f_rep = {}
        if old_p1 and old_p2:
            f_rep["j10"] = measure_frame(old_p1, old_p2, old_c1, old_c2)
        f_rep["r1_base"] = measure_frame(new_p1, new_p2, new_c1, new_c2)
        report["frames"][label] = f_rep
        print(f"[MEASURE] {label} j10={f_rep.get('j10')} | r1_base={f_rep['r1_base']}")

        if not args.skip_render and old_p1 and old_p2:
            v1, t1, _ = eval_world_mesh(old_p1)
            v2, t2, _ = eval_world_mesh(old_p2)
            bvh_list = [BVHTree.FromPolygons(v1, t1), BVHTree.FromPolygons(v2, t2)]
            c1 = sum(v1, Vector((0, 0, 0))) / len(v1)
            c2 = sum(v2, Vector((0, 0, 0))) / len(v2)
            mid = (c1 + c2) * 0.5
            if label == "4626_f19":
                sep = c2 - c1
                sep.z = 0.0
                perp = Vector((-sep.y, sep.x, 0.0))
                if perp.length < 1e-4:
                    perp = Vector((1.0, 0.0, 0.0))
                perp.normalize()
                tgt = mid + Vector((0.0, 0.0, 0.08))
                candidates = [
                    tgt + perp * 1.65 + Vector((0.0, 0.0, 0.42)),
                    tgt - perp * 1.65 + Vector((0.0, 0.0, 0.42)),
                    tgt + Vector((0.0, -1.65, 0.50)),
                    tgt + Vector((0.0, 1.65, 0.50)),
                ]
            else:
                sh_w = arm1.matrix_world @ arm1.pose.bones["upper_arm_L"].head
                el_w = arm1.matrix_world @ arm1.pose.bones["upper_arm_L"].tail
                tgt = sh_w.lerp(el_w, 0.25)
                candidates = [
                    tgt + Vector((0.46, -0.78, 0.24)),
                    tgt + Vector((0.78, -0.46, 0.28)),
                    tgt + Vector((0.46, 0.78, 0.24)),
                    tgt + Vector((-0.55, -0.72, 0.30)),
                    tgt + Vector((-0.78, 0.46, 0.28)),
                    tgt + Vector((0.20, -0.25, 0.90)),
                ]
            cam_pos, clear_r = _pick_clear_camera(tgt, candidates, bvh_list)
            cam_cache[label] = (tgt, cam_pos)
            report["cameras"][label] = {
                "target": [round(x, 4) for x in tgt],
                "position": [round(x, 4) for x in cam_pos],
                "clear_ratio": clear_r,
            }
            _aim_camera(tgt, cam_pos)
            for o in old_objs:
                o.hide_render = False
            for o in new_objs:
                o.hide_render = True
            bpy.context.scene.render.filepath = str(out_dir / f"_tmp_j10_{label}.png")
            bpy.ops.render.render(write_still=True)

    # Optional bounded shoulder/clavicle pose deltas (non-branch frames only)
    if args.apply_pose_deltas:
        for label, sub, exp_c, exp_1, exp_2, fr in frames_spec:
            set_clip_frame(arm1, arm2, sub, exp_c, exp_1, exp_2, fr,
                           new_p1, new_p2, sk_actions, label)
            report["pose_deltas"].extend(optimize_shoulder_pose_on_frame(
                arm1, arm2, new_p1, new_p2, new_c1, new_c2,
                args.max_pose_deg, args.max_clavicle_deg, fr, args.shared_branch_skip,
            ))

    # Optional deterministic 3-pass inverse-LBS contact shape keys (per-clip actions)
    for label, sub, exp_c, exp_1, exp_2, fr in frames_spec:
        set_clip_frame(arm1, arm2, sub, exp_c, exp_1, exp_2, fr,
                       new_p1, new_p2, sk_actions, label)
        if args.bake_shoulder_morphs:
            report["morphs"][label] = bake_frame_contact_pair(
                new_p1, arm1, new_c1, new_p2, arm2, new_c2,
                label, fr, args.body_morph_cap_mm, args.shoulder_morph_cap_mm, sk_actions,
            )
            set_clip_frame(arm1, arm2, sub, exp_c, exp_1, exp_2, fr,
                           new_p1, new_p2, sk_actions, label)
        report["frames"][label]["r1_final"] = measure_frame(new_p1, new_p2, new_c1, new_c2)
        print(f"[FINAL] {label} r1_final={report['frames'][label]['r1_final']}")

        if not args.skip_render and label in cam_cache:
            tgt, cam_pos = cam_cache[label]
            _aim_camera(tgt, cam_pos)
            for o in old_objs:
                o.hide_render = True
            for o in new_objs:
                o.hide_render = False
            p_r = out_dir / f"_tmp_r1_{label}.png"
            bpy.context.scene.render.filepath = str(p_r)
            bpy.ops.render.render(write_still=True)
            _stitch_side_by_side(out_dir / f"_tmp_j10_{label}.png", p_r, out_dir / f"compare_{label}.png")

    report["shape_key_actions"] = sorted(a.name for a in sk_actions.values())

    # Clean temp render objects, clear active SK action & zero morphs on save (keep SK_* via fake_user)
    _cleanup_render_helpers()
    for mobj in new_objs:
        if mobj.data.shape_keys is not None:
            _bind_action_and_slot(mobj.data.shape_keys, None)
            for kb in mobj.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0

    for arm, act, slot in orig_state:
        if arm.animation_data:
            arm.animation_data.action = act
            if (act is not None and slot is not None
                    and hasattr(arm.animation_data, "action_suitable_slots")
                    and hasattr(arm.animation_data, "action_slot")):
                suitable = list(arm.animation_data.action_suitable_slots)
                if slot in suitable:
                    arm.animation_data.action_slot = slot
    bpy.context.scene.frame_set(orig_frame)
    _archive_frozen_meshes(old_objs)
    for o in new_objs:
        o.hide_render = False
        o.hide_set(False)

    out_blend = out_dir / "proto_r1.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    (out_dir / "metrics_proto_r1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_blend} and {out_dir / 'metrics_proto_r1.json'}")


if __name__ == "__main__":
    main()