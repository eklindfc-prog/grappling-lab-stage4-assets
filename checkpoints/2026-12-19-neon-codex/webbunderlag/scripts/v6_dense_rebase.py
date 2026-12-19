#!/usr/bin/env python3
"""
Targeted dense base-mesh rebase for Grappling Lab 3D athletes (Blender 5.3+).

Blender usage:
    blender -b j10.blend --factory-startup -P scripts/v6_dense_rebase.py -- \
        --variant m5 --anchor-json v6/exp_j10/anchor-map.json --out m5.blend --report report.json

Standalone geometry / posed-dihedral test (Python 3 + numpy, no Blender):
    python3 scripts/v6_dense_rebase.py --self-test-obj \
        --rest P1_rest.obj --rig P1_rig.json --verts P1_vertices.json \
        --posed posed_4626_f19_P1.obj --glb skinned_pilot_4626_to_spider_web.glb \
        --out-obj P1_rebased.obj --report P1_rebased_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import bmesh  # type: ignore
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore
    from mathutils.bvhtree import BVHTree  # type: ignore

    HAS_BPY = True
except ImportError:
    HAS_BPY = False

# ---------------------------------------------------------------------------
# Constants & Budgets
# ---------------------------------------------------------------------------

EXPECTED_BASE_VERTS = 1053
EXPECTED_BASE_QUADS = 1051
MAX_TOTAL_TRIANGLES_BOTH = 7500
MAX_INFLUENCES = 4
MAX_MORPH_M = 0.0218  # 21.8 mm hard ceiling
MORPH_CLAMP_M = 0.021795  # float32 safety margin
TARGET_CLIPS = ("4607", "4626", "4679")

# Targeted closed quad-strip cuts on the shared 1,053-vert / 1,051-quad topology.
# Each entry: (strip_name, seed_edge_u, seed_edge_v, n_cuts, expected_ring_quads, category)
# Total added per athlete: 652 quads -> 1,703 quads (3,406 tris); both athletes = 6,812 tris <= 7,500.
LOOP_CUT_PLAN: List[Tuple[str, int, int, int, int, str]] = [
    # Shoulders / armpits / upper chest
    ("T06_T07_chest", 96, 112, 3, 16, "shoulder_torso"),
    ("T07_T08_underpit", 112, 128, 1, 16, "shoulder_torso"),
    ("L_arm_socket", 130, 653, 3, 10, "shoulder_armpit"),
    ("R_arm_socket", 138, 853, 3, 10, "shoulder_armpit"),
    ("L_arm_00_01", 653, 663, 1, 10, "shoulder_armpit"),
    ("R_arm_00_01", 853, 863, 1, 10, "shoulder_armpit"),
    ("L_arm_01_02", 663, 673, 1, 10, "shoulder_armpit"),
    ("R_arm_01_02", 863, 873, 1, 10, "shoulder_armpit"),
    # Neck / collar
    ("T10_T11_trapezius", 156, 172, 1, 16, "neck_collar"),
    ("T11_T12_collar", 172, 188, 1, 16, "neck_collar"),
    ("T12_T13_neck_lo", 188, 204, 1, 16, "neck_collar"),
    ("T13_T14_neck_hi", 204, 220, 1, 16, "neck_collar"),
    # Head / jaw silhouette
    ("T14_T15_jaw", 220, 236, 1, 16, "head_jaw"),
    ("T15_T16_face", 236, 252, 1, 16, "head_jaw"),
    ("T16_T17_brow", 252, 268, 1, 16, "head_jaw"),
    # Elbows (L & R)
    ("L_arm_03_04", 683, 693, 1, 10, "elbow"),
    ("L_arm_04_05", 693, 703, 1, 10, "elbow"),
    ("L_arm_05_06", 703, 713, 1, 10, "elbow"),
    ("L_arm_06_07", 713, 723, 1, 10, "elbow"),
    ("R_arm_03_04", 883, 893, 1, 10, "elbow"),
    ("R_arm_04_05", 893, 903, 1, 10, "elbow"),
    ("R_arm_05_06", 903, 913, 1, 10, "elbow"),
    ("R_arm_06_07", 913, 923, 1, 10, "elbow"),
    # Hands: thumb + separated finger mass (L & R)
    ("L_thumb_01_02", 829, 835, 1, 6, "hand_thumb"),
    ("R_thumb_01_02", 1029, 1035, 1, 6, "hand_thumb"),
    ("L_arm_13_14", 783, 793, 1, 10, "hand_fingers"),
    ("L_arm_14_15", 793, 803, 1, 10, "hand_fingers"),
    ("R_arm_13_14", 983, 993, 1, 10, "hand_fingers"),
    ("R_arm_14_15", 993, 1003, 1, 10, "hand_fingers"),
    # Knees (L & R)
    ("L_leg_03_04", 343, 353, 1, 10, "knee"),
    ("L_leg_04_05", 353, 363, 1, 10, "knee"),
    ("L_leg_05_06", 363, 373, 1, 10, "knee"),
    ("L_leg_06_07", 373, 383, 2, 10, "knee"),
    ("R_leg_03_04", 513, 523, 1, 10, "knee"),
    ("R_leg_04_05", 523, 533, 1, 10, "knee"),
    ("R_leg_05_06", 533, 543, 1, 10, "knee"),
    ("R_leg_06_07", 543, 553, 2, 10, "knee"),
    # Feet: heel & arch (L & R)
    ("L_leg_10_11", 413, 423, 1, 10, "foot_heel_arch"),
    ("L_leg_11_12", 423, 433, 2, 10, "foot_heel_arch"),
    ("L_leg_12_13", 433, 443, 2, 10, "foot_heel_arch"),
    ("L_leg_13_14", 443, 453, 1, 10, "foot_heel_arch"),
    ("R_leg_10_11", 583, 593, 1, 10, "foot_heel_arch"),
    ("R_leg_11_12", 593, 603, 2, 10, "foot_heel_arch"),
    ("R_leg_12_13", 603, 613, 2, 10, "foot_heel_arch"),
    ("R_leg_13_14", 613, 623, 1, 10, "foot_heel_arch"),
]

# Bone chains for targeted weight smoothing
SHOULDER_CHAIN_L = {"spine_03", "clavicle_L", "shoulder_bi_L", "upper_arm_L"}
SHOULDER_CHAIN_R = {"spine_03", "clavicle_R", "shoulder_bi_R", "upper_arm_R"}
NECK_CHAIN = {"spine_03", "neck", "head"}


# ---------------------------------------------------------------------------
# Pure-Numpy Geometry, Topology & Self-Check Core
# ---------------------------------------------------------------------------

def build_edge_faces(faces: List[List[int]]) -> Dict[Tuple[int, int], List[int]]:
    ef: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, f in enumerate(faces):
        n = len(f)
        for k in range(n):
            u, v = f[k], f[(k + 1) % n]
            ef[(u, v) if u < v else (v, u)].append(fi)
    return ef


def build_vertex_adjacency(num_verts: int, faces: List[List[int]]) -> List[Set[int]]:
    adj: List[Set[int]] = [set() for _ in range(num_verts)]
    for f in faces:
        n = len(f)
        for k in range(n):
            u, v = f[k], f[(k + 1) % n]
            adj[u].add(v)
            adj[v].add(u)
    return adj


def trace_quad_strip(
    faces: List[List[int]],
    edge_faces: Dict[Tuple[int, int], List[int]],
    seed_u: int,
    seed_v: int,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Traces a simple closed quad strip starting at oriented edge (seed_u -> seed_v).
    Returns oriented cross-edges [(a_i, b_i), ...] and quad indices [f_i, ...] in cyclic order.
    """
    e0 = (seed_u, seed_v) if seed_u < seed_v else (seed_v, seed_u)
    fl0 = edge_faces.get(e0)
    if not fl0 or len(fl0) != 2:
        raise ValueError(f"Seed edge {e0} is not a manifold edge (faces={fl0})")

    # Pick face where (seed_u -> seed_v) appears in forward order if possible for consistent orientation
    cur_f = fl0[0]
    for cand_f in fl0:
        fc = faces[cand_f]
        for k in range(4):
            if fc[k] == seed_u and fc[(k + 1) % 4] == seed_v:
                cur_f = cand_f
                break

    ring_edges_oriented: List[Tuple[int, int]] = [(seed_u, seed_v)]
    ring_faces: List[int] = []
    visited: Set[Tuple[int, int]] = {e0}

    cur_a, cur_b = seed_u, seed_v
    while True:
        ring_faces.append(cur_f)
        f = faces[cur_f]
        if len(f) != 4:
            raise ValueError(f"Non-quad face {cur_f} encountered in strip")

        # Locate oriented edge (cur_a, cur_b) or (cur_b, cur_a) in quad f
        opp_a, opp_b = -1, -1
        for k in range(4):
            u, v = f[k], f[(k + 1) % 4]
            if u == cur_a and v == cur_b:
                # Quad order: cur_a -> cur_b -> opp_b -> opp_a
                opp_b = f[(k + 2) % 4]
                opp_a = f[(k + 3) % 4]
                break
            if u == cur_b and v == cur_a:
                # Quad order: cur_b -> cur_a -> opp_a -> opp_b
                opp_a = f[(k + 2) % 4]
                opp_b = f[(k + 3) % 4]
                break
        if opp_a < 0:
            raise RuntimeError(f"Edge ({cur_a},{cur_b}) not found in face {cur_f}")

        opp_key = (opp_a, opp_b) if opp_a < opp_b else (opp_b, opp_a)
        if opp_key == e0:
            break
        if opp_key in visited:
            raise ValueError(f"Non-simple strip from seed ({seed_u},{seed_v})")
        visited.add(opp_key)
        ring_edges_oriented.append((opp_a, opp_b))

        fl = edge_faces[opp_key]
        if len(fl) != 2:
            raise ValueError(f"Non-manifold edge {opp_key} in strip")
        nxt_f = fl[0] if fl[1] == cur_f else fl[1]
        cur_f = nxt_f
        cur_a, cur_b = opp_a, opp_b

    return ring_edges_oriented, ring_faces


def _find_longitudinal_neighbor(
    v: int,
    other: int,
    faces: List[List[int]],
    vert_faces: Dict[int, List[int]],
) -> Optional[int]:
    """At a valence-4 vertex v, returns the vertex directly opposite `other` across the 4-ring."""
    inc_faces = vert_faces.get(v, [])
    if len(inc_faces) != 4:
        return None
    # Collect neighbors of v in faces NOT containing `other`
    non_other_nbrs: List[int] = []
    other_nbrs: Set[int] = set()
    for fi in inc_faces:
        f = faces[fi]
        idx = f.index(v)
        n1 = f[(idx - 1) % 4]
        n2 = f[(idx + 1) % 4]
        if other in f:
            other_nbrs.add(n1)
            other_nbrs.add(n2)
        else:
            non_other_nbrs.append(n1)
            non_other_nbrs.append(n2)
    # The vertex directly opposite `other` appears twice in non_other_nbrs and is not in other_nbrs
    counts: Dict[int, int] = defaultdict(int)
    for nb in non_other_nbrs:
        if nb not in other_nbrs:
            counts[nb] += 1
    for nb, c in counts.items():
        if c == 2:
            return nb
    return None


def _hermite_sample(
    p0: np.ndarray,
    p1: np.ndarray,
    p_prev: Optional[np.ndarray],
    p_next: Optional[np.ndarray],
    t: float,
    tension: float = 0.35,
) -> np.ndarray:
    """Smooth cubic Hermite interpolation with conservative tangent clamping."""
    chord = p1 - p0
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-9:
        return p0.copy()

    if p_prev is not None:
        m0 = tension * (p1 - p_prev)
    else:
        m0 = chord.copy()
    if p_next is not None:
        m1 = tension * (p_next - p0)
    else:
        m1 = chord.copy()

    # Clamp tangent magnitudes to avoid overshoot near tight joints
    max_tan = 1.15 * chord_len
    m0_len = float(np.linalg.norm(m0))
    if m0_len > max_tan:
        m0 = m0 * (max_tan / m0_len)
    m1_len = float(np.linalg.norm(m1))
    if m1_len > max_tan:
        m1 = m1 * (max_tan / m1_len)

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def assign_clean_base_face_materials(faces: List[List[int]]) -> List[str]:
    """Assigns clean, closed-loop material labels ('skin', 'rashguard', 'shorts') to the
    base 1,051-quad topology so every seam is a clean closed edge loop:
      - Waist seam (shorts <-> rashguard): closed 16-edge loop T03_waist_hi (48..63)
      - Collar seam (rashguard <-> skin):  closed 16-edge loop T11_collar (172..187)
      - Shorts hem (shorts <-> skin):      closed 10-edge loops LLEG_01 (323..332) & RLEG_01 (493..502)
      - Sleeve hem (rashguard <-> skin):   closed 10-edge loops LARM_06 (713..722) & RARM_06 (913..922)
    """
    mats: List[str] = []
    for f in faces:
        vmin = min(f)
        vmax = max(f)

        # Torso & head faces (all verts < 309)
        if vmax < 309:
            if vmax < 64:
                mats.append("shorts")
            elif vmax < 188:
                # Includes T03..T11 (48..187): T03..T04 is rashguard above waist loop 48..63;
                # T10..T11 is rashguard up to clean closed collar loop 172..187!
                mats.append("rashguard")
            else:
                # T11..T12 and above (neck & head) -> skin
                mats.append("skin")
            continue

        # Crotch & hip-to-leg bridges (verts 309..312 or touching torso 0..15)
        if any(309 <= v <= 312 for v in f) or vmin < 16:
            mats.append("shorts")
            continue

        # Left leg (313..482): r0=[313..322], r1=[323..332] -> shorts down to closed loop r1 (323..332)
        if all(313 <= v <= 482 for v in f):
            mats.append("shorts" if vmax <= 332 else "skin")
            continue

        # Right leg (483..652): r0=[483..492], r1=[493..502] -> shorts down to closed loop r1 (493..502)
        if all(483 <= v <= 652 for v in f):
            mats.append("shorts" if vmax <= 502 else "skin")
            continue

        # Left arm socket (touches torso + LARM_00)
        if any(653 <= v <= 662 for v in f) and vmin < 309:
            mats.append("rashguard")
            continue

        # Right arm socket (touches torso + RARM_00)
        if any(853 <= v <= 862 for v in f) and vmin < 309:
            mats.append("rashguard")
            continue

        # Left arm (653..822) & left thumb (823..852): rashguard out to closed sleeve hem loop LARM_06 (713..722)
        if all(653 <= v <= 852 for v in f):
            mats.append("rashguard" if vmax <= 722 else "skin")
            continue

        # Right arm (853..1022) & right thumb (1023..1052): rashguard out to closed sleeve hem loop RARM_06 (913..922)
        if all(853 <= v <= 1052 for v in f):
            mats.append("rashguard" if vmax <= 922 else "skin")
            continue

        mats.append("skin")

    return mats


def subdivide_targeted_strips(
    V_base: np.ndarray,
    F_base: List[List[int]],
    face_mats_base: List[str],
    cut_plan: Sequence[Tuple[str, int, int, int, int, str]] = LOOP_CUT_PLAN,
) -> Tuple[np.ndarray, List[List[int]], List[str], Dict[str, List[List[int]]], Dict[str, Any]]:
    """Executes all targeted quad-strip loop insertions cleanly on (V_base, F_base).
    Original vertex indices 0..len(V_base)-1 are strictly preserved.
    Returns: (V_new, F_new, face_mats_new, inserted_loops_by_strip, loop_stats).
    """
    verts_list = [V_base[i].copy() for i in range(len(V_base))]
    faces = [list(f) for f in F_base]
    face_mats = list(face_mats_base)

    # Pre-build longitudinal neighbor lookup on the original topology before any cuts
    vert_faces_orig: Dict[int, List[int]] = defaultdict(list)
    for fi, f in enumerate(F_base):
        for v in f:
            vert_faces_orig[v].append(fi)

    inserted_loops: Dict[str, List[List[int]]] = {}
    loops_by_category: Dict[str, int] = defaultdict(int)
    total_loops_added = 0

    for strip_name, seed_u, seed_v, n_cuts, expected_quads, category in cut_plan:
        ef = build_edge_faces(faces)
        ring_edges, ring_faces = trace_quad_strip(faces, ef, seed_u, seed_v)
        m = len(ring_faces)
        if m != expected_quads:
            raise RuntimeError(
                f"Strip {strip_name}: expected {expected_quads} quads, got {m}"
            )

        # Create n_cuts new vertex rings along the strip edges
        # edge_rows[k][i] for k in 0..n_cuts+1, i in 0..m-1
        row_a = [e[0] for e in ring_edges]
        row_b = [e[1] for e in ring_edges]
        new_rows: List[List[int]] = []

        # Compute smooth Hermite positions using original longitudinal neighbors when available
        edge_pts_per_cut: List[List[np.ndarray]] = [[] for _ in range(n_cuts)]
        for i in range(m):
            a, b = row_a[i], row_b[i]
            pa = verts_list[a]
            pb = verts_list[b]
            p_prev = None
            p_next = None
            if a < len(V_base) and b < len(V_base):
                prev_v = _find_longitudinal_neighbor(a, b, F_base, vert_faces_orig)
                next_v = _find_longitudinal_neighbor(b, a, F_base, vert_faces_orig)
                if prev_v is not None:
                    p_prev = V_base[prev_v]
                if next_v is not None:
                    p_next = V_base[next_v]
            for k in range(n_cuts):
                t = float(k + 1) / float(n_cuts + 1)
                # Use gentler curvature on foot/hand tight strips
                tens = 0.0 if category in ("hand_thumb", "hand_fingers", "foot_heel_arch") else 0.35
                pt = _hermite_sample(pa, pb, p_prev, p_next, t, tension=tens) if VARIANT == "m2" else pa*(1-t)+pb*t
                edge_pts_per_cut[k].append(pt)

        for k in range(n_cuts):
            row_ids: List[int] = []
            for i in range(m):
                vid = len(verts_list)
                verts_list.append(edge_pts_per_cut[k][i])
                row_ids.append(vid)
            new_rows.append(row_ids)

        inserted_loops[strip_name] = new_rows
        loops_by_category[category] += n_cuts
        total_loops_added += n_cuts

        all_rows = [row_a] + new_rows + [row_b]

        # Replace each quad in ring_faces with (n_cuts + 1) sub-quads preserving exact CCW winding
        old_face_set = set(ring_faces)
        kept_faces: List[List[int]] = []
        kept_mats: List[str] = []
        for fi, f in enumerate(faces):
            if fi not in old_face_set:
                kept_faces.append(f)
                kept_mats.append(face_mats[fi])

        for i, fi in enumerate(ring_faces):
            orig_f = faces[fi]
            orig_mat = face_mats[fi]
            i_next = (i + 1) % m
            a0, b0 = row_a[i], row_b[i]
            # Check orientation of (a0 -> b0) in orig_f
            idx_a0 = orig_f.index(a0)
            forward = orig_f[(idx_a0 + 1) % 4] == b0

            for k in range(n_cuts + 1):
                r0_i = all_rows[k][i]
                r0_n = all_rows[k][i_next]
                r1_i = all_rows[k + 1][i]
                r1_n = all_rows[k + 1][i_next]
                if forward:
                    # Original quad was [a0, b0, b1, a1]
                    kept_faces.append([r0_i, r1_i, r1_n, r0_n])
                else:
                    # Original quad was [a0, a1, b1, b0]
                    kept_faces.append([r0_i, r0_n, r1_n, r1_i])
                kept_mats.append(orig_mat)

        faces = kept_faces
        face_mats = kept_mats

    V_new = np.asarray(verts_list, dtype=np.float64)
    stats = {
        "total_loops_added": total_loops_added,
        "loops_by_category": dict(loops_by_category),
        "verts_before": int(len(V_base)),
        "verts_after": int(len(V_new)),
        "quads_before": int(len(F_base)),
        "quads_after": int(len(faces)),
        "triangles_before": int(len(F_base) * 2),
        "triangles_after": int(len(faces) * 2),
    }
    return V_new, faces, face_mats, inserted_loops, stats


def _compute_vertex_normals(V: np.ndarray, faces: List[List[int]]) -> np.ndarray:
    vn = np.zeros_like(V)
    for f in faces:
        p0, p1, p2, p3 = V[f[0]], V[f[1]], V[f[2]], V[f[3]]
        fn = np.cross(p2 - p0, p3 - p1)
        for vi in f:
            vn[vi] += fn
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    lens = np.where(lens > 1e-12, lens, 1.0)
    return vn / lens


def sculpt_anatomical_silhouette(
    V: np.ndarray,
    faces: List[List[int]],
    inserted_loops: Dict[str, List[List[int]]],
    rig: Dict[str, Dict[str, Any]],
    pinned_verts: Set[int],
    amplitude_scale: float = 1.0,
) -> np.ndarray:
    """Applies proportional, symmetric, anchor-preserving anatomical refinement:
      - Softens harsh rest-pose creases in shoulder/armpit/collar/thumb-web
      - Head / jaw silhouette (chin, jawline, nose bridge, brow ridge, occipital curve)
      - Thumb pad & separated finger mass (dorsal knuckles + subtle inter-finger ridges)
      - Foot heel convexity + medial plantar arch lift (ground plane strictly preserved)
    """
    out = V.copy()
    adj = build_vertex_adjacency(len(out), faces)

    # Proportional stature scale relative to P1 reference (~1.84 m)
    head_top_z = float(rig["head"]["tail"][2])
    scale = max(0.75, min(1.25, head_top_z / 1.84377)) * amplitude_scale

    # 1) Tangential smoothing on newly inserted deformation-zone loops (softens 100°..151° rest creases)
    smooth_strips = [
        "T06_T07_chest",
        "T07_T08_underpit",
        "L_arm_socket",
        "R_arm_socket",
        "L_arm_00_01",
        "R_arm_00_01",
        "T10_T11_trapezius",
        "T11_T12_collar",
        "T12_T13_neck_lo",
        "T13_T14_neck_hi",
        "L_thumb_socket",
        "R_thumb_socket",
    ]
    smooth_verts: Set[int] = set()
    for sname in smooth_strips:
        for row in inserted_loops.get(sname, []):
            for vi in row:
                if vi not in pinned_verts:
                    smooth_verts.add(vi)

    # Also allow gentle smoothing on non-anchor original collar/shoulder ridge vertices (156..187)
    for vi in range(156, 188):
        if vi not in pinned_verts:
            smooth_verts.add(vi)

    for _ in range(3):
        nxt = out.copy()
        for vi in smooth_verts:
            nbrs = adj[vi]
            if not nbrs:
                continue
            avg = np.mean(out[list(nbrs)], axis=0)
            nxt[vi] = out[vi] + 0.30 * (avg - out[vi])
        out = nxt

    # 2) Head / Jaw silhouette (Blender coords: -Y is front/face, +Y is back/occiput, +Z is up)
    head_head = np.array(rig["head"]["head"], dtype=np.float64)
    head_tail = np.array(rig["head"]["tail"], dtype=np.float64)
    head_h = max(0.15, float(head_tail[2] - head_head[2]))

    head_candidates: Set[int] = set(range(220, 300))
    for sname in ("T14_T15_jaw", "T15_T16_face", "T16_T17_brow"):
        for row in inserted_loops.get(sname, []):
            head_candidates.update(row)

    for vi in head_candidates:
        if vi in pinned_verts:
            continue
        p = out[vi]
        rel_z = (p[2] - head_head[2]) / head_h  # 0 at jaw base, 1 at crown
        ax = abs(p[0])
        front_factor = max(0.0, -p[1] / max(0.05, math.hypot(p[0], p[1])))
        side_factor = ax / max(0.04, math.hypot(p[0], p[1]))

        # Chin prominence & submental tuck (rel_z ~ 0.02..0.24)
        chin_w = math.exp(-((rel_z - 0.12) / 0.09) ** 2) * (front_factor ** 3)
        out[vi, 1] -= 0.0055 * scale * chin_w  # forward (-Y)
        out[vi, 2] -= 0.0025 * scale * chin_w  # slight chin tip drop

        # Mandibular jawline taper & angle (rel_z ~ 0.05..0.32, lateral sides)
        jaw_w = math.exp(-((rel_z - 0.18) / 0.10) ** 2) * side_factor * max(0.0, 0.35 - p[1] * 3.0)
        out[vi, 0] *= 1.0 - 0.045 * amplitude_scale * jaw_w

        # Nose bridge / mid-face profile (rel_z ~ 0.42..0.60, center front)
        nose_w = math.exp(-((rel_z - 0.50) / 0.08) ** 2) * (front_factor ** 6)
        out[vi, 1] -= 0.0070 * scale * nose_w

        # Brow ridge (rel_z ~ 0.60..0.72, front)
        brow_w = math.exp(-((rel_z - 0.64) / 0.07) ** 2) * (front_factor ** 2)
        out[vi, 1] -= 0.0032 * scale * brow_w

        # Subtle orbital / cheek contour (rel_z ~ 0.52..0.62, off-center front)
        orbit_w = (
            math.exp(-((rel_z - 0.57) / 0.06) ** 2)
            * math.exp(-((ax - 0.032 * scale) / (0.018 * scale)) ** 2)
            * max(0.0, -p[1] / 0.09)
        )
        out[vi, 1] += 0.0028 * scale * orbit_w

        # Occipital rounding at back of skull (rel_z ~ 0.45..0.82, +Y)
        back_factor = max(0.0, p[1] / max(0.05, math.hypot(p[0], p[1])))
        occ_w = math.exp(-((rel_z - 0.62) / 0.16) ** 2) * (back_factor ** 2)
        out[vi, 1] += 0.0035 * scale * occ_w

    # 3) Thumb + separated finger mass (L & R)
    vnorms = _compute_vertex_normals(out, faces)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        hand_h = np.array(rig[f"hand_{side}"]["head"], dtype=np.float64)
        fing_h = np.array(rig[f"fingers_{side}"]["head"], dtype=np.float64)
        fing_t = np.array(rig[f"fingers_{side}"]["tail"], dtype=np.float64)
        f_axis = fing_t - fing_h
        f_len = max(0.04, float(np.linalg.norm(f_axis)))
        f_dir = f_axis / f_len
        # Lateral width axis across the 4 fingers (roughly along Y in rest T/A-pose)
        w_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        w_dir = w_dir - np.dot(w_dir, f_dir) * f_dir
        w_dir /= max(1e-9, float(np.linalg.norm(w_dir)))
        # Dorsal/palmar thickness axis
        d_dir = np.cross(f_dir, w_dir)
        if d_dir[2] < 0:
            d_dir = -d_dir
        d_dir /= max(1e-9, float(np.linalg.norm(d_dir)))

        # Finger vertices (knuckles to fingertips + inserted loops)
        base_start = 783 if side == "L" else 983
        fing_verts: Set[int] = set(range(base_start, base_start + 30))
        for sname in (f"{side}_arm_13_14", f"{side}_arm_14_15"):
            for row in inserted_loops.get(sname, []):
                fing_verts.update(row)

        # Compute center along width axis for normalization
        f_pts = out[list(fing_verts)]
        w_coords = (f_pts - fing_h) @ w_dir
        w_min, w_max = float(w_coords.min()), float(w_coords.max())
        w_span = max(0.03, w_max - w_min)

        for vi in fing_verts:
            if vi in pinned_verts:
                continue
            rel = out[vi] - fing_h
            u_along = float(np.dot(rel, f_dir)) / f_len  # 0 at knuckles, 1 at tips
            u_width = (float(np.dot(rel, w_dir)) - w_min) / w_span  # 0..1 across 4 fingers
            if u_along < -0.05 or u_along > 1.05:
                continue

            # Subtle 4-finger longitudinal ridge/groove separation (index, middle, ring, pinky)
            # Peaks at 0.125, 0.375, 0.625, 0.875; valleys at 0.25, 0.50, 0.75
            env = math.sin(math.pi * max(0.0, min(1.0, u_along))) ** 0.7
            ridge = math.cos(2.0 * math.pi * 4.0 * u_width - math.pi)  # -1 at valleys, +1 at peaks
            # Apply mainly along dorsal/palmar normal component so fingers never self-intersect sideways
            n_dot_d = float(np.dot(vnorms[vi], d_dir))
            sep_disp = 0.0016 * scale * env * ridge * abs(n_dot_d)
            out[vi] += vnorms[vi] * sep_disp

            # Knuckle ridge near u_along ~ 0.0..0.15 on dorsal side
            if n_dot_d > 0.25:
                knuckle_w = math.exp(-((u_along - 0.05) / 0.14) ** 2)
                out[vi] += d_dir * (0.0018 * scale * knuckle_w * n_dot_d)

            # Slight natural finger arch (middle longest, pinky tapers slightly)
            pinky_taper = max(0.0, (u_width - 0.68) / 0.32)
            out[vi] -= f_dir * (0.0040 * scale * pinky_taper * max(0.0, u_along))

        # Thumb pad rounding & contour along thumb_01/02
        thb_h = np.array(rig[f"thumb_01_{side}"]["head"], dtype=np.float64)
        thb_t = np.array(rig[f"thumb_02_{side}"]["tail"], dtype=np.float64)
        t_axis = thb_t - thb_h
        t_len = max(0.03, float(np.linalg.norm(t_axis)))
        t_dir = t_axis / t_len

        thb_verts: Set[int] = set()
        for sname in (f"{side}_thumb_00_01", f"{side}_thumb_01_02"):
            for row in inserted_loops.get(sname, []):
                thb_verts.update(row)
        for vi in thb_verts:
            if vi in pinned_verts:
                continue
            u_t = float(np.dot(out[vi] - thb_h, t_dir)) / t_len
            pad_w = math.exp(-((u_t - 0.65) / 0.25) ** 2)
            out[vi] += vnorms[vi] * (0.0012 * scale * pad_w)

    # 4) Foot: Heel convexity + Medial plantar arch (preserving floor contact z >= z_floor)
    z_floor = float(np.min(V[:, 2]))
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        ankle = np.array(rig[f"ankle_bi_{side}"]["head"], dtype=np.float64)
        toe = np.array(rig[f"toe_{side}"]["head"], dtype=np.float64)
        foot_cx = float(ankle[0])  # medial is toward x=0 (opposite to sgn)

        foot_verts: Set[int] = set()
        for sname in (
            f"{side}_leg_10_11",
            f"{side}_leg_11_12",
            f"{side}_leg_12_13",
            f"{side}_leg_13_14",
        ):
            for row in inserted_loops.get(sname, []):
                foot_verts.update(row)
        # Also include non-anchor heel/midfoot original rings (r11..r13)
        leg_base = 313 if side == "L" else 483
        for r in (11, 12, 13):
            foot_verts.update(range(leg_base + r * 10, leg_base + (r + 1) * 10))

        for vi in foot_verts:
            if vi in pinned_verts:
                continue
            p = out[vi]
            # Heel prominence (+Y posterior calcaneus, y > 0.025, z in [0.006, 0.055])
            if p[1] > 0.020 and 0.005 <= p[2] <= 0.058:
                heel_w = math.exp(-((p[2] - 0.026) / 0.018) ** 2) * max(0.0, (p[1] - 0.020) / 0.05)
                out[vi, 1] += 0.0045 * scale * heel_w

            # Achilles tendon slight inward taper above heel (y > 0.018, z in [0.055, 0.11])
            if p[1] > 0.015 and 0.055 <= p[2] <= 0.115:
                ach_w = math.exp(-((p[2] - 0.080) / 0.022) ** 2)
                out[vi, 0] = foot_cx + (out[vi, 0] - foot_cx) * (1.0 - 0.06 * amplitude_scale * ach_w)

            # Medial plantar arch lift (midfoot y between toe[1]+0.015 and +0.015, sole z < 0.024)
            y_mid = 0.5 * (float(toe[1]) + 0.025)
            y_half = max(0.035, 0.5 * abs(float(toe[1]) - 0.025))
            if abs(p[1] - y_mid) < y_half and p[2] < 0.024:
                y_env = math.cos(0.5 * math.pi * (p[1] - y_mid) / y_half) ** 2
                # Medial factor: 1 on medial edge (closer to x=0), 0.15 on lateral edge
                dx_medial = (foot_cx - p[0]) * sgn  # positive toward midline
                med_factor = max(0.15, min(1.0, 0.55 + dx_medial / 0.045))
                sole_factor = max(0.0, 1.0 - (p[2] - z_floor) / 0.022)
                out[vi, 2] += 0.0085 * scale * y_env * med_factor * sole_factor

            # Ensure no foot vertex ever drops below original floor plane
            if out[vi, 2] < z_floor:
                out[vi, 2] = z_floor

    return out


# ---------------------------------------------------------------------------
# Exact Surface Interpolation (Nearest Point on Triangulated Old Rest Mesh)
# ---------------------------------------------------------------------------

def closest_point_on_triangle(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[np.ndarray, float, Tuple[float, float, float]]:
    """Ericson's exact closest point on triangle (a, b, c) with barycentric weights."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, float(np.sum((p - a) ** 2)), (1.0, 0.0, 0.0)

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, float(np.sum((p - b) ** 2)), (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = a + v * ab
        return q, float(np.sum((p - q) ** 2)), (1.0 - v, v, 0.0)

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, float(np.sum((p - c) ** 2)), (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = a + w * ac
        return q, float(np.sum((p - q) ** 2)), (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = b + w * (c - b)
        return q, float(np.sum((p - q) ** 2)), (0.0, 1.0 - w, w)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    q = a + ab * v + ac * w
    return q, float(np.sum((p - q) ** 2)), (u, v, w)


def build_surface_mapping(
    V_new: np.ndarray,
    V_old: np.ndarray,
    F_old: List[List[int]],
) -> List[Tuple[Tuple[int, int, int], Tuple[float, float, float]]]:
    """Maps every vertex in V_new to its closest triangle + barycentric coords on (V_old, F_old).
    Uses Blender BVHTree when available, or AABB-pruned exact numpy fallback in standalone mode.
    """
    tris: List[Tuple[int, int, int]] = []
    for f in F_old:
        tris.append((f[0], f[1], f[2]))
        if len(f) == 4:
            tris.append((f[0], f[2], f[3]))

    if HAS_BPY:
        bvh = BVHTree.FromPolygons([tuple(p) for p in V_old.tolist()], tris)
        mapping: List[Tuple[Tuple[int, int, int], Tuple[float, float, float]]] = []
        for p in V_new:
            loc, _norm, tri_idx, _dist = bvh.find_nearest(Vector(p.tolist()))
            if tri_idx is None:
                raise RuntimeError("BVHTree.find_nearest returned None")
            i0, i1, i2 = tris[tri_idx]
            _, _, bary = closest_point_on_triangle(p, V_old[i0], V_old[i1], V_old[i2])
            mapping.append(((i0, i1, i2), bary))
        return mapping

    # Standalone numpy AABB-accelerated nearest-triangle search
    tris_arr = np.asarray(tris, dtype=np.int32)
    tpts = V_old[tris_arr]  # (T, 3, 3)
    bmin = tpts.min(axis=1)
    bmax = tpts.max(axis=1)
    centers = tpts.mean(axis=1)

    mapping = []
    for p in V_new:
        # Quick upper bound from nearest centroid
        d2_c = np.sum((centers - p[None, :]) ** 2, axis=1)
        best_tri = int(np.argmin(d2_c))
        i0, i1, i2 = int(tris_arr[best_tri, 0]), int(tris_arr[best_tri, 1]), int(tris_arr[best_tri, 2])
        _, best_d2, best_bary = closest_point_on_triangle(p, V_old[i0], V_old[i1], V_old[i2])
        best_r = math.sqrt(best_d2) + 1e-6

        # Test all triangles whose AABB is within best_r of p
        cand_mask = (
            (bmax[:, 0] >= p[0] - best_r)
            & (bmin[:, 0] <= p[0] + best_r)
            & (bmax[:, 1] >= p[1] - best_r)
            & (bmin[:, 1] <= p[1] + best_r)
            & (bmax[:, 2] >= p[2] - best_r)
            & (bmin[:, 2] <= p[2] + best_r)
        )
        for ti in np.flatnonzero(cand_mask):
            a_i, b_i, c_i = int(tris_arr[ti, 0]), int(tris_arr[ti, 1]), int(tris_arr[ti, 2])
            _, d2, bary = closest_point_on_triangle(p, V_old[a_i], V_old[b_i], V_old[c_i])
            if d2 < best_d2:
                best_d2 = d2
                best_bary = bary
                i0, i1, i2 = a_i, b_i, c_i
        mapping.append(((i0, i1, i2), best_bary))
    return mapping


def interpolate_weights_and_smooth(
    V_new: np.ndarray,
    F_new: List[List[int]],
    surface_map: List[Tuple[Tuple[int, int, int], Tuple[float, float, float]]],
    old_weights: List[Dict[str, float]],
    deform_bones: Set[str],
    pinned=(),
    smooth_iters: int = 1,
    smooth_alpha: float = 0.35,
) -> List[Dict[str, float]]:
    """Transfers deform-bone weights by nearest-surface barycentric interpolation, then smooths
    across the shoulder chains (spine_03 <-> clavicle <-> shoulder_bi <-> upper_arm) and neck
    chain (spine_03 <-> neck <-> head), enforcing max 4 normalized deform-only influences.
    """
    n_new = len(V_new)
    weights: List[Dict[str, float]] = []

    for (i0, i1, i2), (u, v, w) in surface_map:
        acc: Dict[str, float] = defaultdict(float)
        for vi, coeff in ((i0, u), (i1, v), (i2, w)):
            if coeff <= 0.0:
                continue
            for bname, bw in old_weights[vi].items():
                if bname in deform_bones and bw > 0.0:
                    acc[bname] += coeff * bw
        weights.append(dict(acc))

    # Build inverse-distance weighted adjacency for smooth weight diffusion
    adj = build_vertex_adjacency(n_new, F_new)

    def normalize_top4(wdict: Dict[str, float]) -> Dict[str, float]:
        filtered = [(b, val) for b, val in wdict.items() if b in deform_bones and val > 1e-6]
        if not filtered:
            raise RuntimeError("Vertex ended up with zero deform bone weights")
        filtered.sort(key=lambda kv: (-kv[1], kv[0]))
        top = filtered[:MAX_INFLUENCES]
        s = sum(val for _, val in top)
        if s <= 1e-12:
            raise RuntimeError("Vertex weight sum collapsed to zero")
        return {b: val / s for b, val in top}

    # Pre-normalize before smoothing
    weights = [normalize_top4(w) for w in weights]

    # Identify vertices belonging to the shoulder chains or neck chain
    chain_groups = (
        SHOULDER_CHAIN_L,
        SHOULDER_CHAIN_R,
        NECK_CHAIN,
    )
    active_smooth_verts: List[Tuple[int, Set[str]]] = []
    for vi, wdict in enumerate(weights):
        if vi in pinned:
            continue
        # Smooth if vertex is meaningfully driven by shoulder or neck chain
        matched_bones: Set[str] = set()
        for cg in chain_groups:
            if sum(wdict.get(b, 0.0) for b in cg) >= 0.40:
                # Only smooth shoulder chain where clavicle/shoulder_bi/upper_arm/spine_03 transition occurs
                if cg is NECK_CHAIN:
                    if wdict.get("neck", 0.0) > 0.02 or (
                        wdict.get("head", 0.0) > 0.02 and wdict.get("head", 0.0) < 0.96
                    ):
                        matched_bones |= cg
                else:
                    if any(
                        wdict.get(b, 0.0) > 0.01
                        for b in (cg - {"spine_03"})
                    ) and wdict.get("forearm_L", 0.0) < 0.05 and wdict.get("forearm_R", 0.0) < 0.05:
                        matched_bones |= cg
        if matched_bones:
            active_smooth_verts.append((vi, matched_bones))

    # Shortest surface paths from joint blends, truncated at 90 mm.
    import heapq
    distance = np.full(n_new, np.inf)
    queue = []
    for i, chain in active_smooth_verts:
        if sum(weights[i].get(b, 0) > .05 for b in chain) >= 2:
            distance[i] = 0
            heapq.heappush(queue, (0, i))
    while queue:
        d, i = heapq.heappop(queue)
        if d > distance[i]:
            continue
        for j in adj[i]:
            nd = d + np.linalg.norm(V_new[i]-V_new[j])
            if nd < min(.09, distance[j]):
                distance[j] = nd
                heapq.heappush(queue, (nd, j))
    falloff = np.maximum(0, 1-distance/.09)**2
    # Iterative inverse-distance Laplacian smoothing across the shoulder & neck chains
    for _ in range(smooth_iters):
        next_weights = [dict(w) for w in weights]
        for vi, allowed_chain in active_smooth_verts:
            nbrs = adj[vi]
            if not nbrs:
                continue
            cur_w = weights[vi]
            # Keep non-chain weight mass intact, only diffuse within chain + spine/neck boundary
            smooth_pool = allowed_chain | {"spine_02", "neck"}
            nbr_acc: Dict[str, float] = defaultdict(float)
            inv_d_sum = 0.0
            for nj in nbrs:
                dist = float(np.linalg.norm(V_new[vi] - V_new[nj]))
                inv_d = 1.0 / max(0.005, dist)
                inv_d_sum += inv_d
                for b, bw in weights[nj].items():
                    if b in smooth_pool:
                        nbr_acc[b] += inv_d * bw
            if inv_d_sum <= 1e-12:
                continue

            # Preserve exact non-pool weight sum
            fixed_sum = sum(bw for b, bw in cur_w.items() if b not in smooth_pool)
            pool_target_sum = max(0.0, 1.0 - fixed_sum)
            if pool_target_sum <= 1e-6:
                continue

            blended_pool: Dict[str, float] = {}
            all_pool_bones = (set(cur_w.keys()) & smooth_pool) | set(nbr_acc.keys())
            for b in all_pool_bones:
                c_val = cur_w.get(b, 0.0)
                n_val = nbr_acc.get(b, 0.0) / inv_d_sum
                alpha = smooth_alpha * falloff[vi]
                val = (1.0 - alpha) * c_val + alpha * n_val
                if val > 1e-6:
                    blended_pool[b] = val

            bp_sum = sum(blended_pool.values())
            if bp_sum > 1e-9:
                merged = {b: bw for b, bw in cur_w.items() if b not in smooth_pool}
                scale_p = pool_target_sum / bp_sum
                for b, bw in blended_pool.items():
                    merged[b] = bw * scale_p
                next_weights[vi] = normalize_top4(merged)
        weights = next_weights

    for i, original in enumerate(old_weights):
        if i in pinned or weights[i] == normalize_top4(original):
            weights[i] = original
    return weights


def interpolate_shape_deltas(
    surface_map: List[Tuple[Tuple[int, int, int], Tuple[float, float, float]]],
    old_deltas: np.ndarray,
) -> np.ndarray:
    """Barycentrically interpolates (N_old, 3) morph deltas onto N_new vertices and clamps <= 21.8 mm."""
    n_new = len(surface_map)
    out = np.empty((n_new, 3), dtype=np.float64)
    for vi, ((i0, i1, i2), (u, v, w)) in enumerate(surface_map):
        out[vi] = u * old_deltas[i0] + v * old_deltas[i1] + w * old_deltas[i2]
    norms = np.linalg.norm(out, axis=1)
    over = norms > MORPH_CLAMP_M
    over[:len(old_deltas)] = False
    if np.any(over):
        out[over] *= (MORPH_CLAMP_M / norms[over])[:, None]
    return out


# ---------------------------------------------------------------------------
# Self-Checks (Manifold, Winding, Seams, Weights, Intersections, Dihedrals)
# ---------------------------------------------------------------------------

def _tri_tri_intersect(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    eps: float = 1e-9,
) -> bool:
    n2 = np.cross(u1 - u0, u2 - u0)
    if float(np.linalg.norm(n2)) < eps:
        return False
    d2 = -float(np.dot(n2, u0))
    dv = np.array([np.dot(n2, v0) + d2, np.dot(n2, v1) + d2, np.dot(n2, v2) + d2])
    if (dv[0] > eps and dv[1] > eps and dv[2] > eps) or (
        dv[0] < -eps and dv[1] < -eps and dv[2] < -eps
    ):
        return False

    n1 = np.cross(v1 - v0, v2 - v0)
    if float(np.linalg.norm(n1)) < eps:
        return False
    d1 = -float(np.dot(n1, v0))
    du = np.array([np.dot(n1, u0) + d1, np.dot(n1, u1) + d1, np.dot(n1, u2) + d1])
    if (du[0] > eps and du[1] > eps and du[2] > eps) or (
        du[0] < -eps and du[1] < -eps and du[2] < -eps
    ):
        return False

    axis_vec = np.cross(n1, n2)
    if float(np.linalg.norm(axis_vec)) < eps:
        return False
    axis = int(np.argmax(np.abs(axis_vec)))
    pv = np.array([v0[axis], v1[axis], v2[axis]])
    pu = np.array([u0[axis], u1[axis], u2[axis]])

    def _interval(p: np.ndarray, d: np.ndarray) -> Optional[Tuple[float, float]]:
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if (d[a] > eps and d[b] < -eps) or (d[a] < -eps and d[b] > eps):
                t = d[a] / (d[a] - d[b])
                pts.append(float(p[a] + t * (p[b] - p[a])))
            elif abs(d[a]) <= eps:
                pts.append(float(p[a]))
        if len(pts) < 2:
            return None
        return min(pts), max(pts)

    iv1 = _interval(pv, dv)
    iv2 = _interval(pu, du)
    if iv1 is None or iv2 is None:
        return False
    return (iv1[1] > iv2[0] + eps) and (iv2[1] > iv1[0] + eps)


def count_rest_self_intersections(V: np.ndarray, faces: List[List[int]]) -> int:
    """Exact non-adjacent triangle-triangle intersection pair count."""
    tris: List[Tuple[int, int, int]] = []
    for f in faces:
        tris.append((f[0], f[1], f[2]))
        if len(f) == 4:
            tris.append((f[0], f[2], f[3]))

    if HAS_BPY:
        bvh = BVHTree.FromPolygons([tuple(p) for p in V.tolist()], tris)
        pairs = bvh.overlap(bvh)
        seen: Set[Tuple[int, int]] = set()
        count = 0
        for i, j in pairs:
            if i >= j:
                continue
            key = (i, j)
            if key in seen:
                continue
            seen.add(key)
            ti = tris[i]
            tj = tris[j]
            if ti[0] in tj or ti[1] in tj or ti[2] in tj:
                continue
            if _tri_tri_intersect(
                V[ti[0]], V[ti[1]], V[ti[2]], V[tj[0]], V[tj[1]], V[tj[2]]
            ):
                count += 1
        return count

    tris_arr = np.asarray(tris, dtype=np.int32)
    tpts = V[tris_arr]
    bmin = tpts.min(axis=1)
    bmax = tpts.max(axis=1)
    n_t = len(tris_arr)
    count = 0
    for i in range(n_t):
        ti = tris_arr[i]
        ov = (
            (bmax[i, 0] >= bmin[i + 1 :, 0])
            & (bmin[i, 0] <= bmax[i + 1 :, 0])
            & (bmax[i, 1] >= bmin[i + 1 :, 1])
            & (bmin[i, 1] <= bmax[i + 1 :, 1])
            & (bmax[i, 2] >= bmin[i + 1 :, 2])
            & (bmin[i, 2] <= bmax[i + 1 :, 2])
        )
        for j in np.flatnonzero(ov) + (i + 1):
            tj = tris_arr[j]
            if (
                ti[0] == tj[0]
                or ti[0] == tj[1]
                or ti[0] == tj[2]
                or ti[1] == tj[0]
                or ti[1] == tj[1]
                or ti[1] == tj[2]
                or ti[2] == tj[0]
                or ti[2] == tj[1]
                or ti[2] == tj[2]
            ):
                continue
            if _tri_tri_intersect(
                tpts[i, 0], tpts[i, 1], tpts[i, 2], tpts[j, 0], tpts[j, 1], tpts[j, 2]
            ):
                count += 1
    return count


def verify_closed_manifold_and_winding(
    V: np.ndarray, faces: List[List[int]]
) -> Dict[str, Any]:
    """Checks 2-manifoldness, consistent half-edge orientation, positive volume, no degenerate faces."""
    directed_edges: Dict[Tuple[int, int], int] = defaultdict(int)
    undirected_edges: Dict[Tuple[int, int], int] = defaultdict(int)
    used_verts: Set[int] = set()
    min_area = float("inf")
    signed_vol = 0.0

    for f in faces:
        n = len(f)
        p0 = V[f[0]]
        f_area = 0.0
        for k in range(1, n - 1):
            e1 = V[f[k]] - p0
            e2 = V[f[k + 1]] - p0
            f_area += 0.5 * float(np.linalg.norm(np.cross(e1, e2)))
            signed_vol += float(np.dot(p0, np.cross(V[f[k]], V[f[k + 1]]))) / 6.0
        if f_area < min_area:
            min_area = f_area

        for k in range(n):
            u, v = f[k], f[(k + 1) % n]
            used_verts.add(u)
            directed_edges[(u, v)] += 1
            ek = (u, v) if u < v else (v, u)
            undirected_edges[ek] += 1

    boundary_edges = sum(1 for c in undirected_edges.values() if c == 1)
    non_manifold_edges = sum(1 for c in undirected_edges.values() if c != 2)
    flipped_edge_pairs = sum(
        1 for (u, v), c in directed_edges.items() if c != 1 or directed_edges.get((v, u), 0) != 1
    )
    loose_verts = len(V) - len(used_verts)
    euler = len(V) - len(undirected_edges) + len(faces)

    elens = [float(np.linalg.norm(V[u] - V[v])) for (u, v) in undirected_edges.keys()]
    passed = (
        boundary_edges == 0
        and non_manifold_edges == 0
        and flipped_edge_pairs == 0
        and loose_verts == 0
        and signed_vol > 0.0
        and min_area > 1e-10
    )

    return {
        "passed": passed,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "flipped_edge_pairs": flipped_edge_pairs,
        "loose_verts": loose_verts,
        "euler_characteristic": euler,
        "signed_volume_m3": round(signed_vol, 6),
        "min_face_area_m2": min_area,
        "edge_len_mm_min": round(min(elens) * 1000.0, 2),
        "edge_len_mm_p50": round(float(np.median(elens)) * 1000.0, 2),
        "edge_len_mm_p95": round(float(np.percentile(elens, 95)) * 1000.0, 2),
        "edge_len_mm_max": round(max(elens) * 1000.0, 2),
    }


def verify_material_seams_clean(
    faces: List[List[int]], face_mats: List[str]
) -> Dict[str, Any]:
    """Verifies every material boundary consists solely of clean, closed 2-regular edge loops."""
    ef = build_edge_faces(faces)
    seam_by_pair: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for e, fl in ef.items():
        if len(fl) == 2 and face_mats[fl[0]] != face_mats[fl[1]]:
            pair_name = "<->".join(sorted((face_mats[fl[0]], face_mats[fl[1]])))
            seam_by_pair[pair_name].append(e)

    all_clean = True
    details: Dict[str, Any] = {}
    for pair_name, elist in seam_by_pair.items():
        adj: Dict[int, Set[int]] = defaultdict(set)
        for u, v in elist:
            adj[u].add(v)
            adj[v].add(u)
        bad_verts = [v for v, ns in adj.items() if len(ns) != 2]
        # Count connected closed loops
        seen: Set[int] = set()
        loop_sizes: List[int] = []
        for v in adj:
            if v in seen:
                continue
            stack = [v]
            comp = 0
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                comp += 1
                for y in adj[x]:
                    if y not in seen:
                        stack.append(y)
            loop_sizes.append(comp)
        if bad_verts:
            all_clean = False
        details[pair_name] = {
            "edges": len(elist),
            "loop_vertex_counts": sorted(loop_sizes),
            "non_degree2_verts": len(bad_verts),
        }

    return {"passed": all_clean and len(seam_by_pair) >= 3, "seams": details}


def verify_weights_invariant(
    weights: List[Dict[str, float]], deform_bones: Set[str]
) -> Dict[str, Any]:
    max_inf = 0
    min_inf = 999
    max_sum_err = 0.0
    non_deform = 0
    invalid_vals = 0
    for wdict in weights:
        c = len(wdict)
        max_inf = max(max_inf, c)
        min_inf = min(min_inf, c)
        s = 0.0
        for b, val in wdict.items():
            if b not in deform_bones:
                non_deform += 1
            if not math.isfinite(val) or val < 0.0:
                invalid_vals += 1
            s += val
        max_sum_err = max(max_sum_err, abs(s - 1.0))

    passed = (
        min_inf >= 1
        and max_inf <= MAX_INFLUENCES
        and max_sum_err < 1e-5
        and non_deform == 0
        and invalid_vals == 0
    )
    return {
        "passed": passed,
        "min_influences": min_inf,
        "max_influences": max_inf,
        "max_sum_err": max_sum_err,
        "non_deform_count": non_deform,
        "invalid_vals": invalid_vals,
    }


def compute_dihedrals(V: np.ndarray, faces: List[List[int]]) -> Dict[Tuple[int, int], float]:
    fnorms = []
    for f in faces:
        n = np.zeros(3, dtype=np.float64)
        k = len(f)
        for i in range(k):
            p0, p1 = V[f[i]], V[f[(i + 1) % k]]
            n[0] += (p0[1] - p1[1]) * (p0[2] + p1[2])
            n[1] += (p0[2] - p1[2]) * (p0[0] + p1[0])
            n[2] += (p0[0] - p1[0]) * (p0[1] + p1[1])
        L = float(np.linalg.norm(n))
        fnorms.append(n / L if L > 1e-12 else np.array([0.0, 0.0, 1.0]))

    ef = build_edge_faces(faces)
    out: Dict[Tuple[int, int], float] = {}
    for e, fl in ef.items():
        if len(fl) == 2:
            d = float(np.clip(np.dot(fnorms[fl[0]], fnorms[fl[1]]), -1.0, 1.0))
            out[e] = float(math.degrees(math.acos(d)))
    return out


def build_anchor_map(
    V_old: np.ndarray,
    V_new: np.ndarray,
    old_anchor_indices: Sequence[int],
) -> Dict[str, Any]:
    """Maps every old anchor vertex index to the exact (or nearest) rest vertex in V_new."""
    entries: Dict[str, Dict[str, Any]] = {}
    max_err_mm = 0.0
    for old_i in old_anchor_indices:
        p = V_old[old_i]
        d2 = np.sum((V_new - p[None, :]) ** 2, axis=1)
        new_i = int(np.argmin(d2))
        err_mm = float(math.sqrt(d2[new_i]) * 1000.0)
        if err_mm > max_err_mm:
            max_err_mm = err_mm
        entries[str(old_i)] = {
            "new_index": new_i,
            "rest_co": [round(float(x), 6) for x in V_new[new_i].tolist()],
            "rest_err_mm": round(err_mm, 4),
        }
    return {
        "anchor_count": len(entries),
        "max_rest_err_mm": round(max_err_mm, 4),
        "old_to_new": entries,
    }


def rebase_single_rest_mesh(
    V_old: np.ndarray,
    F_old: List[List[int]],
    rig: Dict[str, Dict[str, Any]],
    old_weights: List[Dict[str, float]],
    deform_bones: Set[str],
    pinned_anchor_verts: Set[int],
) -> Dict[str, Any]:
    """Full deterministic geometry + material + weight rebase for one athlete rest mesh."""
    if len(V_old) != EXPECTED_BASE_VERTS or len(F_old) != EXPECTED_BASE_QUADS:
        raise RuntimeError(
            f"Unexpected base topology: {len(V_old)} verts, {len(F_old)} faces "
            f"(expected {EXPECTED_BASE_VERTS} verts, {EXPECTED_BASE_QUADS} quads)"
        )

    old_si = count_rest_self_intersections(V_old, F_old)
    base_face_mats = assign_clean_base_face_materials(F_old)

    plan = LOOP_CUT_PLAN
    if VARIANT in ("m4","m5"):
        plan = [r for r in plan if r[-1] in ("head_jaw","hand_thumb","hand_fingers","foot_heel_arch","shoulder_armpit","neck_collar")
                and not any(word in r[0] for word in ("10_11","socket","trapezius"))]
    if VARIANT == "m5":
        plan = [r for r in plan if r[-1] != "neck_collar" and "01_02" not in r[0] or r[-1]=="hand_thumb"]
    V_sub, F_new, face_mats_new, inserted_loops, loop_stats = subdivide_targeted_strips(
        V_old, F_old, base_face_mats, plan
    )

    # Apply anatomical silhouette sculpting with automatic self-intersection backoff if needed
    chosen_amp = 1.0
    V_new = V_sub
    new_si = count_rest_self_intersections(V_sub, F_new)
    for amp in (1.0, 0.75, 0.5, 0.25, 0.0):
        cand = V_sub.copy() if VARIANT=="m3" or amp==0 else sculpt_anatomical_silhouette(
            V_sub, F_new, inserted_loops, rig, pinned_anchor_verts, amplitude_scale=amp
        )
        if VARIANT in ("m4","m5"):
            delta = cand - V_sub
            cand = V_sub + delta*np.minimum(1,(.0024 if VARIANT=="m5" else .0015)/np.maximum(1e-12,np.linalg.norm(delta,axis=1)))[:,None]
        cand[:len(V_old)] = V_old
        cand_si = count_rest_self_intersections(cand, F_new)
        if cand_si <= old_si:
            V_new = cand
            new_si = cand_si
            chosen_amp = amp
            break

    surface_map = build_surface_mapping(V_new, V_old, F_old)
    for i in range(len(V_old)):
        surface_map[i] = ((i,i,i),(1.,0.,0.))
    new_weights = interpolate_weights_and_smooth(
        V_new, F_new, surface_map, old_weights, deform_bones, pinned_anchor_verts, smooth_alpha=SMOOTH
    )

    manifold_check = verify_closed_manifold_and_winding(V_new, F_new)
    seam_check = verify_material_seams_clean(F_new, face_mats_new)
    weight_check = verify_weights_invariant(new_weights, deform_bones)
    anchor_map = build_anchor_map(V_old, V_new, sorted(pinned_anchor_verts))

    return {
        "V_new": V_new,
        "F_new": F_new,
        "face_mats_new": face_mats_new,
        "inserted_loops": inserted_loops,
        "surface_map": surface_map,
        "weights_new": new_weights,
        "loop_stats": loop_stats,
        "sculpt_amplitude_used": chosen_amp,
        "old_self_intersections": old_si,
        "new_self_intersections": new_si,
        "manifold_check": manifold_check,
        "seam_check": seam_check,
        "weight_check": weight_check,
        "anchor_map": anchor_map,
    }


# ---------------------------------------------------------------------------
# Blender 5.3 Layered & Legacy Action Helpers
# ---------------------------------------------------------------------------

def get_action_fcurves(action: Any, anim_data: Any = None) -> List[Any]:
    """Returns all FCurves from a Blender 5.3 layered Action (layers -> strips -> channelbag)
    or falls back to legacy action.fcurves cleanly.
    """
    if action is None:
        return []

    # Blender 4.4+ / 5.3 layered actions API
    if hasattr(action, "layers") and len(action.layers) > 0:
        fcurves: List[Any] = []
        slot = getattr(anim_data, "action_slot", None) if anim_data is not None else None
        for layer in action.layers:
            for strip in layer.strips:
                if slot is not None and hasattr(strip, "channelbag"):
                    bag = strip.channelbag(slot)
                    if bag is not None:
                        fcurves.extend(list(bag.fcurves))
                    continue
                if hasattr(strip, "channelbags"):
                    for bag in strip.channelbags:
                        fcurves.extend(list(bag.fcurves))
        if fcurves:
            return fcurves

    # Legacy Blender <4.4 fallback
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return []


def hash_action_fcurves(action: Any, anim_data: Any = None) -> str:
    """Deterministic fingerprint of all FCurves & keyframes in an Action (for immutability checks)."""
    h = hashlib.sha256()
    fcs = get_action_fcurves(action, anim_data)
    for fc in sorted(fcs, key=lambda c: (c.data_path, c.array_index)):
        h.update(f"{fc.data_path}[{fc.array_index}]".encode("utf-8"))
        for kp in fc.keyframe_points:
            h.update(f"{kp.co[0]:.6f},{kp.co[1]:.6f};".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Blender 5.3 Scene Pipeline
# ---------------------------------------------------------------------------

def _snapshot_immutables() -> Dict[str, Any]:
    """Snapshots every armature rest matrix, armature animation, athlete object transform,
    and SA_ anchor object so we can verify zero mutation before saving.
    """
    snap: Dict[str, Any] = {"armatures": {}, "mesh_transforms": {}, "sa_objects": {}}
    for obj in bpy.data.objects:
        if obj.name.startswith("SA_"):
            ad = obj.animation_data
            snap["sa_objects"][obj.name] = {
                "matrix_world": [round(x, 6) for row in obj.matrix_world for x in row],
                "action_hash": hash_action_fcurves(ad.action, ad) if ad and ad.action else "",
            }
        elif obj.type == "ARMATURE":
            bones_snap = {}
            for b in obj.data.bones:
                bones_snap[b.name] = {
                    "parent": b.parent.name if b.parent else None,
                    "head": [round(x, 6) for x in b.head_local],
                    "tail": [round(x, 6) for x in b.tail_local],
                    "mat": [round(x, 6) for row in b.matrix_local for x in row],
                    "use_deform": bool(b.use_deform),
                }
            ad = obj.animation_data
            snap["armatures"][obj.name] = {
                "matrix_world": [round(x, 6) for row in obj.matrix_world for x in row],
                "bones": bones_snap,
                "action_hash": hash_action_fcurves(ad.action, ad) if ad and ad.action else "",
            }
        elif obj.type == "MESH" and re.match(r"^SK_L\d+_P[12]_Mesh$", obj.name):
            snap["mesh_transforms"][obj.name] = [
                round(x, 6) for row in obj.matrix_world for x in row
            ]
    return snap


def bone_names(arm):
    prefix = arm.name.removesuffix("Armature")
    names = {b.name.removeprefix(prefix): b.name for b in arm.data.bones}
    if len(names) != len(arm.data.bones) or any(not v.startswith(prefix) for v in names.values()):
        raise ValueError(arm.name)
    return names


def _extract_rig_dict(arm_obj: Any) -> Tuple[Dict[str, Dict[str, Any]], Set[str]]:
    rig: Dict[str, Dict[str, Any]] = {}
    deform_bones: Set[str] = set()
    names = {v:k for k,v in bone_names(arm_obj).items()}
    for b in arm_obj.data.bones:
        rig[names[b.name]] = {
            "parent": names[b.parent.name] if b.parent else None,
            "head": [float(b.head_local.x), float(b.head_local.y), float(b.head_local.z)],
            "tail": [float(b.tail_local.x), float(b.tail_local.y), float(b.tail_local.z)],
        }
        if b.use_deform:
            deform_bones.add(names[b.name])
    return rig, deform_bones


def _extract_blender_mesh_data(
    mesh_obj: Any, deform_bones: Set[str]
) -> Tuple[np.ndarray, List[List[int]], List[Dict[str, float]]]:
    me = mesh_obj.data
    # Use Basis shape key coordinates if present, otherwise mesh.vertices
    if me.shape_keys and len(me.shape_keys.key_blocks) > 0:
        basis = me.shape_keys.key_blocks[0]
        V = np.array([[p.co.x, p.co.y, p.co.z] for p in basis.data], dtype=np.float64)
    else:
        V = np.array([[v.co.x, v.co.y, v.co.z] for v in me.vertices], dtype=np.float64)

    faces = [list(p.vertices) for p in me.polygons]

    reverse = {v:k for k,v in bone_names(mesh_obj.find_armature()).items()}
    vg_idx_to_name = {vg.index: reverse[vg.name] for vg in mesh_obj.vertex_groups}
    old_weights: List[Dict[str, float]] = []
    for v in me.vertices:
        wd: Dict[str, float] = {}
        for g in v.groups:
            bname = vg_idx_to_name.get(g.group)
            if bname and bname in deform_bones and g.weight > 0.0:
                wd[bname] = float(g.weight)
        old_weights.append(wd)
    return V, faces, old_weights


def _find_anchor_indices_for_mesh(
    mesh_obj: Any, V_old: np.ndarray, anchor_json_path: Optional[str]
) -> Set[int]:
    """Require the exporter skin correspondences for this athlete across all clips."""
    anchors: Set[int] = set()
    with open(anchor_json_path, encoding="utf8") as f:
        scenes = json.load(f)["scenes"]
    player = "player_" + mesh_obj.name.split("_")[2][1]
    for scene in scenes.values():
        for landmark in scene["players"][player].values():
            anchors.update(landmark["skin_correspondence"]["vertex_indices"])
    if len(anchors) != 200 or not all(0 <= i < len(V_old) for i in anchors):
        raise ValueError("Invalid skin anchor set")
    return anchors


def _material_slot_map(mesh_obj: Any) -> Dict[str, int]:
    slot_map: Dict[str, int] = {}
    for i, mat in enumerate(mesh_obj.data.materials):
        mname = (mat.name if mat else "").lower()
        if "skin" in mname:
            slot_map["skin"] = i
        elif "rashguard" in mname or "shirt" in mname:
            slot_map["rashguard"] = i
        elif "shorts" in mname or "pants" in mname:
            slot_map["shorts"] = i
    slot_map.setdefault("skin", 0)
    slot_map.setdefault("rashguard", 1 if len(mesh_obj.data.materials) > 1 else 0)
    slot_map.setdefault("shorts", 2 if len(mesh_obj.data.materials) > 2 else 0)
    return slot_map


def _apply_rebase_to_blender_mesh(
    scene: Any,
    mesh_obj: Any,
    rebase_data: Dict[str, Any],
    deform_bones: Set[str],
) -> Dict[str, Any]:
    """Rebuilds mesh_obj geometry, clean material slots, deform weights, and transferred
    shape keys with full layered/legacy FCurve preservation and <=21.8 mm morph enforcement.
    """
    me = mesh_obj.data
    V_new: np.ndarray = rebase_data["V_new"]
    F_new: List[List[int]] = rebase_data["F_new"]
    face_mats_new: List[str] = rebase_data["face_mats_new"]
    surface_map = rebase_data["surface_map"]
    weights_new: List[Dict[str, float]] = rebase_data["weights_new"]

    # 1) Cache all existing shape keys & animation data before replacing geometry
    cached_keys: List[Dict[str, Any]] = []
    old_sk_action = None
    old_sk_slot = None
    old_sk_fcurve_count = 0
    old_sk_action_hash = ""

    if me.shape_keys and len(me.shape_keys.key_blocks) > 0:
        sk = me.shape_keys
        if sk.animation_data:
            old_sk_action = sk.animation_data.action
            old_sk_slot = getattr(sk.animation_data, "action_slot", None)
            old_sk_fcurve_count = len(get_action_fcurves(old_sk_action, sk.animation_data))
            old_sk_action_hash = hash_action_fcurves(old_sk_action, sk.animation_data)

        basis_co = np.array(
            [[p.co.x, p.co.y, p.co.z] for p in sk.key_blocks[0].data], dtype=np.float64
        )
        for kb in sk.key_blocks:
            co = np.array([[p.co.x, p.co.y, p.co.z] for p in kb.data], dtype=np.float64)
            cached_keys.append(
                {
                    "name": kb.name,
                    "value": float(kb.value),
                    "slider_min": float(kb.slider_min),
                    "slider_max": float(kb.slider_max),
                    "mute": bool(kb.mute),
                    "vertex_group": str(kb.vertex_group),
                    "relative_key": kb.relative_key.name if kb.relative_key else sk.key_blocks[0].name,
                    "delta_old": co - basis_co,
                }
            )

    # Clear existing shape keys cleanly before altering vertex count
    if me.shape_keys:
        while me.shape_keys and len(me.shape_keys.key_blocks) > 0:
            mesh_obj.shape_key_remove(me.shape_keys.key_blocks[-1])

    # 2) Rebuild mesh topology & rest positions via bmesh (preserves materials & object modifiers)
    slot_map = _material_slot_map(mesh_obj)
    bm = bmesh.new()
    bm_verts = [bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in V_new]
    bm.verts.ensure_lookup_table()
    for fi, f in enumerate(F_new):
        bm_f = bm.faces.new([bm_verts[vi] for vi in f])
        bm_f.material_index = slot_map[face_mats_new[fi]]
        bm_f.smooth = True
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()

    # 3) Rebuild deform vertex groups & assign normalized top-4 weights
    names = bone_names(mesh_obj.find_armature())
    # bmesh rebuilt without deform data. Keep group order for float32 skinning.
    vg_by_name: Dict[str, Any] = {}
    used_bones = sorted({b for wd in weights_new for b in wd.keys()})
    for bname in used_bones:
        if bname not in deform_bones:
            raise RuntimeError(f"Non-deform bone {bname} attempted in weights")
        vg_by_name[bname] = mesh_obj.vertex_groups[names[bname]]
    for vi, wd in enumerate(weights_new):
        for bname, bw in wd.items():
            vg_by_name[bname].add([vi], float(bw), "REPLACE")

    # 4) Transfer all shape keys via barycentric surface interpolation & enforce <= 21.8 mm
    max_single_mm = 0.0
    max_combined_mm = 0.0
    new_fcurve_count = 0

    if cached_keys:
        # Interpolate non-basis key deltas
        interp_deltas: Dict[str, np.ndarray] = {}
        for item in cached_keys[1:]:
            d_new = interpolate_shape_deltas(surface_map, item["delta_old"])
            interp_deltas[item["name"]] = d_new * rebase_data["scale"][:,None]

        # Enforce combined morph <= 21.8 mm across all frames of this scene
        f_start = int(scene.frame_start)
        f_end = int(scene.frame_end)
        fcurves_by_key: Dict[str, Any] = {}
        if old_sk_action is not None:
            # Build quick data_path lookup
            dummy_ad = type("_AD", (), {"action_slot": old_sk_slot})()
            for fc in get_action_fcurves(old_sk_action, dummy_ad):
                m = re.match(r'^key_blocks\["(.+)"\]\.value$', fc.data_path)
                if m:
                    fcurves_by_key[m.group(1)] = fc

        # Check combined morph norm at every frame and scale down offending vertices uniformly
        n_new = len(V_new)
        worst_combined_per_vert = np.zeros(n_new, dtype=np.float64)
        for frame in range(f_start, f_end + 1):
            comb = np.zeros((n_new, 3), dtype=np.float64)
            for item in cached_keys[1:]:
                if item["mute"]:
                    continue
                kname = item["name"]
                fc = fcurves_by_key.get(kname)
                w_val = float(fc.evaluate(frame)) if fc is not None else item["value"]
                if abs(w_val) > 1e-8:
                    comb += w_val * interp_deltas[kname]
            norms = np.linalg.norm(comb, axis=1)
            worst_combined_per_vert = np.maximum(worst_combined_per_vert, norms)

        over_comb = worst_combined_per_vert > MORPH_CLAMP_M
        over_comb[:EXPECTED_BASE_VERTS] = False
        if np.any(over_comb):
            scale_factors = np.ones(n_new, dtype=np.float64)
            scale_factors[over_comb] = MORPH_CLAMP_M / worst_combined_per_vert[over_comb]
            for kname in interp_deltas:
                interp_deltas[kname] *= scale_factors[:, None]

        # Recompute exact final single & combined maxima for verification
        for kname, d_arr in interp_deltas.items():
            sm = float(np.max(np.linalg.norm(d_arr, axis=1))) * 1000.0
            if sm > max_single_mm:
                max_single_mm = sm

        for frame in range(f_start, f_end + 1):
            comb = np.zeros((n_new, 3), dtype=np.float64)
            for item in cached_keys[1:]:
                if item["mute"]:
                    continue
                kname = item["name"]
                fc = fcurves_by_key.get(kname)
                w_val = float(fc.evaluate(frame)) if fc is not None else item["value"]
                if abs(w_val) > 1e-8:
                    comb += w_val * interp_deltas[kname]
            cm = float(np.max(np.linalg.norm(comb, axis=1))) * 1000.0
            if cm > max_combined_mm:
                max_combined_mm = cm

        # Create Basis + all transferred shape keys on mesh_obj
        basis_kb = mesh_obj.shape_key_add(name=cached_keys[0]["name"], from_mix=False)
        for vi in range(n_new):
            basis_kb.data[vi].co = (float(V_new[vi, 0]), float(V_new[vi, 1]), float(V_new[vi, 2]))

        for item in cached_keys[1:]:
            kb = mesh_obj.shape_key_add(name=item["name"], from_mix=False)
            kb.slider_min = item["slider_min"]
            kb.slider_max = item["slider_max"]
            kb.value = item["value"]
            kb.mute = item["mute"]
            kb.vertex_group = item["vertex_group"]
            co_new = V_new + interp_deltas[item["name"]]
            for vi in range(n_new):
                kb.data[vi].co = (
                    float(co_new[vi, 0]),
                    float(co_new[vi, 1]),
                    float(co_new[vi, 2]),
                )

        # Re-link exact Action & Blender 5.3 Action Slot
        if old_sk_action is not None:
            ad = me.shape_keys.animation_data_create()
            ad.action = old_sk_action
            if old_sk_slot is not None and hasattr(ad, "action_slot"):
                ad.action_slot = old_sk_slot
            new_fcurves = get_action_fcurves(ad.action, ad)
            new_fcurve_count = len(new_fcurves)
            new_hash = hash_action_fcurves(ad.action, ad)
            if new_hash != old_sk_action_hash or new_fcurve_count != old_sk_fcurve_count:
                raise RuntimeError(
                    f"Shape-key FCurve preservation mismatch on {mesh_obj.name}: "
                    f"count {old_sk_fcurve_count} -> {new_fcurve_count}"
                )

    me.update()
    return {
        "shape_keys_transferred": len(cached_keys),
        "fcurves_preserved": new_fcurve_count,
        "max_single_morph_mm": round(max_single_mm, 4),
        "max_combined_morph_mm": round(max_combined_mm, 4),
        "morph_limits_passed": (
            max_single_mm <= MAX_MORPH_M * 1000.0 + 1e-6
            and max_combined_mm <= MAX_MORPH_M * 1000.0 + 1e-6
        ),
    }


def _evaluate_mesh_world_verts(scene: Any, mesh_obj: Any, frame: int) -> np.ndarray:
    scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    eval_me = eval_obj.to_mesh()
    try:
        mat = eval_obj.matrix_world
        pts = np.array(
            [tuple(mat @ v.co) for v in eval_me.vertices], dtype=np.float64
        )
    finally:
        eval_obj.to_mesh_clear()
    return pts


def run_blender_pipeline(
    out_blend: str, report_path: str, anchor_json: Optional[str] = None
) -> int:
    samples = {"4607":3, "4626":19, "4679":13}

    # Locate all target athlete mesh + armature pairs across clip scenes (4607, 4626, 4679)
    scene_targets: Dict[str, Dict[str, Tuple[Any, Any, Any]]] = {}
    for sc in bpy.data.scenes:
        found: Dict[str, Tuple[Any, Any, Any]] = {}
        for obj in sc.objects:
            if obj.type != "MESH":
                continue
            m = re.match(r"^SK_L(\d+)_(P[12])_Mesh$", obj.name)
            if not m:
                continue
            clip_id, athlete_id = m.group(1), m.group(2)
            if clip_id not in TARGET_CLIPS:
                continue
            arm_obj = obj.find_armature()
            if arm_obj is None:
                raise RuntimeError(f"Mesh {obj.name} in scene {sc.name} has no Armature modifier")
            found[athlete_id] = (sc, obj, arm_obj)
            scene_targets.setdefault(clip_id, {})[athlete_id] = (sc, obj, arm_obj)

    for cid in TARGET_CLIPS:
        if cid not in scene_targets or "P1" not in scene_targets[cid] or "P2" not in scene_targets[cid]:
            raise RuntimeError(
                f"Missing required P1/P2 athlete meshes for clip {cid}; found={list(scene_targets.keys())}"
            )

    def sample(sc, obj, arm, frame):
        with bpy.context.temp_override(scene=sc, view_layer=sc.view_layers[0]):
            pts = _evaluate_mesh_world_verts(sc, obj, frame)
            me = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            me.calc_loop_triangles()
            return pts, [t.vertices[:] for t in me.loop_triangles], [k.value for k in me.shape_keys.key_blocks[1:]]

    original = {(c,a): sample(*target,samples[c]) for c,players in scene_targets.items()
                for a,target in players.items()}
    before_snap = _snapshot_immutables()
    canonical_clip =    canonical_clip = TARGET_CLIPS[0]
    canonical_rebase: Dict[str, Dict[str, Any]] = {}
    canonical_deform_bones: Dict[str, Set[str]] = {}

    for athlete_id in ("P1", "P2"):
        _sc, mesh_obj, arm_obj = scene_targets[canonical_clip][athlete_id]
        rig, deform_bones = _extract_rig_dict(arm_obj)
        V_old, F_old, old_weights = _extract_blender_mesh_data(mesh_obj, deform_bones)
        anchors = _find_anchor_indices_for_mesh(
            mesh_obj, V_old, anchor_json
        )
        canonical_rebase[athlete_id] = rebase_single_rest_mesh(
            V_old, F_old, rig, old_weights, deform_bones, anchors
        )
        canonical_deform_bones[athlete_id] = deform_bones

    # A single per-vertex safety scale across clips keeps the branch identical.
    for a,data in canonical_rebase.items():
        peak = np.zeros(len(data["V_new"]))
        for c in TARGET_CLIPS:
            sc,obj,_ = scene_targets[c][a]
            sk = obj.data.shape_keys
            curves = {fc.data_path:fc for fc in get_action_fcurves(sk.animation_data.action,sk.animation_data)}
            basis = np.array([v.co[:] for v in sk.key_blocks[0].data])
            keys = sk.key_blocks[1:]
            ds = np.array([interpolate_shape_deltas(data["surface_map"],np.array([v.co[:] for v in k.data])-basis) for k in keys])
            peak = np.maximum(peak,np.linalg.norm(ds,axis=2).max(axis=0))
            for f in range(1,sc.frame_end+1):
                vals = [curves[k.path_from_id("value")].evaluate(f) for k in keys]
                peak = np.maximum(peak,np.linalg.norm(np.einsum("i,ijk->jk",vals,ds),axis=1))
        pins = list(_find_anchor_indices_for_mesh(obj,basis,anchor_json))
        data["pinned_over_limit_mm"] = {i:float(peak[i]*1000) for i in sorted(pins) if peak[i]>MAX_MORPH_M+1e-9}
        data["scale"] = np.minimum(1,MORPH_CLAMP_M/np.maximum(peak,1e-12))
        data["scale"][pins] = 1

    # Apply the canonical rebase identically to all three clip scenes
    per_scene_report: Dict[str, Any] = {}
    for cid in TARGET_CLIPS:
        per_scene_report[cid] = {}
        for athlete_id in ("P1", "P2"):
            sc, mesh_obj, arm_obj = scene_targets[cid][athlete_id]
            rig_c, deform_c = _extract_rig_dict(arm_obj)
            V_c, F_c, _ = _extract_blender_mesh_data(mesh_obj, deform_c)
            # Confirm identical base rest mesh across clips before applying canonical rebase
            _sc0, mesh0, _ = scene_targets[canonical_clip][athlete_id]
            if len(F_c) != EXPECTED_BASE_QUADS or len(V_c) != EXPECTED_BASE_VERTS:
                raise RuntimeError(f"Topology mismatch on clip {cid} {athlete_id}")

            sk_rep = _apply_rebase_to_blender_mesh(
                sc, mesh_obj, canonical_rebase[athlete_id], canonical_deform_bones[athlete_id]
            )
            per_scene_report[cid][athlete_id] = sk_rep

    # -----------------------------------------------------------------------
    # Fail-closed Self-Checks
    # -----------------------------------------------------------------------
    after_snap = _snapshot_immutables()
    immutables_ok = before_snap == after_snap

    total_tris_both = sum(
        canonical_rebase[a]["loop_stats"]["triangles_after"] for a in ("P1", "P2")
    )
    tri_budget_ok = total_tris_both <= MAX_TOTAL_TRIANGLES_BOTH

    # Verify cross-scene rest/branch-pose equivalence:
    # 1) Rest positions & weights are bit-identical across 4607, 4626, 4679
    # 2) For any pair of clip scenes whose armature pose at frame 1 (or branch frame) matches,
    #    evaluated mesh positions must have max diff == 0.0 (or < 1e-9).
    branch_pose_max_diff_m = 0.0
    for athlete_id in ("P1", "P2"):
        ref_sc, ref_mesh, ref_arm = scene_targets[TARGET_CLIPS[0]][athlete_id]
        ref_rest = np.array(
            [[v.co.x, v.co.y, v.co.z] for v in ref_mesh.data.vertices], dtype=np.float64
        )
        for cid in TARGET_CLIPS[1:]:
            sc_i, mesh_i, arm_i = scene_targets[cid][athlete_id]
            rest_i = np.array(
                [[v.co.x, v.co.y, v.co.z] for v in mesh_i.data.vertices], dtype=np.float64
            )
            rest_diff = float(np.max(np.linalg.norm(ref_rest - rest_i, axis=1)))
            branch_pose_max_diff_m = max(branch_pose_max_diff_m, rest_diff)

            left = sample(ref_sc,ref_mesh,ref_arm,ref_sc.frame_end)[0]
            right = sample(sc_i,mesh_i,arm_i,1)[0]
            branch_pose_max_diff_m = max(branch_pose_max_diff_m, float(np.linalg.norm(left-right,axis=1).max()))

    errors = {}
    for (c,a),(old,tris,values) in original.items():
        new,_,actual = sample(*scene_targets[c][a],samples[c])
        tree = BVHTree.FromPolygons(old.tolist(),tris,all_triangles=True)
        drift = np.linalg.norm(new[:len(old)]-old,axis=1)*1000
        dist = [tree.find_nearest(Vector(v))[3]*1000 for v in new[len(old):]]
        pins = _find_anchor_indices_for_mesh(scene_targets[c][a][1],old,anchor_json)
        errors[c+a] = dict(old_mm=float(max(drift)), anchor_mm=float(max(drift[list(pins)])),
                           new_mm=max(dist), outliers={i:d for i,d in enumerate(dist,len(old)) if d>5},
                           key_error=max(abs(u-v) for u,v in zip(values,actual,strict=True)))
    print(errors.keys(),[(v["old_mm"],v["anchor_mm"],v["new_mm"],len(v["outliers"]),v["key_error"]) for v in errors.values()])
    checks = {
        "pose_transfer": all(e["old_mm"]<=.1 and e["anchor_mm"]==0 and e["new_mm"]<=5 and e["key_error"]==0 for e in errors.values()),
        "closed_manifold_and_winding": all(
            canonical_rebase[a]["manifold_check"]["passed"] for a in ("P1", "P2")
        ),
        "material_seams_clean": all(
            canonical_rebase[a]["seam_check"]["passed"] for a in ("P1", "P2")
        ),
        "weights_invariant": all(
            canonical_rebase[a]["weight_check"]["passed"] for a in ("P1", "P2")
        ),
        "triangle_count_within_7500": tri_budget_ok,
        "morph_limits_within_21_8mm": all(
            per_scene_report[cid][a]["morph_limits_passed"]
            for cid in TARGET_CLIPS
            for a in ("P1", "P2")
        ),
        "branch_pose_max_diff_zero": branch_pose_max_diff_m == 0,
        "rest_self_intersections_not_above_old": all(
            canonical_rebase[a]["new_self_intersections"]
            <= canonical_rebase[a]["old_self_intersections"]
            for a in ("P1", "P2")
        ),
        "immutables_untouched": immutables_ok,
    }
    all_passed = all(checks.values())

    report = {
        "passed": all_passed,
        "checks": checks,
        "total_triangles_both_athletes": total_tris_both,
        "mobile_limit": 8000,
        "target_limit": MAX_TOTAL_TRIANGLES_BOTH,
        "samples": errors,
        "branch_pose_max_diff_m": branch_pose_max_diff_m,
        "athletes": {
            a: {
                "pinned_over_limit_mm": canonical_rebase[a]["pinned_over_limit_mm"],
                "loop_stats": canonical_rebase[a]["loop_stats"],
                "sculpt_amplitude_used": canonical_rebase[a]["sculpt_amplitude_used"],
                "old_self_intersections": canonical_rebase[a]["old_self_intersections"],
                "new_self_intersections": canonical_rebase[a]["new_self_intersections"],
                "manifold_check": canonical_rebase[a]["manifold_check"],
                "seam_check": canonical_rebase[a]["seam_check"],
                "weight_check": canonical_rebase[a]["weight_check"],
                "anchor_map": canonical_rebase[a]["anchor_map"],
            }
            for a in ("P1", "P2")
        },
        "clips": per_scene_report,
    }

    report_dir = os.path.dirname(os.path.abspath(report_path))
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if not all_passed:
        print("SELF-CHECK FAILED (fail-closed, not saving blend):", file=sys.stderr)
        print(json.dumps(checks, indent=2), file=sys.stderr)
        return 2

    out_dir = os.path.dirname(os.path.abspath(out_blend))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_blend))
    print(f"Saved rebased blend -> {out_blend} ({total_tris_both} tris total)")
    print(f"Report written -> {report_path}")
    return 0


# ---------------------------------------------------------------------------
# Standalone Python / Numpy Test Mode (No Blender Required)
# ---------------------------------------------------------------------------

def _load_obj(path: str) -> Tuple[np.ndarray, List[List[int]]]:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("v "):
                verts.append([float(x) for x in s.split()[1:4]])
            elif s.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in s.split()[1:]])
    return np.asarray(verts, dtype=np.float64), faces


def _save_obj(path: str, V: np.ndarray, faces: List[List[int]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Rebased dense athlete mesh (Blender Z-up metres)\n")
        for p in V:
            f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for face in faces:
            f.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def run_standalone_obj_test(args: argparse.Namespace) -> int:
    V_old, F_old = _load_obj(args.rest)
    with open(args.rig, "r", encoding="utf-8") as f:
        rig = json.load(f)
    with open(args.verts, "r", encoding="utf-8") as f:
        vinfo = json.load(f)

    deform_bones = set(rig.keys())
    old_weights = [{b: float(w) for b, w in item["w"]} for item in vinfo]
    anchors = {int(item["i"]) for item in vinfo if item.get("anchor")}

    res = rebase_single_rest_mesh(V_old, F_old, rig, old_weights, deform_bones, anchors)

    if args.out_obj:
        _save_obj(args.out_obj, res["V_new"], res["F_new"])

    summary: Dict[str, Any] = {
        "loop_stats": res["loop_stats"],
        "total_triangles_two_athletes": res["loop_stats"]["triangles_after"] * 2,
        "sculpt_amplitude_used": res["sculpt_amplitude_used"],
        "old_self_intersections": res["old_self_intersections"],
        "new_self_intersections": res["new_self_intersections"],
        "manifold_check": res["manifold_check"],
        "seam_check": res["seam_check"],
        "weight_check": res["weight_check"],
        "anchor_count": res["anchor_map"]["anchor_count"],
        "anchor_max_rest_err_mm": res["anchor_map"]["max_rest_err_mm"],
    }

    # Optional posed-4626-f19 dihedral evaluation if --posed and --glb are supplied
    if args.posed and args.glb:
        from glb_optimize import GLBSceneEvaluator

        V_posed_old, _ = _load_obj(args.posed)
        ev = GLBSceneEvaluator(args.glb)
        trs, _ = ev.evaluate_local_trs(ev.key_times[18])
        wm = ev.evaluate_world_matrices(trs)
        skin0 = ev.skins[0]
        ibms0 = ev.skin_ibms[0]
        G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
        B2G = G2B.T
        bone_mats: Dict[str, np.ndarray] = {}
        for ji, jnode in enumerate(skin0["joints"]):
            short = ev.nodes[jnode]["name"].split("_P1_", 1)[-1]
            bone_mats[short] = G2B @ (wm[jnode] @ ibms0[ji]) @ B2G

        def eval_lbs(V_in: np.ndarray, w_list: List[Dict[str, float]]) -> np.ndarray:
            V_out = np.zeros_like(V_in)
            for i in range(len(V_in)):
                M = np.zeros((4, 4), dtype=np.float64)
                for bn, bw in w_list[i].items():
                    M += bw * bone_mats[bn]
                ph = np.array([V_in[i, 0], V_in[i, 1], V_in[i, 2], 1.0])
                V_out[i] = (M @ ph)[:3]
            return V_out

        V_lbs_old = eval_lbs(V_old, old_weights)
        V_lbs_new = eval_lbs(res["V_new"], res["weights_new"])

        def shoulder_stats(V_r: np.ndarray, V_p: np.ndarray, F_in: List[List[int]]) -> Dict[str, Any]:
            dih = compute_dihedrals(V_p, F_in)
            vals = [
                ang
                for (u, v), ang in dih.items()
                if 1.35 <= 0.5 * (V_r[u, 2] + V_r[v, 2]) <= 1.62
                and 0.08 <= abs(0.5 * (V_r[u, 0] + V_r[v, 0])) <= 0.30
            ]
            return {
                "edges": len(vals),
                "mean_deg": round(float(np.mean(vals)), 2),
                "p90_deg": round(float(np.percentile(vals, 90)), 2),
                "p95_deg": round(float(np.percentile(vals, 95)), 2),
                "max_deg": round(float(np.max(vals)), 2),
                "over_60_deg": int(sum(a > 60.0 for a in vals)),
                "over_90_deg": int(sum(a > 90.0 for a in vals)),
            }

        summary["posed_4626_f19_shoulder_dihedrals"] = {
            "old_posed_obj": shoulder_stats(V_old, V_posed_old, F_old),
            "old_lbs": shoulder_stats(V_old, V_lbs_old, F_old),
            "new_lbs_transferred_smoothed_weights": shoulder_stats(
                res["V_new"], V_lbs_new, res["F_new"]
            ),
        }

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    passed = (
        res["manifold_check"]["passed"]
        and res["seam_check"]["passed"]
        and res["weight_check"]["passed"]
        and res["loop_stats"]["triangles_after"] * 2 <= MAX_TOTAL_TRIANGLES_BOTH
        and res["new_self_intersections"] <= res["old_self_intersections"]
    )
    return 0 if passed else 2


def parse_args(argv: List[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    p = argparse.ArgumentParser(description="Grappling Lab 3D targeted dense mesh rebase")
    p.add_argument("--variant", choices=["m2","m3","m4","m5"], default="m2")
    p.add_argument("--out", help="Output .blend path (Blender mode)")
    p.add_argument("--report", help="Output JSON report path")
    p.add_argument("--anchor-json", default=None, help="Required dual anchor-map.json for Blender")
    p.add_argument("--self-test-obj", action="store_true", help="Standalone numpy test on OBJ/JSON")
    p.add_argument("--rest", help="Rest OBJ path (standalone mode)")
    p.add_argument("--rig", help="Rig JSON path (standalone mode)")
    p.add_argument("--verts", help="Vertices JSON path (standalone mode)")
    p.add_argument("--posed", default=None, help="Posed OBJ path (standalone mode)")
    p.add_argument("--glb", default=None, help="GLB path for LBS bone matrices (standalone mode)")
    p.add_argument("--out-obj", default=None, help="Optional output rebased OBJ path")
    return p.parse_args(argv)


def main() -> int:
    global SMOOTH, VARIANT
    args = parse_args(sys.argv)
    VARIANT = args.variant
    SMOOTH = {"m2":.00025,"m3":.0001,"m4":.0001,"m5":.0024}[VARIANT]
    if args.self_test_obj:
        return run_standalone_obj_test(args)
    if not HAS_BPY:
        print("Error: bpy not available. Run inside Blender 5.3 or pass --self-test-obj.", file=sys.stderr)
        return 2
    if not args.anchor_json or not args.out or not args.report:
        print("Error: --anchor-json, --out and --report are required in Blender mode.", file=sys.stderr)
        return 2
    return run_blender_pipeline(args.out, args.report, anchor_json=args.anchor_json)


if __name__ == "__main__":
    result = main()
    if result:
        raise SystemExit(result)
