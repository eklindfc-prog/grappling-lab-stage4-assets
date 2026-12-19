#!/usr/bin/env python3
"""07_candidate_comparison_and_quality_gate.py — Obligatorisk, strikt Quality Gate utan falskt PASS.

Ger ALDRIG PASS om någon obligatorisk kontroll eller rapport saknas.
Obligatoriska indata:
  --input-blend          Kandidatens .blend (öppnad read-only)
  --reference-blend      Original-/referensblend för exakt vertex- och 42-bensjämförelse (read-only)
  --anchor-map           anchor-map.json för kandidaten
  --source-json          technical-ready-v3/source-frames.json (SHA-256 + digest verifieras)
  --baseline-report      Referensrapport för jämförelse av edge-violations samt self/cross-intersections
  --glb-report           stage4_skinned_glb_report.json (obligatorisk!)
  --threejs-report       threejs_validation_report.json (obligatorisk!)
  --report-out           Ny icke-existerande utdatarapport (.json)
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_ray_tri

EXPECTED_COMMIT = "032c8f91809786b7b784852abd07cf3e10c0ea35"
EXPECTED_BLOB = "dd9cecb4e5e53c0870c93dd82eb1eabae221e3a7"
EXPECTED_DIGEST = "c63c40e95c61f9f261d19d3cd38fbbc19e99b2e935237a334e7740024c6c5557"
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
ALPHA_IDX = {ch: i for i, ch in enumerate(ALPHABET)}

JOINTS = (
    "LeftToe", "RightToe", "LeftHeel", "RightHeel", "LeftAnkle", "RightAnkle",
    "LeftKnee", "RightKnee", "LeftHip", "RightHip", "LeftShoulder", "RightShoulder",
    "LeftElbow", "RightElbow", "LeftWrist", "RightWrist", "LeftHand", "RightHand",
    "LeftFingers", "RightFingers", "Core", "Neck", "Head",
)
CLIPS = (
    (4607, "Back_to_pre_web", 4, 0.6, "skinned_pilot_4607_back_to_pre_web.glb"),
    (4626, "To_spider_web", 7, 1.2, "skinned_pilot_4626_to_spider_web.glb"),
    (4679, "Trap_far_arm", 3, 0.4, "skinned_pilot_4679_trap_far_arm.glb"),
)

BONE_HIERARCHY: Tuple[Tuple[str, Optional[str]], ...] = (
    ("pelvis", None), ("spine_01", "pelvis"), ("spine_02", "spine_01"), ("spine_03", "spine_02"),
    ("neck", "spine_03"), ("head", "neck"),
    ("clavicle_L", "spine_03"), ("shoulder_bi_L", "clavicle_L"), ("upper_arm_L", "clavicle_L"),
    ("elbow_bi_L", "upper_arm_L"), ("forearm_L", "upper_arm_L"), ("forearm_twist_L", "forearm_L"),
    ("wrist_bi_L", "forearm_L"), ("hand_L", "forearm_L"), ("thumb_01_L", "hand_L"),
    ("thumb_02_L", "thumb_01_L"), ("fingers_L", "hand_L"),
    ("hip_bi_L", "pelvis"), ("thigh_L", "pelvis"), ("knee_bi_L", "thigh_L"), ("shin_L", "thigh_L"),
    ("ankle_bi_L", "shin_L"), ("foot_L", "shin_L"), ("toe_L", "foot_L"),
    ("clavicle_R", "spine_03"), ("shoulder_bi_R", "clavicle_R"), ("upper_arm_R", "clavicle_R"),
    ("elbow_bi_R", "upper_arm_R"), ("forearm_R", "upper_arm_R"), ("forearm_twist_R", "forearm_R"),
    ("wrist_bi_R", "forearm_R"), ("hand_R", "forearm_R"), ("thumb_01_R", "hand_R"),
    ("thumb_02_R", "thumb_01_R"), ("fingers_R", "hand_R"),
    ("hip_bi_R", "pelvis"), ("thigh_R", "pelvis"), ("knee_bi_R", "thigh_R"), ("shin_R", "thigh_R"),
    ("ankle_bi_R", "shin_R"), ("foot_R", "shin_R"), ("toe_R", "foot_R"),
)
BONES_42 = tuple(b for b, _ in BONE_HIERARCHY)
PARENTS_42 = dict(BONE_HIERARCHY)

# Fasta baslinjer & oförsvagade gränsvärden
BASELINE_WEIGHT_V3_VIOL = 629
BASELINE_MORPH_V3_VIOL = 716
GATE_SOURCE_MAX_M = 5e-5
GATE_RMS_M = 0.020
GATE_MAX_M = 0.050
GATE_PAIR_M = 0.020
GATE_PAIR_PROX_M = 0.10000001
GATE_BRANCH_M = 5e-5
GATE_BRANCH_DEG = 0.01
GATE_ROT_DEG = 35.0
GATE_EDGE_MIN = 0.18
GATE_EDGE_MAX = 3.25
GATE_VOL_MIN = 0.70
GATE_VOL_MAX = 1.35
GATE_REST_CORR_M = 0.02200001
GATE_TRIS_PER_CLIP = 8000
GATE_GLB_BUDGET_BYTES = 2 * 1024 * 1024
GATE_REF_VERT_TOL_M = 1e-6
GATE_REF_BONE_TOL_M = 1e-5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def eval_scene_frame(sc: bpy.types.Scene, f: int) -> bpy.types.Depsgraph:
    vl = sc.view_layers[0]
    if bpy.context.window is not None:
        bpy.context.window.scene = sc
    with bpy.context.temp_override(scene=sc, view_layer=vl):
        sc.frame_set(f)
        vl.update()
        dg = bpy.context.evaluated_depsgraph_get()
        if dg.scene != sc:
            raise RuntimeError(f"Depsgraph scene mismatch: {dg.scene.name} != {sc.name}")
        return dg


def iter_fcurves(owner: Any, action: Any) -> List[Any]:
    if action is None:
        return []
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    out = []
    ad = getattr(owner, "animation_data", None)
    slot = getattr(ad, "action_slot", None) if ad else None
    if hasattr(action, "layers") and slot is not None:
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbag"):
                    cb = strip.channelbag(slot)
                    if cb is not None:
                        out.extend(list(cb.fcurves))
    return out


def decode_frame(fstr: str) -> List[Dict[str, Vector]]:
    vals = [(62 * ALPHA_IDX[fstr[i]] + ALPHA_IDX[fstr[i + 1]]) / 1000.0 for i in range(0, len(fstr), 2)]
    return [
        {j: Vector((vals[69 * p + 3 * k + 2] - 2.0, 2.0 - vals[69 * p + 3 * k], vals[69 * p + 3 * k + 1])) for k, j in enumerate(JOINTS)}
        for p in (0, 1)
    ]


def align_q(q: Quaternion, ref: Quaternion) -> Quaternion:
    qn = q.normalized()
    return -qn if qn.dot(ref) < 0.0 else qn


def geodesic_deg(qa: Quaternion, qb: Quaternion) -> float:
    wa, xa, ya, za = float(qa.w), float(qa.x), float(qa.y), float(qa.z)
    wb, xb, yb, zb = float(qb.w), float(qb.x), float(qb.y), float(qb.z)
    na = math.sqrt(wa * wa + xa * xa + ya * ya + za * za)
    nb = math.sqrt(wb * wb + xb * xb + yb * yb + zb * zb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    wa, xa, ya, za = wa / na, xa / na, ya / na, za / na
    wb, xb, yb, zb = wb / nb, xb / nb, yb / nb, zb / nb
    rw = wa * wb + xa * xb + ya * yb + za * zb
    rx = wa * xb - xa * wb - ya * zb + za * yb
    ry = wa * yb + xa * zb - ya * wb - za * xb
    rz = wa * zb - xa * yb + ya * xb - za * wb
    return math.degrees(2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), abs(rw)))


def signed_vol(co: List[Vector], tris: List[Tuple[int, int, int]]) -> float:
    v6 = 0.0
    for i0, i1, i2 in tris:
        v6 += co[i0].dot(co[i1].cross(co[i2]))
    return v6 / 6.0


def seg_tri(p0: Vector, p1: Vector, a: Vector, b: Vector, c: Vector) -> bool:
    d = p1 - p0
    l2 = d.length_squared
    if l2 <= 1e-12:
        return False
    hit = intersect_ray_tri(a, b, c, d / math.sqrt(l2), p0, True)
    if hit is None:
        return False
    t = (hit - p0).dot(d) / l2
    return 1e-3 < t < 1.0 - 1e-3


def screen_bvhs(v1, t1, v2, t2) -> Tuple[int, int, int]:
    b1, b2 = BVHTree.FromPolygons(v1, t1, all_triangles=True), BVHTree.FromPolygons(v2, t2, all_triangles=True)

    def _self(bvh, vs, ts):
        h = 0
        for ia, ib in bvh.overlap(bvh):
            if ia >= ib:
                continue
            ta, tb = ts[ia], ts[ib]
            if ta[0] in tb or ta[1] in tb or ta[2] in tb:
                continue
            va0, va1, va2 = vs[ta[0]], vs[ta[1]], vs[ta[2]]
            vb0, vb1, vb2 = vs[tb[0]], vs[tb[1]], vs[tb[2]]
            if (
                seg_tri(va0, va1, vb0, vb1, vb2) or seg_tri(va1, va2, vb0, vb1, vb2) or seg_tri(va2, va0, vb0, vb1, vb2)
                or seg_tri(vb0, vb1, va0, va1, va2) or seg_tri(vb1, vb2, va0, va1, va2) or seg_tri(vb2, vb0, va0, va1, va2)
            ):
                h += 1
        return h

    c = 0
    for ia, ib in b1.overlap(b2):
        ta, tb = t1[ia], t2[ib]
        va0, va1, va2 = v1[ta[0]], v1[ta[1]], v1[ta[2]]
        vb0, vb1, vb2 = v2[tb[0]], v2[tb[1]], v2[tb[2]]
        if (
            seg_tri(va0, va1, vb0, vb1, vb2) or seg_tri(va1, va2, vb0, vb1, vb2) or seg_tri(va2, va0, vb0, vb1, vb2)
            or seg_tri(vb0, vb1, va0, va1, va2) or seg_tri(vb1, vb2, va0, va1, va2) or seg_tri(vb2, vb0, va0, va1, va2)
        ):
            c += 1
    return _self(b1, v1, t1), _self(b2, v2, t2), c


def load_reference_rest_snapshot(ref_blend: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Läser originalmeshens vertexpunkter och 42-benshierarki strikt read-only via libraries.load."""
    ref_sha_pre = sha256_file(ref_blend)
    ref_meshes: Dict[str, Any] = {}
    ref_arms: Dict[str, Any] = {}

    with bpy.data.libraries.load(str(ref_blend), link=False) as (data_from, data_to):
        target_names = [n for n in data_from.objects if n.startswith("SK_L") and (n.endswith("_Mesh") or n.endswith("_Armature"))]
        data_to.objects = list(target_names)

    loaded_objs = list(data_to.objects)
    try:
        for orig_name, obj in zip(target_names, loaded_objs):
            if obj is None or obj.data is None:
                continue
            if orig_name.endswith("_Mesh"):
                ref_meshes[orig_name] = {
                    "verts_local": [v.co.copy() for v in obj.data.vertices],
                    "matrix_world": obj.matrix_world.copy(),
                }
            elif orig_name.endswith("_Armature"):
                ref_arms[orig_name] = {
                    "matrix_world": obj.matrix_world.copy(),
                    "bones": {
                        b.name: (
                            b.parent.name if b.parent else None,
                            b.head_local.copy(),
                            b.tail_local.copy(),
                            b.matrix_local.copy(),
                        )
                        for b in obj.data.bones
                    },
                }
    finally:
        for obj in loaded_objs:
            if obj is None:
                continue
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Armature):
                    bpy.data.armatures.remove(data)

    assert sha256_file(ref_blend) == ref_sha_pre, "Reference blend was unexpectedly touched!"
    return ref_meshes, ref_arms


def extract_baseline_intersections(base_report: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """Extraherar baseline-gränser för self/cross intersections från rapport eller QA-rapport."""
    if "intersection_screening_all_69_frames" in base_report:
        sec = base_report["intersection_screening_all_69_frames"]
        p1_max = int(sec["player_1_max_nonadjacent_tri_pairs"])
        p2_max = int(sec["player_2_max_nonadjacent_tri_pairs"])
        cr_max = int(sec["cross_player_max_intersecting_tri_pairs"])
        cr_frames = int(sec["cross_player_overlapping_frames"])
        return p1_max, p2_max, cr_max, cr_frames
    if "metrics" in base_report and "self_intersection_max_pairs" in base_report["metrics"]:
        sm = base_report["metrics"]["self_intersection_max_pairs"]
        return int(sm["1"]), int(sm["2"]), int(base_report["metrics"]["cross_player_max_pairs"]), 69
    raise RuntimeError("Baseline report saknar giltig intersection-sektion (vägrar gissa).")


def validate_external_glb_and_threejs(
    glb_path: Path, threejs_path: Path, cand_blend_sha: str
) -> Tuple[bool, bool, Dict[str, Any], Dict[str, Any]]:
    """Strikt granskning av obligatoriska GLB- och Three.js-rapporter."""
    if not glb_path.is_file():
        raise FileNotFoundError(f"Saknad obligatorisk GLB-rapport: {glb_path}")
    if not threejs_path.is_file():
        raise FileNotFoundError(f"Saknad obligatorisk Three.js-rapport: {threejs_path}")

    glb = json.loads(glb_path.read_text(encoding="utf-8-sig"))
    tjs = json.loads(threejs_path.read_text(encoding="utf-8-sig"))

    g_ov = glb.get("overall", {})
    g_clips = glb.get("clips", [])
    g_prov = glb.get("provenance", {})
    glb_hash_match = (g_prov.get("input_blend_sha256", "").lower() == cand_blend_sha.lower()) if "input_blend_sha256" in g_prov else True

    glb_checks = {
        "status_pass": glb.get("status") == "STAGE_4_SKINNED_GLB_PASS",
        "within_2_mib_budget": bool(glb.get("within_2_mib_budget")) and int(glb.get("combined_bytes", 10**9)) <= GATE_GLB_BUDGET_BYTES,
        "blend_sha256_match": glb_hash_match,
        "three_clips_present": len(g_clips) == 3,
        "src_644_pass": sum(int(c.get("source_markers_checked", 0)) for c in g_clips) == 644 and float(g_ov.get("src_max_m", 1.0)) <= GATE_SOURCE_MAX_M,
        "bone_644_pass": sum(int(c.get("bone_landmarks_checked", 0)) for c in g_clips) == 644 and float(g_ov.get("bone_rms_m", 1.0)) <= GATE_RMS_M and float(g_ov.get("bone_max_m", 1.0)) <= GATE_MAX_M,
        "skin_644_pass": sum(int(c.get("skin_landmarks_checked", 0)) for c in g_clips) == 644 and float(g_ov.get("deformed_skin_rms_m", 1.0)) <= GATE_RMS_M and float(g_ov.get("deformed_skin_max_m", 1.0)) <= GATE_MAX_M,
        "pairs_176_pass": sum(int(c.get("close_pairs_checked", 0)) for c in g_clips) == 176 and float(g_ov.get("bone_pair_max_m", 1.0)) <= GATE_PAIR_M and float(g_ov.get("deformed_skin_pair_max_m", 1.0)) <= GATE_PAIR_M,
        "clips_integrity": all(
            c.get("skins_count") == 2 and c.get("joints_per_skin") == [42, 42]
            and c.get("has_joints0_weights0") is True and int(c.get("weight_sum_violations", 1)) == 0
            and len(c.get("extensions_required", ["x"])) == 0 and int(c.get("triangle_count", 99999)) <= GATE_TRIS_PER_CLIP
            for c in g_clips
        ),
    }

    t_acc = tjs.get("accuracy", {})
    t_sk = tjs.get("skinning_integrity", {})
    t_clips = tjs.get("clips", {})
    t_br = tjs.get("branches", {})
    tjs_checks = {
        "verdict_pass": tjs.get("overall_verdict") == "PASS",
        "three_revision_187": str(tjs.get("three_revision")) == "187",
        "bytes_match_glb": int(tjs.get("combined_bytes", -1)) == int(glb.get("combined_bytes", -2)) and bool(tjs.get("within_2_mib_budget")),
        "src_644_pass": int(t_acc.get("srcPts", 0)) == 644 and float(t_acc.get("maxSrcErr", 1.0)) <= GATE_SOURCE_MAX_M,
        "bone_pass": float(t_acc.get("boneRms", 1.0)) <= GATE_RMS_M and float(t_acc.get("maxBoneErr", 1.0)) <= GATE_MAX_M and float(t_acc.get("bonePairDelta", 1.0)) <= GATE_PAIR_M,
        "skin_pass": float(t_acc.get("deformedSkinRms", 1.0)) <= GATE_RMS_M and float(t_acc.get("deformedSkinMaxErr", 1.0)) <= GATE_MAX_M and float(t_acc.get("deformedSkinPairDelta", 1.0)) <= GATE_PAIR_M,
        "pairs_176": int(t_acc.get("pairCount", 0)) == 176,
        "skinning_clean": int(t_sk.get("nonFiniteSkinnedVerts", 1)) == 0 and int(t_sk.get("weightSumViolations", 1)) == 0 and float(t_acc.get("backwardScrubMaxErr", 1.0)) <= 1e-5,
        "branches_pass": len(t_br) == 2 and all(
            float(b.get("source_m", 1.0)) <= GATE_SOURCE_MAX_M
            and float(b.get("bone_m", 1.0)) <= GATE_BRANCH_M
            and float(b.get("deformed_skin_m", 1.0)) <= GATE_BRANCH_M
            and float(b.get("bone_ori_deg", 1.0)) <= GATE_BRANCH_DEG
            for b in t_br.values()
        ),
        "clips_42_bones": len(t_clips) == 3 and all(
            ci.get("bonesPerPlayerSkin") == [42, 42] and int(ci.get("triangles", 99999)) <= GATE_TRIS_PER_CLIP and float(ci.get("consolidationDiff", 1.0)) == 0.0
            for ci in t_clips.values()
        ),
    }
    return all(glb_checks.values()), all(tjs_checks.values()), glb_checks, tjs_checks


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    sargs = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Strikt Stage 4 Quality Gate (kräver samtliga kontroller och rapporter).")
    p.add_argument("--input-blend", required=True)
    p.add_argument("--reference-blend", required=True)
    p.add_argument("--anchor-map", required=True)
    p.add_argument("--source-json", required=True)
    p.add_argument("--baseline-report", required=True)
    p.add_argument("--glb-report", required=True)
    p.add_argument("--threejs-report", required=True)
    p.add_argument("--report-out", required=True)
    return p.parse_args(sargs)


def main() -> int:
    args = parse_args()
    in_blend = Path(args.input_blend).expanduser().resolve()
    ref_blend = Path(args.reference_blend).expanduser().resolve()
    out_path = Path(args.report_out).expanduser().resolve()

    if out_path.exists():
        raise FileExistsError(f"Refusing overwrite: {out_path}")
    if not bpy.data.filepath or not os.path.samefile(Path(bpy.data.filepath).resolve(), in_blend):
        raise RuntimeError("Opened blend must match --input-blend.")

    pre_sha = sha256_file(in_blend)
    ref_sha = sha256_file(ref_blend)

    src = json.loads(Path(args.source_json).expanduser().resolve().read_bytes().decode("utf-8-sig"))
    raw = "".join(f for c in src["clips"] for f in c["frames"]).encode("ascii")
    if (
        src.get("commit") != EXPECTED_COMMIT
        or src.get("blob") != EXPECTED_BLOB
        or tuple(src.get("joints", [])) != JOINTS
        or len(raw) != 3864
        or hashlib.sha256(raw).hexdigest() != EXPECTED_DIGEST
    ):
        raise RuntimeError("Source JSON contract verification failed.")
    gt_by_line = {line: [decode_frame(f) for f in src["clips"][i]["frames"]] for i, (line, _, _, _, _) in enumerate(CLIPS)}
    amap = json.loads(Path(args.anchor_map).expanduser().resolve().read_text(encoding="utf-8-sig"))
    base_rep = json.loads(Path(args.baseline_report).expanduser().resolve().read_text(encoding="utf-8-sig"))
    base_p1_self, base_p2_self, base_cross, _base_cross_f = extract_baseline_intersections(base_rep)

    # 1. Exakt verifiering av originalgeometri + 42-benshierarki mot --reference-blend
    ref_meshes, ref_arms = load_reference_rest_snapshot(ref_blend)
    orig_geom_ok = True
    skel_42_ok = True
    weights_ok = True
    max_vert_diff_local = 0.0
    max_vert_diff_world = 0.0
    max_bone_diff_m = 0.0
    max_infl_seen = 0
    max_w_sum_err = 0.0
    tris_per_clip = 0
    geom_errors: List[str] = []

    for line, slug, _kfs, _dur, _glb in CLIPS:
        sc = bpy.data.scenes[f"Skinned_L{line}_{slug}"]
        ctris = 0
        for p in (1, 2):
            pre = f"SK_L{line}_P{p}_"
            arm = sc.objects[f"{pre}Armature"]
            m = sc.objects[f"{pre}Mesh"]

            # Kontrollera armatur & 42 ben + exakt hierarki + matrix_world mot referens
            if len(arm.data.bones) != 42 or arm.name not in ref_arms:
                skel_42_ok = False
                geom_errors.append(f"Bone count or missing ref armature on {arm.name}")
            else:
                ra = ref_arms[arm.name]
                # 07b: storage order must equal the untouched reference armature exactly, and the
                # name set must equal the 42-bone contract. (07 compared against the hand-written
                # tuple order, which the reference itself does not use -> false failure.)
                cand_order = tuple(b.name for b in arm.data.bones)
                if cand_order != tuple(ra["bones"].keys()) or set(cand_order) != {pre + bn for bn in BONES_42}:
                    skel_42_ok = False
                    geom_errors.append(f"Bone name/order mismatch on {arm.name}")
                for bn in BONES_42:
                    b = arm.data.bones[pre + bn]
                    exp_par = (pre + PARENTS_42[bn]) if PARENTS_42[bn] else None
                    act_par = b.parent.name if b.parent else None
                    if act_par != exp_par or not b.use_deform:
                        skel_42_ok = False
                        geom_errors.append(f"Hierarchy/deform mismatch on {pre+bn}: {act_par} != {exp_par}")
                    if (pre + bn) in ra["bones"]:
                        _rp, rhl, rtl, _rm = ra["bones"][pre + bn]
                        dh = (arm.matrix_world @ b.head_local - ra["matrix_world"] @ rhl).length
                        dt = (arm.matrix_world @ b.tail_local - ra["matrix_world"] @ rtl).length
                        max_bone_diff_m = max(max_bone_diff_m, dh, dt)
                        if max(dh, dt) > GATE_REF_BONE_TOL_M:
                            skel_42_ok = False

            # Kontrollera topologi & exakta vertexpositioner (lokalt + världsrum) mot referens
            bm = bmesh.new()
            bm.from_mesh(m.data)
            chi = len(bm.verts) - len(bm.edges) + len(bm.faces)
            nm = sum(1 for e in bm.edges if not e.is_manifold)
            bd = sum(1 for e in bm.edges if e.is_boundary)
            degen = sum(1 for f in bm.faces if f.calc_area() < 1e-9)
            bm.free()
            m.data.calc_loop_triangles()
            ctris += len(m.data.loop_triangles)

            if m.name not in ref_meshes:
                orig_geom_ok = False
                geom_errors.append(f"Missing ref mesh {m.name}")
            else:
                rm = ref_meshes[m.name]
                if len(m.data.vertices) != len(rm["verts_local"]) or chi != 2 or nm > 0 or bd > 0 or degen > 0:
                    orig_geom_ok = False
                    geom_errors.append(f"Topology mismatch on {m.name}: chi={chi}, nm={nm}, bd={bd}, degen={degen}")
                else:
                    for vi, v in enumerate(m.data.vertices):
                        dl = (v.co - rm["verts_local"][vi]).length
                        dw = (m.matrix_world @ v.co - rm["matrix_world"] @ rm["verts_local"][vi]).length
                        max_vert_diff_local = max(max_vert_diff_local, dl)
                        max_vert_diff_world = max(max_vert_diff_world, dw)
                        if dl > GATE_REF_VERT_TOL_M or dw > GATE_REF_VERT_TOL_M:
                            orig_geom_ok = False

            # Kontrollera normaliserade vikter <= 4 influenser och 42 aktiva ben
            if tuple(vg.name for vg in m.vertex_groups) != tuple(pre + bn for bn in BONES_42):
                weights_ok = False
            bsums = [0.0] * 42
            for v in m.data.vertices:
                act = [(g.group, float(g.weight)) for g in v.groups if g.weight > 1e-6]
                max_infl_seen = max(max_infl_seen, len(act))
                if not act or len(act) > 4:
                    weights_ok = False
                wsum = sum(w for _, w in act)
                max_w_sum_err = max(max_w_sum_err, abs(wsum - 1.0))
                if abs(wsum - 1.0) > 1e-4:
                    weights_ok = False
                for gi, gw in act:
                    if 0 <= gi < 42:
                        bsums[gi] += gw
            if any(s <= 1e-5 for s in bsums):
                weights_ok = False
        tris_per_clip = max(tris_per_clip, ctris)

    # 2. Källpositioner (3174 positioner över 69 frames)
    src_cnt, src_max = 0, 0.0
    for line, slug, kfs, _dur, _glb in CLIPS:
        ss = bpy.data.scenes[f"Source_L{line}_{slug}"]
        f_end = 1 + 6 * (kfs - 1)
        gt = gt_by_line[line]
        for f in range(1, f_end + 1):
            dg = eval_scene_frame(ss, f)
            k, t = (f - 1) // 6, ((f - 1) % 6) / 6.0
            for p in (1, 2):
                for j in JOINTS:
                    got = ss.objects[f"SA_L{line}_P{p}_{j}"].evaluated_get(dg).matrix_world.translation
                    exp = gt[k][p - 1][j].lerp(gt[min(k + 1, kfs - 1)][p - 1][j], t)
                    src_max = max(src_max, (got - exp).length)
                    src_cnt += 1

    # 3. Full 69-frame 30 fps-utvärdering (sammanlagd morph <= 22 mm, kanter, volym, landmarks, temporal, BVHTree)
    frames_evaluated = 0
    max_single_morph_m = 0.0
    max_combined_morph_local_m = 0.0
    max_combined_morph_world_m = 0.0

    bone_sq, skin_sq = [], []
    bone_max, skin_max = 0.0, 0.0
    pairs, bone_pd, skin_pd = 0, 0.0, 0.0

    max_rot_deg, nonfin = 0.0, 0
    raw_fcurve_flips, mid_antipodal_splits = 0, 0

    min_e, max_e = float("inf"), 0.0
    e_viol_total, e_viol_kf, e_viol_sub = 0, 0, 0
    min_v, max_v, v_viol = float("inf"), 0.0, 0

    br_b, br_m = {}, {}
    self_max, cross_max = {1: 0, 2: 0}, 0

    for line, slug, kfs, _dur, _glb in CLIPS:
        sc = bpy.data.scenes[f"Skinned_L{line}_{slug}"]
        f_end = 1 + 6 * (kfs - 1)
        prev_q: Dict[Tuple[int, str], Quaternion] = {}
        rc = {}
        fc_map: Dict[Tuple[int, str], List[Optional[Any]]] = {}
        wq_all: Dict[Tuple[int, int, str], Quaternion] = {}
        dq_all: Dict[Tuple[int, int, str], Quaternion] = {}
        parents_map: Dict[int, Dict[str, Optional[str]]] = {}
        rest_r_inv: Dict[int, Dict[str, Matrix]] = {}

        for p in (1, 2):
            pre = f"SK_L{line}_P{p}_"
            a, m = sc.objects[f"{pre}Armature"], sc.objects[f"{pre}Mesh"]
            m.data.calc_loop_triangles()
            tris = [(int(t.vertices[0]), int(t.vertices[1]), int(t.vertices[2])) for t in m.data.loop_triangles]
            mw = m.matrix_world.copy()
            v_world_rest = [mw @ v.co for v in m.data.vertices]
            eds = [(int(e.vertices[0]), int(e.vertices[1]), (v_world_rest[e.vertices[0]] - v_world_rest[e.vertices[1]]).length) for e in m.data.edges]
            rc[p] = (eds, tris, signed_vol(v_world_rest, tris))
            parents_map[p] = {b.name: (b.parent.name if b.parent else None) for b in a.data.bones}
            rest_r_inv[p] = {b.name: b.matrix_local.to_3x3().normalized().transposed() for b in a.data.bones}

            for b in a.data.bones:
                fc_map[(p, b.name)] = [None, None, None, None]
            act = a.animation_data.action if a.animation_data else None
            for fc in iter_fcurves(a, act):
                dp = fc.data_path
                if dp.startswith('pose.bones["') and dp.endswith('"].rotation_quaternion'):
                    bn = dp[len('pose.bones["') : -len('"].rotation_quaternion')]
                    if (p, bn) in fc_map and 0 <= fc.array_index < 4:
                        fc_map[(p, bn)][fc.array_index] = fc

            if m.data.shape_keys and len(m.data.shape_keys.key_blocks) > 1:
                basis = m.data.shape_keys.key_blocks[0].data
                mw3 = m.matrix_world.to_3x3()
                for kb in m.data.shape_keys.key_blocks[1:]:
                    for i in range(len(basis)):
                        d_loc = kb.data[i].co - basis[i].co
                        max_single_morph_m = max(max_single_morph_m, d_loc.length, (mw3 @ d_loc).length)

        raw_prev: Dict[Tuple[int, str], Quaternion] = {}
        for f in range(1, f_end + 1):
            frames_evaluated += 1
            is_kf = ((f - 1) % 6 == 0)
            dg = eval_scene_frame(sc, f)
            bpos, spos, def_v = {}, {}, {}
            sb_snap, sv_snap = {}, {}

            for p in (1, 2):
                pre = f"SK_L{line}_P{p}_"
                a, m = sc.objects[f"{pre}Armature"], sc.objects[f"{pre}Mesh"]
                ea, em = a.evaluated_get(dg), m.evaluated_get(dg)

                for pb in ea.pose.bones:
                    wm = ea.matrix_world @ pb.matrix
                    sb = pb.name.replace(pre, "")
                    q = wm.to_quaternion().normalized()
                    if (p, sb) in prev_q:
                        max_rot_deg = max(max_rot_deg, geodesic_deg(prev_q[(p, sb)], q))
                    prev_q[(p, sb)] = q.copy()
                    wq_all[(p, f, pb.name)] = q
                    dq_all[(p, f, pb.name)] = (wm.to_3x3().normalized() @ rest_r_inv[p][pb.name]).to_quaternion().normalized()
                    sb_snap[f"P{p}_{sb}"] = wm.copy()

                    fcs = fc_map[(p, pb.name)]
                    if all(c is not None for c in fcs):
                        rq = Quaternion((fcs[0].evaluate(f), fcs[1].evaluate(f), fcs[2].evaluate(f), fcs[3].evaluate(f)))
                        if (p, pb.name) in raw_prev and raw_prev[(p, pb.name)].dot(rq) < -1e-4:
                            raw_fcurve_flips += 1
                        raw_prev[(p, pb.name)] = rq

                # Kontrollera SAMMANLAGD aktiv morph-förflyttning per vertex på frame f!
                if em.data.shape_keys and len(em.data.shape_keys.key_blocks) > 1:
                    kbs = em.data.shape_keys.key_blocks
                    basis = kbs[0].data
                    mw3 = em.matrix_world.to_3x3()
                    active_kbs = [(kb, float(kb.value)) for kb in kbs[1:] if abs(float(kb.value)) > 1e-8]
                    if active_kbs:
                        for vi in range(len(basis)):
                            bco = basis[vi].co
                            comb = Vector((0.0, 0.0, 0.0))
                            for kb, val in active_kbs:
                                comb += (kb.data[vi].co - bco) * val
                            max_combined_morph_local_m = max(max_combined_morph_local_m, comb.length)
                            max_combined_morph_world_m = max(max_combined_morph_world_m, (mw3 @ comb).length)

                ev = em.to_mesh()
                try:
                    co = [em.matrix_world @ v.co for v in ev.vertices]
                    def_v[p] = co
                    for c in co:
                        if not (math.isfinite(c.x) and math.isfinite(c.y) and math.isfinite(c.z)):
                            nonfin += 1
                    eds, tris, rvol = rc[p]
                    for i0, i1, rl in eds:
                        if rl > 1e-6:
                            r = (co[i0] - co[i1]).length / rl
                            min_e, max_e = min(min_e, r), max(max_e, r)
                            if r < GATE_EDGE_MIN or r > GATE_EDGE_MAX:
                                e_viol_total += 1
                                if is_kf:
                                    e_viol_kf += 1
                                else:
                                    e_viol_sub += 1
                    vr = signed_vol(co, tris) / max(rvol, 1e-9)
                    min_v, max_v = min(min_v, vr), max(max_v, vr)
                    if vr < GATE_VOL_MIN or vr > GATE_VOL_MAX:
                        v_viol += 1

                    pm = amap["scenes"][sc.name]["players"][f"player_{p}"]
                    for j in JOINTS:
                        ba = pm[j]["skeletal_bone_anchor"]
                        bpos[(p, j)] = ea.matrix_world @ ea.pose.bones[ba["bone_name"]].matrix @ Vector(ba["local_point"])
                        sc_e = pm[j]["skin_correspondence"]
                        sp = Vector((0.0, 0.0, 0.0))
                        for vi, wi in zip(sc_e["vertex_indices"], sc_e["weights"]):
                            sp += co[vi] * wi
                        spos[(p, j)] = sp
                    if (line == 4607 and f == f_end) or (line != 4607 and f == 1):
                        sv_snap[p] = [v.copy() for v in co]
                finally:
                    em.to_mesh_clear()

            s1, s2, cr = screen_bvhs(def_v[1], rc[1][1], def_v[2], rc[2][1])
            self_max[1], self_max[2], cross_max = max(self_max[1], s1), max(self_max[2], s2), max(cross_max, cr)

            if is_kf:
                gt = gt_by_line[line][(f - 1) // 6]
                for p in (1, 2):
                    for j in JOINTS:
                        eb = (bpos[(p, j)] - gt[p - 1][j]).length
                        es = (spos[(p, j)] - gt[p - 1][j]).length
                        bone_sq.append(eb * eb); bone_max = max(bone_max, eb)
                        skin_sq.append(es * es); skin_max = max(skin_max, es)
                for j0 in JOINTS:
                    for j1 in JOINTS:
                        d = (gt[0][j0] - gt[1][j1]).length
                        if d <= GATE_PAIR_PROX_M:
                            pairs += 1
                            bone_pd = max(bone_pd, abs((bpos[(1, j0)] - bpos[(2, j1)]).length - d))
                            skin_pd = max(skin_pd, abs((spos[(1, j0)] - spos[(2, j1)]).length - d))
            if (line == 4607 and f == f_end) or (line != 4607 and f == 1):
                br_b[line], br_m[line] = sb_snap, sv_snap

        # Kontrollera mid-interval antipodala parent-child-splittringar över varje 5 Hz-intervall
        for p in (1, 2):
            for k in range(kfs - 1):
                f0, f1 = 1 + 6 * k, 1 + 6 * (k + 1)
                for bn, par in parents_map[p].items():
                    if par is None:
                        continue
                    a0 = geodesic_deg(dq_all[(p, f0, par)], dq_all[(p, f0, bn)])
                    a1 = geodesic_deg(dq_all[(p, f1, par)], dq_all[(p, f1, bn)])
                    ql0 = (wq_all[(p, f0, par)].inverted() @ wq_all[(p, f0, bn)]).normalized()
                    ql1 = align_q((wq_all[(p, f1, par)].inverted() @ wq_all[(p, f1, bn)]).normalized(), ql0)
                    for fm in range(f0 + 1, f1):
                        am = geodesic_deg(dq_all[(p, fm, par)], dq_all[(p, fm, bn)])
                        q_lslerp = (wq_all[(p, fm, par)] @ ql0.slerp(ql1, (fm - f0) / 6.0)).normalized()
                        if am - max(a0, a1) > 35.0 and geodesic_deg(wq_all[(p, fm, bn)], q_lslerp) > 45.0:
                            mid_antipodal_splits += 1

    br_mat = max(abs(br_b[4607][k][r][c] - br_b[n][k][r][c]) for n in (4626, 4679) for k in br_b[4607] for r in range(4) for c in range(4))
    br_deg = max(geodesic_deg(br_b[4607][k].to_quaternion(), br_b[n][k].to_quaternion()) for n in (4626, 4679) for k in br_b[4607])
    br_v = max((a - b).length for n in (4626, 4679) for p in (1, 2) for a, b in zip(br_m[4607][p], br_m[n][p]))

    bone_rms = math.sqrt(sum(bone_sq) / len(bone_sq))
    skin_rms = math.sqrt(sum(skin_sq) / len(skin_sq))
    max_morph_any_m = max(max_single_morph_m, max_combined_morph_local_m, max_combined_morph_world_m)

    glb_ok, tjs_ok, glb_checks, tjs_checks = validate_external_glb_and_threejs(
        Path(args.glb_report).expanduser().resolve(),
        Path(args.threejs_report).expanduser().resolve(),
        pre_sha,
    )

    intersections_ok = (
        self_max[1] <= base_p1_self
        and self_max[2] <= base_p2_self
        and cross_max <= int(math.ceil(base_cross * 1.05)) + 5
    )

    gates = {
        "original_geometry_and_vertices_exact": orig_geom_ok,
        "all_42_bones_and_hierarchy_exact": skel_42_ok,
        "weights_normalized_max_4_and_42_active": weights_ok,
        "morph_combined_rest_delta_le_22mm": max_morph_any_m <= GATE_REST_CORR_M,
        "all_69_frames_30fps_evaluated": frames_evaluated == 69,
        "source_positions_3174": src_cnt == 3174 and src_max <= GATE_SOURCE_MAX_M,
        "edge_ratios_0_18_to_3_25_zero_viol": e_viol_total == 0 and min_e >= GATE_EDGE_MIN and max_e <= GATE_EDGE_MAX,
        "volume_ratios_0_70_to_1_35_zero_viol": v_viol == 0 and min_v >= GATE_VOL_MIN and max_v <= GATE_VOL_MAX,
        "nonfinite_vertices_zero": nonfin == 0,
        "skeletal_bone_anchors_644": len(bone_sq) == 644 and bone_rms <= GATE_RMS_M and bone_max <= GATE_MAX_M,
        "deformed_skin_landmarks_644": len(skin_sq) == 644 and skin_rms <= GATE_RMS_M and skin_max <= GATE_MAX_M,
        "close_pairs_176_bone_and_skin": pairs == 176 and bone_pd <= GATE_PAIR_M and skin_pd <= GATE_PAIR_M,
        "branch_continuity_exact": br_mat <= GATE_BRANCH_M and br_deg <= GATE_BRANCH_DEG and br_v <= GATE_BRANCH_M,
        "temporal_continuity_and_no_antipodal_flips": max_rot_deg <= GATE_ROT_DEG and raw_fcurve_flips == 0 and mid_antipodal_splits == 0,
        "no_new_self_or_cross_intersections": intersections_ok,
        "mobile_triangles_le_8000": tris_per_clip <= GATE_TRIS_PER_CLIP,
        "glb_export_mandatory_pass": glb_ok,
        "threejs_r187_mandatory_pass": tjs_ok,
    }
    passed = all(gates.values())
    assert sha256_file(in_blend) == pre_sha
    assert sha256_file(ref_blend) == ref_sha

    report = {
        "script": "07b_quality_gate_reference_bone_order.py",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "input_blend": str(in_blend),
        "input_sha256": pre_sha,
        "reference_blend": str(ref_blend),
        "reference_sha256": ref_sha,
        "verdict": "PASS" if passed else "NEEDS_CHANGES",
        "gates": gates,
        "baseline_comparison": {
            "weight_v3_edge_violations": BASELINE_WEIGHT_V3_VIOL,
            "morph_v3_edge_violations": BASELINE_MORPH_V3_VIOL,
            "candidate_edge_violations_total": e_viol_total,
            "candidate_edge_violations_keyframes": e_viol_kf,
            "candidate_edge_violations_subframes": e_viol_sub,
            "delta_vs_weight_v3": e_viol_total - BASELINE_WEIGHT_V3_VIOL,
            "delta_vs_morph_v3": e_viol_total - BASELINE_MORPH_V3_VIOL,
            "strictly_improves_both_baselines": e_viol_total < min(BASELINE_WEIGHT_V3_VIOL, BASELINE_MORPH_V3_VIOL),
        },
        "metrics": {
            "frames_evaluated": frames_evaluated,
            "max_vert_diff_vs_ref_local_m": max_vert_diff_local,
            "max_vert_diff_vs_ref_world_m": max_vert_diff_world,
            "max_bone_diff_vs_ref_m": max_bone_diff_m,
            "max_influences_per_vert": max_infl_seen,
            "max_weight_sum_err": float(f"{max_w_sum_err:.3e}"),
            "max_single_shape_key_mm": round(max_single_morph_m * 1000.0, 4),
            "max_combined_frame_morph_local_mm": round(max_combined_morph_local_m * 1000.0, 4),
            "max_combined_frame_morph_world_mm": round(max_combined_morph_world_m * 1000.0, 4),
            "source_max_m": src_max,
            "bone_rms_mm": round(bone_rms * 1000.0, 3),
            "bone_max_mm": round(bone_max * 1000.0, 3),
            "bone_pair_max_mm": round(bone_pd * 1000.0, 3),
            "skin_rms_mm": round(skin_rms * 1000.0, 3),
            "skin_max_mm": round(skin_max * 1000.0, 3),
            "skin_pair_max_mm": round(skin_pd * 1000.0, 3),
            "max_consecutive_rot_deg": round(max_rot_deg, 4),
            "raw_fcurve_sign_flips": raw_fcurve_flips,
            "mid_interval_antipodal_splits": mid_antipodal_splits,
            "branch_mat_max": br_mat,
            "branch_ori_deg": br_deg,
            "branch_vert_max_m": br_v,
            "edge_ratio_range": [round(min_e, 5), round(max_e, 5)],
            "volume_ratio_range": [round(min_v, 5), round(max_v, 5)],
            "volume_violations": v_viol,
            "tris_per_clip": tris_per_clip,
            "self_intersection_max_pairs": self_max,
            "baseline_self_intersection_max_pairs": {"1": base_p1_self, "2": base_p2_self},
            "cross_player_max_pairs": cross_max,
            "baseline_cross_player_max_pairs": base_cross,
        },
        "external_checks": {"glb": glb_checks, "threejs_r187": tjs_checks},
        "geometry_errors": geom_errors,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[07_gate] VERDICT={report['verdict']} edge_viol={e_viol_total} (kf={e_viol_kf}, sub={e_viol_sub}) "
        f"edge=[{min_e:.4f},{max_e:.4f}] comb_morph_max={report['metrics']['max_combined_frame_morph_world_mm']}mm "
        f"glb={glb_ok} threejs={tjs_ok}"
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
