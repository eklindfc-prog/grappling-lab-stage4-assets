#!/usr/bin/env python3
"""Stage 4 Mobile Skinned GLB Exporter + Pure-Python Binary GLB LBS Verifier (v2).

Adapted to the actual 3-scene Stage 4 blend layout (Skinned_L* + Source_L*),
globally scoped SK_L<line>_P<p>_<bone> hierarchy, 6 shared athletic PBR materials,
and dual landmark verification:
  - Skeletal bone anchors evaluated via basis-invariant M_world(bone) @ IBM(bone) @ rest_world_gltf.
  - Independently evaluated binary-GLB CPU Linear Blend Skinning (POSITION + JOINTS_0 +
    WEIGHTS_0 + inverseBindMatrices) verifying all 644 deformed skin landmarks, 176 close pairs,
    and cross-GLB branch vertex identity.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

import bpy
from mathutils import Matrix, Quaternion, Vector

EXPECTED_COMMIT = "032c8f91809786b7b784852abd07cf3e10c0ea35"
EXPECTED_BLOB = "dd9cecb4e5e53c0870c93dd82eb1eabae221e3a7"
EXPECTED_DIGEST = "c63c40e95c61f9f261d19d3cd38fbbc19e99b2e935237a334e7740024c6c5557"
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
ALPHA_IDX = {ch: i for i, ch in enumerate(ALPHABET)}

JOINTS = [
    "LeftToe", "RightToe", "LeftHeel", "RightHeel", "LeftAnkle", "RightAnkle",
    "LeftKnee", "RightKnee", "LeftHip", "RightHip", "LeftShoulder", "RightShoulder",
    "LeftElbow", "RightElbow", "LeftWrist", "RightWrist", "LeftHand", "RightHand",
    "LeftFingers", "RightFingers", "Core", "Neck", "Head",
]

PILOT_CLIPS = [
    (4607, 4, 0.6, "Source_L4607_Back_to_pre_web", "Source_Anchors_L4607", "Skinned_Visual_L4607", "Skinned_L4607_Back_to_pre_web", "skinned_pilot_4607_back_to_pre_web.glb"),
    (4626, 7, 1.2, "Source_L4626_To_spider_web", "Source_Anchors_L4626", "Skinned_Visual_L4626", "Skinned_L4626_To_spider_web", "skinned_pilot_4626_to_spider_web.glb"),
    (4679, 3, 0.4, "Source_L4679_Trap_far_arm", "Source_Anchors_L4679", "Skinned_Visual_L4679", "Skinned_L4679_Trap_far_arm", "skinned_pilot_4679_trap_far_arm.glb"),
]

HARD_TOL_M = 0.00005
RMS_TARGET_M = 0.020
MAX_TARGET_M = 0.050
PAIR_DELTA_TARGET_M = 0.020
PAIR_PROX_M = 0.10000001
EXPECTED_CLOSE_PAIRS = 176
COMBINED_GLB_BUDGET_BYTES = 2 * 1024 * 1024
MOBILE_TRI_LIMIT = 8000
EXPECTED_BONES_PER_SKIN = 42
EXPECTED_MATERIALS_PER_CLIP = 6  # 2 players x (skin, rashguard, shorts)

COMP_FMT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
TYPE_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    sargs = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Stage 4 mobile skinned GLB exporter + binary LBS verifier (v2).")
    p.add_argument("--source-json", required=True)
    p.add_argument("--skinned-blend", required=True)
    p.add_argument("--expected-blend-sha256", default=None)
    p.add_argument("--anchor-map", required=True)
    p.add_argument("--output-dir", required=True)
    return p.parse_args(sargs)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def decode2(tok: str) -> float:
    return (62 * ALPHA_IDX[tok[0]] + ALPHA_IDX[tok[1]]) / 1000.0


def dist3(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def mat4_from_colmajor(vals) -> Matrix:
    return Matrix((
        (vals[0], vals[4], vals[8], vals[12]),
        (vals[1], vals[5], vals[9], vals[13]),
        (vals[2], vals[6], vals[10], vals[14]),
        (vals[3], vals[7], vals[11], vals[15]),
    ))


def geodesic_deg(qa: Quaternion, qb: Quaternion) -> float:
    wa, xa, ya, za = float(qa.w), float(qa.x), float(qa.y), float(qa.z)
    wb, xb, yb, zb = float(qb.w), float(qb.x), float(qb.y), float(qb.z)
    na = math.sqrt(wa * wa + xa * xa + ya * ya + za * za)
    nb = math.sqrt(wb * wb + xb * xb + yb * yb + zb * zb)
    wa, xa, ya, za = wa / na, xa / na, ya / na, za / na
    wb, xb, yb, zb = wb / nb, xb / nb, yb / nb, zb / nb
    rw = wa * wb + xa * xb + ya * yb + za * zb
    rx = wa * xb - xa * wb - ya * zb + za * yb
    ry = wa * yb + xa * zb - ya * wb - za * xb
    rz = wa * zb - xa * yb + ya * xb - za * wb
    return math.degrees(2.0 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), abs(rw)))


def load_gt(source_path: Path) -> Dict[int, List[List[Dict[str, Tuple[float, float, float]]]]]:
    src = json.loads(source_path.read_bytes().decode("utf-8-sig"))
    raw = [f for c in src["clips"] for f in c["frames"]]
    if (
        src.get("commit") != EXPECTED_COMMIT
        or src.get("blob") != EXPECTED_BLOB
        or hashlib.sha256("".join(raw).encode("ascii")).hexdigest() != EXPECTED_DIGEST
    ):
        raise ValueError("Source contract verification failed.")
    gt = {}
    for idx, (line, cnt, *_rest) in enumerate(PILOT_CLIPS):
        clip = src["clips"][idx]
        assert clip["line"] == line and len(clip["frames"]) == cnt
        gt[line] = [
            [
                {
                    JOINTS[j]: (
                        decode2(fstr[6 * (23 * p + j) + 4 : 6 * (23 * p + j) + 6]) - 2.0,
                        decode2(fstr[6 * (23 * p + j) + 2 : 6 * (23 * p + j) + 4]),
                        decode2(fstr[6 * (23 * p + j) : 6 * (23 * p + j) + 2]) - 2.0,
                    )
                    for j in range(23)
                }
                for p in (0, 1)
            ]
            for fstr in clip["frames"]
        ]
    return gt


def _find_source_anchor_collection(src_scene_name: str, sa_col_name: str, line: int) -> bpy.types.Collection:
    col = bpy.data.collections.get(sa_col_name)
    if col is not None:
        return col
    ss = bpy.data.scenes.get(src_scene_name)
    if ss is not None:
        for child in ss.collection.children:
            if any(o.name.startswith(f"SA_L{line}_") for o in child.all_objects):
                return child
        return ss.collection
    raise RuntimeError(f"Could not locate source anchor collection for line {line}: {sa_col_name}")


def export_skinned_clip_glb(
    out_glb: Path, line: int, frame_count: int, src_scene_name: str, sa_col_name: str, sk_col_name: str
) -> None:
    col_sa = _find_source_anchor_collection(src_scene_name, sa_col_name, line)
    col_sk = bpy.data.collections.get(sk_col_name)
    if col_sk is None:
        raise RuntimeError(f"Missing skinned collection: {sk_col_name}")

    orig_sc = bpy.context.window.scene if bpy.context.window is not None else bpy.context.scene
    tmp = bpy.data.scenes.new(f"__ExpSkinGLB_L{line}__")
    tmp.unit_settings.system = "METRIC"
    tmp.render.fps = 30
    tmp.render.fps_base = 1.0
    tmp.frame_start = 1
    tmp.frame_end = 1 + 6 * (frame_count - 1)
    tmp.frame_set(1)

    linked_sa_objs = []
    if col_sa.name == "Scene Collection":
        for o in col_sa.objects:
            if o.name.startswith(f"SA_L{line}_"):
                tmp.collection.objects.link(o)
                linked_sa_objs.append(o)
    else:
        tmp.collection.children.link(col_sa)
    tmp.collection.children.link(col_sk)

    try:
        if bpy.context.window is not None:
            bpy.context.window.scene = tmp
        tmp.view_layers[0].update()
        desired = {
            "filepath": str(out_glb),
            "export_format": "GLB",
            "use_active_scene": True,
            "use_selection": False,
            "export_yup": True,
            "export_apply": False,
            "export_texcoords": False,
            "export_normals": True,
            "export_tangents": False,
            "export_vertex_color": "NONE",
            "export_materials": "EXPORT",
            "export_cameras": False,
            "export_lights": False,
            "export_extras": True,
            "export_skins": True,
            "export_all_influences": False,
            "export_def_bones": False,
            "export_morph": True,
            "export_animations": True,
            "export_animation_mode": "SCENE",
            "export_frame_range": True,
            "export_frame_step": 1,
            "export_force_sampling": True,
            "export_anim_slide_to_zero": True,
            "export_optimize_animation_size": False,
            "export_nla_strips": False,
            "export_draco_mesh_compression_enable": False,
        }
        valid = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
        res = bpy.ops.export_scene.gltf(**{k: v for k, v in desired.items() if k in valid})
        if "FINISHED" not in res:
            raise RuntimeError(f"GLB export failed for line {line}: {res}")
    finally:
        if bpy.context.window is not None and orig_sc is not None:
            bpy.context.window.scene = orig_sc
        for o in linked_sa_objs:
            tmp.collection.objects.unlink(o)
        if col_sa.name in tmp.collection.children:
            tmp.collection.children.unlink(col_sa)
        if col_sk.name in tmp.collection.children:
            tmp.collection.children.unlink(col_sk)
        bpy.data.scenes.remove(tmp, do_unlink=True)


def parse_glb(path: Path) -> Tuple[Dict[str, Any], bytes]:
    data = path.read_bytes()
    magic, ver, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and ver == 2 and length == len(data)
    off, js, bn = 12, None, b""
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        chunk = data[off : off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bn = chunk
    assert js is not None
    return js, bn


def read_acc(gltf: Dict[str, Any], bn: bytes, idx: int) -> List[Any]:
    # v3: supports accessors without bufferView (zero-filled) and sparse accessors (glTF 2.0 sparse storage)
    acc = gltf["accessors"][idx]
    fc, cs = COMP_FMT[acc["componentType"]]
    nc = TYPE_N[acc["type"]]
    fmt = "<" + fc * nc
    if "bufferView" in acc:
        bv = gltf["bufferViews"][acc["bufferView"]]
        stride = bv.get("byteStride", nc * cs)
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        out = [struct.unpack_from(fmt, bn, base + i * stride) for i in range(acc["count"])]
    else:
        out = [tuple([0.0] * nc) for _ in range(acc["count"])]
    sp = acc.get("sparse")
    if sp:
        ii, vv = sp["indices"], sp["values"]
        ifc, ics = COMP_FMT[ii["componentType"]]
        ibv = gltf["bufferViews"][ii["bufferView"]]
        ibase = ibv.get("byteOffset", 0) + ii.get("byteOffset", 0)
        vbv = gltf["bufferViews"][vv["bufferView"]]
        vbase = vbv.get("byteOffset", 0) + vv.get("byteOffset", 0)
        for k in range(sp["count"]):
            (ix,) = struct.unpack_from("<" + ifc, bn, ibase + k * ics)
            out[ix] = struct.unpack_from(fmt, bn, vbase + k * nc * cs)
    return [(v[0] if nc == 1 else v) for v in out]


def sample_track(ts, vs, t: float, path: str):
    if t <= ts[0] + 1e-7:
        return vs[0]
    if t >= ts[-1] - 1e-7:
        return vs[-1]
    lo = 0
    for i in range(len(ts) - 1):
        if ts[i] <= t <= ts[i + 1] + 1e-7:
            lo = i
            break
    u = max(0.0, min(1.0, (t - ts[lo]) / max(ts[lo + 1] - ts[lo], 1e-9)))
    v0, v1 = vs[lo], vs[lo + 1]
    if path == "rotation":
        q0 = Quaternion((v0[3], v0[0], v0[1], v0[2])).normalized()
        q1 = Quaternion((v1[3], v1[0], v1[1], v1[2])).normalized()
        if q0.dot(q1) < 0.0:
            q1 = -q1
        q = q0.slerp(q1, u).normalized()
        return (q.x, q.y, q.z, q.w)
    return tuple((1.0 - u) * a + u * b for a, b in zip(v0, v1))


def verify_skinned_glb_binary(
    glb_path: Path, line: int, frame_count: int, exp_dur: float,
    gt_frames, amap_players: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    gltf, bn = parse_glb(glb_path)
    skins = gltf.get("skins", [])
    mats = gltf.get("materials", [])
    ext_req = gltf.get("extensionsRequired", [])
    images = gltf.get("images", [])
    nodes = gltf.get("nodes", [])
    name_idx = {nd["name"]: i for i, nd in enumerate(nodes) if "name" in nd}
    parent_of = {ch: i for i, nd in enumerate(nodes) for ch in nd.get("children", [])}

    acc_cache: Dict[int, List[Any]] = {}
    def gacc(i: int):
        if i not in acc_cache:
            acc_cache[i] = read_acc(gltf, bn, i)
        return acc_cache[i]

    # Parse skins + IBMs and build bone_name -> (skin_idx, joint_slot, ibm_mat)
    skin_ibms: List[List[Matrix]] = []
    bone_ibm_map: Dict[str, Tuple[int, int, Matrix]] = {}
    for s_idx, sk in enumerate(skins):
        ibms = [mat4_from_colmajor(v) for v in gacc(sk["inverseBindMatrices"])]
        skin_ibms.append(ibms)
        for j_slot, node_i in enumerate(sk["joints"]):
            bname = nodes[node_i].get("name", "")
            bone_ibm_map[bname] = (s_idx, j_slot, ibms[j_slot])

    # Load all mesh primitive buffers (POSITION, JOINTS_0, WEIGHTS_0) keyed by mesh node name
    tris = 0
    has_joints0_weights0 = True
    weight_sum_violations = 0
    mesh_prims_by_name: Dict[str, Tuple[int, List[Dict[str, Any]]]] = {}
    mesh_node_of_name: Dict[str, int] = {}
    for nd in nodes:
        if "mesh" not in nd or "skin" not in nd:
            continue
        m_obj = gltf["meshes"][nd["mesh"]]
        s_idx = nd["skin"]
        prims = []
        for pr in m_obj.get("primitives", []):
            attrs = pr.get("attributes", {})
            if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                has_joints0_weights0 = False
                continue
            pos = gacc(attrs["POSITION"])
            j0 = gacc(attrs["JOINTS_0"])
            w0 = gacc(attrs["WEIGHTS_0"])
            for wv in w0:
                if abs(sum(wv) - 1.0) > 1e-3:
                    weight_sum_violations += 1
            if "indices" in pr:
                tris += gltf["accessors"][pr["indices"]]["count"] // 3
            else:
                tris += len(pos) // 3
            tgts = [gacc(tg["POSITION"]) for tg in pr.get("targets", []) if "POSITION" in tg]
            prims.append({"pos": pos, "joints": j0, "weights": w0, "targets": tgts})
        mesh_prims_by_name[nd["name"]] = (s_idx, prims)
        mesh_node_of_name[nd["name"]] = nodes.index(nd)

    # Match every skin_correspondence rest vertex once by exact rest_positions_gltf coordinate
    # (100% immune to material splitting & vertex re-indexing!)
    matched_skin_verts: Dict[Tuple[int, str], List[Tuple[int, int, int, float]]] = {}
    max_rest_match_err = 0.0
    for pid in (1, 2):
        for jname in JOINTS:
            sc_ent = amap_players[f"player_{pid}"][jname]["skin_correspondence"]
            mname = sc_ent["mesh_name"]
            s_idx, prims = mesh_prims_by_name[mname]
            matched_list = []
            for r_gl, wi in zip(sc_ent["rest_positions_gltf"], sc_ent["weights"]):
                best_d = float("inf")
                best_pv = (0, 0)
                for p_i, pr in enumerate(prims):
                    for v_i, vp in enumerate(pr["pos"]):
                        d = dist3(vp, r_gl)
                        if d < best_d:
                            best_d = d
                            best_pv = (p_i, v_i)
                max_rest_match_err = max(max_rest_match_err, best_d)
                assert best_d < 1e-3, f"Rest vertex match failed for {mname}/{jname}: {best_d}m"
                matched_list.append((s_idx, best_pv[0], best_pv[1], float(wi)))
            matched_skin_verts[(pid, jname)] = matched_list

    # Load animation tracks
    tracks = {}
    t_min, t_max = float("inf"), -float("inf")
    for anim in gltf.get("animations", []):
        samps = anim.get("samplers", [])
        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            if "node" in tgt and tgt.get("path") in ("translation", "rotation", "scale"):
                sp = samps[ch["sampler"]]
                ts, vs = gacc(sp["input"]), gacc(sp["output"])
                tracks[(tgt["node"], tgt["path"])] = (ts, vs)
                t_min, t_max = min(t_min, float(ts[0])), max(t_max, float(ts[-1]))
            elif "node" in tgt and tgt.get("path") == "weights":
                # v3: morph target weights (corrective + contact shape keys); output is flat, n_targets per key
                sp = samps[ch["sampler"]]
                interp = sp.get("interpolation", "LINEAR")
                assert interp in ("LINEAR", "STEP"), f"unsupported weights interpolation {interp}"
                ts, flat = gacc(sp["input"]), gacc(sp["output"])
                nt = len(flat) // len(ts)
                vs = [tuple(flat[i * nt:(i + 1) * nt]) for i in range(len(ts))]
                tracks[(tgt["node"], "weights")] = (ts, vs, interp)

    def local_mat(ni: int, t: float) -> Matrix:
        nd = nodes[ni]
        tr = nd.get("translation", [0.0, 0.0, 0.0])
        rt = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
        sc = nd.get("scale", [1.0, 1.0, 1.0])
        if (ni, "translation") in tracks:
            tr = sample_track(*tracks[(ni, "translation")], t, "translation")
        if (ni, "rotation") in tracks:
            rt = sample_track(*tracks[(ni, "rotation")], t, "rotation")
        if (ni, "scale") in tracks:
            sc = sample_track(*tracks[(ni, "scale")], t, "scale")
        q = Quaternion((rt[3], rt[0], rt[1], rt[2])).normalized()
        return Matrix.Translation(Vector(tr)) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((sc[0], sc[1], sc[2], 1.0))

    def world_mat(ni: int, t: float, cache: Dict[int, Matrix]) -> Matrix:
        if ni not in cache:
            lm = local_mat(ni, t)
            cache[ni] = (world_mat(parent_of[ni], t, cache) @ lm) if ni in parent_of else lm
        return cache[ni]

    def morph_weights(node_i: int, t: float) -> List[float]:
        mw = list(gltf["meshes"][nodes[node_i]["mesh"]].get("weights", []))
        tr = tracks.get((node_i, "weights"))
        if tr:
            ts, vs, interp = tr
            if interp == "STEP":
                k = max([i for i in range(len(ts)) if ts[i] <= t + 1e-7] or [0])
                mw = list(vs[k])
            else:
                mw = list(sample_track(ts, vs, t, "weights"))
        return mw

    cur_morph: Dict[int, List[float]] = {}

    def eval_skinned_vert(s_idx: int, prim: Dict[str, Any], v_i: int, palettes: List[List[Matrix]], node_i: int = -1) -> Tuple[float, float, float]:
        vp = Vector(prim["pos"][v_i])
        mw = cur_morph.get(node_i, [])
        for ti, tg in enumerate(prim.get("targets", [])):
            if ti < len(mw) and mw[ti] != 0.0:
                vp += Vector(tg[v_i]) * float(mw[ti])
        jv = prim["joints"][v_i]
        wv = prim["weights"][v_i]
        pal = palettes[s_idx]
        out = Vector((0.0, 0.0, 0.0))
        for r in range(4):
            w = float(wv[r])
            if w > 0.0:
                out += (pal[int(jv[r])] @ vp) * w
        return (float(out.x), float(out.y), float(out.z))

    max_src_err, src_pts = 0.0, 0
    bone_sq, bone_max_err = [], 0.0
    skin_sq, skin_max_err = [], 0.0
    close_pairs = 0
    bone_pair_delta, skin_pair_delta = 0.0, 0.0
    br: Dict[str, Any] = {}

    for k in range(frame_count):
        tk = t_min + 0.2 * k
        wc: Dict[int, Matrix] = {}
        cur_morph.clear()
        for _ni in mesh_node_of_name.values():
            cur_morph[_ni] = morph_weights(_ni, tk)

        # Build matrix palettes for all skins at tk: M_world(joint_j) @ IBM_j
        palettes: List[List[Matrix]] = []
        for s_idx, sk in enumerate(skins):
            pal = [world_mat(ni, tk, wc) @ skin_ibms[s_idx][j_slot] for j_slot, ni in enumerate(sk["joints"])]
            palettes.append(pal)

        sa_pos, bone_pos, skin_pos = {}, {}, {}
        for p in (0, 1):
            pid = p + 1
            for jname in JOINTS:
                an = f"SA_L{line}_P{pid}_{jname}"
                wm = world_mat(name_idx[an], tk, wc)
                sp = (float(wm[0][3]), float(wm[1][3]), float(wm[2][3]))
                sa_pos[(p, jname)] = sp
                max_src_err = max(max_src_err, dist3(sp, gt_frames[k][p][jname]))
                src_pts += 1

                # 1. Skeletal bone anchor via basis-invariant M_world(bone) @ IBM(bone) @ rest_world_gltf
                ba = amap_players[f"player_{pid}"][jname]["skeletal_bone_anchor"]
                bn_name = ba["bone_name"]
                s_idx_b, j_slot_b, _ibm = bone_ibm_map[bn_name]
                bp_v = palettes[s_idx_b][j_slot_b] @ Vector(ba["rest_world_gltf"])
                bp = (float(bp_v.x), float(bp_v.y), float(bp_v.z))
                bone_pos[(p, jname)] = bp
                be = dist3(bp, gt_frames[k][p][jname])
                bone_sq.append(be * be)
                bone_max_err = max(bone_max_err, be)

                # 2. Independently evaluated binary-GLB CPU-skinned surface correspondence
                mname = amap_players[f"player_{pid}"][jname]["skin_correspondence"]["mesh_name"]
                _, prims = mesh_prims_by_name[mname]
                sx, sy, sz = 0.0, 0.0, 0.0
                for s_idx_m, p_i, v_i, wi in matched_skin_verts[(pid, jname)]:
                    vx, vy, vz = eval_skinned_vert(s_idx_m, prims[p_i], v_i, palettes, mesh_node_of_name[mname])
                    sx += vx * wi
                    sy += vy * wi
                    sz += vz * wi
                skp = (sx, sy, sz)
                skin_pos[(p, jname)] = skp
                se = dist3(skp, gt_frames[k][p][jname])
                skin_sq.append(se * se)
                skin_max_err = max(skin_max_err, se)

        for j0 in JOINTS:
            for j1 in JOINTS:
                ds = dist3(gt_frames[k][0][j0], gt_frames[k][1][j1])
                if ds <= PAIR_PROX_M:
                    bone_pair_delta = max(bone_pair_delta, abs(dist3(bone_pos[(0, j0)], bone_pos[(1, j1)]) - ds))
                    skin_pair_delta = max(skin_pair_delta, abs(dist3(skin_pos[(0, j0)], skin_pos[(1, j1)]) - ds))
                    close_pairs += 1

        if (line == 4607 and k == frame_count - 1) or (line in (4626, 4679) and k == 0):
            bquats = {}
            for s_idx, sk in enumerate(skins):
                for ni in sk["joints"]:
                    nd_name = nodes[ni]["name"]
                    bquats[nd_name.split(f"SK_L{line}_", 1)[1]] = world_mat(ni, tk, wc).to_quaternion().normalized()
            br = {"sa_pos": sa_pos, "bone_pos": bone_pos, "skin_pos": skin_pos, "bquats": bquats}

    rep = {
        "file": glb_path.name,
        "bytes": glb_path.stat().st_size,
        "sha256": sha256_file(glb_path),
        "skins_count": len(skins),
        "joints_per_skin": [len(s.get("joints", [])) for s in skins],
        "has_joints0_weights0": has_joints0_weights0,
        "weight_sum_violations": weight_sum_violations,
        "rest_vertex_match_max_err_m": max_rest_match_err,
        "materials_count": len(mats),
        "images_count": len(images),
        "extensions_required": ext_req,
        "triangle_count": tris,
        "animation_clips_raw": len(gltf.get("animations", [])),
        "unique_animation_channels": len(tracks),
        "duration_s": round(t_max - t_min, 6),
        "expected_duration_s": exp_dur,
        "source_markers_checked": src_pts,
        "max_source_marker_error_m": max_src_err,
        "bone_landmarks_checked": len(bone_sq),
        "bone_rms_m": math.sqrt(sum(bone_sq) / len(bone_sq)),
        "bone_max_m": bone_max_err,
        "skin_landmarks_checked": len(skin_sq),
        "skin_rms_m": math.sqrt(sum(skin_sq) / len(skin_sq)),
        "skin_max_m": skin_max_err,
        "close_pairs_checked": close_pairs,
        "bone_max_close_pair_delta_m": bone_pair_delta,
        "skin_max_close_pair_delta_m": skin_pair_delta,
    }
    return rep, br


def main() -> int:
    args = parse_args()
    src_path = Path(args.source_json).expanduser().resolve()
    in_blend = Path(args.skinned_blend).expanduser().resolve()
    amap_path = Path(args.anchor_map).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()

    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output dir: {out_dir}")
    if not bpy.data.filepath or not os.path.samefile(Path(bpy.data.filepath).resolve(), in_blend):
        raise RuntimeError("Opened bpy.data.filepath must match --skinned-blend.")

    pre_sha = sha256_file(in_blend)
    if args.expected_blend_sha256 and pre_sha != args.expected_blend_sha256.strip().lower():
        raise RuntimeError(f"Input blend SHA-256 mismatch: expected {args.expected_blend_sha256}, got {pre_sha}")

    gt = load_gt(src_path)
    amap = json.loads(amap_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=False)

    reps, brs = [], {}
    for line, cnt, exp_dur, src_sc, sa_col, sk_col, sc_name, glb_name in PILOT_CLIPS:
        gp = out_dir / glb_name
        export_skinned_clip_glb(gp, line, cnt, src_sc, sa_col, sk_col)
        r, b = verify_skinned_glb_binary(gp, line, cnt, exp_dur, gt[line], amap["scenes"][sc_name]["players"])
        reps.append(r)
        brs[line] = b

    post_sha = sha256_file(in_blend)
    if post_sha != pre_sha:
        raise RuntimeError("Read-only input blend was modified during export!")

    br_chk, br_ok = {}, True
    for nxt in (4626, 4679):
        ds = max(dist3(brs[4607]["sa_pos"][k], brs[nxt]["sa_pos"][k]) for k in brs[4607]["sa_pos"])
        db = max(dist3(brs[4607]["bone_pos"][k], brs[nxt]["bone_pos"][k]) for k in brs[4607]["bone_pos"])
        dk = max(dist3(brs[4607]["skin_pos"][k], brs[nxt]["skin_pos"][k]) for k in brs[4607]["skin_pos"])
        do = max(geodesic_deg(brs[4607]["bquats"][k], brs[nxt]["bquats"][k]) for k in brs[4607]["bquats"])
        br_chk[f"4607_end_vs_{nxt}_start"] = {
            "source_m": ds,
            "bone_m": db,
            "deformed_skin_m": dk,
            "bone_ori_deg": do,
        }
        if ds > HARD_TOL_M or db > HARD_TOL_M or dk > HARD_TOL_M or do > 0.01:
            br_ok = False

    tot_bytes = sum(r["bytes"] for r in reps)
    tot_src = sum(r["source_markers_checked"] for r in reps)
    tot_bn = sum(r["bone_landmarks_checked"] for r in reps)
    tot_sk = sum(r["skin_landmarks_checked"] for r in reps)
    tot_pairs = sum(r["close_pairs_checked"] for r in reps)
    max_src = max(r["max_source_marker_error_m"] for r in reps)
    max_bn = max(r["bone_max_m"] for r in reps)
    max_sk = max(r["skin_max_m"] for r in reps)
    max_bpd = max(r["bone_max_close_pair_delta_m"] for r in reps)
    max_spd = max(r["skin_max_close_pair_delta_m"] for r in reps)
    ov_bn_rms = math.sqrt(sum((r["bone_rms_m"] ** 2) * r["bone_landmarks_checked"] for r in reps) / tot_bn)
    ov_sk_rms = math.sqrt(sum((r["skin_rms_m"] ** 2) * r["skin_landmarks_checked"] for r in reps) / tot_sk)

    passed = (
        tot_bytes <= COMBINED_GLB_BUDGET_BYTES
        and tot_src == 644 and tot_bn == 644 and tot_sk == 644 and tot_pairs == EXPECTED_CLOSE_PAIRS
        and max_src <= HARD_TOL_M
        and ov_bn_rms <= RMS_TARGET_M and max_bn <= MAX_TARGET_M and max_bpd <= PAIR_DELTA_TARGET_M
        and ov_sk_rms <= RMS_TARGET_M and max_sk <= MAX_TARGET_M and max_spd <= PAIR_DELTA_TARGET_M
        and br_ok
        and all(
            r["skins_count"] == 2
            and r["joints_per_skin"] == [EXPECTED_BONES_PER_SKIN, EXPECTED_BONES_PER_SKIN]
            and r["has_joints0_weights0"]
            and r["weight_sum_violations"] == 0
            and r["images_count"] == 0
            and len(r["extensions_required"]) == 0
            and r["materials_count"] == EXPECTED_MATERIALS_PER_CLIP
            and r["triangle_count"] <= MOBILE_TRI_LIMIT
            and abs(r["duration_s"] - r["expected_duration_s"]) < 1e-3
            for r in reps
        )
    )
    status = "STAGE_4_SKINNED_GLB_PASS" if passed else "NEEDS_CHANGES"

    rep_path = out_dir / "stage4_skinned_glb_report.json"
    rep_path.write_text(
        json.dumps(
            {
                "stage": "Stage 4 Mobile Skinned GLB Export & Binary LBS Verification (v2)",
                "status": status,
                "combined_bytes": tot_bytes,
                "combined_mib": round(tot_bytes / (1024.0 * 1024.0), 4),
                "within_2_mib_budget": tot_bytes <= COMBINED_GLB_BUDGET_BYTES,
                "overall": {
                    "src_max_m": max_src,
                    "bone_rms_m": ov_bn_rms,
                    "bone_max_m": max_bn,
                    "bone_pair_max_m": max_bpd,
                    "deformed_skin_rms_m": ov_sk_rms,
                    "deformed_skin_max_m": max_sk,
                    "deformed_skin_pair_max_m": max_spd,
                    "branches": br_chk,
                },
                "clips": reps,
                "provenance": {
                    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "blender": bpy.app.version_string,
                    "input_blend_sha256": pre_sha,
                    "input_verified_untouched": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"STAGE 4 SKINNED GLB STATUS: {status}", flush=True)
    print(f"  Combined size : {tot_bytes} bytes ({round(tot_bytes / (1024 * 1024), 4)} MiB / 2.0 MiB)", flush=True)
    print(f"  Source verify : src_max={max_src:.9f} m", flush=True)
    print(f"  Bone verify   : rms={ov_bn_rms*1000:.2f}mm max={max_bn*1000:.2f}mm pair={max_bpd*1000:.2f}mm", flush=True)
    print(f"  Skin verify   : rms={ov_sk_rms*1000:.2f}mm max={max_sk*1000:.2f}mm pair={max_spd*1000:.2f}mm", flush=True)
    print(f"  Cross-GLB br  : {br_chk}", flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"STAGE 4 GLB EXPORT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
