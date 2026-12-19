#!/usr/bin/env python3
"""
Lossless-in-pose GLB post-processor for Grappling Lab 3D.

Usage:
    python glb_optimize.py in.glb out.glb report.json

Operations:
  1. Seam normal weld: per skinned mesh node (athlete), vertices in different
     primitives sharing POSITION (|Δ| < 1e-6) and JOINTS/WEIGHTS receive a
     single shared unit normal (normalized average), and likewise for every
     morph NORMAL target delta. POSITION, JOINTS, WEIGHTS and morph POSITION
     deltas are never modified.
  2. Constant animation channel elimination: for non-SA_ clips and non-SA_
     nodes, removes channels constant over all keys (|Δ| < 1e-6). If the
     constant value differs from the node's static TRS, writes it to the
     node's TRS first. Nodes and clips whose names start with "SA_" are never
     modified.
  3. Zero-delta morph target pruning & NORMAL sparsification: removes morph
     targets whose POSITION deltas are all zero across all primitives of a
     mesh, updating mesh.weights, node.weights, mesh.extras.targetNames, and
     morph-weight animation outputs with clean re-indexing. Converts morph
     NORMAL targets to compact sparse accessors, dropping |Δn| < 0.015.
  4. Compact binary rebuild: drops unused accessors and bufferViews, packs
     all remaining binary data into one 4-byte-aligned BIN chunk, and preserves
     extensions as-is.
  5. Built-in lossless self-test comparing before vs after local TRS at every
     key time, world-space skinned+morphed vertex positions at every key time,
     GLB structural validity, and SA_ node/clip counts.
"""

from __future__ import annotations

import copy
import json
import math
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

COMP_TO_DTYPE: Dict[int, Any] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

TYPE_TO_COUNT: Dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

POS_EPS = 1e-6
WEIGHT_EPS = 1e-6
CONST_EPS = 1e-6
ZERO_MORPH_EPS = 1e-12
NORMAL_DELTA_DROP = 0.015


# ---------------------------------------------------------------------------
# GLB I/O & Accessor Helpers
# ---------------------------------------------------------------------------

def load_glb(path: str) -> Tuple[Dict[str, Any], bytes, int]:
    with open(path, "rb") as f:
        data = f.read()
    total_bytes = len(data)
    if total_bytes < 12:
        raise ValueError(f"File too small to be a GLB: {total_bytes} bytes")
    magic, version, declared_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: {magic!r}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version: {version}")
    if declared_len > total_bytes:
        raise ValueError(f"Truncated GLB: header={declared_len}, actual={total_bytes}")

    offset = 12
    gltf: Optional[Dict[str, Any]] = None
    bin_blob = b""
    while offset < declared_len:
        if offset + 8 > declared_len:
            raise ValueError("Truncated chunk header")
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > declared_len:
            raise ValueError("Truncated chunk payload")
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_JSON:
            gltf = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            bin_blob = chunk_data

    if gltf is None:
        raise ValueError("GLB missing JSON chunk")
    return gltf, bin_blob, total_bytes


def save_glb(path: str, gltf: Dict[str, Any], bin_blob: bytes) -> int:
    # Pad BIN chunk to 4-byte alignment with 0x00
    bin_pad = (-len(bin_blob)) % 4
    bin_padded = bin_blob + (b"\x00" * bin_pad)

    if len(bin_padded) > 0:
        gltf["buffers"] = [{"byteLength": len(bin_padded)}]
    else:
        gltf.pop("buffers", None)

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_padded = json_bytes + (b" " * json_pad)

    total_len = 12 + 8 + len(json_padded)
    if len(bin_padded) > 0:
        total_len += 8 + len(bin_padded)

    out = bytearray()
    out += struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_len)
    out += struct.pack("<II", len(json_padded), CHUNK_JSON)
    out += json_padded
    if len(bin_padded) > 0:
        out += struct.pack("<II", len(bin_padded), CHUNK_BIN)
        out += bin_padded

    with open(path, "wb") as f:
        f.write(out)
    return len(out)


def read_accessor(gltf: Dict[str, Any], bin_blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    comp_type = acc["componentType"]
    dtype = np.dtype(COMP_TO_DTYPE[comp_type]).newbyteorder("<")
    ncomp = TYPE_TO_COUNT[acc["type"]]
    count = acc["count"]

    if "bufferView" in acc:
        bv = gltf["bufferViews"][acc["bufferView"]]
        byte_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        byte_stride = bv.get("byteStride", 0)
        elem_bytes = dtype.itemsize * ncomp
        if byte_stride and byte_stride != elem_bytes:
            raw = np.frombuffer(
                bin_blob, dtype=np.uint8, count=byte_stride * count, offset=byte_offset
            ).reshape(count, byte_stride)
            sliced = np.ascontiguousarray(raw[:, :elem_bytes])
            arr = np.frombuffer(sliced.tobytes(), dtype=dtype).reshape(count, ncomp).copy()
        else:
            arr = np.frombuffer(
                bin_blob, dtype=dtype, count=count * ncomp, offset=byte_offset
            ).reshape(count, ncomp).copy()
    else:
        arr = np.zeros((count, ncomp), dtype=dtype)

    if "sparse" in acc:
        sp = acc["sparse"]
        sp_count = sp["count"]
        idx_info = sp["indices"]
        idx_bv = gltf["bufferViews"][idx_info["bufferView"]]
        idx_off = idx_bv.get("byteOffset", 0) + idx_info.get("byteOffset", 0)
        idx_dtype = np.dtype(COMP_TO_DTYPE[idx_info["componentType"]]).newbyteorder("<")
        indices = np.frombuffer(bin_blob, dtype=idx_dtype, count=sp_count, offset=idx_off)

        val_info = sp["values"]
        val_bv = gltf["bufferViews"][val_info["bufferView"]]
        val_off = val_bv.get("byteOffset", 0) + val_info.get("byteOffset", 0)
        values = np.frombuffer(
            bin_blob, dtype=dtype, count=sp_count * ncomp, offset=val_off
        ).reshape(sp_count, ncomp)
        arr[indices] = values

    if ncomp == 1:
        return arr.reshape(count)
    return arr


class BufferBuilder:
    """Append-only 4-byte-aligned binary buffer & bufferView builder."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.buffer_views: List[Dict[str, Any]] = []

    def add_bytes(
        self,
        raw: bytes,
        target: Optional[int] = None,
        byte_stride: Optional[int] = None,
    ) -> int:
        pad = (-len(self.data)) % 4
        if pad:
            self.data.extend(b"\x00" * pad)
        offset = len(self.data)
        self.data.extend(raw)
        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if byte_stride is not None:
            bv["byteStride"] = byte_stride
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def to_bytes(self) -> bytes:
        pad = (-len(self.data)) % 4
        if pad:
            self.data.extend(b"\x00" * pad)
        return bytes(self.data)


def create_dense_accessor(
    gltf: Dict[str, Any],
    builder: BufferBuilder,
    arr: np.ndarray,
    acc_type: str,
    comp_type: int,
    target: Optional[int] = None,
    include_minmax: bool = False,
    normalized: bool = False,
) -> int:
    dtype = np.dtype(COMP_TO_DTYPE[comp_type]).newbyteorder("<")
    ncomp = TYPE_TO_COUNT[acc_type]
    flat = np.ascontiguousarray(arr, dtype=dtype)
    if ncomp == 1:
        count = int(flat.size)
        reshaped = flat.reshape(count)
    else:
        reshaped = flat.reshape(-1, ncomp)
        count = int(reshaped.shape[0])

    bv_idx = builder.add_bytes(reshaped.tobytes(), target=target)
    acc: Dict[str, Any] = {
        "bufferView": bv_idx,
        "componentType": comp_type,
        "count": count,
        "type": acc_type,
    }
    if normalized:
        acc["normalized"] = True
    if include_minmax and count > 0:
        if ncomp == 1:
            acc["min"] = [float(np.min(reshaped))]
            acc["max"] = [float(np.max(reshaped))]
        else:
            acc["min"] = [float(x) for x in np.min(reshaped, axis=0)]
            acc["max"] = [float(x) for x in np.max(reshaped, axis=0)]

    acc_idx = len(gltf["accessors"])
    gltf["accessors"].append(acc)
    return acc_idx


def create_sparse_vec3_accessor(
    gltf: Dict[str, Any],
    builder: BufferBuilder,
    total_count: int,
    indices: np.ndarray,
    values: np.ndarray,
    include_minmax: bool = False,
) -> Optional[int]:
    """Creates a sparse-only VEC3 float32 accessor (no base bufferView).
    Returns None if indices is empty (glTF 2.0 requires sparse.count >= 1).
    """
    sp_count = int(indices.size)
    if sp_count == 0:
        return None

    max_idx = int(indices[-1])
    if max_idx < 256:
        idx_comp = 5121  # UNSIGNED_BYTE
        idx_dtype = np.dtype(np.uint8)
    elif max_idx < 65536:
        idx_comp = 5123  # UNSIGNED_SHORT
        idx_dtype = np.dtype(np.uint16).newbyteorder("<")
    else:
        idx_comp = 5125  # UNSIGNED_INT
        idx_dtype = np.dtype(np.uint32).newbyteorder("<")

    idx_arr = np.ascontiguousarray(indices, dtype=idx_dtype)
    val_arr = np.ascontiguousarray(
        values, dtype=np.dtype(np.float32).newbyteorder("<")
    ).reshape(sp_count, 3)

    # glTF 2.0: sparse indices/values bufferViews must NOT have `target` set
    idx_bv = builder.add_bytes(idx_arr.tobytes(), target=None)
    val_bv = builder.add_bytes(val_arr.tobytes(), target=None)

    acc: Dict[str, Any] = {
        "componentType": 5126,
        "count": int(total_count),
        "type": "VEC3",
        "sparse": {
            "count": sp_count,
            "indices": {
                "bufferView": idx_bv,
                "componentType": idx_comp,
            },
            "values": {
                "bufferView": val_bv,
            },
        },
    }
    if include_minmax:
        vmin = np.min(val_arr, axis=0)
        vmax = np.max(val_arr, axis=0)
        if sp_count < total_count:
            vmin = np.minimum(vmin, 0.0)
            vmax = np.maximum(vmax, 0.0)
        acc["min"] = [float(x) for x in vmin]
        acc["max"] = [float(x) for x in vmax]

    acc_idx = len(gltf["accessors"])
    gltf["accessors"].append(acc)
    return acc_idx


# ---------------------------------------------------------------------------
# Step 1: Seam Normal Weld (per skinned mesh / athlete)
# ---------------------------------------------------------------------------

def _canonical_skin_key(
    joints_row: np.ndarray, weights_row: np.ndarray
) -> Tuple[Tuple[int, float], ...]:
    accum: Dict[int, float] = {}
    for j, w in zip(joints_row.tolist(), weights_row.tolist()):
        if w > WEIGHT_EPS:
            ji = int(j)
            accum[ji] = accum.get(ji, 0.0) + float(w)
    return tuple(sorted(accum.items()))


def _skin_keys_match(
    k1: Tuple[Tuple[int, float], ...],
    k2: Tuple[Tuple[int, float], ...],
) -> bool:
    if len(k1) != len(k2):
        return False
    for (j1, w1), (j2, w2) in zip(k1, k2):
        if j1 != j2 or abs(w1 - w2) >= WEIGHT_EPS:
            return False
    return True


def find_seam_groups(
    positions_per_prim: List[np.ndarray],
    joints_per_prim: List[Optional[np.ndarray]],
    weights_per_prim: List[Optional[np.ndarray]],
) -> List[List[Tuple[int, int]]]:
    """Finds vertex groups across DIFFERENT primitives with |Δpos| < 1e-6 and identical JOINTS/WEIGHTS."""
    cell_size = 1e-4
    grid: Dict[
        Tuple[int, int, int],
        List[Tuple[int, int, np.ndarray, Optional[Tuple[Tuple[int, float], ...]]]],
    ] = {}

    for pi, pos in enumerate(positions_per_prim):
        jnt = joints_per_prim[pi]
        wgt = weights_per_prim[pi]
        for vi in range(pos.shape[0]):
            p = pos[vi]
            sk = (
                _canonical_skin_key(jnt[vi], wgt[vi])
                if (jnt is not None and wgt is not None)
                else None
            )
            cx = int(math.floor(float(p[0]) / cell_size))
            cy = int(math.floor(float(p[1]) / cell_size))
            cz = int(math.floor(float(p[2]) / cell_size))
            grid.setdefault((cx, cy, cz), []).append((pi, vi, p, sk))

    visited: Set[Tuple[int, int]] = set()
    seam_groups: List[List[Tuple[int, int]]] = []

    for pi, pos in enumerate(positions_per_prim):
        jnt = joints_per_prim[pi]
        wgt = weights_per_prim[pi]
        for vi in range(pos.shape[0]):
            if (pi, vi) in visited:
                continue
            p0 = pos[vi]
            sk0 = (
                _canonical_skin_key(jnt[vi], wgt[vi])
                if (jnt is not None and wgt is not None)
                else None
            )
            cx = int(math.floor(float(p0[0]) / cell_size))
            cy = int(math.floor(float(p0[1]) / cell_size))
            cz = int(math.floor(float(p0[2]) / cell_size))

            candidates: List[Tuple[int, int]] = [(pi, vi)]
            prim_set: Set[int] = {pi}
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        bucket = grid.get((cx + dx, cy + dy, cz + dz))
                        if not bucket:
                            continue
                        for pj, vj, pj_pos, skj in bucket:
                            if (pj, vj) == (pi, vi) or (pj, vj) in visited:
                                continue
                            if (
                                abs(float(p0[0] - pj_pos[0])) < POS_EPS
                                and abs(float(p0[1] - pj_pos[1])) < POS_EPS
                                and abs(float(p0[2] - pj_pos[2])) < POS_EPS
                            ):
                                if sk0 is None and skj is None:
                                    ok = True
                                elif sk0 is not None and skj is not None:
                                    ok = _skin_keys_match(sk0, skj)
                                else:
                                    ok = False
                                if ok:
                                    candidates.append((pj, vj))
                                    prim_set.add(pj)

            if len(prim_set) > 1:
                for item in candidates:
                    visited.add(item)
                seam_groups.append(candidates)

    return seam_groups


def weld_mesh_seams(
    gltf: Dict[str, Any],
    bin_blob: bytes,
    mesh_idx: int,
    normal_arrays: List[Optional[np.ndarray]],
    morph_normal_arrays: List[List[Optional[np.ndarray]]],
) -> int:
    """Welds base normals and morph NORMAL target deltas across primitive seams for one mesh.
    Returns the number of welded seam vertices.
    """
    mesh = gltf["meshes"][mesh_idx]
    prims = mesh.get("primitives", [])
    if len(prims) < 2:
        return 0

    pos_list: List[np.ndarray] = []
    jnt_list: List[Optional[np.ndarray]] = []
    wgt_list: List[Optional[np.ndarray]] = []
    for p in prims:
        attrs = p.get("attributes", {})
        pos_list.append(read_accessor(gltf, bin_blob, attrs["POSITION"]).astype(np.float32))
        jnt_list.append(
            read_accessor(gltf, bin_blob, attrs["JOINTS_0"]) if "JOINTS_0" in attrs else None
        )
        wgt_list.append(
            read_accessor(gltf, bin_blob, attrs["WEIGHTS_0"]).astype(np.float32)
            if "WEIGHTS_0" in attrs
            else None
        )

    groups = find_seam_groups(pos_list, jnt_list, wgt_list)
    if not groups:
        return 0

    orig_normals = [n.copy() if n is not None else None for n in normal_arrays]
    num_targets = len(morph_normal_arrays[0]) if morph_normal_arrays else 0

    welded_vert_count = 0
    for grp in groups:
        welded_vert_count += len(grp)

        # 1) Base NORMAL weld
        valid_base = [orig_normals[pi][vi] for pi, vi in grp if orig_normals[pi] is not None]
        if len(valid_base) == len(grp):
            avg_n = np.mean(np.stack(valid_base, axis=0).astype(np.float64), axis=0)
            norm_len = float(np.linalg.norm(avg_n))
            if norm_len > 1e-12:
                shared_n = (avg_n / norm_len).astype(np.float32)
            else:
                shared_n = valid_base[0].astype(np.float32)
            for pi, vi in grp:
                normal_arrays[pi][vi] = shared_n

            # 2) Morph NORMAL target delta weld
            for ti in range(num_targets):
                has_any = any(morph_normal_arrays[pi][ti] is not None for pi, _ in grp)
                if not has_any:
                    continue
                target_normals = []
                all_zero_delta = True
                for pi, vi in grp:
                    dn = (
                        morph_normal_arrays[pi][ti][vi]
                        if morph_normal_arrays[pi][ti] is not None
                        else np.zeros(3, dtype=np.float32)
                    )
                    if float(np.max(np.abs(dn))) > 0.0:
                        all_zero_delta = False
                    target_normals.append(
                        orig_normals[pi][vi].astype(np.float64) + dn.astype(np.float64)
                    )
                if all_zero_delta:
                    shared_dn = np.zeros(3, dtype=np.float32)
                else:
                    avg_tn = np.mean(np.stack(target_normals, axis=0), axis=0)
                    tn_len = float(np.linalg.norm(avg_tn))
                    if tn_len > 1e-12:
                        shared_tn = (avg_tn / tn_len).astype(np.float32)
                        shared_dn = (shared_tn - shared_n).astype(np.float32)
                    else:
                        dns = [
                            morph_normal_arrays[pi][ti][vi].astype(np.float64)
                            if morph_normal_arrays[pi][ti] is not None
                            else np.zeros(3, dtype=np.float64)
                            for pi, vi in grp
                        ]
                        shared_dn = np.mean(np.stack(dns, axis=0), axis=0).astype(np.float32)

                for pi, vi in grp:
                    if morph_normal_arrays[pi][ti] is not None:
                        morph_normal_arrays[pi][ti][vi] = shared_dn

    return welded_vert_count


# ---------------------------------------------------------------------------
# Step 2: Constant Animation Channel Removal
# ---------------------------------------------------------------------------

def _is_constant_channel(
    path: str, values: np.ndarray, interpolation: str
) -> Tuple[bool, Optional[np.ndarray]]:
    if interpolation == "CUBICSPLINE":
        n_keys = values.shape[0] // 3
        if n_keys == 0:
            return False, None
        reshaped = values.reshape(n_keys, 3, -1)
        in_t = reshaped[:, 0, :]
        vals = reshaped[:, 1, :]
        out_t = reshaped[:, 2, :]
        if np.max(np.abs(in_t)) >= CONST_EPS or np.max(np.abs(out_t)) >= CONST_EPS:
            return False, None
        values = vals

    if values.shape[0] == 0:
        return False, None

    if path == "rotation":
        ref = values[0].astype(np.float64)
        ref_norm = np.linalg.norm(ref)
        if ref_norm > 1e-12:
            ref = ref / ref_norm
        vals = values.astype(np.float64)
        norms = np.linalg.norm(vals, axis=-1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        vals = vals / norms
        dots = np.sum(vals * ref, axis=-1)
        aligned = np.where(dots[:, None] < 0.0, -vals, vals)
        if float(np.max(np.abs(aligned - ref))) < CONST_EPS:
            return True, ref.astype(np.float32)
        return False, None

    ref = values[0].astype(np.float64)
    if float(np.max(np.abs(values.astype(np.float64) - ref))) < CONST_EPS:
        return True, ref.astype(np.float32)
    return False, None


def _matches_static_trs(node: Dict[str, Any], path: str, const_val: np.ndarray) -> bool:
    if path == "translation":
        static = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        return float(np.max(np.abs(static - const_val.astype(np.float64)))) < CONST_EPS
    if path == "scale":
        static = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        return float(np.max(np.abs(static - const_val.astype(np.float64)))) < CONST_EPS
    if path == "rotation":
        static = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        sn = np.linalg.norm(static)
        if sn > 1e-12:
            static = static / sn
        c = const_val.astype(np.float64)
        if np.dot(static, c) < 0.0:
            static = -static
        return float(np.max(np.abs(static - c))) < CONST_EPS
    return False


def prune_constant_channels(gltf: Dict[str, Any], bin_blob: bytes) -> Dict[str, int]:
    """Removes constant TRS channels from non-SA_ animations targeting non-SA_ nodes."""
    nodes = gltf.get("nodes", [])
    animations = gltf.get("animations", [])

    target_counts: Dict[Tuple[int, str], int] = {}
    for anim in animations:
        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            if "node" in tgt and "path" in tgt:
                key = (tgt["node"], tgt["path"])
                target_counts[key] = target_counts.get(key, 0) + 1

    removed_equal = 0
    removed_written = 0

    for anim in animations:
        anim_name = anim.get("name", "")
        if anim_name.startswith("SA_"):
            continue

        samplers = anim.get("samplers", [])
        new_channels: List[Dict[str, Any]] = []

        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            if "node" not in tgt or tgt.get("path") not in ("translation", "rotation", "scale"):
                new_channels.append(ch)
                continue

            node_idx = tgt["node"]
            path = tgt["path"]
            node = nodes[node_idx]
            node_name = node.get("name", "")

            if node_name.startswith("SA_") or "matrix" in node:
                new_channels.append(ch)
                continue

            samp = samplers[ch["sampler"]]
            out_arr = read_accessor(gltf, bin_blob, samp["output"])
            interp = samp.get("interpolation", "LINEAR")
            is_const, const_val = _is_constant_channel(path, out_arr, interp)

            if not is_const or const_val is None:
                new_channels.append(ch)
                continue

            if _matches_static_trs(node, path, const_val):
                removed_equal += 1
            elif target_counts.get((node_idx, path), 0) == 1:
                node[path] = [float(x) for x in const_val.tolist()]
                removed_written += 1
            else:
                new_channels.append(ch)

        used_samplers: List[int] = []
        old_to_new: Dict[int, int] = {}
        for ch in new_channels:
            old_s = ch["sampler"]
            if old_s not in old_to_new:
                old_to_new[old_s] = len(used_samplers)
                used_samplers.append(old_s)
            ch["sampler"] = old_to_new[old_s]

        anim["channels"] = new_channels
        anim["samplers"] = [samplers[i] for i in used_samplers]

    return {
        "channels_removed_equal": removed_equal,
        "channels_removed_written_to_trs": removed_written,
        "channels_removed_total": removed_equal + removed_written,
    }


# ---------------------------------------------------------------------------
# Step 4: Compact Rebuild (drop unused accessors & bufferViews)
# ---------------------------------------------------------------------------

def _collect_used_accessors(gltf: Dict[str, Any]) -> Set[int]:
    used: Set[int] = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                used.add(prim["indices"])
            for acc_idx in prim.get("attributes", {}).values():
                used.add(acc_idx)
            for tgt in prim.get("targets", []):
                for acc_idx in tgt.values():
                    used.add(acc_idx)
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            used.add(skin["inverseBindMatrices"])
    for anim in gltf.get("animations", []):
        for samp in anim.get("samplers", []):
            used.add(samp["input"])
            used.add(samp["output"])
    return used


def _remap_accessor_refs(gltf: Dict[str, Any], old_to_new: Dict[int, int]) -> None:
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                prim["indices"] = old_to_new[prim["indices"]]
            for attr_name, acc_idx in list(prim.get("attributes", {}).items()):
                prim["attributes"][attr_name] = old_to_new[acc_idx]
            for tgt in prim.get("targets", []):
                for attr_name, acc_idx in list(tgt.items()):
                    tgt[attr_name] = old_to_new[acc_idx]
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = old_to_new[skin["inverseBindMatrices"]]
    for anim in gltf.get("animations", []):
        for samp in anim.get("samplers", []):
            samp["input"] = old_to_new[samp["input"]]
            samp["output"] = old_to_new[samp["output"]]


def _copy_raw_buffer_view(
    old_bvs: List[Dict[str, Any]],
    old_bin: bytes,
    old_bv_idx: int,
    builder: BufferBuilder,
    bv_cache: Dict[int, int],
) -> int:
    if old_bv_idx in bv_cache:
        return bv_cache[old_bv_idx]
    bv = old_bvs[old_bv_idx]
    bo = bv.get("byteOffset", 0)
    bl = bv["byteLength"]
    raw = old_bin[bo : bo + bl]
    new_idx = builder.add_bytes(
        raw,
        target=bv.get("target"),
        byte_stride=bv.get("byteStride"),
    )
    bv_cache[old_bv_idx] = new_idx
    return new_idx


# ---------------------------------------------------------------------------
# Main Optimization Pipeline
# ---------------------------------------------------------------------------

def optimize_glb(in_path: str, out_path: str) -> Dict[str, Any]:
    orig_gltf, orig_bin, bytes_before = load_glb(in_path)
    gltf = copy.deepcopy(orig_gltf)

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    animations = gltf.get("animations", [])

    # Identify skinned mesh nodes (athletes)
    skinned_mesh_nodes: List[Tuple[int, int, str]] = []
    for ni, node in enumerate(nodes):
        if "mesh" in node and "skin" in node:
            skinned_mesh_nodes.append((ni, node["mesh"], node.get("name", f"node_{ni}")))

    mesh_to_nodes: Dict[int, List[int]] = {}
    for ni, node in enumerate(nodes):
        if "mesh" in node:
            mesh_to_nodes.setdefault(node["mesh"], []).append(ni)

    # Step 1: Seam normal weld per athlete (skinned mesh node)
    mesh_normal_overrides: Dict[int, List[Optional[np.ndarray]]] = {}
    mesh_morph_normal_overrides: Dict[int, List[List[Optional[np.ndarray]]]] = {}
    seam_welded_per_athlete: Dict[str, int] = {}

    for ni, mi, node_name in skinned_mesh_nodes:
        mesh = meshes[mi]
        prims = mesh.get("primitives", [])
        nrm_arrays: List[Optional[np.ndarray]] = []
        morph_nrm_arrays: List[List[Optional[np.ndarray]]] = []

        for p in prims:
            attrs = p.get("attributes", {})
            if "NORMAL" in attrs:
                nrm_arrays.append(
                    read_accessor(orig_gltf, orig_bin, attrs["NORMAL"]).astype(np.float32)
                )
            else:
                nrm_arrays.append(None)

            p_morph_nrms: List[Optional[np.ndarray]] = []
            for tgt in p.get("targets", []):
                if "NORMAL" in tgt:
                    p_morph_nrms.append(
                        read_accessor(orig_gltf, orig_bin, tgt["NORMAL"]).astype(np.float32)
                    )
                else:
                    p_morph_nrms.append(None)
            morph_nrm_arrays.append(p_morph_nrms)

        welded = weld_mesh_seams(orig_gltf, orig_bin, mi, nrm_arrays, morph_nrm_arrays)
        seam_welded_per_athlete[node_name] = welded
        mesh_normal_overrides[mi] = nrm_arrays
        mesh_morph_normal_overrides[mi] = morph_nrm_arrays

    # Step 2: Constant animation channel pruning (non-SA_ only)
    ch_stats = prune_constant_channels(gltf, orig_bin)

    # Step 3: Prune zero-delta morph targets & prepare sparse NORMAL targets
    targets_removed_total = 0
    targets_removed_per_mesh: Dict[str, List[str]] = {}
    dense_normals_converted = 0
    normal_deltas_dropped = 0
    normal_targets_omitted = 0

    replaced_dense_accessors: Dict[int, Tuple[np.ndarray, str, int, Optional[int], bool]] = {}
    replaced_sparse_normal_targets: Dict[Tuple[int, int, int], np.ndarray] = {}

    for mi, mesh in enumerate(meshes):
        prims = mesh.get("primitives", [])
        if not prims:
            continue
        num_targets = len(prims[0].get("targets", []))
        if num_targets == 0:
            continue

        orig_target_names: Optional[List[str]] = None
        if isinstance(mesh.get("extras"), dict) and isinstance(
            mesh["extras"].get("targetNames"), list
        ):
            orig_target_names = mesh["extras"]["targetNames"]

        keep_indices: List[int] = []
        removed_names: List[str] = []

        for ti in range(num_targets):
            max_pos_delta = 0.0
            for p in prims:
                tgt = p["targets"][ti]
                if "POSITION" in tgt:
                    pos_delta = read_accessor(orig_gltf, orig_bin, tgt["POSITION"])
                    if pos_delta.size > 0:
                        d = float(np.max(np.abs(pos_delta)))
                        if d > max_pos_delta:
                            max_pos_delta = d
            if max_pos_delta <= ZERO_MORPH_EPS:
                targets_removed_total += 1
                tname = (
                    orig_target_names[ti]
                    if (orig_target_names and ti < len(orig_target_names))
                    else f"target_{ti}"
                )
                removed_names.append(tname)
            else:
                keep_indices.append(ti)

        if removed_names:
            targets_removed_per_mesh[mesh.get("name", f"mesh_{mi}")] = removed_names

        if len(keep_indices) != num_targets:
            for p in prims:
                p["targets"] = [p["targets"][ti] for ti in keep_indices]
            if "weights" in mesh:
                mesh["weights"] = [mesh["weights"][ti] for ti in keep_indices]
            if orig_target_names is not None:
                mesh["extras"]["targetNames"] = [orig_target_names[ti] for ti in keep_indices]
            for ni in mesh_to_nodes.get(mi, []):
                if "weights" in nodes[ni]:
                    nodes[ni]["weights"] = [nodes[ni]["weights"][ti] for ti in keep_indices]
            if mi in mesh_morph_normal_overrides:
                mesh_morph_normal_overrides[mi] = [
                    [prim_list[ti] for ti in keep_indices]
                    for prim_list in mesh_morph_normal_overrides[mi]
                ]

            target_node_set = set(mesh_to_nodes.get(mi, []))
            for anim in animations:
                if anim.get("name", "").startswith("SA_"):
                    continue
                for ch in anim.get("channels", []):
                    tgt = ch.get("target", {})
                    if tgt.get("path") == "weights" and tgt.get("node") in target_node_set:
                        node_name = nodes[tgt["node"]].get("name", "")
                        if node_name.startswith("SA_"):
                            continue
                        samp = anim["samplers"][ch["sampler"]]
                        out_acc_idx = samp["output"]
                        out_vals = read_accessor(orig_gltf, orig_bin, out_acc_idx).astype(
                            np.float32
                        )
                        interp = samp.get("interpolation", "LINEAR")
                        in_count = gltf["accessors"][samp["input"]]["count"]
                        if interp == "CUBICSPLINE":
                            reshaped = out_vals.reshape(in_count, 3, num_targets)
                            pruned = reshaped[:, :, keep_indices].reshape(-1)
                        else:
                            reshaped = out_vals.reshape(in_count, num_targets)
                            pruned = reshaped[:, keep_indices].reshape(-1)
                        new_acc_placeholder = len(gltf["accessors"])
                        gltf["accessors"].append(
                            {"componentType": 5126, "count": int(pruned.size), "type": "SCALAR"}
                        )
                        replaced_dense_accessors[new_acc_placeholder] = (
                            pruned,
                            "SCALAR",
                            5126,
                            None,
                            False,
                        )
                        samp["output"] = new_acc_placeholder

        for pi, p in enumerate(prims):
            if mi in mesh_normal_overrides and mesh_normal_overrides[mi][pi] is not None:
                nrm_acc_idx = p["attributes"]["NORMAL"]
                replaced_dense_accessors[nrm_acc_idx] = (
                    mesh_normal_overrides[mi][pi],
                    "VEC3",
                    5126,
                    34962,
                    False,
                )

            for new_ti, tgt in enumerate(p.get("targets", [])):
                if "NORMAL" not in tgt:
                    continue
                orig_n_acc = orig_gltf["accessors"][tgt["NORMAL"]]
                if "sparse" not in orig_n_acc:
                    dense_normals_converted += 1

                if (
                    mi in mesh_morph_normal_overrides
                    and mesh_morph_normal_overrides[mi][pi][new_ti] is not None
                ):
                    dn_arr = mesh_morph_normal_overrides[mi][pi][new_ti]
                else:
                    dn_arr = read_accessor(orig_gltf, orig_bin, tgt["NORMAL"]).astype(np.float32)

                replaced_sparse_normal_targets[(mi, pi, new_ti)] = dn_arr

    # Step 4: Rebuild compact binary buffer & accessors
    builder = BufferBuilder()
    new_accessors: List[Dict[str, Any]] = []
    staging = {"accessors": new_accessors}

    synthesized_morph_normals: Dict[Tuple[int, int, int], Optional[int]] = {}
    for (mi, pi, new_ti), dn_arr in replaced_sparse_normal_targets.items():
        mags = np.linalg.norm(dn_arr.astype(np.float64), axis=-1)
        nonzero_before = int(np.count_nonzero(mags > 0.0))
        keep_idx = np.flatnonzero(mags >= NORMAL_DELTA_DROP)
        normal_deltas_dropped += max(0, nonzero_before - int(keep_idx.size))

        if keep_idx.size == 0:
            synthesized_morph_normals[(mi, pi, new_ti)] = None
            normal_targets_omitted += 1
        else:
            new_acc_i = create_sparse_vec3_accessor(
                staging,
                builder,
                total_count=dn_arr.shape[0],
                indices=keep_idx,
                values=dn_arr[keep_idx],
                include_minmax=False,
            )
            synthesized_morph_normals[(mi, pi, new_ti)] = new_acc_i

    for (mi, pi, new_ti) in replaced_sparse_normal_targets.keys():
        meshes[mi]["primitives"][pi]["targets"][new_ti].pop("NORMAL", None)

    used_old_accessors = sorted(_collect_used_accessors(gltf))
    old_bvs = orig_gltf.get("bufferViews", [])
    old_accs = gltf["accessors"]

    old_to_new_acc: Dict[int, int] = {}
    bv_copy_cache: Dict[int, int] = {}

    for old_idx in used_old_accessors:
        if old_idx in replaced_dense_accessors:
            arr, acc_type, comp_type, target, include_mm = replaced_dense_accessors[old_idx]
            new_idx = create_dense_accessor(
                staging,
                builder,
                arr,
                acc_type=acc_type,
                comp_type=comp_type,
                target=target,
                include_minmax=include_mm,
            )
            old_to_new_acc[old_idx] = new_idx
        else:
            acc_copy = copy.deepcopy(old_accs[old_idx])
            if "bufferView" in acc_copy:
                acc_copy["bufferView"] = _copy_raw_buffer_view(
                    old_bvs, orig_bin, acc_copy["bufferView"], builder, bv_copy_cache
                )
            if "sparse" in acc_copy:
                sp = acc_copy["sparse"]
                sp["indices"]["bufferView"] = _copy_raw_buffer_view(
                    old_bvs, orig_bin, sp["indices"]["bufferView"], builder, bv_copy_cache
                )
                sp["values"]["bufferView"] = _copy_raw_buffer_view(
                    old_bvs, orig_bin, sp["values"]["bufferView"], builder, bv_copy_cache
                )
            new_idx = len(new_accessors)
            new_accessors.append(acc_copy)
            old_to_new_acc[old_idx] = new_idx

    _remap_accessor_refs(gltf, old_to_new_acc)

    for (mi, pi, new_ti), new_acc_i in synthesized_morph_normals.items():
        if new_acc_i is not None:
            meshes[mi]["primitives"][pi]["targets"][new_ti]["NORMAL"] = new_acc_i

    gltf["accessors"] = new_accessors
    gltf["bufferViews"] = builder.buffer_views
    out_bin = builder.to_bytes()
    bytes_after = save_glb(out_path, gltf, out_bin)

    return {
        "input_path": in_path,
        "output_path": out_path,
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "bytes_saved": bytes_before - bytes_after,
        "size_reduction_pct": round((bytes_before - bytes_after) * 100.0 / bytes_before, 2),
        "accessors_before": len(orig_gltf.get("accessors", [])),
        "accessors_after": len(gltf["accessors"]),
        "buffer_views_before": len(orig_gltf.get("bufferViews", [])),
        "buffer_views_after": len(gltf["bufferViews"]),
        **ch_stats,
        "morph_targets_removed": targets_removed_total,
        "morph_targets_removed_per_mesh": targets_removed_per_mesh,
        "dense_normal_targets_converted": dense_normals_converted,
        "morph_normal_deltas_dropped": normal_deltas_dropped,
        "morph_normal_targets_omitted_all_small": normal_targets_omitted,
        "seam_vertices_welded_per_athlete": seam_welded_per_athlete,
    }


# ---------------------------------------------------------------------------
# Step 5: Self-Test Verification (TRS + Full LBS & Morphs at Every Key Time)
# ---------------------------------------------------------------------------

def _quat_to_mat4(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _trs_to_mat4(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = _quat_to_mat4(r)
    m[:3, 0] *= float(s[0])
    m[:3, 1] *= float(s[1])
    m[:3, 2] *= float(s[2])
    m[:3, 3] = t.astype(np.float64)
    return m


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = q0.astype(np.float64)
    b = q1.astype(np.float64)
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an > 1e-12:
        a = a / an
    if bn > 1e-12:
        b = b / bn
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + alpha * (b - a)
        return out / np.linalg.norm(out)
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    sin0 = math.sin(theta0)
    theta = theta0 * alpha
    s0 = math.sin(theta0 - theta) / sin0
    s1 = math.sin(theta) / sin0
    return s0 * a + s1 * b


def _sample_channel(
    times: np.ndarray,
    values: np.ndarray,
    t: float,
    path: str,
    interpolation: str,
    num_weights: int = 1,
) -> np.ndarray:
    n = int(times.shape[0])
    if n == 0:
        raise ValueError("Empty animation sampler")
    if path == "weights":
        if interpolation == "CUBICSPLINE":
            vals = values.reshape(n, 3, num_weights)[:, 1, :]
        else:
            vals = values.reshape(n, num_weights)
    else:
        if interpolation == "CUBICSPLINE":
            vals = values.reshape(n, 3, -1)[:, 1, :]
        else:
            vals = values

    if t <= float(times[0]):
        return vals[0].astype(np.float64)
    if t >= float(times[-1]):
        return vals[-1].astype(np.float64)

    hi = int(np.searchsorted(times, t, side="right"))
    lo = max(0, hi - 1)
    if hi >= n:
        return vals[-1].astype(np.float64)
    t0 = float(times[lo])
    t1 = float(times[hi])
    if abs(t - t0) < 1e-9 or interpolation == "STEP" or t1 <= t0:
        return vals[lo].astype(np.float64)
    alpha = (t - t0) / (t1 - t0)
    if path == "rotation":
        return _slerp(vals[lo], vals[hi], alpha)
    return (1.0 - alpha) * vals[lo].astype(np.float64) + alpha * vals[hi].astype(np.float64)


class GLBSceneEvaluator:
    """Exact CPU evaluator for glTF 2.0 animations, hierarchy, morph targets, and LBS skinning."""

    def __init__(self, path: str) -> None:
        self.gltf, self.bin_blob, self.byte_length = load_glb(path)
        self.nodes = self.gltf.get("nodes", [])
        self.meshes = self.gltf.get("meshes", [])
        self.skins = self.gltf.get("skins", [])
        self.animations = self.gltf.get("animations", [])

        self.parents: List[Optional[int]] = [None] * len(self.nodes)
        for pi, node in enumerate(self.nodes):
            for ci in node.get("children", []):
                self.parents[ci] = pi

        self.anim_channels: List[Tuple[int, str, str, np.ndarray, np.ndarray, int]] = []
        all_times: List[float] = []
        for anim in self.animations:
            samplers = anim.get("samplers", [])
            for ch in anim.get("channels", []):
                tgt = ch.get("target", {})
                if "node" not in tgt or "path" not in tgt:
                    continue
                ni = tgt["node"]
                path = tgt["path"]
                samp = samplers[ch["sampler"]]
                times = read_accessor(self.gltf, self.bin_blob, samp["input"]).astype(np.float64)
                vals = read_accessor(self.gltf, self.bin_blob, samp["output"]).astype(np.float64)
                interp = samp.get("interpolation", "LINEAR")
                nw = 1
                if path == "weights":
                    mi = self.nodes[ni]["mesh"]
                    nw = len(self.meshes[mi]["primitives"][0].get("targets", []))
                self.anim_channels.append((ni, path, interp, times, vals, nw))
                all_times.extend(times.tolist())

        sorted_t = sorted(all_times)
        unique_t: List[float] = []
        for tv in sorted_t:
            if not unique_t or abs(tv - unique_t[-1]) > 1e-7:
                unique_t.append(tv)
        self.key_times = unique_t if unique_t else [0.0]

        self.skin_ibms: List[np.ndarray] = []
        for skin in self.skins:
            if "inverseBindMatrices" in skin:
                raw = read_accessor(
                    self.gltf, self.bin_blob, skin["inverseBindMatrices"]
                ).astype(np.float64)
                ibms = raw.reshape(-1, 4, 4).transpose(0, 2, 1)
            else:
                ibms = np.broadcast_to(
                    np.eye(4, dtype=np.float64), (len(skin["joints"]), 4, 4)
                ).copy()
            self.skin_ibms.append(ibms)

        self.skinned_prims: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for ni, node in enumerate(self.nodes):
            if "mesh" in node and "skin" in node:
                mi = node["mesh"]
                for pi, prim in enumerate(self.meshes[mi].get("primitives", [])):
                    attrs = prim["attributes"]
                    pos = read_accessor(self.gltf, self.bin_blob, attrs["POSITION"]).astype(
                        np.float64
                    )
                    jnt = read_accessor(self.gltf, self.bin_blob, attrs["JOINTS_0"]).astype(
                        np.int64
                    )
                    wgt = read_accessor(self.gltf, self.bin_blob, attrs["WEIGHTS_0"]).astype(
                        np.float64
                    )
                    pos_deltas = [
                        read_accessor(self.gltf, self.bin_blob, t["POSITION"]).astype(np.float64)
                        if "POSITION" in t
                        else np.zeros_like(pos)
                        for t in prim.get("targets", [])
                    ]
                    self.skinned_prims[(ni, pi)] = {
                        "mesh": mi,
                        "skin": node["skin"],
                        "pos": pos,
                        "jnt": jnt,
                        "wgt": wgt,
                        "pos_deltas": pos_deltas,
                    }

    def evaluate_local_trs(
        self, t: float
    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[int, np.ndarray]]:
        trs_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        weights_map: Dict[int, np.ndarray] = {}

        for ni, node in enumerate(self.nodes):
            tr = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            ro = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
            rn = np.linalg.norm(ro)
            if rn > 1e-12:
                ro = ro / rn
            sc = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
            trs_list.append((tr, ro, sc))
            if "mesh" in node:
                mi = node["mesh"]
                if "weights" in node:
                    weights_map[ni] = np.array(node["weights"], dtype=np.float64)
                elif "weights" in self.meshes[mi]:
                    weights_map[ni] = np.array(self.meshes[mi]["weights"], dtype=np.float64)

        for ni, path, interp, times, vals, nw in self.anim_channels:
            val = _sample_channel(times, vals, t, path, interp, num_weights=nw)
            tr, ro, sc = trs_list[ni]
            if path == "translation":
                trs_list[ni] = (val, ro, sc)
            elif path == "rotation":
                rn = np.linalg.norm(val)
                trs_list[ni] = (tr, val / rn if rn > 1e-12 else val, sc)
            elif path == "scale":
                trs_list[ni] = (tr, ro, val)
            elif path == "weights":
                weights_map[ni] = val

        return trs_list, weights_map

    def evaluate_world_matrices(
        self, trs_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> List[np.ndarray]:
        n = len(self.nodes)
        local_mats = [_trs_to_mat4(t, r, s) for (t, r, s) in trs_list]
        world_mats: List[Optional[np.ndarray]] = [None] * n

        def get_world(idx: int) -> np.ndarray:
            if world_mats[idx] is not None:
                return world_mats[idx]  # type: ignore[return-value]
            p = self.parents[idx]
            if p is None:
                world_mats[idx] = local_mats[idx]
            else:
                world_mats[idx] = get_world(p) @ local_mats[idx]
            return world_mats[idx]  # type: ignore[return-value]

        for i in range(n):
            get_world(i)
        return world_mats  # type: ignore[return-value]

    def evaluate_skinned_positions(
        self,
        world_mats: List[np.ndarray],
        weights_map: Dict[int, np.ndarray],
    ) -> Dict[Tuple[int, int], np.ndarray]:
        out: Dict[Tuple[int, int], np.ndarray] = {}
        for key, pdata in self.skinned_prims.items():
            ni, _pi = key
            skin_idx = pdata["skin"]
            joints = self.skins[skin_idx]["joints"]
            ibms = self.skin_ibms[skin_idx]

            joint_mats = np.empty((len(joints), 4, 4), dtype=np.float64)
            for ji, jnode in enumerate(joints):
                joint_mats[ji] = world_mats[jnode] @ ibms[ji]

            pos = pdata["pos"].copy()
            deltas = pdata["pos_deltas"]
            if deltas:
                w = weights_map.get(ni)
                if w is not None:
                    for ti, dpos in enumerate(deltas):
                        wt = float(w[ti])
                        if abs(wt) > 0.0:
                            pos += wt * dpos

            n_verts = pos.shape[0]
            pos_h = np.concatenate([pos, np.ones((n_verts, 1), dtype=np.float64)], axis=1)
            jnt = pdata["jnt"]
            wgt = pdata["wgt"]

            blended = np.zeros((n_verts, 4, 4), dtype=np.float64)
            for r in range(4):
                blended += wgt[:, r, None, None] * joint_mats[jnt[:, r]]

            skinned_h = np.einsum("vij,vj->vi", blended, pos_h)
            out[key] = skinned_h[:, :3]
        return out


def verify_glb_equivalence(in_path: str, out_path: str) -> Dict[str, Any]:
    before = GLBSceneEvaluator(in_path)
    after = GLBSceneEvaluator(out_path)

    sa_nodes_before = sum(1 for n in before.nodes if n.get("name", "").startswith("SA_"))
    sa_nodes_after = sum(1 for n in after.nodes if n.get("name", "").startswith("SA_"))
    sa_clips_before = sum(1 for a in before.animations if a.get("name", "").startswith("SA_"))
    sa_clips_after = sum(1 for a in after.animations if a.get("name", "").startswith("SA_"))

    if len(before.nodes) != len(after.nodes):
        raise AssertionError(f"Node count mismatch: {len(before.nodes)} vs {len(after.nodes)}")

    ext_used_ok = before.gltf.get("extensionsUsed") == after.gltf.get("extensionsUsed")
    ext_req_ok = before.gltf.get("extensionsRequired") == after.gltf.get("extensionsRequired")
    all_bv_aligned = all(
        bv.get("byteOffset", 0) % 4 == 0 for bv in after.gltf.get("bufferViews", [])
    )

    max_t_diff = 0.0
    max_r_diff = 0.0
    max_s_diff = 0.0
    max_vertex_pos_diff_m = 0.0

    for t in before.key_times:
        trs_b, w_b = before.evaluate_local_trs(t)
        trs_a, w_a = after.evaluate_local_trs(t)

        for (tb, rb, sb), (ta, ra, sa) in zip(trs_b, trs_a):
            max_t_diff = max(max_t_diff, float(np.max(np.abs(tb - ta))))
            ra_aligned = -ra if float(np.dot(rb, ra)) < 0.0 else ra
            max_r_diff = max(max_r_diff, float(np.max(np.abs(rb - ra_aligned))))
            max_s_diff = max(max_s_diff, float(np.max(np.abs(sb - sa))))

        wm_b = before.evaluate_world_matrices(trs_b)
        wm_a = after.evaluate_world_matrices(trs_a)
        verts_b = before.evaluate_skinned_positions(wm_b, w_b)
        verts_a = after.evaluate_skinned_positions(wm_a, w_a)

        for key in verts_b:
            dists = np.linalg.norm(verts_b[key] - verts_a[key], axis=-1)
            dmax = float(np.max(dists))
            if dmax > max_vertex_pos_diff_m:
                max_vertex_pos_diff_m = dmax

    max_trs_diff = max(max_t_diff, max_r_diff, max_s_diff)
    sa_unchanged = (sa_nodes_before == sa_nodes_after) and (sa_clips_before == sa_clips_after)
    passed = (
        max_trs_diff < 1e-6
        and max_vertex_pos_diff_m < 1e-5
        and sa_unchanged
        and ext_used_ok
        and ext_req_ok
        and all_bv_aligned
    )

    return {
        "parsed_ok": True,
        "key_times_tested": len(before.key_times),
        "max_local_translation_diff": max_t_diff,
        "max_local_rotation_diff": max_r_diff,
        "max_local_scale_diff": max_s_diff,
        "max_local_trs_diff": max_trs_diff,
        "max_skinned_vertex_pos_diff_m": max_vertex_pos_diff_m,
        "sa_nodes_before": sa_nodes_before,
        "sa_nodes_after": sa_nodes_after,
        "sa_clips_before": sa_clips_before,
        "sa_clips_after": sa_clips_after,
        "sa_counts_unchanged": sa_unchanged,
        "extensions_preserved": ext_used_ok and ext_req_ok,
        "all_buffer_views_4byte_aligned": all_bv_aligned,
        "passed": passed,
    }


def main(argv: List[str]) -> int:
    if len(argv) != 4:
        print("Usage: python glb_optimize.py in.glb out.glb report.json", file=sys.stderr)
        return 2

    in_path, out_path, report_path = argv[1], argv[2], argv[3]
    opt_report = optimize_glb(in_path, out_path)
    verify_report = verify_glb_equivalence(in_path, out_path)

    full_report = {
        "optimization": opt_report,
        "verification": verify_report,
    }

    report_dir = os.path.dirname(os.path.abspath(report_path))
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("=== GLB Optimize Report ===")
    print(
        f"Bytes: {opt_report['bytes_before']:,} -> {opt_report['bytes_after']:,} "
        f"(saved {opt_report['bytes_saved']:,} bytes / {opt_report['size_reduction_pct']:.2f}%)"
    )
    print(
        f"Accessors: {opt_report['accessors_before']} -> {opt_report['accessors_after']} | "
        f"BufferViews: {opt_report['buffer_views_before']} -> {opt_report['buffer_views_after']}"
    )
    print(
        f"Channels removed: {opt_report['channels_removed_total']} "
        f"(equal={opt_report['channels_removed_equal']}, written_to_TRS={opt_report['channels_removed_written_to_trs']})"
    )
    print(
        f"Morph targets removed: {opt_report['morph_targets_removed']} "
        f"({opt_report['morph_targets_removed_per_mesh']})"
    )
    print(
        f"Dense NORMAL targets -> sparse: {opt_report['dense_normal_targets_converted']} | "
        f"Normal deltas dropped (<{NORMAL_DELTA_DROP}): {opt_report['morph_normal_deltas_dropped']} | "
        f"NORMAL targets omitted (all <{NORMAL_DELTA_DROP}): {opt_report['morph_normal_targets_omitted_all_small']}"
    )
    print(f"Seam vertices welded per athlete: {opt_report['seam_vertices_welded_per_athlete']}")
    print("=== Self-Test Verification ===")
    print(f"Key times evaluated: {verify_report['key_times_tested']}")
    print(
        f"Max local TRS diff: {verify_report['max_local_trs_diff']:.3e} "
        f"(T={verify_report['max_local_translation_diff']:.3e}, "
        f"R={verify_report['max_local_rotation_diff']:.3e}, "
        f"S={verify_report['max_local_scale_diff']:.3e}) [limit < 1e-6]"
    )
    print(
        f"Max skinned vertex position diff (LBS + morphs): "
        f"{verify_report['max_skinned_vertex_pos_diff_m']:.3e} m [limit < 1e-5 m]"
    )
    print(
        f"Parsed OK: {verify_report['parsed_ok']} | "
        f"SA_ nodes: {verify_report['sa_nodes_before']} -> {verify_report['sa_nodes_after']} | "
        f"SA_ clips: {verify_report['sa_clips_before']} -> {verify_report['sa_clips_after']} | "
        f"Extensions preserved: {verify_report['extensions_preserved']} | "
        f"4B aligned: {verify_report['all_buffer_views_4byte_aligned']}"
    )
    print(f"SELF-TEST PASSED: {verify_report['passed']}")

    return 0 if verify_report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
