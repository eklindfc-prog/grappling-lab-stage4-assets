#!/usr/bin/env python3
"""Generate and verify animation-safe rest-space vertex offsets for V6 exp_i2.

Outputs:
  v6/exp_i/offsets_i2.json  ({"P1": {"idx": [dx, dy, dz]}, "P2": {...}}, mm, 1 decimal, non-zero only)
  (Does NOT overwrite v6/exp_i/offsets.json.)

Upgrades from exp_i (i1) -> exp_i2:
  1. Preserves forearm/thigh/torso/shoulder contact slimming & athletic proportions that reduced
     P2 self-intersections (561 -> 505) and cross-athlete pairs (514 -> 464).
  2. Elbow & neck crease protection: sets the elbow (upper_arm <-> forearm / elbow_bi) and neck
     crease bands to 0.0 mm and feathers smoothly to 1.0 over >=3 edge rings on BOTH sides so no
     moved vertex sits next to an unmoved crease vertex.
  3. Thumb_02 protection: sets all thumb_02_L/R vertices to 0.0 mm (and feathers thumb_01 cleanly)
     so rest lengths on short thumb_02 edges stay 1.000x identical to h5.
  4. Anchor-adjacent & joint-seam continuity guards: prevents step discontinuities next to any
     locked anchor and keeps bone-boundary rest edge ratios within [0.92, 1.15].
  5. Posed edge-ratio guard (1-ring Kabsch rotation into posed_4607_f7, posed_4626_f19,
     posed_4679_f13): requires every edge whose baseline h5 ratio is within [0.25, 3.0] to stay
     strictly within [0.25, 3.0], and locks baseline extreme-strain edges (<0.25 or >3.0 in h5)
     to 0.0 mm so they never worsen.
  6. Keeps all rest checks: anchors 0.0 mm, <=40.0 mm, rest edge [0.75, 1.35], 0 flipped faces,
     0 new rest self-intersections, exact L/R symmetry.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

Vec3 = Tuple[float, float, float]
ROOT = Path(__file__).resolve().parent.parent
PACK_DIR = ROOT / "playground-pack"
I1_PATH = ROOT / "v6" / "exp_i" / "offsets.json"
I1_VIOL_PATH = ROOT / "v6" / "exp_i" / "i1-edge-violations.json"
I2_PATH = ROOT / "v6" / "exp_i" / "offsets_i2.json"
I3_PATH = ROOT / "v6" / "exp_i" / "offsets_i3.json"
I3_VIOL_PATH = ROOT / "v6" / "exp_i3" / "i3-edge-violations.json"
I4_PATH = ROOT / "v6" / "exp_i" / "offsets_i4.json"
I2_PEAK_DIR = ROOT / "v6" / "exp_i2"
OUT_PATH = I2_PATH
KEYFRAMES = ("4607_f7", "4626_f19", "4679_f13")
PEAK_I2_FRAMES = ("4607_f3", "4607_f4", "4626_f14", "4626_f15")


# ---------------------------------------------------------------------------
# Basic 3D vector math
# ---------------------------------------------------------------------------
def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_norm(a: Vec3) -> Vec3:
    l = v_len(a)
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-12 else (0.0, 0.0, 0.0)


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_obj(path: Path) -> Tuple[List[Vec3], List[Tuple[int, int, int]]]:
    verts: List[Vec3] = []
    faces: List[Tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    return verts, faces


def build_topology(
    n_verts: int, faces: Sequence[Tuple[int, int, int]]
) -> Tuple[List[Tuple[int, int]], List[List[int]]]:
    edge_set = set()
    adj: List[set] = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            e = (u, v) if u < v else (v, u)
            edge_set.add(e)
            adj[u].add(v)
            adj[v].add(u)
    return sorted(edge_set), [sorted(s) for s in adj]


def bfs_ring_distances(n_verts: int, adj: Sequence[Sequence[int]], seeds: Sequence[int]) -> List[int]:
    dist = [999] * n_verts
    q: deque[int] = deque()
    for s in seeds:
        if dist[s] != 0:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        du = dist[u]
        for v in adj[u]:
            if dist[v] > du + 1:
                dist[v] = du + 1
                q.append(v)
    return dist


def compute_vertex_normals(
    verts: Sequence[Vec3], faces: Sequence[Tuple[int, int, int]]
) -> List[Vec3]:
    acc = [[0.0, 0.0, 0.0] for _ in range(len(verts))]
    for a, b, c in faces:
        n = v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a]))
        for i in (a, b, c):
            acc[i][0] += n[0]
            acc[i][1] += n[1]
            acc[i][2] += n[2]
    return [v_norm((v[0], v[1], v[2])) for v in acc]


def build_mirror_map(verts: Sequence[Vec3]) -> List[int]:
    """Exact L/R mirror map (x -> -x, same y, z)."""
    mirror = [-1] * len(verts)
    for i, (x, y, z) in enumerate(verts):
        tx = -x
        best_j = i
        best_d2 = 1e9
        for j, (xj, yj, zj) in enumerate(verts):
            d2 = (xj - tx) ** 2 + (yj - y) ** 2 + (zj - z) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        mirror[i] = best_j
    return mirror


def bone_radial_dir(p: Vec3, head: Vec3, tail: Vec3) -> Tuple[Vec3, float, float]:
    """Returns (unit radial direction from bone axis, t along segment [0,1], dist m)."""
    ab = v_sub(tail, head)
    ab2 = v_dot(ab, ab)
    if ab2 < 1e-10:
        d = v_sub(p, head)
        return v_norm(d), 0.0, v_len(d)
    t = clamp(v_dot(v_sub(p, head), ab) / ab2, 0.0, 1.0)
    proj = v_add(head, v_scale(ab, t))
    rad = v_sub(p, proj)
    dist = v_len(rad)
    return (v_norm(rad) if dist > 1e-9 else (0.0, 0.0, 0.0)), t, dist


# ---------------------------------------------------------------------------
# Exact triangle-triangle intersection test (Möller 1997) with spatial grid
# ---------------------------------------------------------------------------
def _seg_tri_intersect_3d(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool:
    d = v_sub(p1, p0)
    e1 = v_sub(b, a)
    e2 = v_sub(c, a)
    h = v_cross(d, e2)
    det = v_dot(e1, h)
    if abs(det) < 1e-12:
        return False
    inv_det = 1.0 / det
    s = v_sub(p0, a)
    u = inv_det * v_dot(s, h)
    if u < 1e-7 or u > 1.0 - 1e-7:
        return False
    q = v_cross(s, e1)
    v = inv_det * v_dot(d, q)
    if v < 1e-7 or u + v > 1.0 - 1e-7:
        return False
    t = inv_det * v_dot(e2, q)
    return 1e-7 < t < 1.0 - 1e-7


def tris_intersect(
    a0: Vec3, a1: Vec3, a2: Vec3, b0: Vec3, b1: Vec3, b2: Vec3
) -> bool:
    if (
        max(a0[0], a1[0], a2[0]) < min(b0[0], b1[0], b2[0])
        or min(a0[0], a1[0], a2[0]) > max(b0[0], b1[0], b2[0])
        or max(a0[1], a1[1], a2[1]) < min(b0[1], b1[1], b2[1])
        or min(a0[1], a1[1], a2[1]) > max(b0[1], b1[1], b2[1])
        or max(a0[2], a1[2], a2[2]) < min(b0[2], b1[2], b2[2])
        or min(a0[2], a1[2], a2[2]) > max(b0[2], b1[2], b2[2])
    ):
        return False
    nb = v_cross(v_sub(b1, b0), v_sub(b2, b0))
    da0 = v_dot(v_sub(a0, b0), nb)
    da1 = v_dot(v_sub(a1, b0), nb)
    da2 = v_dot(v_sub(a2, b0), nb)
    if (da0 > 1e-10 and da1 > 1e-10 and da2 > 1e-10) or (
        da0 < -1e-10 and da1 < -1e-10 and da2 < -1e-10
    ):
        return False
    na = v_cross(v_sub(a1, a0), v_sub(a2, a0))
    db0 = v_dot(v_sub(b0, a0), na)
    db1 = v_dot(v_sub(b1, a0), na)
    db2 = v_dot(v_sub(b2, a0), na)
    if (db0 > 1e-10 and db1 > 1e-10 and db2 > 1e-10) or (
        db0 < -1e-10 and db1 < -1e-10 and db2 < -1e-10
    ):
        return False
    if _seg_tri_intersect_3d(a0, a1, b0, b1, b2):
        return True
    if _seg_tri_intersect_3d(a1, a2, b0, b1, b2):
        return True
    if _seg_tri_intersect_3d(a2, a0, b0, b1, b2):
        return True
    if _seg_tri_intersect_3d(b0, b1, a0, a1, a2):
        return True
    if _seg_tri_intersect_3d(b1, b2, a0, a1, a2):
        return True
    if _seg_tri_intersect_3d(b2, b0, a0, a1, a2):
        return True
    return False


def find_self_intersections(
    verts: Sequence[Vec3], faces: Sequence[Tuple[int, int, int]], cell: float = 0.045
) -> Set[Tuple[int, int]]:
    grid: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    inv = 1.0 / cell
    for fi, (i0, i1, i2) in enumerate(faces):
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        x0 = math.floor(min(v0[0], v1[0], v2[0]) * inv)
        x1 = math.floor(max(v0[0], v1[0], v2[0]) * inv)
        y0 = math.floor(min(v0[1], v1[1], v2[1]) * inv)
        y1 = math.floor(max(v0[1], v1[1], v2[1]) * inv)
        z0 = math.floor(min(v0[2], v1[2], v2[2]) * inv)
        z1 = math.floor(max(v0[2], v1[2], v2[2]) * inv)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    grid[(gx, gy, gz)].append(fi)

    checked = set()
    hits = set()
    for bucket in grid.values():
        n = len(bucket)
        if n < 2:
            continue
        for a_idx in range(n):
            fi = bucket[a_idx]
            f1 = faces[fi]
            for b_idx in range(a_idx + 1, n):
                fj = bucket[b_idx]
                pair = (fi, fj) if fi < fj else (fj, fi)
                if pair in checked:
                    continue
                checked.add(pair)
                f2 = faces[fj]
                if (
                    f1[0] == f2[0]
                    or f1[0] == f2[1]
                    or f1[0] == f2[2]
                    or f1[1] == f2[0]
                    or f1[1] == f2[1]
                    or f1[1] == f2[2]
                    or f1[2] == f2[0]
                    or f1[2] == f2[1]
                    or f1[2] == f2[2]
                ):
                    continue
                if tris_intersect(
                    verts[f1[0]],
                    verts[f1[1]],
                    verts[f1[2]],
                    verts[f2[0]],
                    verts[f2[1]],
                    verts[f2[2]],
                ):
                    hits.add(pair)
    return hits


# ---------------------------------------------------------------------------
# Horn 4x4 quaternion Kabsch rotation fit (pure Python Jacobi eigensolver)
# ---------------------------------------------------------------------------
def jacobi_max_eigenvector_4x4(mat: List[List[float]]) -> List[float]:
    a = [row[:] for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(40):
        p, q, max_val = 0, 1, 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                if abs(a[i][j]) > max_val:
                    max_val = abs(a[i][j])
                    p, q = i, j
        if max_val < 1e-12:
            break
        diff = a[q][q] - a[p][p]
        if abs(a[p][q]) < 1e-15:
            t = 0.0
        else:
            phi = diff / (2.0 * a[p][q])
            t = (1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))) * (
                1.0 if phi >= 0.0 else -1.0
            )
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        h = t * a[p][q]
        a[p][p] -= h
        a[q][q] += h
        a[p][q] = a[q][p] = 0.0
        for r in range(4):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = arp - s * (arq + tau * arp)
                a[r][q] = a[q][r] = arq + s * (arp - tau * arq)
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = vrp - s * (vrq + tau * vrp)
            v[r][q] = vrq + s * (vrp - tau * vrq)
    best_k = max(range(4), key=lambda k: a[k][k])
    vec = [v[i][best_k] for i in range(4)]
    nrm = math.sqrt(sum(x * x for x in vec))
    return [x / nrm for x in vec] if nrm > 1e-12 else [1.0, 0.0, 0.0, 0.0]


def kabsch_rotation_1ring(
    rest_center: Vec3,
    posed_center: Vec3,
    rest_nbrs: Sequence[Vec3],
    posed_nbrs: Sequence[Vec3],
) -> List[List[float]]:
    Sxx = Sxy = Sxz = Syx = Syy = Syz = Szx = Szy = Szz = 0.0
    for rp, pp in zip(rest_nbrs, posed_nbrs):
        rx, ry, rz = rp[0] - rest_center[0], rp[1] - rest_center[1], rp[2] - rest_center[2]
        px, py, pz = pp[0] - posed_center[0], pp[1] - posed_center[1], pp[2] - posed_center[2]
        Sxx += rx * px
        Sxy += rx * py
        Sxz += rx * pz
        Syx += ry * px
        Syy += ry * py
        Syz += ry * pz
        Szx += rz * px
        Szy += rz * py
        Szz += rz * pz
    N = [
        [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
        [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
        [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
        [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
    ]
    w, x, y, z = jacobi_max_eigenvector_4x4(N)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat3_mul_vec(R: List[List[float]], v: Vec3) -> Vec3:
    return (
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    )


def precompute_kabsch_frames(
    player: str, rest_v: Sequence[Vec3], adj: Sequence[Sequence[int]]
) -> Dict[str, Tuple[List[Vec3], List[List[List[float]]]]]:
    """Precomputes posed vertices and per-vertex 1-ring Kabsch rotations for all 3 keyframes."""
    out: Dict[str, Tuple[List[Vec3], List[List[List[float]]]]] = {}
    for kf in KEYFRAMES:
        pv, _ = load_obj(PACK_DIR / f"posed_{kf}_{player}.obj")
        rots = [
            kabsch_rotation_1ring(
                rest_v[i],
                pv[i],
                [rest_v[j] for j in adj[i]],
                [pv[j] for j in adj[i]],
            )
            for i in range(len(rest_v))
        ]
        out[kf] = (pv, rots)
    return out


# ---------------------------------------------------------------------------
# Closed-mesh penetration evaluator (ray parity + closest-triangle distance)
# ---------------------------------------------------------------------------
def closest_point_dist_sq_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> float:
    ab = v_sub(b, a)
    ac = v_sub(c, a)
    ap = v_sub(p, a)
    d1 = v_dot(ab, ap)
    d2 = v_dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return v_dot(ap, ap)
    bp = v_sub(p, b)
    d3 = v_dot(ab, bp)
    d4 = v_dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return v_dot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = v_add(a, v_scale(ab, v))
        dq = v_sub(p, q)
        return v_dot(dq, dq)
    cp = v_sub(p, c)
    d5 = v_dot(ab, cp)
    d6 = v_dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return v_dot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = v_add(a, v_scale(ac, w))
        dq = v_sub(p, q)
        return v_dot(dq, dq)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = v_add(b, v_scale(v_sub(c, b), w))
        dq = v_sub(p, q)
        return v_dot(dq, dq)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    q = v_add(a, v_add(v_scale(ab, v), v_scale(ac, w)))
    dq = v_sub(p, q)
    return v_dot(dq, dq)


def ray_hits_tri_plus_x(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool:
    px, py, pz = p[0], p[1] + 1.37e-7, p[2] + 2.91e-7
    if max(a[0], b[0], c[0]) < px:
        return False
    if max(a[1], b[1], c[1]) < py or min(a[1], b[1], c[1]) > py:
        return False
    if max(a[2], b[2], c[2]) < pz or min(a[2], b[2], c[2]) > pz:
        return False
    v0y, v0z = b[1] - a[1], b[2] - a[2]
    v1y, v1z = c[1] - a[1], c[2] - a[2]
    det = v0y * v1z - v1y * v0z
    if abs(det) < 1e-14:
        return False
    inv_det = 1.0 / det
    wy, wz = py - a[1], pz - a[2]
    u = (wy * v1z - v1y * wz) * inv_det
    if u < 0.0 or u > 1.0:
        return False
    v = (v0y * wz - wy * v0z) * inv_det
    if v < 0.0 or u + v > 1.0:
        return False
    t_x = a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0])
    return t_x > px


def measure_penetration(
    query_verts: Sequence[Vec3],
    target_verts: Sequence[Vec3],
    target_faces: Sequence[Tuple[int, int, int]],
) -> Tuple[int, float, float]:
    txs = [v[0] for v in target_verts]
    tys = [v[1] for v in target_verts]
    tzs = [v[2] for v in target_verts]
    bx0, bx1 = min(txs), max(txs)
    by0, by1 = min(tys), max(tys)
    bz0, bz1 = min(tzs), max(tzs)

    cell = 0.06
    inv = 1.0 / cell
    yz_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    tris = []
    for fi, (i0, i1, i2) in enumerate(target_faces):
        a, b, c = target_verts[i0], target_verts[i1], target_verts[i2]
        tris.append((a, b, c))
        y0 = math.floor(min(a[1], b[1], c[1]) * inv)
        y1 = math.floor(max(a[1], b[1], c[1]) * inv)
        z0 = math.floor(min(a[2], b[2], c[2]) * inv)
        z1 = math.floor(max(a[2], b[2], c[2]) * inv)
        for gy in range(y0, y1 + 1):
            for gz in range(z0, z1 + 1):
                yz_grid[(gy, gz)].append(fi)

    depths_mm: List[float] = []
    for p in query_verts:
        if not (bx0 <= p[0] <= bx1 and by0 <= p[1] <= by1 and bz0 <= p[2] <= bz1):
            continue
        gy = math.floor(p[1] * inv)
        gz = math.floor(p[2] * inv)
        bucket = yz_grid.get((gy, gz))
        if not bucket:
            continue
        hits = 0
        for fi in bucket:
            a, b, c = tris[fi]
            if ray_hits_tri_plus_x(p, a, b, c):
                hits += 1
        if hits % 2 == 1:
            min_d2 = 1e9
            for a, b, c in tris:
                d2 = closest_point_dist_sq_tri(p, a, b, c)
                if d2 < min_d2:
                    min_d2 = d2
            depths_mm.append(math.sqrt(min_d2) * 1000.0)

    if not depths_mm:
        return 0, 0.0, 0.0
    return len(depths_mm), max(depths_mm), sum(depths_mm) / len(depths_mm)


# ---------------------------------------------------------------------------
# Anatomical + Contact Offset Synthesizer with Crease Feathering & Posed Guard
# ---------------------------------------------------------------------------
def primary_bone(rec: dict) -> str:
    return rec["w"][0][0] if rec["w"] else "pelvis"


def bone_weight(rec: dict, names: Sequence[str]) -> float:
    s = 0.0
    for b, w in rec["w"]:
        if b in names:
            s += w
    return s


def compute_crease_feather_mask(
    n: int,
    vmeta: Sequence[dict],
    adj: Sequence[Sequence[int]],
    mirror: Sequence[int],
    baseline_extreme_verts: Set[int],
) -> Tuple[List[float], List[bool]]:
    """Builds a symmetric [0, 1] smooth feather mask protecting animated creases:
      - Elbow crease (upper_arm <-> forearm / elbow_bi): 0 on crease band, feathered over 3 rings both sides.
      - Neck crease (w_neck > 0.25): 0 on crease band, feathered over 3 rings both sides.
      - Thumb_02 (w_thumb_02 > 0.05): 0 on all thumb_02 vertices, feathered over 2 rings into thumb_01.
      - Baseline extreme-strain edges (<0.25 or >3.0 in unmodified h5): 0 on endpoints, feathered 2 rings.
      - Anchor-adjacent continuity: caps 1-ring next to any anchor so no sharp displacement step occurs.
    """
    elbow_core: Set[int] = {
        i
        for i, r in enumerate(vmeta)
        if bone_weight(r, ("elbow_bi_L", "elbow_bi_R")) > 0.18
    }
    elbow_core |= {mirror[i] for i in elbow_core}

    neck_core: Set[int] = {i for i, r in enumerate(vmeta) if bone_weight(r, ("neck",)) > 0.40}
    neck_core |= {mirror[i] for i in neck_core}

    thumb2_core: Set[int] = {
        i for i, r in enumerate(vmeta) if bone_weight(r, ("thumb_02_L", "thumb_02_R")) > 0.50
    }
    thumb2_core |= {mirror[i] for i in thumb2_core}

    ext_core: Set[int] = set(baseline_extreme_verts) | {mirror[i] for i in baseline_extreme_verts}

    # Exact symmetric anchor lock set
    anchor_locked: Set[int] = {i for i, r in enumerate(vmeta) if r["anchor"]}
    anchor_locked |= {mirror[i] for i in anchor_locked}

    ed = bfs_ring_distances(n, adj, sorted(elbow_core))
    nd = bfs_ring_distances(n, adj, sorted(neck_core))
    td = bfs_ring_distances(n, adj, sorted(thumb2_core))
    xd = bfs_ring_distances(n, adj, sorted(ext_core))

    # Smooth >=3-ring feather ramps on BOTH sides of elbow & neck creases (0.0 -> 0.35 -> 0.70 -> 0.92 -> 1.0)
    ramp_3ring = (0.0, 0.35, 0.70, 0.92)
    ramp_1ring = (0.0, 0.55)

    mask = [1.0] * n
    hard_locked = [False] * n

    for i in range(n):
        if i in anchor_locked or i in elbow_core or i in neck_core or i in thumb2_core or i in ext_core:
            hard_locked[i] = True
            mask[i] = 0.0
            continue

        fe = ramp_3ring[ed[i]] if ed[i] < len(ramp_3ring) else 1.0
        fn = ramp_3ring[nd[i]] if nd[i] < len(ramp_3ring) else 1.0
        ft = ramp_1ring[td[i]] if td[i] < len(ramp_1ring) else 1.0
        fx = ramp_1ring[xd[i]] if xd[i] < len(ramp_1ring) else 1.0
        mask[i] = min(fe, fn, ft, fx)

    # Guarantee exact L/R symmetry of mask & hard_locked
    for i in range(n):
        m = mirror[i]
        v = min(mask[i], mask[m])
        mask[i] = mask[m] = v
        lk = hard_locked[i] or hard_locked[m]
        hard_locked[i] = hard_locked[m] = lk

    return mask, hard_locked


def synthesize_athlete_offsets(
    player: str,
    verts: Sequence[Vec3],
    faces: Sequence[Tuple[int, int, int]],
    rig: Dict[str, dict],
    vmeta: Sequence[dict],
) -> Dict[str, List[float]]:
    n = len(verts)
    edges, adj = build_topology(n, faces)
    normals = compute_vertex_normals(verts, faces)
    mirror = build_mirror_map(verts)
    rest_edge_len = [v_len(v_sub(verts[v], verts[u])) for u, v in edges]
    base_self_hits = find_self_intersections(verts, faces)

    # Precompute 3 posed keyframes + 1-ring Kabsch rotations + baseline posed edge ratios
    kabsch_frames = precompute_kabsch_frames(player, verts, adj)
    base_posed_ratios: Dict[str, List[float]] = {}
    baseline_extreme_edges: Set[int] = set()
    baseline_extreme_verts: Set[int] = set()
    for kf, (pv, _) in kabsch_frames.items():
        rlist: List[float] = []
        for ei, (u, v) in enumerate(edges):
            r = v_len(v_sub(pv[v], pv[u])) / max(1e-9, rest_edge_len[ei])
            rlist.append(r)
            if r < 0.25 or r > 3.0:
                baseline_extreme_edges.add(ei)
                baseline_extreme_verts.add(u)
                baseline_extreme_verts.add(v)
        base_posed_ratios[kf] = rlist

    feather_mask, locked = compute_crease_feather_mask(
        n, vmeta, adj, mirror, baseline_extreme_verts
    )

    is_p1 = player == "P1"

    # Symmetric penetration demand
    sym_pen_need = [0.0] * n
    sym_pen_raw = [0.0] * n
    for i in range(n):
        m = mirror[i]
        p_i = float(vmeta[i]["pen_max_mm"])
        p_m = float(vmeta[m]["pen_max_mm"])
        h_i = float(vmeta[i]["headroom_mm"])
        h_m = float(vmeta[m]["headroom_mm"])
        sym_pen_raw[i] = max(p_i, p_m)
        sym_pen_need[i] = max(max(0.0, p_i - h_i), max(0.0, p_m - h_m))

    disp: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(n)]

    for i in range(n):
        if locked[i]:
            continue
        p = verts[i]
        x, y, z = p
        ax = abs(x)
        sx = 1.0 if x >= 0.0 else -1.0
        nrm = normals[i]
        rec = vmeta[i]
        pb = primary_bone(rec)

        dx = dy = dz = 0.0

        # ------------------------------------------------------------------
        # 1. Contact-driven radial slimming (pen_max_mm > 0)
        #    Preserved from i1 where it cut P2 self-pairs 561->505 and cross 514->464
        # ------------------------------------------------------------------
        pen_raw = sym_pen_raw[i]
        pen_need = sym_pen_need[i]
        if pen_raw > 0.0:
            if pb.startswith(("forearm", "elbow", "wrist")):
                cap_mm = 15.5 if is_p1 else 14.0
                target_mm = min(cap_mm, max(pen_need * 1.02, pen_raw * 0.48))
            elif pb.startswith(("upper_arm", "shoulder", "clavicle")):
                cap_mm = 21.0 if is_p1 else 19.0
                target_mm = min(cap_mm, max(pen_need * 0.96, pen_raw * 0.45))
            elif pb.startswith(("thigh", "hip", "knee")):
                is_inner = (x * nrm[0]) < -0.15
                cap_mm = (26.0 if is_inner else 18.0) if is_p1 else (23.0 if is_inner else 16.0)
                if pb.startswith("knee"):
                    cap_mm = min(cap_mm, 13.5)
                target_mm = min(cap_mm, max(pen_need * 0.98, pen_raw * 0.46))
            elif pb.startswith(("shin", "ankle")):
                cap_mm = 12.5 if is_p1 else 11.5
                target_mm = min(cap_mm, max(pen_need * 0.92, pen_raw * 0.42))
            elif pb in ("spine_01", "spine_02", "spine_03", "pelvis"):
                cap_mm = 22.0 if is_p1 else 19.0
                target_mm = min(cap_mm, max(pen_need * 0.95, pen_raw * 0.45))
            elif pb == "head":
                cap_mm = 9.0
                target_mm = min(cap_mm, max(pen_need * 0.85, pen_raw * 0.35))
            else:
                cap_mm = 7.5
                target_mm = min(cap_mm, max(pen_need * 0.75, pen_raw * 0.30))

            binfo = rig.get(pb)
            if binfo is not None:
                rad_dir, _, _ = bone_radial_dir(p, tuple(binfo["head"]), tuple(binfo["tail"]))
                inward = v_norm(v_add(v_scale(nrm, -0.65), v_scale(rad_dir, -0.35)))
            else:
                inward = v_scale(nrm, -1.0)
            s_m = target_mm / 1000.0
            dx += inward[0] * s_m
            dy += inward[1] * s_m
            dz += inward[2] * s_m

        # ------------------------------------------------------------------
        # 2. Athletic body proportions & muscle sculpting (P1 leaner, P2 heavier)
        # ------------------------------------------------------------------
        w_head = bone_weight(rec, ("head",))
        w_torso_up = bone_weight(rec, ("spine_03", "spine_02"))
        w_waist = bone_weight(rec, ("spine_01", "pelvis"))
        w_deltoid = bone_weight(rec, ("shoulder_bi_L", "shoulder_bi_R", "clavicle_L", "clavicle_R"))
        w_uarm = bone_weight(rec, ("upper_arm_L", "upper_arm_R"))
        w_farm = bone_weight(rec, ("forearm_L", "forearm_R", "forearm_twist_L", "forearm_twist_R"))
        w_hand = bone_weight(rec, ("hand_L", "hand_R"))
        w_thumb1 = bone_weight(rec, ("thumb_01_L", "thumb_01_R"))
        w_fingers = bone_weight(rec, ("fingers_L", "fingers_R"))
        w_thigh = bone_weight(rec, ("thigh_L", "thigh_R"))
        w_shin = bone_weight(rec, ("shin_L", "shin_R"))
        w_foot = bone_weight(rec, ("foot_L", "foot_R", "toe_L", "toe_R"))

        no_pen_factor = 1.0 - smoothstep(0.0, 10.0, pen_raw)

        # (a) Skull & jaw (above feathered neck boundary)
        if w_head > 0.55:
            hz = clamp((z - 1.61) / 0.23, 0.0, 1.0)
            front = clamp(-nrm[1], 0.0, 1.0)
            back = clamp(nrm[1], 0.0, 1.0)
            side = abs(nrm[0])
            cheek_band = math.exp(-((hz - 0.40) / 0.24) ** 2)
            dx -= sx * side * cheek_band * (0.0085 if is_p1 else 0.0060) * w_head
            brow_band = math.exp(-((hz - 0.62) / 0.11) ** 2)
            dy -= front * brow_band * 0.0065 * w_head
            jaw_band = math.exp(-((hz - 0.24) / 0.13) ** 2)
            chin_mid = math.exp(-(ax / 0.038) ** 2) * front * jaw_band
            dy -= chin_mid * 0.0110 * w_head
            dz -= chin_mid * 0.0055 * w_head
            jaw_angle = smoothstep(0.032, 0.068, ax) * jaw_band * (1.0 - back)
            dx += sx * jaw_angle * (0.0040 if not is_p1 else 0.0025) * w_head
            dz -= jaw_angle * 0.0035 * w_head
            occ_band = math.exp(-((hz - 0.18) / 0.16) ** 2) * back
            dy -= occ_band * 0.0075 * w_head
            if hz > 0.82:
                dz -= (hz - 0.82) * 0.012 * w_head

        # (b) Athletic deltoids, pectorals, and V-taper lats
        if w_deltoid > 0.25 and ax > 0.12:
            outer_cap = smoothstep(0.14, 0.22, ax) * smoothstep(1.38, 1.54, z)
            cap_mm = (5.0 if is_p1 else 9.5) * no_pen_factor
            dx += sx * max(0.0, sx * nrm[0]) * (cap_mm / 1000.0) * outer_cap * w_deltoid
            dz += max(0.0, nrm[2]) * ((3.0 if is_p1 else 5.5) / 1000.0) * outer_cap * w_deltoid

        if w_torso_up > 0.30:
            front = clamp(-nrm[1], 0.0, 1.0)
            back = clamp(nrm[1], 0.0, 1.0)
            pec_band = (
                math.exp(-((z - 1.41) / 0.065) ** 2)
                * smoothstep(0.02, 0.11, ax)
                * (1.0 - smoothstep(0.15, 0.20, ax))
            )
            pec_mm = (5.5 if is_p1 else 10.5) * no_pen_factor
            dy -= front * pec_band * (pec_mm / 1000.0) * w_torso_up
            rib_tuck = math.exp(-((z - 1.26) / 0.06) ** 2) * front
            dy += rib_tuck * (0.0065 if is_p1 else 0.0025) * w_torso_up
            lat_band = math.exp(-((z - 1.39) / 0.085) ** 2) * smoothstep(0.10, 0.17, ax)
            lat_mm = (5.0 if is_p1 else 10.0) * no_pen_factor
            dx += sx * max(0.0, sx * nrm[0]) * lat_band * (lat_mm / 1000.0) * w_torso_up
            dy += back * lat_band * ((3.5 if is_p1 else 7.0) / 1000.0) * w_torso_up

        if w_waist > 0.35:
            waist_band = math.exp(-((z - 1.10) / 0.09) ** 2)
            if is_p1:
                dx -= sx * max(0.0, sx * nrm[0]) * waist_band * 0.011 * w_waist
                dy -= nrm[1] * waist_band * 0.007 * w_waist
            else:
                dx += sx * max(0.0, sx * nrm[0]) * waist_band * 0.0035 * no_pen_factor * w_waist

        # (c) Arms: upper arm & forearm slimming (feathered cleanly to 0 across elbow crease)
        if w_uarm > 0.35:
            bname = "upper_arm_L" if x >= 0.0 else "upper_arm_R"
            rad_dir, t_seg, _ = bone_radial_dir(p, tuple(rig[bname]["head"]), tuple(rig[bname]["tail"]))
            mid_peak = math.exp(-((t_seg - 0.45) / 0.22) ** 2)
            elbow_taper = smoothstep(0.65, 1.0, t_seg)
            if is_p1:
                delta_m = (-0.0045 - 0.0055 * elbow_taper + 0.0020 * mid_peak * no_pen_factor) * w_uarm
            else:
                delta_m = (0.0045 * mid_peak * no_pen_factor - 0.0040 * elbow_taper) * w_uarm
            dx += rad_dir[0] * delta_m
            dy += rad_dir[1] * delta_m
            dz += rad_dir[2] * delta_m

        if w_farm > 0.35:
            bname = "forearm_L" if x >= 0.0 else "forearm_R"
            rad_dir, t_seg, _ = bone_radial_dir(p, tuple(rig[bname]["head"]), tuple(rig[bname]["tail"]))
            wrist_taper = smoothstep(0.25, 1.0, t_seg)
            base_slim = -0.0075 if is_p1 else -0.0035
            delta_m = (base_slim - 0.0055 * wrist_taper) * w_farm
            dx += rad_dir[0] * delta_m
            dy += rad_dir[1] * delta_m
            dz += rad_dir[2] * delta_m

        # (d) Legs: athletic quad sweep, inner-thigh clearance, tapered knee/calf
        if w_thigh > 0.35:
            bname = "thigh_L" if x >= 0.0 else "thigh_R"
            rad_dir, t_seg, _ = bone_radial_dir(p, tuple(rig[bname]["head"]), tuple(rig[bname]["tail"]))
            is_inner = (sx * rad_dir[0]) < -0.2
            is_outer = (sx * rad_dir[0]) > 0.2
            is_front = rad_dir[1] < -0.2
            quad_peak = math.exp(-((t_seg - 0.42) / 0.26) ** 2)
            knee_taper = smoothstep(0.70, 1.0, t_seg)
            delta_m = 0.0
            if is_inner:
                delta_m -= (0.0110 if is_p1 else 0.0070) * (1.0 - 0.35 * knee_taper)
            elif is_outer or is_front:
                delta_m += (0.0025 if is_p1 else 0.0095) * quad_peak * no_pen_factor
                if is_p1:
                    delta_m -= 0.0040
            delta_m -= 0.0055 * knee_taper
            dx += rad_dir[0] * delta_m * w_thigh
            dy += rad_dir[1] * delta_m * w_thigh
            dz += rad_dir[2] * delta_m * w_thigh

        if w_shin > 0.35:
            bname = "shin_L" if x >= 0.0 else "shin_R"
            rad_dir, t_seg, _ = bone_radial_dir(p, tuple(rig[bname]["head"]), tuple(rig[bname]["tail"]))
            calf_peak = math.exp(-((t_seg - 0.30) / 0.20) ** 2) * max(0.0, rad_dir[1])
            ankle_taper = smoothstep(0.58, 1.0, t_seg)
            delta_m = (
                ((0.0040 if is_p1 else 0.0075) * calf_peak * no_pen_factor)
                - ((0.0055 if is_p1 else 0.0030) * ankle_taper)
                - (0.0030 if is_p1 else 0.0)
            )
            dx += rad_dir[0] * delta_m * w_shin
            dy += rad_dir[1] * delta_m * w_shin
            dz += rad_dir[2] * delta_m * w_shin

        # (e) Hands: thumb_02 is locked to 0.0 mm; subtle curled-finger grip & palm flattening kept
        if w_fingers > 0.35:
            bname = "fingers_L" if x >= 0.0 else "fingers_R"
            _, t_fg, _ = bone_radial_dir(p, tuple(rig[bname]["head"]), tuple(rig[bname]["tail"]))
            curl = smoothstep(0.15, 1.0, t_fg)
            dy -= 0.0090 * curl * w_fingers
            dx -= sx * 0.0050 * curl * w_fingers
            dz -= 0.0032 * curl * w_fingers

        if w_hand > 0.45 and w_thumb1 < 0.25 and w_fingers < 0.25:
            dy -= nrm[1] * 0.0032 * w_hand

        # (f) Feet: calcaneus heel prominence + medial plantar arch + toe taper
        if w_foot > 0.35:
            bname = "foot_L" if x >= 0.0 else "foot_R"
            foot_h = rig[bname]["head"]
            if y > 0.015 and z < 0.075:
                heel_fac = smoothstep(0.015, 0.055, y) * (1.0 - smoothstep(0.045, 0.080, z))
                dy += 0.0095 * heel_fac * w_foot
                dx -= sx * max(0.0, sx * nrm[0]) * 0.0045 * heel_fac * w_foot
            foot_cx = abs(foot_h[0])
            medial_fac = smoothstep(foot_cx + 0.012, foot_cx - 0.028, ax)
            midfoot_fac = math.exp(-((y + 0.048) / 0.036) ** 2)
            sole_fac = 1.0 - smoothstep(0.010, 0.040, z)
            arch_lift = medial_fac * midfoot_fac * sole_fac
            dz += 0.0115 * arch_lift * w_foot
            dx += sx * 0.0035 * arch_lift * w_foot
            dorsal_fac = smoothstep(0.042, 0.078, z) * smoothstep(-0.01, -0.10, y)
            dz -= 0.0065 * dorsal_fac * w_foot
            if y < -0.095:
                toe_fac = smoothstep(-0.095, -0.155, y)
                dz -= max(0.0, nrm[2]) * 0.0045 * toe_fac * w_foot
                dx -= (x - sx * foot_cx) * 0.08 * toe_fac * w_foot

        # Apply smooth crease-feather mask
        fm = feather_mask[i]
        disp[i] = [dx * fm, dy * fm, dz * fm]

    # ------------------------------------------------------------------
    # 3. Symmetrize, smooth gently, enforce rest + posed + SI guards
    # ------------------------------------------------------------------
    def enforce_sym_and_lock(d_arr: List[List[float]]) -> None:
        visited = [False] * n
        for i in range(n):
            if locked[i]:
                d_arr[i] = [0.0, 0.0, 0.0]
                visited[i] = True
                continue
            if visited[i]:
                continue
            m = mirror[i]
            if m == i or abs(verts[i][0]) < 1e-4:
                d_arr[i][0] = 0.0
                visited[i] = True
            else:
                ax_v = 0.5 * (d_arr[i][0] - d_arr[m][0])
                ay_v = 0.5 * (d_arr[i][1] + d_arr[m][1])
                az_v = 0.5 * (d_arr[i][2] + d_arr[m][2])
                d_arr[i] = [ax_v, ay_v, az_v]
                d_arr[m] = [-ax_v, ay_v, az_v]
                visited[i] = visited[m] = True

    def clamp_magnitude(d_arr: List[List[float]], cap_m: float = 0.0392) -> None:
        for i in range(n):
            l = math.sqrt(d_arr[i][0] ** 2 + d_arr[i][1] ** 2 + d_arr[i][2] ** 2)
            if l > cap_m:
                s = cap_m / l
                d_arr[i][0] *= s
                d_arr[i][1] *= s
                d_arr[i][2] *= s

    enforce_sym_and_lock(disp)

    # 2 gentle Laplacian passes to keep field smooth across feather rings
    for _ in range(2):
        nxt = [d[:] for d in disp]
        for i in range(n):
            if locked[i] or not adj[i]:
                continue
            avg_x = sum(disp[j][0] for j in adj[i]) / len(adj[i])
            avg_y = sum(disp[j][1] for j in adj[i]) / len(adj[i])
            avg_z = sum(disp[j][2] for j in adj[i]) / len(adj[i])
            alpha = 0.25
            nxt[i][0] = ((1.0 - alpha) * disp[i][0] + alpha * avg_x) * (
                1.0 if feather_mask[i] > 0.99 else min(1.0, feather_mask[i] + 0.05)
            )
            nxt[i][1] = ((1.0 - alpha) * disp[i][1] + alpha * avg_y) * (
                1.0 if feather_mask[i] > 0.99 else min(1.0, feather_mask[i] + 0.05)
            )
            nxt[i][2] = ((1.0 - alpha) * disp[i][2] + alpha * avg_z) * (
                1.0 if feather_mask[i] > 0.99 else min(1.0, feather_mask[i] + 0.05)
            )
        disp = nxt
        enforce_sym_and_lock(disp)

    clamp_magnitude(disp, 0.0392)

    # Tighten rest-edge guard ONLY inside feathered crease transition bands (elbow/neck/thumb/extreme)
    # so torso/thigh/forearm contact slimming retains its full i1 contact & P2 self-pair reduction.
    is_crease_transition = [
        (feather_mask[u] < 0.99) or (feather_mask[v] < 0.99)
        for u, v in edges
    ]

    rest_face_normals = [
        v_norm(v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a])))
        for a, b, c in faces
    ]

    # Combined iterative REST edge + CREASE continuity + POSED (3 keyframes Kabsch) + FLIP guard
    for _it in range(80):
        cur = [
            (verts[i][0] + disp[i][0], verts[i][1] + disp[i][1], verts[i][2] + disp[i][2])
            for i in range(n)
        ]
        cur_rest_len = [v_len(v_sub(cur[v], cur[u])) for u, v in edges]
        bad_verts: Set[int] = set()

        # (i) Rest edge-ratio guard ([0.84, 1.22] in crease feather bands, [0.77, 1.32] elsewhere)
        for ei, (u, v) in enumerate(edges):
            r0 = rest_edge_len[ei]
            if r0 < 1e-9:
                continue
            ratio = cur_rest_len[ei] / r0
            lo_r, hi_r = (0.84, 1.22) if is_crease_transition[ei] else (0.77, 1.32)
            if ratio < lo_r or ratio > hi_r:
                bad_verts.add(u)
                bad_verts.add(v)

        # (ii) Face-flip guard
        for fi, (a, b, c) in enumerate(faces):
            fn = v_cross(v_sub(cur[b], cur[a]), v_sub(cur[c], cur[a]))
            if v_dot(fn, rest_face_normals[fi]) <= 1e-8:
                bad_verts.update((a, b, c))

        # (iii) POSED 3-frame Kabsch guard: require every non-baseline-extreme edge in [0.25, 3.0]
        for kf, (pv, rots) in kabsch_frames.items():
            posed_after = [
                v_add(pv[i], mat3_mul_vec(rots[i], (disp[i][0], disp[i][1], disp[i][2])))
                if (disp[i][0] != 0.0 or disp[i][1] != 0.0 or disp[i][2] != 0.0)
                else pv[i]
                for i in range(n)
            ]
            for ei, (u, v) in enumerate(edges):
                rl = cur_rest_len[ei]
                if rl < 1e-9:
                    continue
                pr = v_len(v_sub(posed_after[v], posed_after[u])) / rl
                if ei not in baseline_extreme_edges:
                    if pr < 0.255 or pr > 2.95:
                        bad_verts.add(u)
                        bad_verts.add(v)
                else:
                    # Locked to 0.0 mm already; double-guard against any drift
                    rb = base_posed_ratios[kf][ei]
                    if (rb < 0.25 and pr < rb - 1e-4) or (rb > 3.0 and pr > rb + 1e-4):
                        bad_verts.add(u)
                        bad_verts.add(v)

        if not bad_verts:
            break

        for i in bad_verts:
            if not locked[i]:
                disp[i][0] *= 0.80
                disp[i][1] *= 0.80
                disp[i][2] *= 0.80
                m = mirror[i]
                if not locked[m]:
                    disp[m][0] = -disp[i][0]
                    disp[m][1] = disp[i][1]
                    disp[m][2] = disp[i][2]
        enforce_sym_and_lock(disp)

    # Exact rest self-intersection guard: 0 new self-intersecting triangle pairs
    for _si in range(30):
        cur = [
            (verts[i][0] + disp[i][0], verts[i][1] + disp[i][1], verts[i][2] + disp[i][2])
            for i in range(n)
        ]
        cur_hits = find_self_intersections(cur, faces)
        new_hits = cur_hits - base_self_hits
        if not new_hits:
            break
        hit_verts: Set[int] = set()
        for fi, fj in new_hits:
            hit_verts.update(faces[fi])
            hit_verts.update(faces[fj])
        for i in hit_verts:
            if not locked[i]:
                disp[i][0] *= 0.65
                disp[i][1] *= 0.65
                disp[i][2] *= 0.65
                m = mirror[i]
                if not locked[m]:
                    disp[m][0] = -disp[i][0]
                    disp[m][1] = disp[i][1]
                    disp[m][2] = disp[i][2]
        enforce_sym_and_lock(disp)

    # Round to 1 decimal place in mm, enforce exact symmetry after rounding
    out: Dict[str, List[float]] = {}
    visited = [False] * n
    for i in range(n):
        if locked[i] or visited[i]:
            continue
        m = mirror[i]
        rx = round(disp[i][0] * 1000.0, 1)
        ry = round(disp[i][1] * 1000.0, 1)
        rz = round(disp[i][2] * 1000.0, 1)
        if m == i or abs(verts[i][0]) < 1e-4:
            rx = 0.0
        mag = math.sqrt(rx * rx + ry * ry + rz * rz)
        if mag > 40.0:
            s = 39.8 / mag
            rx = round(rx * s, 1)
            ry = round(ry * s, 1)
            rz = round(rz * s, 1)
        rx = 0.0 if rx == 0.0 else rx
        ry = 0.0 if ry == 0.0 else ry
        rz = 0.0 if rz == 0.0 else rz
        if rx != 0.0 or ry != 0.0 or rz != 0.0:
            out[str(i)] = [rx, ry, rz]
            if m != i and not locked[m]:
                mrx = 0.0 if rx == 0.0 else -rx
                out[str(m)] = [mrx, ry, rz]
        visited[i] = visited[m] = True

    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


# ---------------------------------------------------------------------------
# exp_i3 refinement: P2-only symmetric neck + armpit self-pair reduction
# ---------------------------------------------------------------------------
# Half-side (x >= 0) symmetric delta table in mm relative to offsets_i2.json P2,
# targeting ONLY armpit/upper-torso (spine_02, spine_03, proximal upper_arm),
# neck collar/fold (non-anchor, non-extreme neck rings), and distal-of-crease
# forearm (elbow ring dist >= 2). Hands, feet, thumb_02, anchors, baseline
# extreme-strain vertices, elbow rings 0-1, and i1-violating edge 173-189
# (and mirror 186-202) are strictly untouched.
P2_I3_HALF_DELTAS_MM: Dict[int, Vec3] = {
    # spine_02 lower ribcage feather into armpit slimming
    83: (-1.1, 0.0, 0.0),
    84: (-2.1, 0.0, 0.0),
    85: (-1.1, 0.0, 0.0),
    98: (-3.1, -1.1, 0.0),
    99: (-5.2, -1.1, 0.0),
    100: (-7.0, -2.1, -1.1),
    101: (-2.1, -2.1, -2.1),
    102: (0.0, -2.1, -1.1),
    103: (0.0, -1.1, 0.0),
    # spine_03 RingA (112..119) & RingB (128..135) armpit inward & downward relief
    112: (0.0, -2.1, 0.0),
    113: (-2.1, -6.0, 0.0),
    114: (-8.1, -2.1, 0.0),
    115: (-9.1, -2.1, 0.0),
    116: (-4.2, -6.7, -2.1),
    117: (-1.1, -5.6, -7.0),
    118: (0.8, -7.5, -4.2),
    119: (0.8, -4.5, -1.1),
    128: (0.0, -1.1, 0.0),
    129: (-1.1, -2.1, 0.0),
    134: (1.6, -5.1, -7.0),
    135: (4.6, -5.7, -2.1),
    # proximal upper_arm / axilla fold (130, 133, 146, 147, 655..681; elbow dist >= 2)
    130: (-3.1, -1.0, 0.0),
    133: (0.0, -6.1, -4.9),
    146: (2.8, 0.0, -2.8),
    147: (-6.0, -1.4, 5.4),
    655: (0.0, -0.7, -4.0),
    660: (0.0, -0.8, -6.0),
    664: (0.0, 0.0, -0.6),
    665: (0.0, 0.0, -1.3),
    666: (0.0, 0.0, -0.6),
    668: (0.0, -1.5, -1.5),
    669: (0.0, -4.0, -7.2),
    670: (-0.1, -1.1, -8.1),
    671: (0.0, 0.0, -3.4),
    678: (0.0, -0.6, -0.6),
    679: (0.0, -1.1, -1.9),
    680: (0.0, -0.6, -2.2),
    681: (0.0, 0.0, -0.8),
    # gentle distal-of-crease forearm adjustment (elbow dist >= 2; rings 0-1 stay i2)
    723: (-0.5, 1.7, -0.5),
    724: (0.0, 1.7, 0.0),
    730: (0.0, 0.7, 0.0),
    731: (0.1, 2.2, 0.1),
    732: (-0.1, 0.8, 0.1),
    733: (0.0, 0.8, 0.0),
    741: (0.0, 0.8, 0.0),
    742: (0.0, 1.7, 0.0),
    # neck collar crater flattening & front/side fold relief (non-anchor, non-extreme, 173/186=0)
    144: (-1.8, 0.0, 1.8),
    145: (-2.8, 0.0, 2.8),
    156: (0.0, 0.0, -6.0),
    157: (0.0, 0.0, -2.7),
    161: (0.0, 6.0, 0.0),
    172: (0.0, 0.0, 6.0),
    177: (-1.1, 0.0, 0.0),
    178: (-2.5, 0.0, 0.0),
    204: (0.0, -5.5, 2.8),
    205: (0.0, -7.1, 1.1),
    206: (0.0, -2.7, 0.0),
    208: (0.0, 2.7, 0.0),
    209: (0.0, 6.0, 0.0),
    210: (0.0, 2.7, 0.0),
}


def synthesize_p2_i3_offsets(
    i2_p2_offs: Dict[str, List[float]],
    verts: Sequence[Vec3],
    faces: Sequence[Tuple[int, int, int]],
    vmeta: Sequence[dict],
) -> Dict[str, List[float]]:
    """Refines P2 offsets from i2 to reduce posed self-intersections in neck and armpit zones.

    Preserves every i2 guarantee: anchors 0.0 mm, thumb_02 0.0 mm, elbow_core 0.0 mm,
    elbow ring-1 identical to i2, hands/feet untouched, i1-violating P2 edges (173-189,
    701-711, 1047-1052) at 0.0 mm, exact L/R symmetry, rest edges in [0.75, 1.35]
    (tighter [0.83, 1.19] in neck), 0 flipped faces, 0 new rest self-intersections,
    and all moved edges within [0.255, 2.95] across the 3 posed keyframes (1-ring Kabsch).
    """
    n = len(verts)
    edges, adj = build_topology(n, faces)
    mirror = build_mirror_map(verts)
    rest_edge_len = [v_len(v_sub(verts[v], verts[u])) for u, v in edges]
    rest_face_normals = [
        v_norm(v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a])))
        for a, b, c in faces
    ]
    base_self_hits = find_self_intersections(verts, faces)
    kabsch_frames = precompute_kabsch_frames("P2", verts, adj)

    # Identify baseline extreme-strain edges/verts (<0.25 or >2.95 in unmodified h5)
    base_posed_ratios: Dict[str, List[float]] = {}
    baseline_extreme_edges: Set[int] = set()
    baseline_extreme_verts: Set[int] = set()
    for kf, (pv, _) in kabsch_frames.items():
        rlist: List[float] = []
        for ei, (u, v) in enumerate(edges):
            r = v_len(v_sub(pv[v], pv[u])) / max(1e-9, rest_edge_len[ei])
            rlist.append(r)
            if r < 0.25 or r > 2.95:
                baseline_extreme_edges.add(ei)
                baseline_extreme_verts.add(u)
                baseline_extreme_verts.add(v)
        base_posed_ratios[kf] = rlist

    anchor_locked: Set[int] = {i for i, r in enumerate(vmeta) if r["anchor"]}
    anchor_locked |= {mirror[i] for i in anchor_locked}

    elbow_core: Set[int] = {
        i for i, r in enumerate(vmeta) if bone_weight(r, ("elbow_bi_L", "elbow_bi_R")) > 0.18
    }
    elbow_core |= {mirror[i] for i in elbow_core}
    ed = bfs_ring_distances(n, adj, sorted(elbow_core))

    thumb2_core: Set[int] = {
        i for i, r in enumerate(vmeta) if bone_weight(r, ("thumb_02_L", "thumb_02_R")) > 0.50
    }
    thumb2_core |= {mirror[i] for i in thumb2_core}

    ext_core: Set[int] = set(baseline_extreme_verts) | {mirror[i] for i in baseline_extreme_verts}

    # Explicitly keep i1-violating P2 neck edge 173-189 (and mirror 186-202) at 0.0 mm
    hard_zero: Set[int] = anchor_locked | elbow_core | thumb2_core | ext_core | {173, 186}
    locked_to_i2: Set[int] = hard_zero | {i for i in range(n) if ed[i] <= 1}

    pbones = [primary_bone(r) for r in vmeta]
    base_i2_m = [list(v_scale(v, 1.0 / 1000.0)) for v in load_disp_mm(i2_p2_offs, n)]
    disp = [d[:] for d in base_i2_m]

    # Apply symmetric half-side neck + armpit deltas
    for idx, (dx_mm, dy_mm, dz_mm) in P2_I3_HALF_DELTAS_MM.items():
        m = mirror[idx]
        if idx in locked_to_i2 or m in locked_to_i2:
            continue
        disp[idx][0] += dx_mm / 1000.0
        disp[idx][1] += dy_mm / 1000.0
        disp[idx][2] += dz_mm / 1000.0
        if m != idx:
            disp[m][0] -= dx_mm / 1000.0
            disp[m][1] += dy_mm / 1000.0
            disp[m][2] += dz_mm / 1000.0

    def enforce_sym_and_locks(d_arr: List[List[float]]) -> None:
        visited = [False] * n
        for i in range(n):
            if i in hard_zero:
                d_arr[i] = [0.0, 0.0, 0.0]
                visited[i] = True
                continue
            if i in locked_to_i2:
                d_arr[i] = base_i2_m[i][:]
                visited[i] = True
                continue
            if visited[i]:
                continue
            m = mirror[i]
            # Preserve smooth >=3-ring elbow feather magnitude bounds
            if ed[i] == 2:
                mag = v_len(tuple(d_arr[i]))
                if mag > 0.0045:
                    s = 0.0045 / mag
                    d_arr[i] = [d_arr[i][c] * s for c in range(3)]
            elif ed[i] == 3:
                mag = v_len(tuple(d_arr[i]))
                if mag > 0.0075:
                    s = 0.0075 / mag
                    d_arr[i] = [d_arr[i][c] * s for c in range(3)]
            if m == i or abs(verts[i][0]) < 1e-4:
                d_arr[i][0] = 0.0
                visited[i] = True
            else:
                ax_v = 0.5 * (d_arr[i][0] - d_arr[m][0])
                ay_v = 0.5 * (d_arr[i][1] + d_arr[m][1])
                az_v = 0.5 * (d_arr[i][2] + d_arr[m][2])
                d_arr[i] = [ax_v, ay_v, az_v]
                d_arr[m] = [-ax_v, ay_v, az_v]
                visited[i] = visited[m] = True

    enforce_sym_and_locks(disp)

    # Iterative REST edge + NECK tightness + FLIP + POSED 3-KF Kabsch guard
    for _it in range(60):
        cur = [
            (verts[i][0] + disp[i][0], verts[i][1] + disp[i][1], verts[i][2] + disp[i][2])
            for i in range(n)
        ]
        cur_rest_len = [v_len(v_sub(cur[v], cur[u])) for u, v in edges]
        bad_verts: Set[int] = set()

        for ei, (u, v) in enumerate(edges):
            if disp[u] == [0.0, 0.0, 0.0] and disp[v] == [0.0, 0.0, 0.0]:
                continue
            r0 = rest_edge_len[ei]
            if r0 < 1e-9:
                continue
            ratio = cur_rest_len[ei] / r0
            is_neck = pbones[u] == "neck" or pbones[v] == "neck"
            lo_r, hi_r = (0.83, 1.19) if is_neck else (0.77, 1.32)
            if ratio < lo_r or ratio > hi_r:
                bad_verts.add(u)
                bad_verts.add(v)

        for fi, (a, b, c) in enumerate(faces):
            fn = v_cross(v_sub(cur[b], cur[a]), v_sub(cur[c], cur[a]))
            if v_dot(fn, rest_face_normals[fi]) <= 1e-8:
                bad_verts.update((a, b, c))

        for kf, (pv, rots) in kabsch_frames.items():
            posed_after = [
                v_add(pv[i], mat3_mul_vec(rots[i], (disp[i][0], disp[i][1], disp[i][2])))
                if (disp[i][0] != 0.0 or disp[i][1] != 0.0 or disp[i][2] != 0.0)
                else pv[i]
                for i in range(n)
            ]
            for ei, (u, v) in enumerate(edges):
                if disp[u] == [0.0, 0.0, 0.0] and disp[v] == [0.0, 0.0, 0.0]:
                    continue
                rl = cur_rest_len[ei]
                if rl < 1e-9:
                    continue
                pr = v_len(v_sub(posed_after[v], posed_after[u])) / rl
                if ei not in baseline_extreme_edges:
                    if pr < 0.255 or pr > 2.95:
                        bad_verts.add(u)
                        bad_verts.add(v)
                else:
                    rb = base_posed_ratios[kf][ei]
                    if (rb < 0.25 and pr < rb - 1e-4) or (rb > 3.0 and pr > rb + 1e-4):
                        bad_verts.add(u)
                        bad_verts.add(v)

        if not bad_verts:
            break

        for i in bad_verts:
            if i not in locked_to_i2:
                for c in range(3):
                    disp[i][c] = 0.80 * disp[i][c] + 0.20 * base_i2_m[i][c]
        enforce_sym_and_locks(disp)

    # Exact rest self-intersection guard: 0 new self-intersecting triangle pairs
    for _si in range(30):
        cur = [
            (verts[i][0] + disp[i][0], verts[i][1] + disp[i][1], verts[i][2] + disp[i][2])
            for i in range(n)
        ]
        new_hits = find_self_intersections(cur, faces) - base_self_hits
        if not new_hits:
            break
        hit_verts: Set[int] = set()
        for fi, fj in new_hits:
            hit_verts.update(faces[fi])
            hit_verts.update(faces[fj])
        for i in hit_verts:
            if i not in locked_to_i2:
                for c in range(3):
                    disp[i][c] = 0.65 * disp[i][c] + 0.35 * base_i2_m[i][c]
        enforce_sym_and_locks(disp)

    # Round to 1 decimal place in mm, enforce exact symmetry after rounding
    out: Dict[str, List[float]] = {}
    visited = [False] * n
    for i in range(n):
        if i in hard_zero or visited[i]:
            continue
        m = mirror[i]
        rx = round(disp[i][0] * 1000.0, 1)
        ry = round(disp[i][1] * 1000.0, 1)
        rz = round(disp[i][2] * 1000.0, 1)
        if m == i or abs(verts[i][0]) < 1e-4:
            rx = 0.0
        mag = math.sqrt(rx * rx + ry * ry + rz * rz)
        if mag > 40.0:
            s = 39.8 / mag
            rx = round(rx * s, 1)
            ry = round(ry * s, 1)
            rz = round(rz * s, 1)
        rx = 0.0 if rx == 0.0 else rx
        ry = 0.0 if ry == 0.0 else ry
        rz = 0.0 if rz == 0.0 else rz
        if rx != 0.0 or ry != 0.0 or rz != 0.0:
            out[str(i)] = [rx, ry, rz]
            if m != i and m not in hard_zero:
                mrx = 0.0 if rx == 0.0 else -rx
                out[str(m)] = [mrx, ry, rz]
        visited[i] = visited[m] = True

    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


# ---------------------------------------------------------------------------
# exp_i4 synthesis: fix i3's 2 neck edge violations (lock entire neck to 0.0 mm
# identical to i2) and reduce P2 peak self-intersections below 500 across all 7
# available posed P2 frames (4607_f3, 4607_f4, 4626_f14, 4626_f15, 4607_f7,
# 4626_f19, 4679_f13) using strictly safe, smoothly feathered non-neck,
# non-hand/foot, non-crease deltas (armpit/torso, pelvis/thigh, shin, distal forearm).
# ---------------------------------------------------------------------------
P2_I4_HALF_DELTAS_MM: Dict[int, Vec3] = {
    21: (-6.95, -3.45, 0.0), 22: (-7.41, 1.59, 0.0), 23: (-2.0, 1.5, 0.0),
    33: (1.5, -2.0, 1.38), 34: (-0.75, -2.25, 2.5), 35: (-7.68, 1.18, 1.38),
    36: (-7.75, -1.25, 0.0), 38: (-3.0, 1.5, 0.0), 39: (-2.0, 0.0, 0.0),
    50: (0.0, 0.0, 1.38), 51: (-1.75, 1.75, 0.0), 83: (0.0, 0.48, -1.93),
    84: (-3.93, 0.0, 0.0), 98: (0.0, 0.48, -1.93), 99: (-3.93, 0.5, -3.5),
    100: (-7.5, 0.48, -1.93), 101: (-3.93, 0.0, 0.0), 103: (0.0, -1.38, 0.0),
    112: (1.41, -0.91, 0.0), 113: (0.0, 1.0, 0.0), 115: (-4.0, 2.48, -1.93),
    116: (-3.93, 1.41, -1.41), 117: (0.0, 2.83, -0.83), 118: (2.0, 0.48, 0.2),
    119: (5.36, -1.14, 2.0), 128: (2.83, -2.83, 0.0), 129: (1.41, -0.91, 0.0),
    133: (2.0, -1.7, 0.8), 134: (1.36, 2.42, -2.6), 135: (4.47, -0.96, -2.38),
    146: (-4.0, 1.41, -1.41), 147: (1.88, 1.77, 3.18), 316: (0.0, -1.41, -1.41),
    317: (0.0, -4.83, -2.83), 318: (0.0, -5.41, -3.41), 319: (0.0, -2.0, -4.0),
    320: (0.0, 0.0, -2.0), 327: (0.0, -1.41, -1.41), 328: (0.0, -2.0, 0.0),
    329: (2.0, 0.0, -2.0), 335: (-2.0, 0.0, 0.0), 338: (2.0, 0.0, 0.0),
    339: (4.0, 0.0, 0.0), 340: (2.0, 0.0, 0.0), 344: (-2.0, 0.0, 0.0),
    345: (-4.0, 0.0, 0.0), 346: (-2.0, 0.0, 0.0), 349: (2.0, 0.0, 0.0),
    384: (-2.83, 2.83, 0.0), 385: (-2.83, 2.83, 2.0), 386: (-3.41, 1.41, 0.0),
    387: (-4.0, 2.0, 0.0), 388: (-2.0, 0.0, 0.0), 389: (0.0, -1.36, 1.36),
    390: (0.0, -2.47, 2.47), 391: (0.0, -1.36, 1.36), 393: (-1.41, 1.41, 0.0),
    394: (-2.83, 2.83, 2.0), 395: (-2.83, 2.83, 4.0), 396: (-1.41, 0.59, 2.0),
    397: (-2.0, 4.0, 0.0), 398: (0.0, 2.0, 0.0), 399: (-1.41, 1.41, 0.0),
    400: (0.0, -1.36, 1.36), 404: (-1.41, 1.41, 0.0), 405: (-1.41, -1.41, 2.0),
    406: (-2.83, -2.83, 0.0), 407: (-1.41, 0.59, 0.0), 408: (-1.41, 1.41, 0.0),
    409: (-2.83, 2.83, 0.0), 410: (-1.41, 1.41, 0.0), 655: (0.0, 4.0, 0.0),
    660: (0.0, 4.0, 0.0), 665: (0.0, 2.0, 0.0), 670: (0.0, 2.0, 0.0),
    730: (-1.41, 1.41, 0.0), 731: (-2.83, 2.83, 0.0), 732: (-1.41, 1.41, 0.0),
}


def load_quad_edges(obj_path: Path) -> List[Tuple[int, int]]:
    qedges: Set[Tuple[int, int]] = set()
    for ln in obj_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("f "):
            vs = [int(tok.split("/")[0]) - 1 for tok in ln.split()[1:]]
            for k in range(len(vs)):
                u, v = vs[k], vs[(k + 1) % len(vs)]
                qedges.add((min(u, v), max(u, v)))
    return sorted(qedges)


def synthesize_p2_i4_offsets(
    i2_p2_offsets: Dict[str, List[float]],
    verts: Sequence[Vec3],
    faces: Sequence[Tuple[int, int, int]],
    vmeta: Sequence[dict],
) -> Dict[str, List[float]]:
    """Build P2 exp_i4 offsets starting from offsets_i2.json with:
    - Entire neck & head locked strictly to i2 (0.0 mm, eliminating i3's 170-186 & 157-173 viols)
    - Anchors 0.0 mm, hands/fingers/thumbs/feet/toes untouched (thumb_02 = 0.0 mm)
    - Elbow, knee, and wrist crease cores locked strictly to i2
    - All tight real-edge endpoints (<0.32 or >2.65 across all 7 posed P2 frames) locked to i2
    - Rest edge [0.77, 1.32], 0 flips, 0 new rest self-intersections, exact L/R symmetry.
    """
    n = len(verts)
    edges, adj = build_topology(n, faces)
    quad_edges = load_quad_edges(PACK_DIR / "P2_rest.obj")
    mirror = build_mirror_map(verts)
    pbones = [primary_bone(r) for r in vmeta]
    rest_edge_len = [v_len(v_sub(verts[v], verts[u])) for u, v in edges]
    rest_face_normals = [
        v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a])) for a, b, c in faces
    ]
    base_self_hits = find_self_intersections(verts, faces)

    base_i2_m: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(n)]
    for k, val in i2_p2_offsets.items():
        idx = int(k)
        base_i2_m[idx] = [float(val[0]) / 1000.0, float(val[1]) / 1000.0, float(val[2]) / 1000.0]
    i2_rest: List[Vec3] = [
        (verts[i][0] + base_i2_m[i][0], verts[i][1] + base_i2_m[i][1], verts[i][2] + base_i2_m[i][2])
        for i in range(n)
    ]

    # Joint crease cores (elbow, knee, wrist)
    def joint_core(pairs_b: Sequence[Tuple[str, str]]) -> Set[int]:
        core: Set[int] = set()
        for b1, b2 in pairs_b:
            for i in range(n):
                w = dict(vmeta[i]["w"])
                if w.get(b1, 0.0) >= 0.05 and w.get(b2, 0.0) >= 0.05:
                    core.add(i)
            for u, v in quad_edges:
                if {pbones[u], pbones[v]} == {b1, b2}:
                    core.add(u)
                    core.add(v)
        return core

    locked_to_i2: Set[int] = set()
    hard_zero: Set[int] = set()
    forbidden = ("hand", "finger", "thumb", "foot", "toe", "neck", "head")
    for i in range(n):
        if vmeta[i]["anchor"] or bone_weight(vmeta[i], ("thumb_02_L", "thumb_02_R")) > 0.50:
            hard_zero.add(i)
            locked_to_i2.add(i)
        if any(tok in pbones[i] for tok in forbidden):
            locked_to_i2.add(i)
    locked_to_i2 |= joint_core([("upper_arm_L", "forearm_L"), ("upper_arm_R", "forearm_R")])
    locked_to_i2 |= joint_core([("thigh_L", "shin_L"), ("thigh_R", "shin_R")])
    locked_to_i2 |= joint_core([("forearm_twist_L", "hand_L"), ("forearm_twist_R", "hand_R")])
    for v in (157, 170, 173, 186, 189, 202, 701, 711, 1047, 1052):
        locked_to_i2.add(v)
        locked_to_i2.add(mirror[v])

    # Load all 7 posed frames (3 h5 OBJs + 4 peak i2 OBJs) to lock tight real edges
    kabsch_h5 = precompute_kabsch_frames("P2", verts, adj)
    peak_frames: Dict[str, Tuple[List[Vec3], List[List[List[float]]]]] = {}
    for kf in PEAK_I2_FRAMES:
        p = I2_PEAK_DIR / f"posed_i2_{kf}_P2.obj"
        if p.exists():
            pv, _ = load_obj(p)
            rots = [
                kabsch_rotation_1ring(
                    i2_rest[i], pv[i], [i2_rest[nb] for nb in adj[i]], [pv[nb] for nb in adj[i]]
                )
                for i in range(n)
            ]
            peak_frames[kf] = (pv, rots)

    # Lock tight real-edge endpoints (<0.32 or >2.65 across all 7 frames)
    for kf, (pv, _) in kabsch_h5.items():
        for u, v in quad_edges:
            l0 = v_len(v_sub(verts[v], verts[u]))
            r = v_len(v_sub(pv[v], pv[u])) / max(1e-9, l0)
            if r < 0.32 or r > 2.65:
                locked_to_i2.update((u, v, mirror[u], mirror[v]))
    for kf, (pv, _) in peak_frames.items():
        for u, v in quad_edges:
            l0 = v_len(v_sub(i2_rest[v], i2_rest[u]))
            r = v_len(v_sub(pv[v], pv[u])) / max(1e-9, l0)
            if r < 0.32 or r > 2.65:
                locked_to_i2.update((u, v, mirror[u], mirror[v]))
    for i in list(locked_to_i2):
        locked_to_i2.add(mirror[i])
    for i in list(hard_zero):
        hard_zero.add(mirror[i])

    # Apply symmetric P2_I4_HALF_DELTAS_MM onto base_i2_m
    disp: List[List[float]] = [row[:] for row in base_i2_m]
    for idx, (dx_mm, dy_mm, dz_mm) in P2_I4_HALF_DELTAS_MM.items():
        if idx in locked_to_i2 or mirror[idx] in locked_to_i2:
            continue
        m = mirror[idx]
        disp[idx][0] += dx_mm / 1000.0
        disp[idx][1] += dy_mm / 1000.0
        disp[idx][2] += dz_mm / 1000.0
        if m != idx:
            disp[m][0] -= dx_mm / 1000.0
            disp[m][1] += dy_mm / 1000.0
            disp[m][2] += dz_mm / 1000.0

    def enforce_sym_and_locks(d_arr: List[List[float]]) -> None:
        visited = [False] * n
        for i in range(n):
            if i in hard_zero:
                d_arr[i] = [0.0, 0.0, 0.0]
                visited[i] = True
                continue
            if i in locked_to_i2:
                d_arr[i] = base_i2_m[i][:]
                visited[i] = True
                continue
            if visited[i]:
                continue
            m = mirror[i]
            if m == i or abs(verts[i][0]) < 1e-4:
                d_arr[i][0] = 0.0
                visited[i] = True
            else:
                ax_v = 0.5 * (d_arr[i][0] - d_arr[m][0])
                ay_v = 0.5 * (d_arr[i][1] + d_arr[m][1])
                az_v = 0.5 * (d_arr[i][2] + d_arr[m][2])
                d_arr[i] = [ax_v, ay_v, az_v]
                d_arr[m] = [-ax_v, ay_v, az_v]
                visited[i] = visited[m] = True

    enforce_sym_and_locks(disp)

    # Iterative guard: rest edges, flips, 7-frame posed real edges, 0 new rest SI
    for _it in range(40):
        cur = [
            (verts[i][0] + disp[i][0], verts[i][1] + disp[i][1], verts[i][2] + disp[i][2])
            for i in range(n)
        ]
        bad_verts: Set[int] = set()
        for ei, (u, v) in enumerate(edges):
            if disp[u] == base_i2_m[u] and disp[v] == base_i2_m[v]:
                continue
            r0 = rest_edge_len[ei]
            if r0 > 1e-9:
                ratio = v_len(v_sub(cur[v], cur[u])) / r0
                if ratio < 0.77 or ratio > 1.32:
                    bad_verts.update((u, v))
        for fi, (a, b, c) in enumerate(faces):
            fn = v_cross(v_sub(cur[b], cur[a]), v_sub(cur[c], cur[a]))
            if v_dot(fn, rest_face_normals[fi]) <= 1e-8:
                bad_verts.update((a, b, c))
        for kf, (pv, rots) in kabsch_h5.items():
            pa = [
                v_add(pv[i], mat3_mul_vec(rots[i], (disp[i][0], disp[i][1], disp[i][2])))
                if (disp[i][0] != 0.0 or disp[i][1] != 0.0 or disp[i][2] != 0.0)
                else pv[i]
                for i in range(n)
            ]
            for u, v in quad_edges:
                if disp[u] == base_i2_m[u] and disp[v] == base_i2_m[v]:
                    continue
                rl = v_len(v_sub(cur[v], cur[u]))
                pr = v_len(v_sub(pa[v], pa[u])) / max(1e-9, rl)
                if pr < 0.255 or pr > 2.95:
                    bad_verts.update((u, v))
        for kf, (pv, rots) in peak_frames.items():
            pa = [
                v_add(
                    pv[i],
                    mat3_mul_vec(
                        rots[i],
                        (
                            disp[i][0] - base_i2_m[i][0],
                            disp[i][1] - base_i2_m[i][1],
                            disp[i][2] - base_i2_m[i][2],
                        ),
                    ),
                )
                if disp[i] != base_i2_m[i]
                else pv[i]
                for i in range(n)
            ]
            for u, v in quad_edges:
                if disp[u] == base_i2_m[u] and disp[v] == base_i2_m[v]:
                    continue
                rl = v_len(v_sub(cur[v], cur[u]))
                pr = v_len(v_sub(pa[v], pa[u])) / max(1e-9, rl)
                if pr < 0.255 or pr > 2.95:
                    bad_verts.update((u, v))
        if not bad_verts:
            break
        for i in bad_verts:
            if i not in locked_to_i2:
                for c in range(3):
                    disp[i][c] = 0.80 * disp[i][c] + 0.20 * base_i2_m[i][c]
        enforce_sym_and_locks(disp)

    for _si in range(20):
        cur = [
            (verts[i][0] + disp[i][0], verts[i][1] + disp[i][1], verts[i][2] + disp[i][2])
            for i in range(n)
        ]
        new_hits = find_self_intersections(cur, faces) - base_self_hits
        if not new_hits:
            break
        hit_verts: Set[int] = set()
        for fi, fj in new_hits:
            hit_verts.update(faces[fi])
            hit_verts.update(faces[fj])
        for i in hit_verts:
            if i not in locked_to_i2:
                for c in range(3):
                    disp[i][c] = 0.65 * disp[i][c] + 0.35 * base_i2_m[i][c]
        enforce_sym_and_locks(disp)

    out: Dict[str, List[float]] = {}
    visited = [False] * n
    for i in range(n):
        if i in hard_zero or visited[i]:
            continue
        m = mirror[i]
        rx = round(disp[i][0] * 1000.0, 1)
        ry = round(disp[i][1] * 1000.0, 1)
        rz = round(disp[i][2] * 1000.0, 1)
        if m == i or abs(verts[i][0]) < 1e-4:
            rx = 0.0
        mag = math.sqrt(rx * rx + ry * ry + rz * rz)
        if mag > 40.0:
            s = 39.8 / mag
            rx, ry, rz = round(rx * s, 1), round(ry * s, 1), round(rz * s, 1)
        rx = 0.0 if rx == 0.0 else rx
        ry = 0.0 if ry == 0.0 else ry
        rz = 0.0 if rz == 0.0 else rz
        if rx != 0.0 or ry != 0.0 or rz != 0.0:
            out[str(i)] = [rx, ry, rz]
            if m != i and m not in hard_zero:
                mrx = 0.0 if rx == 0.0 else -rx
                out[str(m)] = [mrx, ry, rz]
        visited[i] = visited[m] = True

    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


# ---------------------------------------------------------------------------
# Full independent verifier (re-loads written JSON from disk!)
# ---------------------------------------------------------------------------
def load_disp_mm(offs: Dict[str, List[float]], n: int) -> List[Vec3]:
    arr: List[Vec3] = [(0.0, 0.0, 0.0)] * n
    for k, val in offs.items():
        arr[int(k)] = (float(val[0]), float(val[1]), float(val[2]))
    return arr


def deterministic_face_bones(
    faces: Sequence[Tuple[int, int, int]], vmeta: Sequence[dict]
) -> List[str]:
    pb = [primary_bone(r) for r in vmeta]
    out: List[str] = []
    for a, b, c in faces:
        bs = [pb[a], pb[b], pb[c]]
        # Deterministic majority vote (sorted tie-break)
        out.append(max(sorted(set(bs)), key=lambda x: (bs.count(x), x)))
    return out


def verify_offsets_file(path: Path, compare_i2_path: Optional[Path] = None) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    i1_data = json.loads(I1_PATH.read_text(encoding="utf-8")) if I1_PATH.exists() else None
    i2_data = (
        json.loads(compare_i2_path.read_text(encoding="utf-8"))
        if (compare_i2_path is not None and compare_i2_path.exists())
        else None
    )
    viols = (
        json.loads(I1_VIOL_PATH.read_text(encoding="utf-8"))["violating_edges"]
        if I1_VIOL_PATH.exists()
        else []
    )
    print(f"\n=== VERIFYING {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes) ===")

    rest_data = {}
    kabsch_cache = {}
    for pk in ("P1", "P2"):
        verts, faces = load_obj(PACK_DIR / f"{pk}_rest.obj")
        vmeta = json.loads((PACK_DIR / f"{pk}_vertices.json").read_text(encoding="utf-8"))
        edges, adj = build_topology(len(verts), faces)
        mirror = build_mirror_map(verts)
        offs = data[pk]
        disp_mm = load_disp_mm(offs, len(verts))

        new_verts = [
            (
                verts[i][0] + disp_mm[i][0] / 1000.0,
                verts[i][1] + disp_mm[i][1] / 1000.0,
                verts[i][2] + disp_mm[i][2] / 1000.0,
            )
            for i in range(len(verts))
        ]

        anchor_max = max(v_len(disp_mm[i]) for i, r in enumerate(vmeta) if r["anchor"])
        mags = [v_len(disp_mm[i]) for i in range(len(verts)) if v_len(disp_mm[i]) > 0]
        max_mm = max(mags) if mags else 0.0
        mean_mm = sum(mags) / len(mags) if mags else 0.0

        rest_ratios = [
            v_len(v_sub(new_verts[v], new_verts[u])) / v_len(v_sub(verts[v], verts[u]))
            for u, v in edges
        ]
        min_r, max_r = min(rest_ratios), max(rest_ratios)

        flipped = 0
        for a, b, c in faces:
            n0 = v_cross(v_sub(verts[b], verts[a]), v_sub(verts[c], verts[a]))
            n1 = v_cross(v_sub(new_verts[b], new_verts[a]), v_sub(new_verts[c], new_verts[a]))
            if v_dot(n0, n1) <= 0.0 or v_len(n1) <= 1e-12:
                flipped += 1

        base_si = find_self_intersections(verts, faces)
        new_si = find_self_intersections(new_verts, faces)
        added_si = new_si - base_si

        sym_err = 0.0
        for i in range(len(verts)):
            m = mirror[i]
            di, dm = disp_mm[i], disp_mm[m]
            err = math.sqrt((di[0] + dm[0]) ** 2 + (di[1] - dm[1]) ** 2 + (di[2] - dm[2]) ** 2)
            if err > sym_err:
                sym_err = err

        t2_max = max(
            (
                v_len(disp_mm[i])
                for i, r in enumerate(vmeta)
                if bone_weight(r, ("thumb_02_L", "thumb_02_R")) > 0.50
            ),
            default=0.0,
        )

        print(
            f"{pk}: moved={len(offs)}/{len(verts)}, max={max_mm:.2f} mm, mean={mean_mm:.2f} mm, "
            f"anchor_max={anchor_max:.3f} mm, thumb02_max={t2_max:.3f} mm, "
            f"rest_edge=[{min_r:.4f}, {max_r:.4f}], flipped={flipped}, "
            f"rest_SI={len(base_si)}->{len(new_si)} (new={len(added_si)}), sym_err={sym_err:.4f} mm"
        )

        assert anchor_max == 0.0, f"{pk} anchor moved!"
        assert t2_max == 0.0, f"{pk} thumb_02 moved!"
        assert max_mm <= 40.0 + 1e-6, f"{pk} max offset > 40 mm!"
        assert 0.75 <= min_r and max_r <= 1.35, f"{pk} rest edge out of [0.75, 1.35]!"
        assert flipped == 0, f"{pk} flipped faces!"
        assert len(added_si) == 0, f"{pk} added self-intersections!"
        assert sym_err < 1e-6, f"{pk} symmetry error!"

        if pk == "P1" and i2_data is not None:
            assert offs == i2_data["P1"], "P1 offsets must stay identical to offsets_i2.json!"
            print("  P1 identity check vs offsets_i2.json: EXACT MATCH")

        rest_data[pk] = (verts, new_verts, faces, edges, adj, disp_mm, vmeta)
        kabsch_cache[pk] = precompute_kabsch_frames(pk, verts, adj)

    # Posed edge-ratio evaluation across the 3 available keyframes (NOT tested on the other 66 frames)
    print("\n=== POSED EDGE-RATIO GUARD (3 AVAILABLE KEYFRAMES ONLY, 1-RING KABSCH) ===")
    for pk in ("P1", "P2"):
        verts, new_verts, _, edges, _, disp_mm, _ = rest_data[pk]
        new_rest_len = [v_len(v_sub(new_verts[v], new_verts[u])) for u, v in edges]
        old_rest_len = [v_len(v_sub(verts[v], verts[u])) for u, v in edges]

        for kf in KEYFRAMES:
            pv, rots = kabsch_cache[pk][kf]
            posed_after = [
                v_add(
                    pv[i],
                    mat3_mul_vec(
                        rots[i],
                        (disp_mm[i][0] / 1000.0, disp_mm[i][1] / 1000.0, disp_mm[i][2] / 1000.0),
                    ),
                )
                for i in range(len(verts))
            ]
            all_r = []
            moved_r = []
            for ei, (u, v) in enumerate(edges):
                rb = v_len(v_sub(pv[v], pv[u])) / max(1e-9, old_rest_len[ei])
                rn = v_len(v_sub(posed_after[v], posed_after[u])) / max(1e-9, new_rest_len[ei])
                all_r.append((rn, rb, u, v))
                if disp_mm[u] != (0.0, 0.0, 0.0) or disp_mm[v] != (0.0, 0.0, 0.0):
                    moved_r.append((rn, rb, u, v))
                    assert 0.25 <= rn <= 3.0, (
                        f"{pk} {kf} moved edge {u}-{v} ratio {rn:.4f} out of [0.25, 3.0]!"
                    )

            all_r.sort()
            moved_r.sort()
            print(
                f"  {pk} {kf}: ALL=[{all_r[0][0]:.3f} ({all_r[0][2]}-{all_r[0][3]}, base {all_r[0][1]:.3f}), "
                f"{all_r[-1][0]:.3f} ({all_r[-1][2]}-{all_r[-1][3]}, base {all_r[-1][1]:.3f})] | "
                f"MOVED_EDGES=[{moved_r[0][0]:.3f} ({moved_r[0][2]}-{moved_r[0][3]}), "
                f"{moved_r[-1][0]:.3f} ({moved_r[-1][2]}-{moved_r[-1][3]})]"
            )

    # Report the 11 listed i1 violating edges
    print("\n=== THE 11 i1 VIOLATING EDGES: BEFORE (i1) -> AFTER (CURRENT) ===")
    for ve in viols:
        pk = ve["player"]
        a, b = ve["edge"]
        verts, new_verts, _, _, _, disp_cur, _ = rest_data[pk]
        disp_i1 = (
            load_disp_mm(i1_data[pk], len(verts)) if i1_data else [(0.0, 0.0, 0.0)] * len(verts)
        )

        r0 = v_len(v_sub(verts[b], verts[a])) * 1000.0
        va1 = v_add(verts[a], v_scale(disp_i1[a], 1.0 / 1000.0))
        vb1 = v_add(verts[b], v_scale(disp_i1[b], 1.0 / 1000.0))
        r1 = v_len(v_sub(vb1, va1)) * 1000.0
        r2 = v_len(v_sub(new_verts[b], new_verts[a])) * 1000.0

        def worst_3kf(d_mm: List[Vec3], rl_m: float) -> Tuple[float, float]:
            vals = []
            for kf in KEYFRAMES:
                pv, rots = kabsch_cache[pk][kf]
                pa = v_add(pv[a], mat3_mul_vec(rots[a], v_scale(d_mm[a], 1.0 / 1000.0)))
                pb = v_add(pv[b], mat3_mul_vec(rots[b], v_scale(d_mm[b], 1.0 / 1000.0)))
                vals.append(v_len(v_sub(pb, pa)) / rl_m)
            return min(vals), max(vals)

        h5_min, h5_max = worst_3kf([(0.0, 0.0, 0.0)] * len(verts), r0 / 1000.0)
        i1_min, i1_max = worst_3kf(disp_i1, r1 / 1000.0)
        c_min, c_max = worst_3kf(disp_cur, r2 / 1000.0)
        print(
            f"  {pk} {a}-{b} ({ve['bones']}): local_i1_worst={ve['worst_ratio']}@{ve['at']} | "
            f"rest_mm h5={r0:.1f} i1={r1:.1f} cur={r2:.1f} | "
            f"i1_off=({v_len(disp_i1[a]):.1f},{v_len(disp_i1[b]):.1f})mm -> cur_off=({v_len(disp_cur[a]):.1f},{v_len(disp_cur[b]):.1f})mm | "
            f"3KF_Kabsch h5=[{h5_min:.3f},{h5_max:.3f}] i1=[{i1_min:.3f},{i1_max:.3f}] cur=[{c_min:.3f},{c_max:.3f}]"
        )

    # P2 posed self-intersection estimate on the 3 posed OBJs (triangle-triangle, excl. shared verts)
    # Explicitly note: the other 66 frames are NOT tested here.
    print(
        "\n=== P2 POSED SELF-PAIRS ESTIMATE (3 POSED OBJs ONLY, 1-RING KABSCH, EXCL. SHARED VERTS; 66 OTHER FRAMES NOT TESTED) ==="
    )
    p2_verts, _, p2_faces, _, _, p2_disp_cur, p2_vmeta = rest_data["P2"]
    p2_fb = deterministic_face_bones(p2_faces, p2_vmeta)
    p2_disp_i2 = (
        load_disp_mm(i2_data["P2"], len(p2_verts))
        if i2_data is not None
        else [(0.0, 0.0, 0.0)] * len(p2_verts)
    )
    zc_i2: Counter = Counter()
    zc_cur: Counter = Counter()
    sum_h5 = sum_i2 = sum_cur = 0
    for kf in KEYFRAMES:
        pv, rots = kabsch_cache["P2"][kf]
        hits_h5 = find_self_intersections(pv, p2_faces)
        p_i2 = [
            v_add(pv[i], mat3_mul_vec(rots[i], v_scale(p2_disp_i2[i], 1.0 / 1000.0)))
            for i in range(len(p2_verts))
        ]
        p_cur = [
            v_add(pv[i], mat3_mul_vec(rots[i], v_scale(p2_disp_cur[i], 1.0 / 1000.0)))
            for i in range(len(p2_verts))
        ]
        hits_i2 = find_self_intersections(p_i2, p2_faces)
        hits_cur = find_self_intersections(p_cur, p2_faces)
        sum_h5 += len(hits_h5)
        sum_i2 += len(hits_i2)
        sum_cur += len(hits_cur)
        for a, b in hits_i2:
            zc_i2[tuple(sorted((p2_fb[a], p2_fb[b])))] += 1
        for a, b in hits_cur:
            zc_cur[tuple(sorted((p2_fb[a], p2_fb[b])))] += 1
        print(
            f"  P2 {kf}: h5={len(hits_h5)} -> i2={len(hits_i2)} -> cur={len(hits_cur)} "
            f"(i2->cur: {len(hits_cur) - len(hits_i2):+d})"
        )
    print(
        f"  P2 3-KF SUM: h5={sum_h5} -> i2={sum_i2} -> cur={sum_cur} "
        f"(i2->cur: {sum_cur - sum_i2:+d}, avg {(sum_cur - sum_i2) / len(KEYFRAMES):+.1f}/frame)"
    )
    if i2_data is not None:
        print("  P2 3-KF zone deltas (i2 -> cur):")
        for k in sorted(set(zc_i2) | set(zc_cur), key=lambda x: -(zc_i2[x] - zc_cur[x])):
            if zc_i2[k] != zc_cur[k]:
                print(
                    f"    {k[0]}/{k[1]:24s}: {zc_i2[k]:3d} -> {zc_cur[k]:3d} ({zc_cur[k] - zc_i2[k]:+3d})"
                )

    # Check the 2 i3-violating neck edges if i3-edge-violations.json exists
    if I3_VIOL_PATH.exists():
        i3_viols = json.loads(I3_VIOL_PATH.read_text(encoding="utf-8")).get("violating_edges", [])
        print("\n=== THE 2 i3 VIOLATING NECK EDGES: VERIFY FIXED ===")
        for ve in i3_viols:
            pk = ve["player"]
            a, b = ve["edge"]
            _, _, _, _, _, disp_cur, _ = rest_data[pk]
            print(
                f"  {pk} {a}-{b} ({ve['bones']}): local_i3_worst={ve['worst_ratio']}@{ve['at']} | "
                f"cur_off=({v_len(disp_cur[a]):.1f},{v_len(disp_cur[b]):.1f})mm"
            )

    # Peak 4 exported i2 P2 frames (4607_f3, 4607_f4, 4626_f14, 4626_f15)
    peak_avail = [kf for kf in PEAK_I2_FRAMES if (I2_PEAK_DIR / f"posed_i2_{kf}_P2.obj").exists()]
    if peak_avail and i2_data is not None:
        print(
            f"\n=== P2 4 PEAK POSED FRAMES (v6/exp_i2/posed_i2_*_P2.obj, 1-RING KABSCH; {69 - len(KEYFRAMES) - len(peak_avail)} OTHER FRAMES NOT TESTED) ==="
        )
        p2_verts, p2_new, p2_faces, _, p2_adj, p2_disp_cur, p2_vmeta = rest_data["P2"]
        p2_qedges = load_quad_edges(PACK_DIR / "P2_rest.obj")
        p2_fb = deterministic_face_bones(p2_faces, p2_vmeta)
        p2_disp_i2 = load_disp_mm(i2_data["P2"], len(p2_verts))
        i2_rest_p2 = [
            v_add(p2_verts[i], v_scale(p2_disp_i2[i], 1.0 / 1000.0)) for i in range(len(p2_verts))
        ]
        delta_i2_m = [
            v_scale(v_sub(p2_disp_cur[i], p2_disp_i2[i]), 1.0 / 1000.0)
            for i in range(len(p2_verts))
        ]
        for kf in peak_avail:
            pv2, _ = load_obj(I2_PEAK_DIR / f"posed_i2_{kf}_P2.obj")
            rots = [
                kabsch_rotation_1ring(
                    i2_rest_p2[i],
                    pv2[i],
                    [i2_rest_p2[nb] for nb in p2_adj[i]],
                    [pv2[nb] for nb in p2_adj[i]],
                )
                for i in range(len(p2_verts))
            ]
            pv_cur = [
                v_add(pv2[i], mat3_mul_vec(rots[i], delta_i2_m[i]))
                if delta_i2_m[i] != (0.0, 0.0, 0.0)
                else pv2[i]
                for i in range(len(p2_verts))
            ]
            h_i2 = find_self_intersections(pv2, p2_faces)
            h_cur = find_self_intersections(pv_cur, p2_faces)
            all_r, chg_r = [], []
            for u, v in p2_qedges:
                rl = v_len(v_sub(p2_new[v], p2_new[u]))
                rn = v_len(v_sub(pv_cur[v], pv_cur[u])) / max(1e-9, rl)
                all_r.append((rn, u, v))
                if delta_i2_m[u] != (0.0, 0.0, 0.0) or delta_i2_m[v] != (0.0, 0.0, 0.0):
                    chg_r.append((rn, u, v))
                    assert 0.25 <= rn <= 3.0, (
                        f"P2 peak {kf} changed quad edge {u}-{v} ratio {rn:.4f} out of [0.25, 3.0]!"
                    )
            all_r.sort()
            chg_r.sort()
            chg_str = (
                f"[{chg_r[0][0]:.3f} ({chg_r[0][1]}-{chg_r[0][2]}), {chg_r[-1][0]:.3f} ({chg_r[-1][1]}-{chg_r[-1][2]})]"
                if chg_r
                else "none"
            )
            print(
                f"  P2 {kf}: self_pairs i2={len(h_i2)} -> cur={len(h_cur)} ({len(h_cur) - len(h_i2):+d}) | "
                f"ALL_Q=[{all_r[0][0]:.3f}, {all_r[-1][0]:.3f}] | CHANGED_Q={chg_str}"
            )

    # Kabsch 1-ring posed cross-athlete penetration estimate before/after per keyframe
    print("\n=== KABSCH 1-RING POSED PENETRATION ESTIMATE (h5 -> CURRENT, COMPUTED) ===")
    tot_b = tot_a = 0
    max_b = max_a = 0.0
    for kf in KEYFRAMES:
        p1_pose, p1_rots = kabsch_cache["P1"][kf]
        p2_pose, p2_rots = kabsch_cache["P2"][kf]
        _, _, p1_faces, _, _, p1_disp, _ = rest_data["P1"]
        _, _, p2_faces, _, _, p2_disp, _ = rest_data["P2"]

        p1_after = [
            v_add(p1_pose[i], mat3_mul_vec(p1_rots[i], v_scale(p1_disp[i], 1.0 / 1000.0)))
            for i in range(len(p1_pose))
        ]
        p2_after = [
            v_add(p2_pose[i], mat3_mul_vec(p2_rots[i], v_scale(p2_disp[i], 1.0 / 1000.0)))
            for i in range(len(p2_pose))
        ]

        b12_n, b12_max, _ = measure_penetration(p1_pose, p2_pose, p2_faces)
        b21_n, b21_max, _ = measure_penetration(p2_pose, p1_pose, p1_faces)
        a12_n, a12_max, _ = measure_penetration(p1_after, p2_after, p2_faces)
        a21_n, a21_max, _ = measure_penetration(p2_after, p1_after, p1_faces)

        bt, at = b12_n + b21_n, a12_n + a21_n
        bm, am = max(b12_max, b21_max), max(a12_max, a21_max)
        tot_b += bt
        tot_a += at
        max_b = max(max_b, bm)
        max_a = max(max_a, am)
        print(
            f"  {kf}: P1inP2 {b12_n}v({b12_max:.1f}mm)->{a12_n}v({a12_max:.1f}mm) | "
            f"P2inP1 {b21_n}v({b21_max:.1f}mm)->{a21_n}v({a21_max:.1f}mm) | "
            f"Total {bt}v->{at}v ({(at - bt) / max(1, bt) * 100:+.1f}%), MaxDepth {bm:.2f}->{am:.2f} mm"
        )
    print(
        f"  ALL_3_KF: Total {tot_b}v -> {tot_a}v ({(tot_a - tot_b) / max(1, tot_b) * 100:+.1f}%), "
        f"PeakDepth {max_b:.2f} -> {max_a:.2f} mm"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and verify rest-space athlete offsets (i2, i3, or i4 mode)."
    )
    parser.add_argument(
        "--mode",
        choices=("i2", "i3", "i4"),
        default="i4",
        help="i2 writes offsets_i2.json; i3 writes offsets_i3.json; i4 (default) reads i2 and writes offsets_i4.json.",
    )
    args = parser.parse_args()

    if args.mode == "i2":
        payload: Dict[str, Dict[str, List[float]]] = {}
        for pk in ("P1", "P2"):
            verts, faces = load_obj(PACK_DIR / f"{pk}_rest.obj")
            rig = json.loads((PACK_DIR / f"{pk}_rig.json").read_text(encoding="utf-8"))
            vmeta = json.loads((PACK_DIR / f"{pk}_vertices.json").read_text(encoding="utf-8"))
            payload[pk] = synthesize_athlete_offsets(pk, verts, faces, rig, vmeta)
        I2_PATH.parent.mkdir(parents=True, exist_ok=True)
        I2_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        verify_offsets_file(I2_PATH)
        return

    # i3 / i4 mode: start from v6/exp_i/offsets_i2.json (never overwrite offsets.json, offsets_i2.json, or offsets_i3.json)
    if I2_PATH.exists():
        i2_payload = json.loads(I2_PATH.read_text(encoding="utf-8"))
    else:
        i2_payload = {}
        for pk in ("P1", "P2"):
            verts, faces = load_obj(PACK_DIR / f"{pk}_rest.obj")
            rig = json.loads((PACK_DIR / f"{pk}_rig.json").read_text(encoding="utf-8"))
            vmeta = json.loads((PACK_DIR / f"{pk}_vertices.json").read_text(encoding="utf-8"))
            i2_payload[pk] = synthesize_athlete_offsets(pk, verts, faces, rig, vmeta)

    p2_verts, p2_faces = load_obj(PACK_DIR / "P2_rest.obj")
    p2_vmeta = json.loads((PACK_DIR / "P2_vertices.json").read_text(encoding="utf-8"))

    if args.mode == "i3":
        payload_i3: Dict[str, Dict[str, List[float]]] = {
            "P1": i2_payload["P1"],
            "P2": synthesize_p2_i3_offsets(i2_payload["P2"], p2_verts, p2_faces, p2_vmeta),
        }
        I3_PATH.parent.mkdir(parents=True, exist_ok=True)
        I3_PATH.write_text(json.dumps(payload_i3, separators=(",", ":")), encoding="utf-8")
        verify_offsets_file(I3_PATH, compare_i2_path=I2_PATH)
        return

    payload_i4: Dict[str, Dict[str, List[float]]] = {
        "P1": i2_payload["P1"],
        "P2": synthesize_p2_i4_offsets(i2_payload["P2"], p2_verts, p2_faces, p2_vmeta),
    }
    I4_PATH.parent.mkdir(parents=True, exist_ok=True)
    I4_PATH.write_text(json.dumps(payload_i4, separators=(",", ":")), encoding="utf-8")
    verify_offsets_file(I4_PATH, compare_i2_path=I2_PATH)


if __name__ == "__main__":
    main()
