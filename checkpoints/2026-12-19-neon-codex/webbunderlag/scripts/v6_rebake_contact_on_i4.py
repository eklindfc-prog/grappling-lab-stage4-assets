"""Re-bake bounded inter-athlete contact shape keys directly on top of i4-reference.blend (exp_i5).

Preserves all hard constraints:
  - 42 bones, bone hierarchy, rest matrices, animation, 1,053 vertices & vertex weights untouched.
  - 200 skin-anchor vertices locked (0 contact delta).
  - Strips stale pre-i4 *_Contact_* shape keys (baked on thicker exp_g2 geometry) and their fcurves,
    then re-optimizes fresh sparse contact shape keys on the slimmed i4 base mesh.
  - Keeps single-key and combined-frame rest-space morph deltas <= --budget-mm (default 21.8 mm < 22 mm).
  - Guards edge ratios with an internal margin [0.184, 3.22] inside [0.18, 3.25] AND never allows
    self-intersection pairs to exceed the input i4 baseline per frame.
  - Preserves exact branch continuity (4607 last keyframe == 4626/4679 first keyframe).

Usage (Blender 5.3):
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
    baselines/i4-reference/i4-reference.blend \
    --python scripts/v6_rebake_contact_on_i4.py -- \
    --anchor-map v6/exp_i4/anchor-map.json \
    --out v6/exp_i5/i5.blend \
    --report v6/exp_i5/contact-i5.json
"""

import collections
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def opt(name, default=None, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


OUT = opt("--out")
REPORT = opt("--report")
ANCHORS = opt("--anchor-map")
BUDGET = opt("--budget-mm", 21.8, float) / 1000.0
SHARE = opt("--share", 0.55, float)
MARGIN = opt("--margin-mm", 1.5, float) / 1000.0
ITERS = opt("--iters", 4, int)
SMOOTH = opt("--smooth", 3, int)
GUARD = opt("--guard-rounds", 12, int)
EDGE_MIN = opt("--edge-min", 0.184, float)
EDGE_MAX = opt("--edge-max", 3.22, float)
MEASURE_ONLY = "--measure" in argv

CLIPS = [(4607, 4), (4626, 7), (4679, 3)]
DIRS = [
    Vector((1.0, 0.0013, 0.0007)).normalized(),
    Vector((0.0011, 1.0, 0.0017)).normalized(),
    Vector((0.0009, 0.0015, 1.0)).normalized(),
]

protect = collections.defaultdict(set)
if ANCHORS:
    with open(ANCHORS, encoding="utf-8-sig") as fh:
        am = json.load(fh)
    for scd in am["scenes"].values():
        for pk, pm in scd["players"].items():
            for j in pm.values():
                protect[int(pk.split("_")[1])].update(j["skin_correspondence"]["vertex_indices"])


def scene_of(line):
    return next(s for s in bpy.data.scenes if f"SK_L{line}_P1_Mesh" in s.objects)


def fcurves_of(id_data):
    ad = id_data.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    if hasattr(act, "fcurves") and len(getattr(act, "fcurves", [])):
        return list(act.fcurves)
    out = []
    slot = getattr(ad, "action_slot", None)
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            cb = strip.channelbag(slot) if slot is not None else None
            if cb is not None:
                out += list(cb.fcurves)
    return out


def remove_fcurve_by_datapath(id_data, target_dp):
    ad = id_data.animation_data
    act = ad.action if ad else None
    if act is None:
        return 0
    removed = 0
    if hasattr(act, "fcurves") and len(getattr(act, "fcurves", [])):
        for fc in [c for c in act.fcurves if c.data_path == target_dp]:
            act.fcurves.remove(fc)
            removed += 1
        return removed
    slot = getattr(ad, "action_slot", None)
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            cb = strip.channelbag(slot) if slot is not None else None
            if cb is not None:
                for fc in [c for c in cb.fcurves if c.data_path == target_dp]:
                    cb.fcurves.remove(fc)
                    removed += 1
    return removed


def key_fcurves(m):
    sk = m.data.shape_keys
    res = {}
    if not sk:
        return res
    for fc in fcurves_of(sk):
        dp = fc.data_path
        if dp.startswith('key_blocks["') and dp.endswith('"].value'):
            res[dp[len('key_blocks["') : -len('"].value')]] = fc
    return res


def is_contact_key_name(name):
    return "_Contact_" in name


def strip_old_contact_keys(m):
    sk = m.data.shape_keys
    if not sk:
        return 0
    old_names = [kb.name for kb in list(sk.key_blocks)[1:] if is_contact_key_name(kb.name)]
    for name in old_names:
        remove_fcurve_by_datapath(sk, f'key_blocks["{name}"].value')
        kb = sk.key_blocks.get(name)
        if kb is not None:
            m.shape_key_remove(kb)
    m.data.update()
    return len(old_names)


def frame_eval(sc, f):
    vl = sc.view_layers[0]
    with bpy.context.temp_override(scene=sc, view_layer=vl):
        sc.frame_set(f)
        vl.update()
        return bpy.context.evaluated_depsgraph_get()


def posed(m, dg):
    em = m.evaluated_get(dg)
    me = em.to_mesh()
    mw = em.matrix_world
    co = [mw @ v.co for v in me.vertices]
    me.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    nrm = [(mw.to_3x3() @ v.normal).normalized() for v in me.vertices]
    em.to_mesh_clear()
    return co, tris, nrm


def inside(bvh, p):
    votes = 0
    for d in DIRS:
        n, o = 0, p.copy()
        for _ in range(64):
            hit = bvh.ray_cast(o, d)
            if hit[0] is None:
                break
            n += 1
            o = hit[0] + d * 1e-6
        votes += n % 2
    return votes >= 2


def penetration(coA, bvhB):
    res = {}
    for i, p in enumerate(coA):
        if inside(bvhB, p):
            q = bvhB.find_nearest(p)
            res[i] = q[3] if q[0] is not None else 0.0
    return res


def lbs_3x3(m, arm, dg, vi_list):
    ea = arm.evaluated_get(dg)
    amw = ea.matrix_world
    S = {}
    for pb in ea.pose.bones:
        S[pb.name] = (
            amw @ pb.matrix @ arm.data.bones[pb.name].matrix_local.inverted() @ amw.inverted()
        ).to_3x3()
    gname = {g.index: g.name for g in m.vertex_groups}
    mw3 = m.matrix_world.to_3x3()
    out = {}
    for vi in vi_list:
        A = Matrix(((0, 0, 0), (0, 0, 0), (0, 0, 0)))
        for g in m.data.vertices[vi].groups:
            n = gname[g.group]
            if n in S:
                A = A + S[n] * g.weight
        out[vi] = A @ mw3
    return out


def stats(pen):
    d = list(pen.values())
    return {
        "verts": len(d),
        "max_mm": round(max(d) * 1000.0, 2) if d else 0.0,
        "mean_mm": round(sum(d) / len(d) * 1000.0, 2) if d else 0.0,
    }


def measure_all(tag):
    out = {}
    for line, _nkf in CLIPS:
        sc = scene_of(line)
        ms = {p: sc.objects[f"SK_L{line}_P{p}_Mesh"] for p in (1, 2)}
        per = []
        for f in range(1, sc.frame_end + 1):
            dg = frame_eval(sc, f)
            g = {p: posed(ms[p], dg) for p in (1, 2)}
            bvh = {p: BVHTree.FromPolygons(g[p][0], g[p][1], all_triangles=True) for p in (1, 2)}
            pen12 = penetration(g[1][0], bvh[2])
            pen21 = penetration(g[2][0], bvh[1])
            pairs = len(bvh[1].overlap(bvh[2]))
            per.append(
                {
                    "frame": f,
                    "kf": (f - 1) % 6 == 0,
                    "P1_in_P2": stats(pen12),
                    "P2_in_P1": stats(pen21),
                    "tri_pairs": pairs,
                }
            )
        out[str(line)] = per
    tot = [r for v in out.values() for r in v]
    summ = {
        "frames": len(tot),
        "mean_penetrating_verts": round(
            sum(r["P1_in_P2"]["verts"] + r["P2_in_P1"]["verts"] for r in tot) / len(tot), 1
        ),
        "max_depth_mm": max(
            max(r["P1_in_P2"]["max_mm"], r["P2_in_P1"]["max_mm"]) for r in tot
        ),
        "mean_depth_mm": round(
            sum(r["P1_in_P2"]["mean_mm"] + r["P2_in_P1"]["mean_mm"] for r in tot)
            / (2 * len(tot)),
            2,
        ),
        "max_tri_pairs": max(r["tri_pairs"] for r in tot),
        "sum_tri_pairs": sum(r["tri_pairs"] for r in tot),
    }
    print(f"[rebake-i4] {tag} " + json.dumps(summ), flush=True)
    return summ, out


def adjacency(m):
    adj = collections.defaultdict(set)
    for e in m.data.edges:
        a, b = e.vertices
        adj[a].add(b)
        adj[b].add(a)
    return adj


def orig_delta_frames(m, nfr):
    """D_orig(f)[v] for all frames from non-contact corrective shape keys (rest-local)."""
    kb = m.data.shape_keys.key_blocks
    basis = kb[0].data
    fcs = key_fcurves(m)
    keys = [k for k in list(kb)[1:] if not is_contact_key_name(k.name)]
    rel = [[k.data[i].co - basis[i].co for i in range(len(basis))] for k in keys]
    out = []
    for f in range(1, nfr + 1):
        w = [fcs[k.name].evaluate(f) if k.name in fcs else k.value for k in keys]
        out.append(w)
    return rel, out


def write_contact_keys(m, nkf, C, nfr):
    kb = m.data.shape_keys.key_blocks
    basis = kb[0].data
    pre = m.name[: -len("Mesh")]
    fcs = key_fcurves(m)
    for k in range(nkf):
        name = f"{pre}Contact_{k}"
        key = kb.get(name) or m.shape_key_add(name=name, from_mix=False)
        for i in range(len(basis)):
            key.data[i].co = basis[i].co + C[k].get(i, Vector())
        if name not in fcs:
            for f in range(1, nfr + 1):
                t = (f - 1) / 6.0
                key.value = max(0.0, 1.0 - abs(t - k))
                key.keyframe_insert("value", frame=f)
    for name, fc in key_fcurves(m).items():
        if is_contact_key_name(name):
            for p in fc.keyframe_points:
                p.interpolation = "LINEAR"
            fc.update()
    m.data.update()


def self_pairs(co, tris):
    bvh = BVHTree.FromPolygons(co, tris, all_triangles=True)
    return [(i, j) for i, j in bvh.overlap(bvh) if i < j and not (set(tris[i]) & set(tris[j]))]


def frame_checks(line):
    sc = scene_of(line)
    res = {}
    ms = {p: sc.objects[f"SK_L{line}_P{p}_Mesh"] for p in (1, 2)}
    rest = {}
    for p in (1, 2):
        mw = ms[p].matrix_world
        vr = [mw @ v.co for v in ms[p].data.vertices]
        rest[p] = [
            (e.vertices[0], e.vertices[1], (vr[e.vertices[0]] - vr[e.vertices[1]]).length)
            for e in ms[p].data.edges
        ]
    for f in range(1, sc.frame_end + 1):
        dg = frame_eval(sc, f)
        for p in (1, 2):
            co, tris, _n = posed(ms[p], dg)
            ev = set()
            for a, b, rl in rest[p]:
                if rl > 1e-6:
                    r = (co[a] - co[b]).length / rl
                    if r < EDGE_MIN or r > EDGE_MAX:
                        ev.update((a, b))
            sp = self_pairs(co, tris)
            res[(f, p)] = (ev, set(sp), tris)
    return res


def hat(f, k):
    return max(0.0, 1.0 - abs((f - 1) / 6.0 - k))


def main():
    before_summ, before_detail = measure_all("INPUT_I4")
    report = {
        "before": before_summ,
        "params": {
            "budget_mm": BUDGET * 1000.0,
            "share": SHARE,
            "margin_mm": MARGIN * 1000.0,
            "iters": ITERS,
            "smooth": SMOOTH,
            "edge_guard": [EDGE_MIN, EDGE_MAX],
        },
        "before_detail": before_detail,
    }

    if MEASURE_ONLY:
        if REPORT:
            with open(REPORT, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=1)
        print("REBAKE_MEASURE_DONE", flush=True)
        return

    # Record input i4 self-intersection baseline so re-bake never introduces new self-pairs
    base_self = {
        line: {k: v[1] for k, v in frame_checks(line).items()} for line, _n in CLIPS
    }

    # Strip stale pre-i4 Contact_* shape keys cleanly
    stripped = {}
    for line, _nkf in CLIPS:
        sc = scene_of(line)
        for p in (1, 2):
            m = sc.objects[f"SK_L{line}_P{p}_Mesh"]
            stripped[f"{line}_P{p}"] = strip_old_contact_keys(m)
    print("[rebake-i4] stripped old contact keys:", json.dumps(stripped), flush=True)
    clean_summ, _ = measure_all("CLEAN_I4_NO_CONTACT")
    report["stripped_old_keys"] = stripped
    report["clean_no_contact"] = clean_summ

    scale = max(
        max(o.matrix_world.to_scale())
        for o in bpy.data.objects
        if o.type == "MESH" and o.name.startswith("SK_L")
    )
    local_budget = BUDGET / scale
    print(
        "[rebake-i4] local budget mm",
        round(local_budget * 1000.0, 3),
        "scale",
        round(scale, 4),
        flush=True,
    )

    C = {(line, p): [{} for _ in range(nkf)] for line, nkf in CLIPS for p in (1, 2)}
    clamped = 0

    for it in range(ITERS):
        for line, nkf in CLIPS:
            sc = scene_of(line)
            ms = {p: sc.objects[f"SK_L{line}_P{p}_Mesh"] for p in (1, 2)}
            arms = {p: sc.objects[f"SK_L{line}_P{p}_Armature"] for p in (1, 2)}
            adj = {p: adjacency(ms[p]) for p in (1, 2)}

            for k in range(nkf):
                f = 1 + 6 * k
                if line != 4607 and k == 0:
                    for p in (1, 2):
                        C[(line, p)][0] = {vi: v.copy() for vi, v in C[(4607, p)][3].items()}
                    continue

                dg = frame_eval(sc, f)
                g = {p: posed(ms[p], dg) for p in (1, 2)}
                bvh = {
                    p: BVHTree.FromPolygons(g[p][0], g[p][1], all_triangles=True) for p in (1, 2)
                }

                for p, q in ((1, 2), (2, 1)):
                    pen = penetration(g[p][0], bvh[q])
                    mag = {vi: SHARE * d + MARGIN for vi, d in pen.items() if vi not in protect[p]}
                    field = dict(mag)
                    for ring, fall in ((1, 0.62), (2, 0.32)):
                        add = {}
                        for vi, mval in mag.items():
                            frontier = {vi}
                            for _ in range(ring):
                                frontier = {n for x in frontier for n in adj[p][x]}
                            for n in frontier:
                                if n not in protect[p]:
                                    add[n] = max(add.get(n, 0.0), mval * fall)
                        for n, val in add.items():
                            field[n] = max(field.get(n, 0.0), val)
                    if not field:
                        continue
                    A = lbs_3x3(ms[p], arms[p], dg, list(field.keys()))
                    for vi, mval in field.items():
                        try:
                            dl = A[vi].inverted() @ (-g[p][2][vi] * mval)
                        except ValueError:
                            continue
                        C[(line, p)][k][vi] = C[(line, p)][k].get(vi, Vector()) + dl

            for p in (1, 2):
                for k in range(nkf):
                    c = C[(line, p)][k]
                    for _s in range(SMOOTH):
                        support = set(c) | {n for vi in c for n in adj[p][vi] if n not in protect[p]}
                        c = {
                            vi: c.get(vi, Vector()) * 0.5
                            + sum((c.get(n, Vector()) for n in adj[p][vi]), Vector())
                            * (0.5 / max(1, len(adj[p][vi])))
                            for vi in support
                        }
                    C[(line, p)][k] = {vi: v for vi, v in c.items() if v.length > 1e-5}
                write_contact_keys(ms[p], nkf, C[(line, p)], sc.frame_end)

        # Enforce combined-frame & single-key morph budget on every frame
        for line, nkf in CLIPS:
            sc = scene_of(line)
            nfr = sc.frame_end
            for p in (1, 2):
                m = sc.objects[f"SK_L{line}_P{p}_Mesh"]
                rel, W = orig_delta_frames(m, nfr)
                verts = set().union(*[set(c.keys()) for c in C[(line, p)]])
                for vi in verts:

                    def worst(s):
                        w = max(
                            (C[(line, p)][k][vi].length * s for k in range(nkf) if vi in C[(line, p)][k]),
                            default=0.0,
                        )
                        for f in range(1, nfr + 1):
                            d = Vector()
                            for j, wj in enumerate(W[f - 1]):
                                if abs(wj) > 1e-12:
                                    d += rel[j][vi] * wj
                            for k in range(nkf):
                                h = hat(f, k)
                                if h and vi in C[(line, p)][k]:
                                    d += C[(line, p)][k][vi] * (h * s)
                            w = max(w, d.length)
                        return w

                    if worst(1.0) <= local_budget:
                        continue
                    lo, hi = 0.0, 1.0
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if worst(mid) <= local_budget else (lo, mid)
                    clamped += 1
                    for k in range(nkf):
                        if vi in C[(line, p)][k]:
                            C[(line, p)][k][vi] = C[(line, p)][k][vi] * lo

            if line != 4607:
                for p in (1, 2):
                    C[(line, p)][0] = {vi: v.copy() for vi, v in C[(4607, p)][3].items()}
            for p in (1, 2):
                write_contact_keys(sc.objects[f"SK_L{line}_P{p}_Mesh"], nkf, C[(line, p)], nfr)

        iter_summ, _ = measure_all(f"ITER{it + 1}")
        report[f"iter{it + 1}"] = iter_summ

    # Repair rounds: dampen any vertex (plus 1-ring) causing edge violations or new self-pairs
    repairs = []
    for rnd in range(GUARD):
        bad_total = 0
        for line, nkf in CLIPS:
            sc = scene_of(line)
            chk = frame_checks(line)
            for p in (1, 2):
                m = sc.objects[f"SK_L{line}_P{p}_Mesh"]
                adj = adjacency(m)
                moved = set().union(*[set(c.keys()) for c in C[(line, p)]])
                bad = set()
                for f in range(1, sc.frame_end + 1):
                    ev, sp, tris = chk[(f, p)]
                    bad |= ev & moved
                    for i, j in sp - base_self[line][(f, p)]:
                        bad |= (set(tris[i]) | set(tris[j])) & moved
                if not bad:
                    continue
                ring = bad | {n for v in bad for n in adj[v]}
                for k in range(nkf):
                    for vi in ring:
                        if vi in C[(line, p)][k]:
                            C[(line, p)][k][vi] = C[(line, p)][k][vi] * 0.5
                        if line != 4607 and k == 0 and vi in C[(4607, p)][3]:
                            C[(4607, p)][3][vi] = C[(4607, p)][3][vi] * 0.5
                bad_total += len(bad)

        for p in (1, 2):
            for line in (4626, 4679):
                C[(line, p)][0] = {vi: v.copy() for vi, v in C[(4607, p)][3].items()}
        for line, nkf in CLIPS:
            sc = scene_of(line)
            for p in (1, 2):
                write_contact_keys(sc.objects[f"SK_L{line}_P{p}_Mesh"], nkf, C[(line, p)], sc.frame_end)
        repairs.append(bad_total)
        print(f"[rebake-i4] repair round {rnd + 1}: bad vertices {bad_total}", flush=True)
        if bad_total == 0:
            break

    # Final exact budget + branch lock pass
    for r in range(6):
        changed = 0
        for line, nkf in CLIPS:
            sc = scene_of(line)
            nfr = sc.frame_end
            for p in (1, 2):
                m = sc.objects[f"SK_L{line}_P{p}_Mesh"]
                rel, W = orig_delta_frames(m, nfr)
                CC = C[(line, p)]
                for vi in set().union(*[set(c.keys()) for c in CC]):

                    def worst(s):
                        w = max((CC[k][vi].length * s for k in range(nkf) if vi in CC[k]), default=0.0)
                        for f in range(1, nfr + 1):
                            d = Vector()
                            for j, wj in enumerate(W[f - 1]):
                                if abs(wj) > 1e-12:
                                    d += rel[j][vi] * wj
                            for k in range(nkf):
                                h = hat(f, k)
                                if h and vi in CC[k]:
                                    d += CC[k][vi] * (h * s)
                            w = max(w, d.length)
                        return w

                    if worst(1.0) <= local_budget:
                        continue
                    lo, hi = 0.0, 1.0
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if worst(mid) <= local_budget else (lo, mid)
                    for k in range(nkf):
                        if vi in CC[k]:
                            CC[k][vi] = CC[k][vi] * lo
                    changed += 1
                    clamped += 1
        for p in (1, 2):
            keys = set(C[(4607, p)][3]) | set(C[(4626, p)][0]) | set(C[(4679, p)][0])
            for vi in keys:
                cands = [
                    C[(4607, p)][3].get(vi, Vector()),
                    C[(4626, p)][0].get(vi, Vector()),
                    C[(4679, p)][0].get(vi, Vector()),
                ]
                best = min(cands, key=lambda v: v.length).copy()
                C[(4607, p)][3][vi] = best.copy()
                C[(4626, p)][0][vi] = best.copy()
                C[(4679, p)][0][vi] = best.copy()
        for line, nkf in CLIPS:
            sc = scene_of(line)
            for p in (1, 2):
                write_contact_keys(sc.objects[f"SK_L{line}_P{p}_Mesh"], nkf, C[(line, p)], sc.frame_end)
        print(f"[rebake-i4] final budget round {r + 1}: rescaled {changed}", flush=True)
        if changed == 0:
            break

    after_summ, after_detail = measure_all("AFTER_REBAKE_I5")
    report.update(
        repairs=repairs,
        after=after_summ,
        after_detail=after_detail,
        clamped_vertices=clamped,
        contact_verts={f"{l}_P{p}": [len(c) for c in C[(l, p)]] for (l, p) in C},
        max_contact_key_mm=round(
            max((v.length for cs in C.values() for c in cs for v in c.values()), default=0.0)
            * 1000.0,
            3,
        ),
    )

    if OUT:
        bpy.ops.wm.save_as_mainfile(filepath=OUT)
    if REPORT:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print("REBAKE_I4_DONE", flush=True)


if __name__ == "__main__":
    main()
