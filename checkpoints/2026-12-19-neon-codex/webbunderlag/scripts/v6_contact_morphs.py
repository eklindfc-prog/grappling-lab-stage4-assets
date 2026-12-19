"""exp_h: bounded inter-athlete contact flattening for V6 42-bone meshes.

Bones, rest matrices, animation, base geometry and weights are untouched. Only the 8 corrective
shape keys and their weight keyframes are rebuilt:
  * Existing per-keyframe corrective delta D_k(v) = sum_j w_j(kf_k) * (key_j - basis) is reproduced
    exactly, then a contact delta C_k(v) is added (rest space, via inverse LBS 3x3 at that frame).
  * Key j := D_k + C_k for keyframe k=j, weights one-hot at keyframes, LINEAR in between (same
    interpolation as before), so delta(f) stays linear between keyframes and every single key and
    every combined frame delta stays <= --budget-mm (default 21.8 mm < 22 mm gate).
  * Contact: vertex of athlete A inside athlete B (closed meshes, 3-ray parity majority) moves
    inward along A's own normal by share*depth + margin, smoothed over 2 rings, clamped to budget.
    Skin-anchor vertices (anchor-map) are locked. Shared branch pose (4607 last == 4626/4679 first)
    gets one identical correction.
Modes: --measure (report only) or apply (writes --out blend + report).
"""
import bpy, sys, json, math, collections
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
def opt(name, default=None, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default
OUT = opt("--out"); REPORT = opt("--report"); ANCHORS = opt("--anchor-map")
BUDGET = opt("--budget-mm", 21.8, float) / 1000.0
SHARE = opt("--share", 0.5, float); MARGIN = opt("--margin-mm", 1.0, float) / 1000.0
ITERS = opt("--iters", 3, int); MEASURE = "--measure" in argv; SMOOTH = opt("--smooth", 3, int); GUARD = opt("--guard-rounds", 10, int)
CLIPS = [(4607, 4), (4626, 7), (4679, 3)]
DIRS = [Vector((1, 0.0013, 0.0007)).normalized(), Vector((0.0011, 1, 0.0017)).normalized(), Vector((0.0009, 0.0015, 1)).normalized()]

protect = collections.defaultdict(set)
if ANCHORS:
    am = json.load(open(ANCHORS, encoding="utf-8-sig"))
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

def key_fcurves(m):
    sk = m.data.shape_keys; res = {}
    for fc in fcurves_of(sk):
        dp = fc.data_path
        if dp.startswith('key_blocks["') and dp.endswith('"].value'):
            res[dp[len('key_blocks["'):-len('"].value')]] = fc
    return res

def frame_eval(sc, f):
    vl = sc.view_layers[0]
    with bpy.context.temp_override(scene=sc, view_layer=vl):
        sc.frame_set(f); vl.update()
        return bpy.context.evaluated_depsgraph_get()

def posed(m, dg):
    em = m.evaluated_get(dg); me = em.to_mesh(); mw = em.matrix_world
    co = [mw @ v.co for v in me.vertices]
    me.calc_loop_triangles(); tris = [tuple(t.vertices) for t in me.loop_triangles]
    nrm = [(mw.to_3x3() @ v.normal).normalized() for v in me.vertices]
    em.to_mesh_clear()
    return co, tris, nrm

def inside(bvh, p):
    votes = 0
    for d in DIRS:
        n, o = 0, p.copy()
        for _ in range(64):
            hit = bvh.ray_cast(o, d)
            if hit[0] is None: break
            n += 1; o = hit[0] + d * 1e-6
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
    ea = arm.evaluated_get(dg); amw = ea.matrix_world
    S = {}
    for pb in ea.pose.bones:
        S[pb.name] = (amw @ pb.matrix @ arm.data.bones[pb.name].matrix_local.inverted() @ amw.inverted()).to_3x3()
    gname = {g.index: g.name for g in m.vertex_groups}
    mw3 = m.matrix_world.to_3x3(); out = {}
    for vi in vi_list:
        A = Matrix(((0, 0, 0), (0, 0, 0), (0, 0, 0)))
        for g in m.data.vertices[vi].groups:
            n = gname[g.group]
            if n in S: A = A + S[n] * g.weight
        out[vi] = A @ mw3
    return out

def stats(pen):
    d = list(pen.values())
    return {"verts": len(d), "max_mm": round(max(d) * 1000, 2) if d else 0.0, "mean_mm": round(sum(d) / len(d) * 1000, 2) if d else 0.0}

def keyframe_deltas(m, line, nkf):
    """D_k(v) in mesh-local rest space from the current keys and fcurves."""
    kb = m.data.shape_keys.key_blocks; basis = kb[0].data; fcs = key_fcurves(m)
    keys = list(kb)[1:]
    if len(keys) < nkf:
        raise RuntimeError("fewer keys than keyframes")
    D = []
    for k in range(nkf):
        f = 1 + 6 * k
        w = [fcs[kk.name].evaluate(f) if kk.name in fcs else kk.value for kk in keys]
        row = []
        for i in range(len(basis)):
            acc = Vector((0.0, 0.0, 0.0)); b = basis[i].co
            for j in range(len(keys)):
                if abs(w[j]) > 1e-12:
                    acc += (keys[j].data[i].co - b) * w[j]
            row.append(acc)
        D.append(row)
    return D

def rebuild_keys(m, D):
    kb = m.data.shape_keys.key_blocks; basis = kb[0].data; keys = list(kb)[1:]; fcs = key_fcurves(m)
    nkf = len(D)
    for j, key in enumerate(keys):
        for i in range(len(basis)):
            key.data[i].co = basis[i].co + (D[j][i] if j < nkf else Vector())
    for j, key in enumerate(keys):
        fc = fcs.get(key.name)
        if fc is None:
            raise RuntimeError(f"no fcurve for {key.name}")
        pts = fc.keyframe_points
        frames = [round(p.co[0]) for p in pts]
        if frames != [1 + 6 * k for k in range(nkf)]:
            raise RuntimeError(f"unexpected keyframe layout on {key.name}: {frames}")
        for k, p in enumerate(pts):
            v = 1.0 if (j == k) else 0.0
            p.co[1] = v; p.handle_left[1] = v; p.handle_right[1] = v; p.interpolation = "LINEAR"
        fc.update()
    m.data.update()

def clamp_add(Dk, c):
    """largest s in [0,1] with |Dk + s c| <= BUDGET"""
    if (Dk + c).length <= BUDGET: return c
    a = c.dot(c); b = 2 * Dk.dot(c); cc = Dk.dot(Dk) - BUDGET * BUDGET
    if a < 1e-18 or cc > 0: return Vector()
    s = (-b + math.sqrt(max(0.0, b * b - 4 * a * cc))) / (2 * a)
    return c * max(0.0, min(1.0, s))

def measure_all(tag):
    out = {}
    for line, nkf in CLIPS:
        sc = scene_of(line); ms = {p: sc.objects[f"SK_L{line}_P{p}_Mesh"] for p in (1, 2)}
        per = []
        for f in range(1, sc.frame_end + 1):
            dg = frame_eval(sc, f)
            g = {p: posed(ms[p], dg) for p in (1, 2)}
            bvh = {p: BVHTree.FromPolygons(g[p][0], g[p][1], all_triangles=True) for p in (1, 2)}
            pen12 = penetration(g[1][0], bvh[2]); pen21 = penetration(g[2][0], bvh[1])
            pairs = len(bvh[1].overlap(bvh[2]))
            per.append({"frame": f, "kf": (f - 1) % 6 == 0, "P1_in_P2": stats(pen12), "P2_in_P1": stats(pen21), "tri_pairs": pairs})
        out[str(line)] = per
    tot = [r for v in out.values() for r in v]
    summ = {"frames": len(tot),
            "mean_penetrating_verts": round(sum(r["P1_in_P2"]["verts"] + r["P2_in_P1"]["verts"] for r in tot) / len(tot), 1),
            "max_depth_mm": max(max(r["P1_in_P2"]["max_mm"], r["P2_in_P1"]["max_mm"]) for r in tot),
            "mean_depth_mm": round(sum(r["P1_in_P2"]["mean_mm"] + r["P2_in_P1"]["mean_mm"] for r in tot) / (2 * len(tot)), 2),
            "max_tri_pairs": max(r["tri_pairs"] for r in tot), "sum_tri_pairs": sum(r["tri_pairs"] for r in tot)}
    print(f"[contact] {tag} " + json.dumps(summ), flush=True)
    return summ, out

def adjacency(m):
    adj = collections.defaultdict(set)
    for e in m.data.edges:
        a, b = e.vertices; adj[a].add(b); adj[b].add(a)
    return adj

before, before_detail = measure_all("BEFORE")
report = {"before": before, "params": {"budget_mm": BUDGET * 1000, "share": SHARE, "margin_mm": MARGIN * 1000, "iters": ITERS}}
def orig_delta_frames(m, nfr):
    """D_orig(f)[v] for all frames from the 8 existing correctives (exp_e keys), rest-local."""
    kb = m.data.shape_keys.key_blocks; basis = kb[0].data; fcs = key_fcurves(m)
    keys = [k for k in list(kb)[1:] if not k.name.endswith(tuple(f"_Contact_{x}" for x in range(16)))]
    rel = [[k.data[i].co - basis[i].co for i in range(len(basis))] for k in keys]
    out = []
    for f in range(1, nfr + 1):
        w = [fcs[k.name].evaluate(f) if k.name in fcs else k.value for k in keys]
        out.append(w)
    return rel, out

def write_contact_keys(m, line, nkf, C, nfr):
    kb = m.data.shape_keys.key_blocks; basis = kb[0].data
    pre = m.name[:-len("Mesh")]
    for k in range(nkf):
        name = f"{pre}Contact_{k}"
        key = kb.get(name) or m.shape_key_add(name=name, from_mix=False)
        for i in range(len(basis)):
            key.data[i].co = basis[i].co + C[k].get(i, Vector())
        if not getattr(key, "_gl_keyed", False):
            for f in range(1, nfr + 1):
                t = (f - 1) / 6.0
                key.value = max(0.0, 1.0 - abs(t - k))
                key.keyframe_insert("value", frame=f)
    for name, fc in key_fcurves(m).items():
        if "_Contact_" in name:
            for p in fc.keyframe_points: p.interpolation = "LINEAR"
            fc.update()
    m.data.update()

def self_pairs(co, tris):
    bvh = BVHTree.FromPolygons(co, tris, all_triangles=True)
    return [(i, j) for i, j in bvh.overlap(bvh) if i < j and not (set(tris[i]) & set(tris[j]))]

def frame_checks(line):
    """per frame, per player: violating edge vertices and self-intersection pair count + tri verts."""
    sc = scene_of(line); res = {}
    ms = {p: sc.objects[f"SK_L{line}_P{p}_Mesh"] for p in (1, 2)}
    rest = {}
    for p in (1, 2):
        mw = ms[p].matrix_world; vr = [mw @ v.co for v in ms[p].data.vertices]
        rest[p] = [(e.vertices[0], e.vertices[1], (vr[e.vertices[0]] - vr[e.vertices[1]]).length) for e in ms[p].data.edges]
    for f in range(1, sc.frame_end + 1):
        dg = frame_eval(sc, f)
        for p in (1, 2):
            co, tris, _n = posed(ms[p], dg)
            ev = set()
            for a, b, rl in rest[p]:
                if rl > 1e-6:
                    r = (co[a] - co[b]).length / rl
                    if r < 0.18 or r > 3.25: ev.update((a, b))
            sp = self_pairs(co, tris)
            res[(f, p)] = (ev, set(sp), tris)
    return res
def hat(f, k):
    return max(0.0, 1.0 - abs((f - 1) / 6.0 - k))

if not MEASURE:
    BASE_SELF = {line: {k: v[1] for k, v in frame_checks(line).items()} for line, _n in CLIPS}  # baseline tri pair sets
    SCALE = max(max(o.matrix_world.to_scale()) for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('SK_L'))
    BUDGET = BUDGET / SCALE
    print('[contact] local budget mm', round(BUDGET * 1000, 3), 'scale', round(SCALE, 4), flush=True)
    C = {}
    for line, nkf in CLIPS:
        for p in (1, 2):
            C[(line, p)] = [dict() for _ in range(nkf)]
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
                    for p in (1, 2): C[(line, p)][0] = {vi: v.copy() for vi, v in C[(4607, p)][3].items()}
                    continue
                dg = frame_eval(sc, f)
                g = {p: posed(ms[p], dg) for p in (1, 2)}
                bvh = {p: BVHTree.FromPolygons(g[p][0], g[p][1], all_triangles=True) for p in (1, 2)}
                for p, q in ((1, 2), (2, 1)):
                    pen = penetration(g[p][0], bvh[q])
                    mag = {vi: SHARE * d + MARGIN for vi, d in pen.items() if vi not in protect[p]}
                    field = dict(mag)
                    for ring, fall in ((1, 0.6), (2, 0.3)):
                        add = {}
                        for vi, mval in mag.items():
                            frontier = {vi}
                            for _ in range(ring): frontier = {n for x in frontier for n in adj[p][x]}
                            for n in frontier:
                                if n not in protect[p]: add[n] = max(add.get(n, 0.0), mval * fall)
                        for n, v in add.items(): field[n] = max(field.get(n, 0.0), v)
                    if not field: continue
                    A = lbs_3x3(ms[p], arms[p], dg, list(field.keys()))
                    for vi, mval in field.items():
                        try: dl = A[vi].inverted() @ (-g[p][2][vi] * mval)
                        except ValueError: continue
                        C[(line, p)][k][vi] = C[(line, p)][k].get(vi, Vector()) + dl
            for p in (1, 2):
                for k in range(nkf):
                    c = C[(line, p)][k]
                    for _s in range(SMOOTH):
                        support = set(c) | {n for vi in c for n in adj[p][vi] if n not in protect[p]}
                        c = {vi: c.get(vi, Vector()) * 0.5 + sum((c.get(n, Vector()) for n in adj[p][vi]), Vector()) * (0.5 / max(1, len(adj[p][vi]))) for vi in support}
                    C[(line, p)][k] = {vi: v for vi, v in c.items() if v.length > 1e-5}
                write_contact_keys(ms[p], line, nkf, C[(line, p)], sc.frame_end)
        # per-vertex budget scaling over EVERY frame: |D_orig(f) + sum_k hat_k(f) C_k| <= BUDGET, |C_k| <= BUDGET
        for line, nkf in CLIPS:
            sc = scene_of(line); nfr = sc.frame_end
            for p in (1, 2):
                m = sc.objects[f"SK_L{line}_P{p}_Mesh"]
                rel, W = orig_delta_frames(m, nfr)
                verts = set().union(*[set(c.keys()) for c in C[(line, p)]])
                for vi in verts:
                    def worst(s):
                        w = 0.0
                        for f in range(1, nfr + 1):
                            d = Vector()
                            for j, wj in enumerate(W[f - 1]):
                                if abs(wj) > 1e-12: d += rel[j][vi] * wj
                            for k in range(nkf):
                                h = hat(f, k)
                                if h and vi in C[(line, p)][k]: d += C[(line, p)][k][vi] * (h * s)
                            w = max(w, d.length)
                        return max(w, max((C[(line, p)][k][vi].length * s for k in range(nkf) if vi in C[(line, p)][k]), default=0.0))
                    if worst(1.0) <= BUDGET: continue
                    lo, hi = 0.0, 1.0
                    for _ in range(18):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if worst(mid) <= BUDGET else (lo, mid)
                    clamped += 1
                    for k in range(nkf):
                        if vi in C[(line, p)][k]: C[(line, p)][k][vi] = C[(line, p)][k][vi] * lo
            # keep shared branch pose identical after scaling
            if line != 4607:
                for p in (1, 2): C[(line, p)][0] = {vi: v.copy() for vi, v in C[(4607, p)][3].items()}
            for p in (1, 2):
                write_contact_keys(sc.objects[f"SK_L{line}_P{p}_Mesh"], line, nkf, C[(line, p)], nfr)
        s, _ = measure_all(f"ITER{it + 1}")
        report[f"iter{it + 1}"] = s
    # repair rounds: halve contact (vertex + 1 ring) wherever an edge violates or self pairs exceed baseline
    repairs = []
    for rnd in range(GUARD):
        bad_total = 0
        for line, nkf in CLIPS:
            sc = scene_of(line); chk = frame_checks(line)
            for p in (1, 2):
                m = sc.objects[f"SK_L{line}_P{p}_Mesh"]; adj = adjacency(m)
                moved = set().union(*[set(c.keys()) for c in C[(line, p)]])
                bad = set()
                for f in range(1, sc.frame_end + 1):
                    ev, sp, tris = chk[(f, p)]
                    bad |= ev & moved
                    for i, j in sp - BASE_SELF[line][(f, p)]:
                        bad |= (set(tris[i]) | set(tris[j])) & moved
                if not bad: continue
                ring = bad | {n for v in bad for n in adj[v]}
                for k in range(nkf):
                    for vi in ring:
                        if vi in C[(line, p)][k]: C[(line, p)][k][vi] = C[(line, p)][k][vi] * 0.5
                        if line != 4607 and k == 0 and vi in C[(4607, p)][3]: C[(4607, p)][3][vi] = C[(4607, p)][3][vi] * 0.5
                bad_total += len(bad)
        # branch: 4607 last keyframe must be repaired together with 4626/4679 first keyframes
        for p in (1, 2):
            for line in (4626, 4679):
                C[(line, p)][0] = {vi: v.copy() for vi, v in C[(4607, p)][3].items()}
        for line, nkf in CLIPS:
            sc = scene_of(line)
            for p in (1, 2): write_contact_keys(sc.objects[f"SK_L{line}_P{p}_Mesh"], line, nkf, C[(line, p)], sc.frame_end)
        repairs.append(bad_total)
        print(f"[contact] repair round {rnd + 1}: bad vertices {bad_total}", flush=True)
        if bad_total == 0: break
    def final_budget(rounds=6):
        global clamped
        for _r in range(rounds):
            changed = 0
            for line, nkf in CLIPS:
                sc = scene_of(line); nfr = sc.frame_end
                for p in (1, 2):
                    m = sc.objects[f"SK_L{line}_P{p}_Mesh"]; rel, W = orig_delta_frames(m, nfr); CC = C[(line, p)]
                    for vi in set().union(*[set(c.keys()) for c in CC]):
                        def worst(s):
                            w = max((CC[k][vi].length * s for k in range(nkf) if vi in CC[k]), default=0.0)
                            for f in range(1, nfr + 1):
                                d = Vector()
                                for j, wj in enumerate(W[f - 1]):
                                    if abs(wj) > 1e-12: d += rel[j][vi] * wj
                                for k in range(nkf):
                                    h = hat(f, k)
                                    if h and vi in CC[k]: d += CC[k][vi] * (h * s)
                                w = max(w, d.length)
                            return w
                        if worst(1.0) <= BUDGET: continue
                        lo, hi = 0.0, 1.0
                        for _ in range(18):
                            mid = (lo + hi) / 2
                            lo, hi = (mid, hi) if worst(mid) <= BUDGET else (lo, mid)
                        for k in range(nkf):
                            if vi in CC[k]: CC[k][vi] = CC[k][vi] * lo
                        changed += 1; clamped += 1
            for p in (1, 2):
                keys = set(C[(4607, p)][3]) | set(C[(4626, p)][0]) | set(C[(4679, p)][0])
                for vi in keys:
                    cands = [C[(4607, p)][3].get(vi, Vector()), C[(4626, p)][0].get(vi, Vector()), C[(4679, p)][0].get(vi, Vector())]
                    best = min(cands, key=lambda v: v.length).copy()
                    C[(4607, p)][3][vi] = best.copy(); C[(4626, p)][0][vi] = best.copy(); C[(4679, p)][0][vi] = best.copy()
            for line, nkf in CLIPS:
                sc = scene_of(line)
                for p in (1, 2): write_contact_keys(sc.objects[f"SK_L{line}_P{p}_Mesh"], line, nkf, C[(line, p)], sc.frame_end)
            print(f"[contact] final budget round {_r + 1}: rescaled {changed}", flush=True)
            if changed == 0: break
    final_budget()
    report["repairs"] = repairs
    after, after_detail = measure_all("AFTER")
    report.update(after=after, clamped_vertices=clamped,
                  contact_verts={f"{l}_P{p}": [len(c) for c in C[(l, p)]] for (l, p) in C},
                  max_contact_key_mm=round(max((v.length for cs in C.values() for c in cs for v in c.values()), default=0) * 1000, 3),
                  before_detail=before_detail, after_detail=after_detail)
    bpy.ops.wm.save_as_mainfile(filepath=OUT)
if REPORT:
    if MEASURE: report["before_detail"] = before_detail
    json.dump(report, open(REPORT, "w"), indent=1)
print("CONTACT_DONE", flush=True)
