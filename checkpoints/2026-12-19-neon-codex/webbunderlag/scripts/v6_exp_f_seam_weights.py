"""exp_f: bounded seam weight optimizer for V6 42-bone meshes.
Touches ONLY vertex weights of endpoints of edge-ratio violators (0.18-3.25, unchanged).
Geometry, shape keys, bones, rest matrices, animation untouched. Top-4, normalized.
Accepts an edit only if the player's total violation count over all 69 frames drops."""
import bpy, sys, json, math, time, collections
argv = sys.argv[sys.argv.index("--")+1:]
out_blend, out_report = argv[0], argv[1]
EMIN, EMAX = 0.18, 3.25
CLIPS = [4607, 4626, 4679]
scenes = {l: next(s for s in bpy.data.scenes if f"SK_L{l}_P1_Mesh" in s.objects) for l in CLIPS}

def meshes(p): return [(scenes[l], bpy.data.objects[f"SK_L{l}_P{p}_Mesh"], f"SK_L{l}_P{p}_") for l in CLIPS]

def rest_edges(m):
    mw = m.matrix_world; v = [mw @ x.co for x in m.data.vertices]
    return [(e.vertices[0], e.vertices[1], (v[e.vertices[0]] - v[e.vertices[1]]).length) for e in m.data.edges]

def evaluate(p):
    per = collections.Counter(); tot = 0; lo, hi = 9.0, 0.0
    for sc, m, pre in meshes(p):
        eds = rest_edges(m); vl = sc.view_layers[0]
        for f in range(sc.frame_start, sc.frame_end + 1):
            with bpy.context.temp_override(scene=sc, view_layer=vl):
                sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
                em = m.evaluated_get(dg); me = em.to_mesh(); mw = em.matrix_world
                co = [mw @ v.co for v in me.vertices]; em.to_mesh_clear()
            for a, b, rl in eds:
                if rl <= 1e-6: continue
                r = (co[a] - co[b]).length / rl; lo = min(lo, r); hi = max(hi, r)
                if r < EMIN or r > EMAX: per[(a, b)] += 1; tot += 1
    return tot, per, (lo, hi)

def get_w(m, pre, vi):
    return {m.vertex_groups[g.group].name[len(pre):]: g.weight for g in m.data.vertices[vi].groups if g.weight > 0}

PROTECT = collections.defaultdict(set)
if "--protect" in sys.argv:
    _am = json.load(open(sys.argv[sys.argv.index("--protect") + 1], encoding="utf-8-sig"))
    for _sc in _am["scenes"].values():
        for _pk, _pm in _sc["players"].items():
            for _j in _pm.values():
                PROTECT[int(_pk.split("_")[1])].update(_j["skin_correspondence"]["vertex_indices"])
    print("[exp_f] protected anchor vertices", {k: len(v) for k, v in PROTECT.items()}, flush=True)

def set_w(m, pre, vi, wmap):
    if vi in PROTECT[int(pre.split("_P")[1][0])]:
        return
    top = sorted(((k, v) for k, v in wmap.items() if v > 1e-6), key=lambda kv: -kv[1])[:4]
    s = math.fsum(v for _, v in top); top = {k: v / s for k, v in top}
    for g in list(m.data.vertices[vi].groups):
        n = m.vertex_groups[g.group].name[len(pre):]
        if n not in top: m.vertex_groups[g.group].remove([vi])
    for k, v in top.items(): m.vertex_groups[pre + k].add([vi], v, "REPLACE")

def lerp(a, b, t):
    keys = set(a) | set(b); return {k: (1 - t) * a.get(k, 0) + t * b.get(k, 0) for k in keys}

report = {"players": {}}
for p in (1, 2):
    t0 = time.time()
    ms = meshes(p); _, ref_m, ref_pre = ms[0]
    adj = collections.defaultdict(set)
    for e in ref_m.data.edges: a, b = e.vertices; adj[a].add(b); adj[b].add(a)
    base, per, rng = evaluate(p)
    log = [{"step": "baseline", "violations": base, "range": rng, "sec": round(time.time() - t0, 1)}]
    print(f"[exp_f] P{p} baseline={base} range={rng} eval_sec={time.time()-t0:.1f}", flush=True)
    best = base
    for _pass in range(3):
        improved_pass = False
        cands = [e for e, _n in sorted(per.items(), key=lambda kv: -kv[1])]
        if "--ring" in sys.argv:
            hot = {v for e in cands for v in e}
            cands += sorted({tuple(sorted((v, n))) for v in hot for n in adj[v]} - set(cands) - {(b, a) for a, b in cands})
        for (a, b) in cands:
            snap = {(id(m), vi): get_w(m, pre, vi) for _, m, pre in ms for vi in (a, b)}
            accepted = None
            for op, t in (("pair_mutual", 0.5), ("pair_mutual", 1.0), ("pair_a_to_b", 0.6), ("pair_b_to_a", 0.6), ("ring_smooth", 0.5), ("ring_smooth", 0.9)):
                for _, m, pre in ms:
                    wa, wb = snap[(id(m), a)], snap[(id(m), b)]
                    if op == "pair_mutual":
                        set_w(m, pre, a, lerp(wa, wb, t / 2)); set_w(m, pre, b, lerp(wb, wa, t / 2))
                    elif op == "pair_a_to_b": set_w(m, pre, a, lerp(wa, wb, t))
                    elif op == "pair_b_to_a": set_w(m, pre, b, lerp(wb, wa, t))
                    else:
                        for vi, wv in ((a, wa), (b, wb)):
                            nb = [get_w(m, pre, n) for n in adj[vi]]
                            avg = collections.Counter()
                            for d in nb:
                                for k, v in d.items(): avg[k] += v / len(nb)
                            set_w(m, pre, vi, lerp(wv, dict(avg), t))
                    m.data.update()
                tot, per2, rng2 = evaluate(p)
                if tot < best:
                    accepted = (op, t, tot, per2, rng2); break
                for _, m, pre in ms:
                    for vi in (a, b): set_w(m, pre, vi, snap[(id(m), vi)])
                    m.data.update()
            if accepted:
                op, t, tot, per, rng = accepted; best = tot; improved_pass = True
                log.append({"edge": [a, b], "op": op, "t": t, "violations": tot, "range": rng})
                print(f"[exp_f] P{p} edge {a}-{b} {op}@{t} -> {tot} range={rng}", flush=True)
        if not improved_pass: break
    report["players"][f"P{p}"] = {"baseline": base, "final": best, "log": log, "remaining": {f"{a}-{b}": n for (a, b), n in per.items()}}
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
json.dump(report, open(out_report, "w"), indent=1)
print("EXPF_DONE", {k: (v["baseline"], v["final"]) for k, v in report["players"].items()}, flush=True)
