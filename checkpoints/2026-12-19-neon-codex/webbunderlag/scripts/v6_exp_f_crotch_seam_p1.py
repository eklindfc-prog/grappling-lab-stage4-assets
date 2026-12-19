import bpy, sys, collections
argv = sys.argv[sys.argv.index("--")+1:]
sys.argv = [sys.argv[0], "--", "unused.blend", "unused.json"]  # reuse helpers without running main loop
src = open(argv[0], encoding="utf-8").read()
ns = {}
exec(src.split("report = {\"players\": {}}")[0], ns)
meshes, evaluate, get_w, set_w, lerp = ns["meshes"], ns["evaluate"], ns["get_w"], ns["set_w"], ns["lerp"]
p = 1; ms = meshes(p); ref = ms[0][1]
adj = collections.defaultdict(set)
for e in ref.data.edges: a, b = e.vertices; adj[a].add(b); adj[b].add(a)
base, per, rng = evaluate(p); print("BASE", base, rng, flush=True)
seed = {311, 491}
best = base; best_cfg = None
snap = {(id(m), vi): get_w(m, pre, vi) for _, m, pre in ms for vi in range(len(ref.data.vertices))}
def restore():
    for _, m, pre in ms:
        for vi in range(len(ref.data.vertices)): set_w(m, pre, vi, snap[(id(m), vi)])
        m.data.update()
for rings in (1, 2):
    region = set(seed)
    for _ in range(rings): region |= {n for v in region for n in adj[v]}
    for iters in (1, 2, 4):
        for t in (0.5, 1.0):
            for _, m, pre in ms:
                for _i in range(iters):
                    cur = {vi: get_w(m, pre, vi) for vi in region | {n for v in region for n in adj[v]}}
                    for vi in region:
                        avg = collections.Counter()
                        for n in adj[vi]:
                            for k, v in cur[n].items(): avg[k] += v / len(adj[vi])
                        set_w(m, pre, vi, lerp(cur[vi], dict(avg), t))
                m.data.update()
            tot, per2, rng2 = evaluate(p)
            print("TRY rings", rings, "iters", iters, "t", t, "->", tot, rng2, flush=True)
            if tot < best: best, best_cfg = tot, (rings, iters, t)
            restore()
print("BEST", best, best_cfg)
if best_cfg and "--apply" in argv:
    rings, iters, t = best_cfg
    region = set(seed)
    for _ in range(rings): region |= {n for v in region for n in adj[v]}
    for _, m, pre in ms:
        for _i in range(iters):
            cur = {vi: get_w(m, pre, vi) for vi in region | {n for v in region for n in adj[v]}}
            for vi in region:
                avg = collections.Counter()
                for n in adj[vi]:
                    for k, v in cur[n].items(): avg[k] += v / len(adj[vi])
                set_w(m, pre, vi, lerp(cur[vi], dict(avg), t))
        m.data.update()
    print("APPLIED", evaluate(p)[0], "region", sorted(region))
    bpy.ops.wm.save_as_mainfile(filepath=argv[1])
