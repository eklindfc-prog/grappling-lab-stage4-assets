import bpy, sys, json, collections
argv = sys.argv[sys.argv.index("--")+1:]
helpers, out_blend, rep_in = argv[0], argv[1], argv[2]
sys.argv = [sys.argv[0], "--", "u.blend", "u.json", "--protect", argv[3]]
ns = {}; exec(open(helpers, encoding="utf-8").read().split("report = {\"players\": {}}")[0], ns)
meshes, evaluate, get_w, set_w = ns["meshes"], ns["evaluate"], ns["get_w"], ns["set_w"]
rep = json.load(open(rep_in))
touched = sorted({v for s in rep["players"]["P2"]["log"] if "edge" in s for v in s["edge"]})
p1, p2 = meshes(1), meshes(2)
assert len(p1[0][1].data.vertices) == len(p2[0][1].data.vertices)
base = evaluate(1)[0]
snap = {(id(m), vi): get_w(m, pre, vi) for _, m, pre in p1 for vi in touched}
src_m, src_pre = p2[0][1], p2[0][2]
def apply(vs):
    for _, m, pre in p1:
        for vi in vs: set_w(m, pre, vi, get_w(src_m, src_pre, vi))
        m.data.update()
def restore(vs):
    for _, m, pre in p1:
        for vi in vs: set_w(m, pre, vi, snap[(id(m), vi)])
        m.data.update()
apply(touched); full, per, rng = evaluate(1)
print("TRANSPLANT_ALL", base, "->", full, rng, flush=True)
crotch = [v for v in touched if v >= 300]
restore(touched); apply(crotch); c, perc, rngc = evaluate(1)
print("TRANSPLANT_CROTCH", crotch, base, "->", c, rngc, flush=True)
best = min((base, "none"), (full, "all"), (c, "crotch"))
restore(touched)
if best[1] == "all": apply(touched)
elif best[1] == "crotch": apply(crotch)
print("CHOSEN", best, evaluate(1)[:1], flush=True)
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
