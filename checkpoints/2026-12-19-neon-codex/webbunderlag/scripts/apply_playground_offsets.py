"""Apply rest-space vertex offsets produced offline (Playground) to a V6 candidate.

offsets JSON: {"P1": {"<vertex index>": [dx_mm, dy_mm, dz_mm], ...}, "P2": {...}}  (Blender world, Z up, millimetres)
Moves Basis AND every shape key by the same offset (relative morphs unchanged) in all 3 clips, so the
shared branch pose stays identical. Bones, weights, animation, materials untouched. Fails closed on
bad input. Run the normal checks afterwards (scripts/run_v6_checks.ps1)."""
import bpy, sys, json, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
off_path, out_blend = argv[0], argv[1]
CAP_MM = float(argv[argv.index("--cap-mm") + 1]) if "--cap-mm" in argv else 40.0
data = json.load(open(off_path, encoding="utf-8-sig"))
report = {"cap_mm": CAP_MM, "players": {}}
for pk in ("P1", "P2"):
    offs = data.get(pk, {})
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("SK_L") and o.name.endswith(f"_{pk}_Mesh")]
    if len(meshes) != 3:
        raise SystemExit(f"expected 3 meshes for {pk}, found {len(meshes)}")
    n = len(meshes[0].data.vertices)
    parsed = {}
    for k, v in offs.items():
        i = int(k)
        if not (0 <= i < n) or len(v) != 3 or not all(math.isfinite(float(x)) for x in v):
            raise SystemExit(f"bad entry {pk}[{k}]={v}")
        d = Vector([float(x) / 1000.0 for x in v])
        if d.length * 1000 > CAP_MM + 1e-6:
            raise SystemExit(f"{pk}[{k}] offset {d.length*1000:.2f} mm exceeds cap {CAP_MM} mm")
        parsed[i] = d
    for m in meshes:
        inv = m.matrix_world.to_3x3().inverted()
        keys = list(m.data.shape_keys.key_blocks) if m.data.shape_keys else []
        for i, d in parsed.items():
            dl = inv @ d
            m.data.vertices[i].co = m.data.vertices[i].co + dl
            for kb in keys:
                kb.data[i].co = kb.data[i].co + dl
        m.data.update()
    lens = [d.length * 1000 for d in parsed.values()]
    report["players"][pk] = {"moved_vertices": len(parsed), "max_mm": round(max(lens, default=0), 3), "mean_mm": round(sum(lens) / len(lens), 3) if lens else 0}
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
json.dump(report, open(out_blend.replace(".blend", "-apply-report.json"), "w"), indent=1)
print("APPLY_DONE", json.dumps(report))
