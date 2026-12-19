import bpy, sys, json, bmesh
from mathutils.bvhtree import BVHTree
argv = sys.argv[sys.argv.index("--")+1:]; base_blend, anchor_path = argv[0], argv[1]
am = json.load(open(anchor_path, encoding="utf-8-sig")); anchors = {1: set(), 2: set()}
for scd in am["scenes"].values():
    for pk, pm in scd["players"].items():
        for j in pm.values(): anchors[int(pk.split("_")[1])].update(j["skin_correspondence"]["vertex_indices"])
new = {o.name: o for o in bpy.data.objects}
with bpy.data.libraries.load(base_blend) as (src, dst): dst.meshes = [n for n in src.meshes]
def rest(m):
    mw = m.matrix_world; return [mw @ v.co for v in m.data.vertices]
def selfpairs(co, m):
    bm = bmesh.new(); bm.from_mesh(m.data); bmesh.ops.triangulate(bm, faces=bm.faces[:]); tris = [tuple(v.index for v in f.verts) for f in bm.faces]; bm.free()
    t = BVHTree.FromPolygons(co, tris, all_triangles=True)
    return sum(1 for i, j in t.overlap(t) if i < j and not set(tris[i]) & set(tris[j]))
for p in (1, 2):
    m = next(o for o in bpy.data.objects if o.name == f"SK_L4607_P{p}_Mesh")
    old_me = next(me for me in bpy.data.meshes if me.name == m.data.name and me.library)
    mw = m.matrix_world
    a = [mw @ v.co for v in old_me.vertices]; b = rest(m)
    moved = [(b[i] - a[i]).length * 1000 for i in range(len(a))]
    anc = max((moved[i] for i in anchors[p]), default=0)
    ratios = [(b[e.vertices[0]] - b[e.vertices[1]]).length / max(1e-9, (a[e.vertices[0]] - a[e.vertices[1]]).length) for e in m.data.edges]
    flips = 0
    for pl in m.data.polygons:
        vs = list(pl.vertices)
        na = (a[vs[1]] - a[vs[0]]).cross(a[vs[2]] - a[vs[0]]); nb = (b[vs[1]] - b[vs[0]]).cross(b[vs[2]] - b[vs[0]])
        if na.dot(nb) <= 0: flips += 1
    # symmetry of offsets left/right is not checked; volume change
    print(f"P{p} moved>0.05mm {sum(x>0.05 for x in moved)} max_mm {max(moved):.2f} mean_moved {sum(x for x in moved if x>0.05)/max(1,sum(x>0.05 for x in moved)):.2f} anchor_max_mm {anc:.3f} edge_ratio {min(ratios):.3f}-{max(ratios):.3f} out_0.75_1.35 {sum(r<0.75 or r>1.35 for r in ratios)} flipped {flips} self_pairs_rest old {selfpairs(a, m)} new {selfpairs(b, m)}", flush=True)
