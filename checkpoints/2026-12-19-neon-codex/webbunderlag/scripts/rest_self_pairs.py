import bpy, bmesh
from mathutils.bvhtree import BVHTree
for p in (1, 2):
    m = bpy.data.objects[f"SK_L4607_P{p}_Mesh"]; mw = m.matrix_world; co = [mw @ v.co for v in m.data.vertices]
    bm = bmesh.new(); bm.from_mesh(m.data); bmesh.ops.triangulate(bm, faces=bm.faces[:]); tris = [tuple(v.index for v in f.verts) for f in bm.faces]; bm.free()
    t = BVHTree.FromPolygons(co, tris, all_triangles=True)
    print(f"P{p} rest_self_pairs", sum(1 for i, j in t.overlap(t) if i < j and not set(tris[i]) & set(tris[j])), flush=True)
