"""Diagnostic rest reference, built only from pinned j10 and committed m13 centers."""
import sys,json,bpy,bmesh,hashlib
from pathlib import Path
src=Path(bpy.data.filepath)
prior=Path('v6/exp_m13/trial.json')
data=json.loads(prior.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(src)==data['source_sha256']
dest=Path(sys.argv[-1])/'surface-reference.blend'
assert not dest.exists()
for line in (4607,4626,4679):
    m=bpy.data.objects[f'SK_L{line}_P1_Mesh']
    bm=bmesh.new()
    bm.from_mesh(m.data)
    layers=[bm.verts.layers.shape[k.name] for k in m.data.shape_keys.key_blocks]
    deform=bm.verts.layers.deform.verify()
    for row in data['new_P1']:
        face=next(f for f in bm.faces if [v.index for v in f.verts]==row['ids'])
        border=list(face.verts)
        mat=face.material_index
        bm.faces.remove(face)
        center=bm.verts.new(row['co'])
        for name,value in row['groups'].items():
            center[deform][m.vertex_groups[m.name[:12]+name].index]=value
        for layer in layers:center[layer]=center.co
        for i in range(4):
            q=bm.faces.new((border[i-1],border[i],center))
            q.material_index=mat
            q.smooth=True
    assert all(e.is_contiguous and e.is_manifold for e in bm.edges)
    bm.normal_update()
    bm.to_mesh(m.data)
    bm.free()
    m.data.update()
    assert len(m.data.vertices)==1058
bpy.ops.wm.save_as_mainfile(filepath=str(dest))
Path('v6/exp_m14/reference.json').write_text(json.dumps(dict(diagnostic_only=True,j10=sha(src),
    m13_plan=sha(prior),reference_sha256=sha(dest),previous_i4_sha256=sha(Path('baselines/i4-reference/i4-reference.blend'))),indent=2))
