import bpy,sys
from pathlib import Path
from mathutils import Vector
out=Path(sys.argv[-1])
cameras={}
tags=("m10","m11","m12","m13") if "--surface" in sys.argv else ("m6","m7","m8","m9")
if "--patches" in sys.argv: tags=("m14","m15","m16","m17")
if "--shoulders" in sys.argv: tags=("m18","m19","m20","m21")
for tag in ("j10",*tags):
    path=Path('v6/exp_j10/j10.blend').resolve() if tag=='j10' else out/tag/(tag+'.blend')
    bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
    for l,f in ((4607,3),(4626,19),(4679,13)):
        if "detail" in sys.argv and l!=4626:continue
        objs=[bpy.data.objects[f"SK_L{l}_P{p}_Mesh"] for p in (1,2)]
        sc=objs[0].users_scene[0]
        bpy.context.window.scene=sc
        with bpy.context.temp_override(scene=sc,view_layer=sc.view_layers[0]):
            sc.frame_set(f)
            dg=bpy.context.evaluated_depsgraph_get()
            points=[[v.co.copy() for v in m.evaluated_get(dg).data.vertices] for m in objs]
        for o in sc.objects:
            if o.type in ("MESH","LIGHT") and o not in objs: o.hide_render=True
        sc.render.engine="CYCLES"
        sc.cycles.samples=4
        sc.cycles.use_denoising=True
        sc.render.resolution_x=500
        sc.render.resolution_y=400
        sc.render.resolution_percentage=100
        sc.render.image_settings.file_format="PNG"
        sc.world=bpy.data.worlds.new("Grey")
        sc.world.color=(.42,.42,.42)
        cam=bpy.data.objects.new("Camera",bpy.data.cameras.new("Camera"))
        sc.collection.objects.link(cam)
        sc.camera=cam
        cam.data.type="ORTHO"
        c=sum(points[0][:1053]+points[1][:1053],Vector())/2106
        target=(points[0][132]+points[0][655])/2 if l==4607 else (points[0][148]+points[0][162])/2
        if tag=="j10":
            cameras[l]=(c.copy(),target.copy(),target-sum(points[0][:1053],Vector())/1053)
        c,target,axis=cameras[l]
        for n,d in enumerate([(1,-2,3),(-2,1,1)]):
            light=bpy.data.lights.new("Soft","AREA")
            light.energy=280 if not n else 140
            light.size=2
            o=bpy.data.objects.new("Soft",light)
            sc.collection.objects.link(o)
            o.location=c+Vector(d)
            o.rotation_euler=(-Vector(d)).to_track_quat("-Z","Y").to_euler()
        wide=Vector((1.6,-2.2,1.5))
        views=[("both",c,wide,2.7),("P1",target,axis,.48),("P2",c,wide,2.7)]
        for label,start,end in (("head",236,284),("hand",793,823),("foot",423,463)):
            center=sum(points[0][start:end],Vector())/(end-start)
            if tag=="j10": cameras[l,label]=center
            center=cameras[l,label]
            direction=center-c
            if label=="hand" and l==4626:
                direction=center-sum(points[0][236:284],Vector())/48
            if tag=="j10": cameras[l,label,"axis"]=direction
            views.append((label,center,cameras[l,label,"axis"],.44))
        for name,center,d,size in views:
            if tag=="j10":
                import json
                (out/f"{l}-{name}.json").write_text(json.dumps([list(center),list(d.normalized()),size]))
            objs[0].hide_render=name=="P2"
            objs[1].hide_render=name not in ("both","P2")
            cam.data.ortho_scale=size
            cam.location=center+d.normalized()*3
            cam.rotation_euler=(-d).to_track_quat("-Z","Y").to_euler()
            prefix="detail" if "detail" in sys.argv else "correct"
            sc.render.filepath=str(out/f"{prefix}-{tag}-{l}-{name}.png")
            def record(scene,dg):
                seen.append((scene.name,scene.frame_current))
            for actual in [f]:
                sc.frame_set(actual)
                if actual!=f: sc.render.filepath=str(out/f"correct-{tag}-legacy-P1.png")
                seen=[]
                bpy.app.handlers.frame_change_post.append(record)
                bpy.ops.render.render(write_still=True,scene=sc.name)
                bpy.app.handlers.frame_change_post.remove(record)
                assert seen and all(r==(sc.name,actual) for r in seen),seen
                print("Verified",tag,l,actual,name)
            sc.frame_set(f)
