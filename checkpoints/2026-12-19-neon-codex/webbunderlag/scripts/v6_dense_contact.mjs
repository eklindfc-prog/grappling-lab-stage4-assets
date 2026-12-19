// Sample the actual exported skinned primitives. No Blender quad retriangulation.
import fs from 'node:fs'
import path from 'node:path'
import assert from 'node:assert/strict'
import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
globalThis.self??=globalThis
assert.equal(T.REVISION,'187')
const folder=process.argv[2], dir=path.join(folder,'opt/glb')
const reference=JSON.parse(fs.readFileSync(path.join(folder,'runtime-reference.json')))
for(const [l,players] of Object.entries(reference)){
 const glb=fs.readFileSync(path.join(dir,fs.readdirSync(dir).find(s=>s.includes('_'+l+'_')&&s.endsWith('.glb'))))
 const g=await new GLTFLoader().parseAsync(glb.buffer.slice(glb.byteOffset,glb.byteOffset+glb.byteLength),'')
 const tracks=new Map()
 for(const a of g.animations)for(const tr of a.tracks){
   if(tracks.has(tr.name)){
     assert.deepEqual(tr.values,tracks.get(tr.name).values)
     assert.deepEqual(tr.times,tracks.get(tr.name).times)
   }
   tracks.set(tr.name,tr)
 }
 const n=players['1'].frames.length
 const mix=new T.AnimationMixer(g.scene)
 const action=mix.clipAction(new T.AnimationClip('measure',(n-1)/30,[...tracks.values()]))
 action.setLoop(T.LoopOnce,1);action.clampWhenFinished=true;action.play()
 for(const [p,r] of Object.entries(players)){
   const verts=Array(r.rest.length).fill(null),tris=[]
   const root=g.scene.getObjectByName(r.name)
   root.traverse(m=>{
     if(!m.isSkinnedMesh)return
     const pos=m.geometry.attributes.position
     const map=[]
     for(let i=0;i<pos.count;i++){
       const v=new T.Vector3().fromBufferAttribute(pos,i)
       const id=r.rest.findIndex(([x,y,z])=>Math.hypot(x-v.x,y-v.y,z-v.z)<1e-5)
       assert(id>=0)
       map.push(id);verts[id]=[m,i]
     }
     const idx=m.geometry.index.array
     for(let i=0;i<idx.length;i+=3)tris.push([map[idx[i]],map[idx[i+1]],map[idx[i+2]]])
   })
   assert(verts.every(Boolean))
   const frames=(n-1)*16+1
   const x=new Float32Array(frames*verts.length*3)
   const v=new T.Vector3()
   let maxError=0
   for(let f=0;f<frames;f++){
     action.reset().play();mix.setTime(f/480);g.scene.updateMatrixWorld(true)
     assert(Math.abs(action.time-f/480)<1e-6)
     for(const [j,[m,i]] of verts.entries()){
       m.getVertexPosition(i,v).applyMatrix4(m.matrixWorld)
       if(f%16===0)maxError=Math.max(maxError,v.distanceTo(new T.Vector3(...r.frames[f/16][j])))
       const k=(f*verts.length+j)*3
       x[k]=v.x;x[k+1]=-v.z;x[k+2]=v.y
     }
   }
   assert(maxError<5e-5)
   const base=path.join(folder,'sample-'+l+'-'+p)
   fs.writeFileSync(base+'.bin',Buffer.from(x.buffer))
   fs.writeFileSync(base+'.json',JSON.stringify({frames,tris,maxError}))
 }
}
