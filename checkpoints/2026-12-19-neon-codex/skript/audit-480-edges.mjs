import fs from 'node:fs';
import * as T from 'file:///C:/Users/Linus/GrappleMap-Neon-Lab/stage4-continuation-20261218/node_modules/three/build/three.module.js';
import {GLTFLoader} from 'file:///C:/Users/Linus/GrappleMap-Neon-Lab/stage4-continuation-20261218/node_modules/three/examples/jsm/loaders/GLTFLoader.js';
globalThis.self??=globalThis;
const dir=process.argv[2], versions=['v30','v31','v32'];if(T.REVISION!=='187')throw Error('wrong Three.js');
for(const version of versions) for(const color of ['blue','red']){
 const file=fs.readFileSync(dir+'/'+color+'-neck-'+version+'-reduced.glb');
 const gltf=await new GLTFLoader().parseAsync(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength),'');
 let mesh;gltf.scene.traverse(o=>{if(o.isSkinnedMesh){if(mesh)throw Error('multiple meshes');mesh=o}});
 if(!mesh||mesh.skeleton.bones.length!==53||gltf.animations.length!==2)throw Error('unexpected contents');
 const index=mesh.geometry.index.array;const set=new Set();
 for(let i=0;i<index.length;i+=3)for(const [a,b] of [[index[i],index[i+1]],[index[i+1],index[i+2]],[index[i+2],index[i]]])if(a!==b)set.add(Math.min(a,b)+','+Math.max(a,b));
 const edges=Array.from(set,s=>s.split(',').map(Number));const pos=mesh.geometry.attributes.position;const out=new Float64Array(pos.count*3);let mixer=new T.AnimationMixer(gltf.scene);for(const anim of gltf.animations)mixer.clipAction(anim).play();
 const point=new T.Vector3();
 function evaluate(t){mixer.setTime(t);gltf.scene.updateMatrixWorld(true);mesh.skeleton.update();for(let i=0;i<pos.count;i++){point.fromBufferAttribute(pos,i);if(mesh.morphTargetInfluences?.length){const influence=mesh.morphTargetInfluences[0];const mp=mesh.geometry.morphAttributes.position[0];point.x+=mp.getX(i)*influence;point.y+=mp.getY(i)*influence;point.z+=mp.getZ(i)*influence}mesh.applyBoneTransform(i,point);point.applyMatrix4(mesh.matrixWorld);out.set([point.x,point.y,point.z],i*3)}}
 function length(a,b){let i=a*3,j=b*3;return Math.hypot(out[i]-out[j],out[i+1]-out[j+1],out[i+2]-out[j+2])}
 evaluate(0);const lengths=edges.map(([a,b])=>length(a,b));if(lengths.some(x=>x<1e-8))throw Error('zero rest edge');
 let min=Infinity,max=0,violations=0,worst=null,minimum=null;
 for(let f=0;f<=2820;f++){evaluate(f/480);for(let i=0;i<edges.length;i++){const [a,b]=edges[i],ratio=length(a,b)/lengths[i];if(!Number.isFinite(ratio))throw Error('invalid');if(ratio<min){min=ratio; minimum={sample:f,edge:[a,b],ratio};}if(ratio>max){max=ratio;worst={sample:f,edge:[a,b],ratio}}if(ratio<.18||ratio>3.25)violations++}}
 const result={color,version,triangles:index.length/3,revision:T.REVISION,frames:2821,edges:edges.length,min,max,violations,worst,minimum,coverage:'single-player synthetic hip animation; candidate edges relative to own frame 1'};
 fs.writeFileSync(dir+'/'+color+'-'+version+'-480-edges.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}
