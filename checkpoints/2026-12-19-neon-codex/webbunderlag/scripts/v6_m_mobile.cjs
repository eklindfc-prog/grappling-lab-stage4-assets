// Local-only instrumented Viewport3D. No server, app changes or network requests.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert')
const {chromium}=require('C:/Users/Linus/Projects/New/node_modules/playwright')
const work=process.argv[2]
const bundle=require('esbuild').buildSync({stdin:{contents:
  fs.readFileSync('src/components/Viewport3D.tsx','utf8')
  .replace('engine.mixer = mixer;', 'engine.mixer = mixer; engine.inspectionURL = activeAssetUrl;')
  .replace('engineRef.current = {','window.engine = engineRef.current = {')+
  '\nimport {createRoot} from "react-dom/client"; window.mount=createRoot(document.getElementById("root"));window.draw=(props)=>window.mount.render(<Viewport3D {...props}/>);window.T=THREE',
  resolveDir:path.resolve('src/components'),loader:'tsx'},bundle:true,write:false,jsx:'automatic',define:{'process.env.NODE_ENV':'"production"'}}).outputFiles[0].text
const views=['both','P1','P2','head','hand','foot']
;(async()=>{
 const browser=await chromium.launch({args:['--enable-unsafe-swiftshader']})
 try{
 const page=await browser.newPage({viewport:{width:390,height:844}})
 page.on('pageerror',err=>console.error(err.message))
 const files={}
 await page.route('**/*',r=>{
   const url=new URL(r.request().url())
   if(url.host!=='lab.test')return r.abort()
   if(url.pathname==='/')return r.fulfill({contentType:'text/html',body:'<style>body{margin:0}div:has(>canvas){width:390px;height:844px}</style><div id="root"></div>'})
   const file=files[url.pathname]
   return file?r.fulfill({path:file,contentType:'model/gltf-binary'}):r.abort()
 })
 await page.goto('http://lab.test/')
 await page.addScriptTag({content:bundle})
 for(const [clip,frame,total] of [[4626,19,37],[4607,3,19],[4679,13,13]]){
   const cameras=views.map(v=>JSON.parse(fs.readFileSync(path.join(work,clip+'-'+v+'.json'))))
   for(const tag of (process.argv.includes('--shoulders')?['j10','m18','m19','m20','m21']:process.argv.includes('--patches')?['j10','m14','m15','m16','m17']:process.argv.includes('--surface')?['j10','m10','m11','m12','m13']:['j10','m6','m7','m8','m9'])){
     const dir=tag==='j10'?'v6/exp_j10/glb':path.join(work,tag,'opt','glb')
     const url='/'+tag+'-'+clip+'.glb'
     files[url]=path.join(dir,fs.readdirSync(dir).find(x=>x.includes('_'+clip+'_')&&x.endsWith('.glb')))
     const asset={label:tag,url,bytes:fs.statSync(files[url]).size,totalFrames:total,keyframes:Array.from({length:1+(total-1)/6},(_,i)=>1+6*i)}
     await page.evaluate(({asset,clip,frame})=>window.draw({datasetMode:'v6',candidateId:'exp_j10',clipId:String(clip),frame,resetSignal:0,
       labData:{candidates:{exp_j10:{label:asset.label,clips:{[clip]:asset}}},male1591:[]},
       onFrameChange:()=>{},onClipChange:()=>{},onCandidateChange:()=>{},onDatasetModeChange:()=>{},onMaleVariantChange:()=>{}}),{asset,clip,frame})
     await page.waitForFunction(url=>window.engine?.inspectionURL===url,url,{timeout:12000})
     await page.locator('[data-loaded-model="'+url+'"]').waitFor({state:'attached',timeout:12000})
     const result=await page.evaluate(({cameras,frame,total,views})=>{
       const {renderer,scene,modelGroup,mixer,clipDuration}=window.engine
       const T=window.T,root=modelGroup.children[0]
       const time=(frame-1)/(total-1)*clipDuration
       const actions=mixer._actions
       const nativeTime=actions[0].time
       for(const action of actions){action.reset().setLoop(T.LoopOnce,1);action.clampWhenFinished=true;action.play()}
       mixer.setTime(time)
       if(!actions.every(a=>Math.abs(a.time-Math.min(a.getClip().duration,time))<1e-5))throw Error('wrong pose')
       renderer.setPixelRatio(1);renderer.setSize(390,844)
       const vec=([x,y,z])=>new T.Vector3(x,z,-y)
       const meshes=[]
       root.traverse(m=>{if(m.isSkinnedMesh)meshes.push(m)})
       if(meshes.length!==6||meshes.some(m=>!m.userData.athleteMeta))throw Error('missing athlete')
       const images=cameras.map(([center,axis,width],i)=>{
          const w=width/2,h=w*844/390
          const camera=new T.OrthographicCamera(-w,w,h,-h,.01,20)
          const target=vec(center).add(root.position)
          // Keep close-up cameras above the viewer mat. Both-athlete view stays fixed.
          const direction=vec(axis)
          if(i>2||i===1)direction.y=Math.max(.24,direction.y)
          camera.position.copy(target).addScaledVector(direction.normalize(),4)
          camera.lookAt(target)
          for(const m of meshes)m.visible=!i||m.userData.athleteMeta.athlete===(i===2?'P2':'P1')
          if(meshes.filter(m=>m.visible).length!==(i?3:6))throw Error('visibility')
          renderer.render(scene,camera)
          return renderer.domElement.toDataURL().split(',')[1]
       })
       for(const m of meshes)m.visible=true
       return {images,frame,time,nativeTime,revision:T.REVISION}
     },{frame,total,cameras,views})
     result.url=url
     result.sha256=require('node:crypto').createHash('sha256').update(fs.readFileSync(files[url])).digest('hex')
     assert.ok(Math.abs((frame-1)/30-result.time)<1e-6)
     assert.equal(result.revision,'187')
     result.images.forEach((v,i)=>fs.writeFileSync(path.join(work,'mobile-'+tag+'-'+clip+'-'+views[i]+'.png'),Buffer.from(v,'base64')))
     delete result.images
     console.log(tag,clip,result)
     fs.writeFileSync(path.join(work,tag+'-'+clip+'-frame.json'),JSON.stringify(result))
   }
 }
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
