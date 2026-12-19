// Render j10 vs optimized GLBs in Three.js (SwiftShader) at P1 shoulder close-ups.
const {chromium} = require('C:/Users/Linus/Projects/New/node_modules/playwright');
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = 'C:/Users/Linus/GrappleMap-Neon-Lab/stage4-continuation-20261218';
const OUT = process.argv[2];
const types = {'.js':'text/javascript','.html':'text/html','.glb':'model/gltf-binary'};
const page_html = `<!doctype html><html><body style="margin:0;background:#3a3a3a">
<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
window.shot = async (url, frame, bone) => {
  const r = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
  r.setSize(600, 600); r.toneMapping = THREE.ACESFilmicToneMapping; r.outputColorSpace = THREE.SRGBColorSpace;
  document.body.innerHTML = ''; document.body.appendChild(r.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x3a3a3a);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(1.5, 3, 2); scene.add(key);
  const g = await new GLTFLoader().loadAsync(url);
  scene.add(g.scene);
  const anims = g.animations.filter(a => !a.name.startsWith('SA_'));
  const mixer = new THREE.AnimationMixer(g.scene); let dur = 0;
  for (const a of anims) { mixer.clipAction(a).play(); dur = Math.max(dur, a.duration); }
  const nf = Math.round(dur * 30) + 1;
  mixer.setTime(Math.min((frame - 1) / 30, dur - 1e-4));
  g.scene.traverse(o => { if (o.isMesh && o.name.includes('P2')) o.visible = false; });
  g.scene.updateMatrixWorld(true);
  const b = g.scene.getObjectByName(bone), sp = g.scene.getObjectByName(bone.replace(/shoulder_bi_[LR]/, 'spine_03'));
  const p = b.getWorldPosition(new THREE.Vector3()), c = sp.getWorldPosition(new THREE.Vector3());
  const dir = p.clone().sub(c).normalize().add(new THREE.Vector3(0, 0.6, 0)).normalize();
  const cam = new THREE.PerspectiveCamera(35, 1, 0.01, 20); cam.position.copy(p.clone().add(dir.multiplyScalar(0.55))); cam.lookAt(p);
  r.render(scene, cam);
  return {nf, dur};
};
window.ready = true;
</script></body></html>`;
const srv = http.createServer((q, s) => {
  if (q.url === '/') { s.writeHead(200, {'content-type':'text/html'}); return s.end(page_html); }
  const f = path.join(ROOT, decodeURIComponent(q.url));
  fs.readFile(f, (e, d) => { if (e) { s.writeHead(404); return s.end(); } s.writeHead(200, {'content-type': types[path.extname(f)] || 'application/octet-stream'}); s.end(d); });
}).listen(45877);
(async () => {
  const br = await chromium.launch({args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
  const pg = await br.newPage({viewport:{width:600, height:600}});
  pg.on('pageerror', e => console.log('page error', e.message));
  await pg.goto('http://127.0.0.1:45877/'); await pg.waitForFunction('window.ready');
  const jobs = [['4626_to_spider_web', 'L4626', 19], ['4607_back_to_pre_web', 'L4607', 3]];
  for (const [clip, line, fr] of jobs) for (const side of ['L', 'R']) for (const [tag, dir] of [['j10', 'v6/verify_j10/glb'], ['opt', 'v6/verify_opt/glb']]) {
    const info = await pg.evaluate(([u, f, b]) => window.shot(u, f, b), [`/${dir}/skinned_pilot_${clip}.glb`, fr, `SK_${line}_P1_shoulder_bi_${side}`]);
    await pg.locator('canvas').screenshot({path: `${OUT}/${line}_f${fr}_${side}_${tag}.png`});
    console.log(line, fr, side, tag, JSON.stringify(info));
  }
  await br.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
