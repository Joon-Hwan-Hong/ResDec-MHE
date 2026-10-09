/** Export the staged anatomy viewers through existing Chrome and Plotly. */
import {spawn} from 'node:child_process';
import {readFile, writeFile, mkdir, rm} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';

const out = resolve(process.argv[2] || '.scratchpad/reader_revision_20261007/anatomy');
if(!out.includes('/.scratchpad/')) throw new Error('Anatomy exports must stay in scratch staging');
const profile=join(out,'.chrome-anatomy-'+process.pid);
await mkdir(profile,{recursive:true});
let stderr='';
const chrome=spawn('/usr/bin/google-chrome-stable',[
  '--headless=new','--no-first-run','--no-default-browser-check',
  '--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
  '--remote-debugging-port=0','--user-data-dir='+profile,'about:blank',
],{stdio:['ignore','ignore','pipe']});
chrome.stderr.on('data',chunk=>{stderr=(stderr+chunk.toString()).slice(-8000);});
let socket;
try {
  let port;const start=Date.now();
  while(Date.now()-start<15000){
    if(chrome.exitCode!==null) throw new Error('Chrome exited: '+stderr);
    try {port=Number((await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]);if(port)break;} catch{}
    await new Promise(done=>setTimeout(done,50));
  }
  if(!port) throw new Error('Chrome debugging endpoint unavailable: '+stderr);
  const target=await (await fetch('http://127.0.0.1:'+port+'/json/new?about:blank',{method:'PUT'})).json();
  socket=new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok,bad)=>{socket.addEventListener('open',ok,{once:true});socket.addEventListener('error',bad,{once:true});});
  let id=0;const pending=new Map();const events=new Map();
  socket.addEventListener('message',ev=>{
    const msg=JSON.parse(ev.data);
    if(msg.id){const p=pending.get(msg.id);if(!p)return;clearTimeout(p.timer);pending.delete(msg.id);msg.error?p.reject(new Error(JSON.stringify(msg.error))):p.resolve(msg.result);}
    else{const listeners=events.get(msg.method)||[];events.delete(msg.method);for(const f of listeners)f(msg.params);}
  });
  const send=(method,params={})=>new Promise((resolve,reject)=>{
    const n=++id;const timer=setTimeout(()=>{pending.delete(n);reject(new Error('CDP timeout: '+method));},45000);
    pending.set(n,{resolve,reject,timer});socket.send(JSON.stringify({id:n,method,params}));
  });
  const once=method=>new Promise(ok=>events.set(method,[...(events.get(method)||[]),ok]));
  const evaluate=async(expression,awaitPromise=false)=>{
    const r=await send('Runtime.evaluate',{expression,awaitPromise,returnByValue:true});
    if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;
  };
  await send('Page.enable');await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:920,height:580,deviceScaleFactor:1,mobile:false});
  const records=[];
  for(const slug of ['rosmap','seaad','psychad']){
    const stem=join(out,slug+'_anatomy_medial');
    const loaded=once('Page.loadEventFired');
    await send('Page.navigate',{url:pathToFileURL(stem+'.html').href});await loaded;
    await evaluate('document.fonts.ready.then(()=>true)',true);
    await evaluate(`new Promise((ok,bad)=>{const started=Date.now();function ready(){const g=document.getElementById('cohort-anatomy');if(g?._fullLayout?.scene?._scene){ok(true);return;}if(Date.now()-started>15000){bad(new Error('Plotly scene not ready'));return;}requestAnimationFrame(ready);}ready();})`,true);
    // Relayout resolves after the final draw; no arbitrary timed visual wait.
    await evaluate(`Plotly.relayout('cohort-anatomy',{}).then(()=>true)`,true);
    for(const format of ['png','svg']){
      const data=await evaluate(`Plotly.toImage('cohort-anatomy',{format:${JSON.stringify(format)},width:900,height:560,scale:${format==='png'?2:1}})`,true);
      if(format==='png')await writeFile(stem+'_full.png',Buffer.from(data.split(',')[1],'base64'));
      else await writeFile(stem+'_full.svg',decodeURIComponent(data.slice(data.indexOf(',')+1))+'\n');
    }
    const inspected=await evaluate(`(()=>{const g=document.getElementById('cohort-anatomy');const scene=g._fullLayout.scene;return {camera:scene.camera,mesh_trace_count:g.data.filter(t=>t.type==='mesh3d').length,line_trace_count:g.data.filter(t=>t.type==='scatter3d').length,annotations:scene.annotations.map(a=>({text:a.text,x:a.x,y:a.y,z:a.z,font:a.font})),webgl_canvas_count:g.querySelectorAll('canvas').length,scene_size:{width:g._fullLayout.width,height:g._fullLayout.height}};})()`);
    const rotation=await evaluate(`(async()=>{const g=document.getElementById('cohort-anatomy');await Plotly.relayout(g,{'scene.camera.eye':{x:2.4,y:0,z:0}});const hidden=g.data.filter(t=>t.type==='scatter3d').every(t=>t.visible===false)&&g.layout.scene.annotations.length===0;await document.getElementById('reset-medial').onclick();const restored=g.data.filter(t=>t.type==='scatter3d').every(t=>t.visible===true)&&g.layout.scene.annotations.length===2&&g.layout.scene.camera.eye.x===-2.4;return {projected_contours_hidden_on_rotation:hidden,exact_medial_camera_and_contours_restored:restored};})()`,true);
    if(!rotation.projected_contours_hidden_on_rotation||!rotation.exact_medial_camera_and_contours_restored)throw new Error('Viewer rotation/reset fidelity failed');
    const version=(await (await fetch('http://127.0.0.1:'+port+'/json/version')).json()).Browser;
    records.push({cohort:slug,...inspected,viewer_interaction:rotation,chrome_version:version,
      software_rendering:'Chrome ANGLE SwiftShader; no GPU computation or scientific fit',
      html_sha256:createHash('sha256').update(await readFile(stem+'.html')).digest('hex'),
      png_sha256:createHash('sha256').update(await readFile(stem+'_full.png')).digest('hex'),
      svg_sha256:createHash('sha256').update(await readFile(stem+'_full.svg')).digest('hex'),
      svg_structure:'Source-native Plotly export; WebGL mesh/line layer is embedded raster, A/P text is vector',
    });
    console.log(slug+' medial anatomy exported');
  }
  await writeFile(join(out,'medial_anatomy_browser.json'),JSON.stringify({renderer:import.meta.url,records},null,2)+'\n');
} finally {
  if(socket)socket.close();chrome.kill('SIGTERM');
  await new Promise(ok=>{if(chrome.exitCode!==null)ok();else{chrome.once('exit',ok);setTimeout(()=>{chrome.kill('SIGKILL');ok();},3000).unref();}});
  await rm(profile,{recursive:true,force:true});
}
