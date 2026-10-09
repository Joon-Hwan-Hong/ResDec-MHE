/** Inspect and export the local editable framework with Chrome/CDP and Node built-ins. */
import {spawn} from 'node:child_process';
import {readFile,writeFile,mkdir,rm} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {withPngResolution} from './png_resolution.mjs';

const [htmlArg,outArg,widthArg,heightArg,maxHeightArg]=process.argv.slice(2);
if(!htmlArg || !outArg) throw new Error('Usage: node render_figure1_html.mjs HTML OUT WIDTH_IN HEIGHT_IN MAX_HEIGHT_IN');
const html=resolve(htmlArg),out=resolve(outArg),width=Number(widthArg),height=Number(heightArg),maxHeight=Number(maxHeightArg);
if(!(width>0 && width<=7.25 && height>0 && height<=maxHeight)) throw new Error('Figure exceeds the approved plate envelope');
await mkdir(out,{recursive:true});
const profile=join(out,'.chrome-'+process.pid);
await mkdir(profile,{recursive:true});
let stderr='';
const chrome=spawn('/usr/bin/google-chrome-stable',['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{stdio:['ignore','ignore','pipe']});
chrome.stderr.on('data',chunk=>{stderr=(stderr+chunk.toString()).slice(-8000);});
let socket;
try{
  const started=Date.now();let port;
  while(Date.now()-started<15000){
    if(chrome.exitCode!==null) throw new Error('Chrome exited: '+stderr);
    try{port=Number((await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]);if(port)break;}catch{}
    await new Promise(resolve=>setTimeout(resolve,50));
  }
  if(!port) throw new Error('Chrome debugging endpoint was not ready: '+stderr);
  const target=await (await fetch('http://127.0.0.1:'+port+'/json/new?about:blank',{method:'PUT'})).json();
  socket=new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
  let id=0;const pending=new Map();const events=new Map();
  socket.addEventListener('message',event=>{
    const msg=JSON.parse(event.data);
    if(msg.id){const p=pending.get(msg.id);if(!p)return;clearTimeout(p.timer);pending.delete(msg.id);msg.error?p.reject(new Error(JSON.stringify(msg.error))):p.resolve(msg.result);}
    else{const listeners=events.get(msg.method)||[];events.delete(msg.method);for(const f of listeners)f(msg.params);}
  });
  const send=(method,params={})=>new Promise((resolve,reject)=>{const request=++id;const timer=setTimeout(()=>{pending.delete(request);reject(new Error('CDP timeout: '+method));},20000);pending.set(request,{resolve,reject,timer});socket.send(JSON.stringify({id:request,method,params}));});
  const once=method=>new Promise(resolve=>events.set(method,[...(events.get(method)||[]),resolve]));
  const evaluate=async(expression,awaitPromise=false)=>{
    const r=await send('Runtime.evaluate',{expression,awaitPromise,returnByValue:true});
    if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;
  };
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:Math.ceil(width*96),height:Math.ceil(height*96)+10,deviceScaleFactor:600/96,mobile:false});
  const loaded=once('Page.loadEventFired');
  await send('Page.navigate',{url:pathToFileURL(html).href});await loaded;
  await evaluate('document.fonts.ready.then(()=>true)',true);
  await evaluate("Promise.all([...document.querySelectorAll('#study-svg image')].map(e=>{const i=new Image();i.src=e.href.baseVal;return i.decode()})).then(()=>true)",true);
  await evaluate(`document.documentElement.dataset.export='true';document.querySelector('#figure-frame').style.width='${width*96}px';document.querySelector('#study-svg').classList.remove('show-bounds');true`);
  const inspection=await evaluate(`(()=>{
    const svg=document.querySelector('#study-svg'),root=svg.getBoundingClientRect();
    const texts=[...svg.querySelectorAll('text')].filter(e=>!e.closest('defs')).map(e=>{
      const r=e.getBoundingClientRect();return {text:e.textContent.trim(),panel:e.closest('[data-panel]')?.dataset.panel||null,x:r.x-root.x,y:r.y-root.y,w:r.width,h:r.height,font:parseFloat(getComputedStyle(e).fontSize)};
    });
    const objects=[...svg.querySelectorAll('path,rect,circle,ellipse,line,use,image,text')].filter(e=>!e.closest('defs')).map(e=>{const r=e.getBoundingClientRect();return {name:e.tagName+(e.textContent.trim()?': '+e.textContent.trim().slice(0,70):''),x:r.x-root.x,y:r.y-root.y,w:r.width,h:r.height};}).filter(r=>r.w||r.h);
    return {viewbox_width:svg.viewBox.baseVal.width,viewport:{x:root.x,y:root.y,width:root.width,height:root.height},texts,objects,svg:svg.outerHTML};
  })()`);
  const tol=.6;
  const outOfBounds=inspection.objects.filter(r=>r.x < -tol||r.y < -tol||r.x+r.w>inspection.viewport.width+tol||r.y+r.h>inspection.viewport.height+tol);
  const overlaps=[];
  for(let i=0;i<inspection.texts.length;i++)for(let j=i+1;j<inspection.texts.length;j++){
    const a=inspection.texts[i],b=inspection.texts[j];
    if(Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x)>tol && Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y)>tol) overlaps.push([a.text,b.text]);
  }
  const tooSmall=inspection.texts.filter(t=>t.font*(6.5/inspection.viewbox_width)*72<7);
  if(tooSmall.length)throw new Error('Text below 7pt at Word width: '+JSON.stringify(tooSmall));
  const svg=inspection.svg;
  await writeFile(join(out,'figure1.svg'),svg+'\n');
  const shot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{...inspection.viewport,scale:1}});
  const primaryPng=withPngResolution(Buffer.from(shot.data,'base64'),600);
  await writeFile(join(out,'figure1.png'),primaryPng);
  // Save a second view at the actual Word embedding width for independent inspection.
  await send('Emulation.setDeviceMetricsOverride',{width:640,height:Math.ceil(height/width*624)+20,deviceScaleFactor:2,mobile:false});
  await evaluate("document.querySelector('#figure-frame').style.width='624px';true");
  const wordRect=await evaluate("(()=>{const r=document.querySelector('#study-svg').getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height};})()");
  const word=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{...wordRect,scale:1}});
  await writeFile(join(out,'figure1.word-width.png'),Buffer.from(word.data,'base64'));
  const report={html_sha256:createHash('sha256').update(await readFile(html)).digest('hex'),svg_sha256:createHash('sha256').update(svg+'\n').digest('hex'),png_sha256:createHash('sha256').update(primaryPng).digest('hex'),chrome_version:(await (await fetch('http://127.0.0.1:'+port+'/json/version')).json()).Browser,size_inches:[width,height],png_dpi:600,png_resolution_metadata:{chunk:'pHYs',unit:'metre',pixels_per_metre:[Math.round(600/.0254),Math.round(600/.0254)],requested_dpi:600},word_width_inches:6.5,viewport:inspection.viewport,texts:inspection.texts,out_of_bounds:outOfBounds,text_overlaps:overlaps,min_text_points_at_word_width:Math.min(...inspection.texts.map(t=>t.font*(6.5/inspection.viewbox_width)*72)),biological_objects:'schematic',arrows:'data and analytical flow'};
  await writeFile(join(out,'figure1.browser.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify({png:join(out,'figure1.png'),svg:join(out,'figure1.svg'),size_inches:[width,height],out_of_bounds:outOfBounds.length,text_overlaps:overlaps,min_text_points_at_word_width:report.min_text_points_at_word_width}));
}finally{
  if(socket)socket.close();chrome.kill('SIGTERM');
  await new Promise(resolve=>{if(chrome.exitCode!==null)resolve();else{chrome.once('exit',resolve);setTimeout(()=>{chrome.kill('SIGKILL');resolve();},3000).unref();}});
  await rm(profile,{recursive:true,force:true});
}
