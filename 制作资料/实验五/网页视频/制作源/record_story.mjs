import fs from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {chromium} from 'file:///F:/人工智能/仓库预览/artificial-intelligence-main/源码/web/node_modules/playwright/index.mjs';
const ROOT='F:/人工智能/演示视频_20261222/工作文件/网页逻辑重构';
const smoke=process.argv.includes('--smoke');const DIR=ROOT+(smoke?'/smoke':'/recording');await fs.mkdir(DIR,{recursive:true});
const Z=1.25;const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',args:['--disable-features=CalculateNativeWinOcclusion']});
const context=await browser.newContext({viewport:{width:1728,height:864},deviceScaleFactor:1,...(smoke?{}:{recordVideo:{dir:DIR,size:{width:1728,height:864}}})});
const page=await context.newPage();page.setDefaultTimeout(6000);page.setDefaultNavigationTimeout(30000);
let zero=0,index=0;const events=[];const pause=ms=>page.waitForTimeout(smoke?Math.min(ms,140):ms);const main=()=>page.locator('#main-content');
async function wait(t){if(smoke)return;const dt=zero+t*1000-performance.now();if(dt>0)await page.waitForTimeout(dt);}
async function shot(label){if(smoke){await page.waitForTimeout(260);await page.screenshot({path:DIR+'/'+String(++index).padStart(2,'0')+'-'+label+'.png'});}}
async function at(t,label,fn){await wait(t);const start=(performance.now()-zero)/1000;await fn();const end=(performance.now()-zero)/1000;events.push({label,planned:t,start,end});console.log('ACTION',label,end.toFixed(3));await shot(label);}
async function show(loc,top=180){await loc.evaluate((e,y)=>window.scrollTo({top:Math.max(0,window.scrollY+e.getBoundingClientRect().top-y),behavior:'smooth'}),top);await pause(530);}
async function pointer(loc){const r=await loc.boundingBox();if(!r)return;const x=Math.max(60,Math.min(1660,r.x+r.width*.78)),y=Math.max(116,Math.min(810,r.y+r.height*.52));await page.mouse.move(x,y,{steps:8});await page.evaluate(({x,y,z})=>{const c=document.getElementById('story-cursor');c.style.left=x/z+'px';c.style.top=y/z+'px';},{x,y,z:Z});}
async function mark(loc){await page.evaluate(()=>document.querySelectorAll('.story-focus').forEach(e=>e.classList.remove('story-focus')));await loc.evaluate(e=>e.classList.add('story-focus'));await pointer(loc);}
async function click(loc){await pointer(loc);await loc.click();await pause(210);}
async function note(text){await page.evaluate(({text,z})=>{let e=document.getElementById('story-note');if(!e){e=document.createElement('div');e.id='story-note';document.body.appendChild(e);}e.textContent=text;e.style.display=text?'block':'none';e.style.top=(114/z)+'px';e.style.left=(128/z)+'px';},{text,z:Z});}
async function go(route){await note('');const a=main().locator('a[href="#/labs/lab05/'+route+'"]').first();await show(a,170);await click(a);await main().locator('.l5-panel').first().waitFor();await pause(320);}
async function pick(id){const search=main().getByRole('searchbox',{name:'查找题目'});await show(search,172);await search.fill('hau:test:'+id);await main().getByLabel('选择问题').selectOption('hau:test:'+id);await pause(160);await show(main().locator('.l5-question'),205);await note(id===18?'案例18｜加拿大有多少所大学？':'案例26｜马来西亚有多少家报纸？');}
async function selectText(loc,text,scroll=false){const found=await loc.evaluate((el,{text,scroll})=>{const walk=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);let n;while(n=walk.nextNode()){const i=n.textContent.indexOf(text);if(i>=0){const r=document.createRange();r.setStart(n,i);r.setEnd(n,i+text.length);const s=window.getSelection();s.removeAllRanges();s.addRange(r);if(scroll){window.scrollTo({top:window.scrollY+r.getBoundingClientRect().top-370,behavior:'smooth'});}return true;}}return false;},{text,scroll});if(!found)throw new Error('Evidence text not found: '+text);await pause(350);}
const answers=()=>main().locator('.l5-answer-grid article');
try{
 await page.goto('http://127.0.0.1:8876/#/labs/lab05/protocol',{waitUntil:'domcontentloaded'});await main().locator('.l5-panel').first().waitFor();await page.waitForTimeout(500);
 await page.evaluate(z=>{document.documentElement.style.zoom=String(z);const st=document.createElement('style');st.textContent='html{scroll-behavior:smooth}body{padding-bottom:440px!important}.story-focus{outline:3px solid #8b3e1d!important;outline-offset:4px;box-shadow:0 0 0 6px #8b3e1d13!important}tr.story-focus{outline-offset:-2px;background:#f6e8dc!important}#story-cursor{position:fixed;left:1280px;top:120px;width:20px;height:20px;border:2px solid #8b3e1d;border-radius:50%;background:#8b3e1d20;box-shadow:0 0 0 4px #fff9f0aa;z-index:2147483646;pointer-events:none;transition:left .22s ease,top .22s ease;transform:translate(-50%,-50%)}#story-note{position:fixed;z-index:2147483600;font-family:Microsoft YaHei,sans-serif;font-weight:600;font-size:19px;line-height:1.3;padding:10px 18px;color:#8b3e1d;background:#fffdf9;box-shadow:0 5px 18px #32261f14;border:1px solid #e0c7b3;border-radius:9px;pointer-events:none;max-width:1100px}::selection{background:#ffcd9d;color:#32261f}';document.head.appendChild(st);const c=document.createElement('div');c.id='story-cursor';document.body.appendChild(c);},Z);
 await page.waitForTimeout(400);
 if(!smoke){await page.evaluate(()=>{const e=document.createElement('div');e.id='story-sync';e.style.cssText='position:fixed;inset:0;background:#00ff00;z-index:2147483647';document.body.appendChild(e)});await page.waitForTimeout(650);await page.evaluate(()=>document.getElementById('story-sync').remove());}
 zero=performance.now();
 await at(.0,'opening',async()=>{await pointer(main().locator('h1'));});
 const cards=()=>main().locator('article.l5-panel');
 await at(7,'methods-overview',async()=>{await show(cards().first(),285);});
 await at(8.4,'method-a',async()=>{await mark(cards().nth(0));});
 await at(10.9,'method-b',async()=>{await mark(cards().nth(1));});
 await at(14.05,'method-c',async()=>{await mark(cards().nth(2));});
 await at(19.6,'method-c-plus',async()=>{await mark(cards().nth(3));});
 await at(25.5,'results-page',async()=>{await go('comparison');await show(main().locator('.l5-toolbar'),152);});
 await at(28.1,'same-299-questions',async()=>{await mark(main().getByRole('button',{name:/^测试集/}));});
 await at(32.25,'four-method-table',async()=>{await show(main().getByRole('table',{name:'四方法结果表'}),185);});
 const rows=()=>main().getByRole('table',{name:'四方法结果表'}).locator('tbody tr');
 await at(36.85,'result-a-36',async()=>{await mark(rows().nth(0));await pointer(rows().nth(0).locator('td').nth(1));});
 await at(37.85,'result-b-89',async()=>{await mark(rows().nth(1));await pointer(rows().nth(1).locator('td').nth(1));});
 await at(39.05,'result-c-117',async()=>{await mark(rows().nth(2));await pointer(rows().nth(2).locator('td').nth(1));});
 await at(40.90,'result-c-plus-125',async()=>{await mark(rows().nth(3));await pointer(rows().nth(3).locator('td').nth(1));});
 await at(43.0,'result-c-plus-rate',async()=>{await pointer(rows().nth(3).locator('td').nth(2));});
 await at(46.80,'open-case18',async()=>{await go('cases');await pick(18);});
 await at(50.2,'case18-reference',async()=>{await mark(main().locator('.l5-question'));await selectText(main().locator('.l5-question'),'97');});
 await at(52.1,'case18-evidence',async()=>{const c=answers().nth(3);await show(c,200);await click(c.locator('.l5-evidence > summary'));const source=c.locator('.l5-source').filter({hasText:'List of universities in Canada'}).first();await click(source.locator('summary'));await selectText(source,'97 universities',true);await note('案例18｜参考答案97 · 检索证据：97 universities');});
 await at(55.40,'case18-answer-pair',async()=>{const d=answers().nth(3).locator('.l5-evidence');await d.evaluate(e=>e.open=false);await page.evaluate(()=>window.getSelection()?.removeAllRanges());await show(answers().nth(2),250);await note('案例18｜初答已含97 → C＋提取数字97');});
 await at(56.30,'case18-original-answer',async()=>{await mark(answers().nth(2));await selectText(answers().nth(2).locator('.l5-answer-english'),'97');});
 await at(58.55,'case18-short-answer',async()=>{await mark(answers().nth(3));});
 await at(62.70,'open-case26',async()=>{await pick(26);});
 await at(65.50,'case26-answer-pair',async()=>{await show(answers().nth(2),250);await selectText(answers().nth(2).locator('.l5-answer-english'),'over 30');await mark(answers().nth(2));});
 await at(67.3,'case26-short-answer',async()=>{await mark(answers().nth(3));await note('案例26｜“超过30” → “30”：数量限定丢失');});
 await at(69.0,'case26-scope',async()=>{await selectText(answers().nth(2).locator('.l5-answer-english'),'over 30');});
 const closing=await fs.readFile(ROOT+'/closing.png');
 await at(73.5,'conclusion',async()=>{await page.evaluate(b64=>{document.documentElement.style.zoom='1';const wrap=document.createElement('div');wrap.id='story-ending';wrap.style.cssText='position:fixed;inset:0;background:#f8f3ea;z-index:2147483647;opacity:0;transition:opacity .45s ease';const img=document.createElement('img');img.src='data:image/png;base64,'+b64;img.style.cssText='width:100%;height:100%;object-fit:contain';wrap.appendChild(img);document.body.appendChild(wrap);requestAnimationFrame(()=>requestAnimationFrame(()=>wrap.style.opacity='1'));},closing.toString('base64'));await pause(470);});
 await at(87.45,'closing-hold',async()=>{});await wait(90.4);
 const video=page.video();await context.close();let videoPath=null;if(video)videoPath=await video.path();
 await fs.writeFile(DIR+'/events.json',JSON.stringify({smoke,events,video:videoPath,viewport:[1728,864],zoom:Z},null,2));if(videoPath)await fs.writeFile(ROOT+'/recording.json',JSON.stringify({video:videoPath,log:DIR+'/events.json'},null,2));console.log('RECORDING_COMPLETE',JSON.stringify({smoke,video:videoPath,events:events.length}));
}finally{await browser.close();}
