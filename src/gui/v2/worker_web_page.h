#pragma once
#include "../shared/worker_web.h"

namespace ecmgui_v2 {
inline constexpr char worker_web_page[]=R"html(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ECM-ELF Workers</title><link rel="stylesheet" href="/worker.css"><script src="/worker.js" defer></script></head>
<body><main>
<header><h1>ECM-ELF <span data-text="Workers"></span></h1><button id="theme" type="button"></button></header>
<p id="message" role="status"></p>
<section id="dashboard">
<nav><button id="start-all" class="primary" data-action="start" data-text="Start all" disabled></button>
<button id="stop-all" data-action="stop" data-text="Safe stop all" disabled></button>
<button id="watch" aria-pressed="false" disabled></button>
<button id="disconnect" data-text="Sign out" hidden></button></nav>
<div class="table"><table><thead><tr>
<th scope="col">#</th><th scope="col" data-text="Worker"></th><th scope="col" data-text="State"></th>
<th scope="col" data-text="Progress"></th>
<th scope="col" data-text="Rate"></th><th scope="col">ETA</th><th scope="col" data-text="Completed / hits"></th>
<th scope="col" data-text="Actions"></th>
</tr></thead><tbody id="rows"></tbody></table></div>
</section>
<dialog id="authorization" aria-labelledby="authorization-title">
<h2 id="authorization-title" data-text="Authorize Worker control"></h2>
<form id="login"><label for="token" data-text="Access token"></label>
<input id="token" type="password" autocomplete="off" maxlength="128" required autofocus>
<p id="login-message" role="status"></p>
<div class="dialog-actions"><button id="cancel-login" type="button" data-text="Cancel"></button>
<button id="submit-login" class="primary" data-text="Authorize"></button></div>
</form></dialog></main></body></html>)html";

inline constexpr char worker_web_css[]=R"css(
:root{color-scheme:dark;font:15px system-ui,sans-serif;--bg:#171923;--panel:#1d2230;--raised:#252c3e;--detail:#202637;--fg:#eef1f8;--muted:#b5bfd4;--line:#384359;--hover:#35425b;--accent:#a7c6ff;--accent-ink:#17243f;--stage2:#c8b0ff;--ok:#8de2b6;--pending:#f3d487;--error:#ffaea9}
:root[data-theme="light"]{color-scheme:light;--bg:#f1f4fa;--panel:#fff;--raised:#e9eff9;--detail:#f6f8fd;--fg:#1d2940;--muted:#4e607b;--line:#cdd7e7;--hover:#dce7f8;--accent:#295ba6;--accent-ink:#fff;--stage2:#7043b2;--ok:#137348;--pending:#865f00;--error:#ad2525}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--fg)}
main{max-width:88rem;margin:auto;padding:2rem clamp(.8rem,3vw,2rem)}
header{display:flex;align-items:center;justify-content:space-between;gap:1rem;margin-bottom:1.15rem}
h1{margin:0;font-size:1.5rem;line-height:1.2}h1 span,#message{color:var(--muted)}#message:empty{display:none}
form,nav{display:flex;flex-wrap:wrap;align-items:center;gap:.6rem;margin:1rem 0}
button,input{font:inherit;color:inherit;background:var(--raised);border:1px solid var(--line);border-radius:.55rem;padding:.48rem .75rem}
button{cursor:pointer}button:enabled:hover{background:var(--hover)}button:disabled{opacity:.5;cursor:default}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button.primary:not(:disabled),button[aria-pressed="true"]:not(:disabled){background:var(--accent);border-color:var(--accent);color:var(--accent-ink)}
button.primary:enabled:hover,button[aria-pressed="true"]:enabled:hover{filter:brightness(1.12)}
input{width:min(24rem,100%)}.table{border:1px solid var(--line);border-radius:.85rem;overflow:hidden;background:var(--panel)}
dialog{width:min(26rem,calc(100% - 2rem));padding:1.25rem;border:1px solid var(--line);border-radius:.85rem;background:var(--panel);color:var(--fg)}
dialog::backdrop{background:#0a142080}dialog h2{margin:0;font-size:1.15rem}dialog form{display:grid;margin:1rem 0 0}
dialog input{width:100%}#login-message{margin:0;color:var(--error)}#login-message:empty{display:none}
.dialog-actions{display:flex;justify-content:flex-end;gap:.6rem;margin-top:.4rem}
table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}
th,td{padding:.65rem .8rem}th{background:var(--raised);font-size:.85rem;white-space:nowrap}
.worker td{border-top:1px solid var(--line)}.worker td:nth-child(2){font-weight:650;overflow-wrap:anywhere}
.worker td:nth-child(4){min-width:8rem}.worker td:last-child{white-space:nowrap}td button+button{margin-left:.4rem}
.state{color:var(--muted)}.state[data-mark="active"]{color:var(--ok)}.state[data-mark="pending"]{color:var(--pending)}.state[data-mark="error"]{color:var(--error)}
.worker,.worker-detail{--curve:var(--accent)}[data-stage="stage2"]{--curve:var(--stage2)}
progress{display:block;width:100%;height:.62rem;margin-top:.3rem;accent-color:var(--curve)}
.worker-detail td{padding:.75rem 1rem 1rem;background:var(--detail)}
.detail-grid{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:.75rem 1.5rem}
.task{white-space:pre-line;overflow-wrap:anywhere;color:var(--muted);line-height:1.55}
.batches{display:grid;gap:.45rem;margin-top:.4rem}.batch{display:grid;grid-template-columns:minmax(0,2fr) minmax(5rem,1fr);align-items:center;gap:.75rem;font-size:.85rem}
.batch progress{margin:0;height:.45rem}.chart{margin:0;color:var(--muted);font-size:.82rem}
.chart figcaption,.chart-scale{display:flex;align-items:center;justify-content:space-between;gap:.5rem}
.chart-value{color:var(--fg);white-space:nowrap}.chart-scale{font-size:.73rem;padding-top:.15rem}
.plot{display:block;width:100%;height:3.6rem;margin:.3rem 0 0;border-bottom:1px solid var(--line);background:linear-gradient(transparent 49%,var(--line) 50%,transparent 51%);color:var(--curve)}
@media(max-width:790px){
  .table table,.table tbody,.table tr,.table td{display:block}.table thead{display:none}
  .table .worker{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.55rem .9rem;padding:.75rem .9rem;border-top:1px solid var(--line)}
  .table .worker td{border:0;padding:0;min-width:0}
  .table .worker td::before{content:attr(data-label);display:block;color:var(--muted);font-size:.72rem;font-weight:400}
  .table .worker td:last-child{grid-column:1/-1}
  .table .worker-detail td{padding:.65rem .9rem .85rem}
  .detail-grid{grid-template-columns:1fr}
}
)css";

inline constexpr char worker_web_js[]=R"js(
'use strict';
const chinese = navigator.language.startsWith('zh');
const translations = {
  'Workers':'任务管理','Access token':'访问令牌','Sign out':'退出授权','Cancel':'取消',
  'Authorize':'授权','Authorize Worker control':'授权 Worker 操作','Try again in a minute':'请稍等一分钟再试',
  'Start all':'全部开始','Safe stop all':'全部安全停止','Worker':'Worker','State':'状态','Task':'任务',
  'Progress':'进度','Completed / hits':'完成 / 命中','Actions':'操作','Start':'开始','Safe stop':'安全停止',
  'Rate':'速度','Task watch on':'任务监听已开启','Task watch off':'任务监听已关闭',
  'Light mode':'浅色模式','Dark mode':'深色模式','Curve time':'曲线耗时','Iteration rate':'迭代速度',
  'Samples':'样本','Waiting for samples':'等待采样','Show tasks':'展开任务','Collapse tasks':'收起任务',
  'Connection failed':'连接失败','Invalid token':'口令无效','Command queued':'指令已入队',
  'Command unavailable':'当前无法提交指令','No workers':'没有可用 Worker'
};
const tr = s => (chinese && translations[s]) || s;
const get = id => document.getElementById(id);
document.documentElement.lang = chinese ? 'zh' : 'en';
document.querySelectorAll('[data-text]').forEach(e => e.textContent = tr(e.dataset.text));
const login=get('login'), dialog=get('authorization'), dashboard=get('dashboard'), message=get('message'), rows=get('rows');
const themeButton=get('theme'), watch=get('watch');
const workerRows=new Map();
let theme=matchMedia('(prefers-color-scheme: light)').matches?'light':'dark';
try { const saved=localStorage.getItem('worker-theme'); if(saved==='light'||saved==='dark')theme=saved; } catch {}
function setTheme(value){
  theme=value; document.documentElement.dataset.theme=theme;
  themeButton.textContent=tr(theme==='dark'?'Light mode':'Dark mode');
}
setTheme(theme);
themeButton.addEventListener('click',()=>{
  setTheme(theme==='dark'?'light':'dark');
  try { localStorage.setItem('worker-theme',theme); } catch {}
});
let sending=false, pendingAction=null, noticeUntil=0, actionMessage='';
function note(text) { message.textContent = tr(text); }
function request(path, method='GET', token='') {
  const headers={};
  if(method==='POST')headers['X-ECM-Action']='1';
  if(token)headers.Authorization='Bearer '+token;
  return fetch(path, {method, headers, credentials:'same-origin', cache:'no-store', signal:AbortSignal.timeout(5000)});
}
function element(parent, tag, className) {
  const node=document.createElement(tag);
  if(className)node.className=className;
  parent.append(node); return node;
}
function button(cell, label, action, id, disabled) {
  const b = document.createElement('button');
  b.textContent = tr(label); b.disabled = disabled; b.dataset.action = action; b.dataset.worker = id; cell.append(b);
}
function progress(parent){
  const bar=element(parent,'progress'); bar.max=1; return bar;
}
function createWorker(id) {
  const row=rows.insertRow(); row.className='worker'; row.dataset.worker=id;
  for(const label of ['#','Worker','State','Progress','Rate','ETA','Completed / hits','Actions'])
    row.insertCell().dataset.label=tr(label);
  const cells=row.cells;
  const badge=element(cells[2],'span','state');
  const progressText=element(cells[3],'span'), progressBar=progress(cells[3]);
  button(cells[7],'Start','start',id,false);
  button(cells[7],'Safe stop','stop',id,false);
  const detail=rows.insertRow(); detail.className='worker-detail';
  const wide=detail.insertCell(); wide.colSpan=cells.length;
  const grid=element(wide,'div','detail-grid'), task=element(grid,'div','task');
  const batchList=element(task,'div','batches'), taskText=document.createElement('div'); task.prepend(taskText);
  const toggle=element(task,'button'); toggle.style.float='right'; toggle.hidden=true; task.prepend(toggle);
  const showTasks=()=>{
    toggle.hidden=lanes.length<2;
    toggle.textContent=tr(expanded?'Collapse tasks':'Show tasks');
    toggle.setAttribute('aria-expanded',String(expanded));
    taskText.textContent=lanes.length?lanes.slice(0,expanded?lanes.length:1).join('\n'):summary;
  };
  let expanded=false,lanes=[],summary='';
  toggle.onclick=()=>{expanded=!expanded;showTasks();};
  const chart=element(grid,'figure','chart');
  const caption=element(chart,'figcaption');
  const title=element(caption,'span'), latest=element(caption,'span','chart-value');
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('class','plot'); svg.setAttribute('viewBox','0 0 360 52'); svg.setAttribute('preserveAspectRatio','none');
  svg.setAttribute('aria-hidden','true'); chart.append(svg);
  const line=document.createElementNS(svg.namespaceURI,'path');
  line.setAttribute('fill','none'); line.setAttribute('stroke','currentColor'); line.setAttribute('stroke-width','1.5');
  line.setAttribute('vector-effect','non-scaling-stroke'); svg.append(line);
  const scale=element(chart,'div','chart-scale');
  return {row,detail,cells,badge,progressText,progressBar,taskText,batchList,
    updateTasks:worker=>{lanes=worker.lanes||[];summary=worker.task;showTasks();progressBar.hidden=lanes.length>0;},
    title,latest,svg,line,scale,chartKey:null};
}
function renderChart(view, unit, history) {
  const key=unit+'/'+history.join(',');
  if(view.chartKey===key)return;
  view.chartKey=key;
  view.title.textContent=tr(unit==='iter/s'?'Iteration rate':'Curve time');
  const samples=history.filter(Number.isFinite);
  view.svg.toggleAttribute('hidden',!samples.length); view.scale.hidden=!samples.length;
  if(!samples.length){view.latest.textContent=tr('Waiting for samples');return;}
  const value=n=>n.toLocaleString(chinese?'zh-CN':'en',{maximumFractionDigits:unit==='iter/s'?0:2});
  view.latest.textContent=value(samples.at(-1))+' '+unit;
  const low=Math.min(...samples), high=Math.max(...samples);
  view.scale.textContent=tr('Samples')+' '+history.length+' · '+value(low)+' – '+value(high)+' '+unit;
  const range=high-low;
  let path='', pen=false;
  for(let i=0;i<history.length;++i){
    const sample=history[i];
    if(!Number.isFinite(sample)){pen=false;continue;}
    const x=history.length===1?180:360*i/(history.length-1);
    const y=range===0?26:48-44*(sample-low)/range;
    path+=(pen?'L':'M')+x.toFixed(2)+' '+y.toFixed(2)+' ';
    if(!pen&&!Number.isFinite(history[i+1]))path+='h0.5 ';
    pen=true;
  }
  view.line.setAttribute('stroke-linecap','round');
  view.line.setAttribute('d',path);
}
function render(data) {
  const present=new Set();
  for (const worker of data.workers) {
    const id = String(worker.id);
    present.add(id);
    let view=workerRows.get(id);
    if(!view){view=createWorker(id);workerRows.set(id,view);}
    const c=view.cells;
    view.row.dataset.stage=view.detail.dataset.stage=worker.stage||'stage1';
    c[0].textContent=id; c[1].textContent=worker.device;
    view.badge.textContent=worker.state; view.badge.dataset.mark=worker.state_mark||'idle';
    view.updateTasks(worker);
    view.progressText.textContent=worker.progress; view.progressBar.value=worker.fraction;
    view.batchList.replaceChildren();
    for(const batch of worker.batches) {
      const entry=element(view.batchList,'div','batch');
      element(entry,'span').textContent=batch.label;
      progress(entry).value=batch.fraction;
    }
    const unit=worker.rate_unit||'s/curve', rate=worker.rate??worker.speed;
    c[4].textContent=(rate==='--'?rate:rate+' '+unit)+(worker.lanes?.length && worker.speed!=='--'?' · '+worker.speed+' s/curve':'');
    c[5].textContent=worker.eta; c[6].textContent=worker.done+' / '+worker.hits;
    c[7].children[0].disabled=!worker.can_start; c[7].children[1].disabled=!worker.can_stop;
    renderChart(view,unit,worker.history||[]);
  }
  for(const [id,view] of workerRows)if(!present.has(id)){
    view.row.remove();view.detail.remove();workerRows.delete(id);
  }
  get('start-all').disabled=!data.workers.some(worker=>worker.can_start);
  get('stop-all').disabled=!data.control||data.workers.length===0;
  watch.disabled=!data.control;
  watch.setAttribute('aria-pressed',String(Boolean(data.task_watch)));
  watch.textContent=tr(data.task_watch?'Task watch on':'Task watch off');
}
async function poll() {
  try {
    const response = await request('/api/workers');
    if (!response.ok) throw new Error();
    const data=await response.json();
    render(data);
    note(Date.now()<noticeUntil?actionMessage:data.workers.length?'':'No workers');
  } catch {
    note('Connection failed');
  }
  setTimeout(poll,1000);
}
function report(message){actionMessage=message;noticeUntil=Date.now()+3500;note(message);}
async function sendAction(path){
  if(sending)return;
  sending=true;
  try {
    const response=await request(path,'POST');
    if(response.status===401){
      get('disconnect').hidden=true;
      pendingAction={path};
      get('login-message').textContent='';
      dialog.showModal();
      return;
    }
    report(response.status===202?'Command queued':'Command unavailable');
  } catch {report('Connection failed');}
  finally {sending=false;}
}
login.addEventListener('submit',async event=>{
  event.preventDefault();
  const submit=get('submit-login');
  if(submit.disabled)return;
  const action=pendingAction;
  submit.disabled=true;
  try {
    const response=await request('/api/session','POST',get('token').value.trim());
    if(response.ok){
      get('disconnect').hidden=false;
      if(dialog.open&&action===pendingAction){
        dialog.close();
        if(action)await sendAction(action.path);
      }
    } else get('login-message').textContent=tr(response.status===429?'Try again in a minute':
      response.status===401?'Invalid token':'Command unavailable');
  } catch {get('login-message').textContent=tr('Connection failed');}
  finally {get('token').value='';submit.disabled=false;}
});
dialog.addEventListener('close',()=>{if(!dialog.open){pendingAction=null;get('token').value='';}});
get('cancel-login').addEventListener('click',()=>dialog.close());
get('disconnect').addEventListener('click',async()=>{
  try {
    const response=await request('/api/logout','POST');
    if(response.ok){get('disconnect').hidden=true;report('');}
    else report('Command unavailable');
  }catch {report('Connection failed');}
});
dashboard.addEventListener('click',event=>{
  const button=event.target.closest('button[data-action],#watch');
  if (!button || sending || button.disabled) return;
  const path=button===watch?'/api/watch/'+(watch.getAttribute('aria-pressed')==='true'?'off':'on'):
    '/api/'+button.dataset.action+'/'+(button.dataset.worker||'all');
  sendAction(path);
});
request('/api/session').then(response=>{if(response.ok)get('disconnect').hidden=false;}).catch(()=>{});
poll();
)js";
inline ecmgui::WorkerWeb::Asset classic_asset(std::string_view path) {
    if(path=="/")return {"text/html; charset=utf-8",worker_web_page};
    if(path=="/worker.css")return {"text/css; charset=utf-8",worker_web_css};
    if(path=="/worker.js")return {"text/javascript; charset=utf-8",worker_web_js};
    return {};
}
}
