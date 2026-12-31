// Transport is the only difference between local review, WebView2 and browser.
let review=null, pollTimer=0, pollDue=false, nextAction=null;
const maxSamples=180;
const kinds=['cpu','memory','gpu','npu'];
// The embedded view has no HTTP origin on the network. The host accepts only
// messages from the document served out of its own embedded resources.
let elevationShown=false,bridgeID=0,localNotice=0,exitPanel=null;
function createExitPanel(){
  // Existing modal layers would make a modeless progress panel inert.
  id('resultHistory')?.close();
  closePopup();
  clearCursor();
  const panel=document.createElement('dialog'),shade=document.createElement('div');
  shade.id='exitShade';
  panel.id='exitProgress';
  panel.setAttribute('aria-labelledby','exitHeading');
  panel.innerHTML=`<div class="popup-top">
      <h2 id="exitHeading" tabindex="-1" autofocus title="${t('settings.drag_title')}">${t('connection.stopping_workers_safely')}</h2>
      <strong class="exit-remaining"></strong>
      ${button('foldExit',t('worker.collapse'),'up')}
      ${button('cancelExit',t('connection.cancel_exit'),'',t('connection.cancel_exit'))}
    </div>
    <div id="exitContent" class="exit-content">
      <p>${t('connection.exit_countdown')}</p>
      <div class="exit-workers"></div>
      <p class="exit-hint">${t('connection.cancel_exit_hint')}</p>
      <details><summary>${t('connection.cannot_wait')}</summary>
        <p>${t('connection.force_exit_warning')}</p>
        ${button('forceExit',t('connection.force_stop_and_exit_anyway'),'',t('connection.force_stop_and_exit_anyway'))}
      </details>
    </div>`;
  const title=panel.querySelector('h2'),fold=panel.querySelector('[data-action=foldExit]');
  fold.setAttribute('aria-controls','exitContent');
  fold.setAttribute('aria-expanded','true');
  function place(x,y){
    const dx=innerWidth-panel.offsetWidth,dy=innerHeight-panel.offsetHeight;
    panel.style.left=Math.round(clamp(x??dx/2,8,Math.max(8,dx-8)))+'px';
    panel.style.top=Math.round(clamp(y??dy/2,8,Math.max(8,dy-8)))+'px';
  }
  function fit(){place(panel.offsetLeft,panel.offsetTop)}
  function toggle(){
    const folded=panel.classList.toggle('folded');
    const label=folded?t('worker.expand'):t('worker.collapse');
    fold.setAttribute('aria-expanded',String(!folded));
    fold.setAttribute('aria-label',label);fold.title=label;
    fold.innerHTML=icon(folded?'down':'up');
    if(folded)panel.querySelector('details').open=false;
    fold.focus({preventScroll:true});
    fit();
  }
  draggablePanel(panel,()=>true,place,()=>place());
  panel.onkeydown=e=>{
    e.stopPropagation();
    if(e.key==='Escape'){
      e.preventDefault();
      if(!panel.classList.contains('folded'))toggle();
      else id('sheet').focus({preventScroll:true});
    }
  };
  panel.onclick=e=>{
    e.stopPropagation();
    const action=e.target.closest('button')?.dataset.action;
    if(action==='foldExit')toggle();
    if(e.isTrusted&&(action==='cancelExit'||action==='forceExit')){
      for(const el of panel.querySelectorAll('button'))el.disabled=true;
      native.postMessage(action==='cancelExit'?'cancel-exit':'confirm-force-exit');
    }
  };
  const events=new AbortController(),options={signal:events.signal};
  const observer=new ResizeObserver(fit);
  window.addEventListener('resize',fit,options);
  window.addEventListener('blur',()=>panel.classList.add('inactive'),options);
  window.addEventListener('focus',()=>panel.classList.remove('inactive'),options);
  document.addEventListener('pointerdown',e=>{
    if(panel.contains(e.target)){
      if(!e.target.closest('button,summary'))title.focus({preventScroll:true});
    }else if(panel.contains(document.activeElement))document.activeElement.blur();
  },{...options,capture:true});
  panel.onclose=()=>{
    observer.disconnect();events.abort();panel.remove();
    setTimeout(()=>shade.remove(),180);
  };
  document.body.append(panel,shade);
  panel.show();place();observer.observe(panel);
  return panel;
}
function showExitProgress(rows){
  if(!exitPanel){
    exitPanel=createExitPanel();
    if(ui.ready)draw();
  }
  exitPanel.querySelector('.exit-remaining').textContent=rows.length+' · '+Math.max(0,...rows.map(r=>r.seconds))+' s';
  put(exitPanel.querySelector('.exit-workers'),rows.map(r=>`<div data-key="exit-${r.id}">
    <b>${t('common.worker')} ${r.id}</b><span>${r.stage===2?t('connection.waiting_for_stage_two'):t('connection.waiting_for_stage_one')}</span>
    <strong>${r.seconds} s</strong></div>`).join(''));
}
const replies=new Map();
native?.addEventListener('message',({data})=>{
  if(Number.isInteger(data?.windowState)){windowTopmost=data.windowTopmost===true;setWindowState(data.windowState,data.dragRegions,data.windowHidden===true);return}
  if(Array.isArray(data?.closingWorkers)){showExitProgress(data.closingWorkers);return}
  if(data?.exitCancelled===true){
    exitPanel?.close();exitPanel=null;
    toast(t('connection.exit_cancelled'));
    schedule(0);return;
  }
  const pending=replies.get(data?.id);
  if(!pending)return;
  replies.delete(data.id);clearTimeout(pending.timer);
  pending.resolve({status:data.status,ok:data.status>=200&&data.status<300,json:async()=>data.data});
});
function localRequest(path,method='GET',body={}){
  return new Promise((resolve,reject)=>{
    if(!native){reject(Error(t('error.desktop_only')));return}
    const id=++bridgeID;
    const message=JSON.stringify({id,path,method,body:{...body,epoch:ui.profile,
      external_revision:editor.externalRevision??ui.snapshot.external_revision??0}});
    if(message.length>4194304){reject(Error(t('connection.payload_exceeds_4_mib_limit')));return}
    const timeout=['/local/open','/local/pick','/local/group-order/pick'].includes(path)?600000:
      ['/local/generator/preview','/local/probability/calculate','/local/probability/pm1'].includes(path)?30000:10000;
    const timer=setTimeout(()=>{replies.delete(id);reject(Error(t('connection.desktop_not_responding')))},timeout);
    replies.set(id,{resolve,timer});
    native.postMessage(message);
  });
}
async function localCall(path,method='GET',body={}){
  const response=await localRequest('/local/'+path,method,body);
  const data=await response.json();
  if(!response.ok)throw Error(data||t(exitPanel&&response.status===503?'connection.closing':'connection.workflow_changed'));
  return data;
}
const hasHostTools=()=>onDesktop()||(!ui.preview&&!ui.monitor&&ui.snapshot.tools_api===true);
const canUseTools=()=>onDesktop()||(hasHostTools()&&ui.authorized);
async function toolCall(path,method='GET',body={}){
  if(onDesktop())return localCall(path,method,body);
  if(!hasHostTools())throw Error(t('connection.no_workflow_host_connected'));
  let url='/api/tools/'+path;
  if(method==='GET'&&body&&Object.keys(body).length){
    const qs=new URLSearchParams();
    for(const [k,v] of Object.entries(body))if(v!=null&&v!=='')qs.set(k,String(v));
    const s=qs.toString();
    if(s)url+='?'+s;
  }
  const headers={};
  let payload;
  if(method==='POST'){
    headers['X-ECM-Action']='1';
    headers['Content-Type']='application/json';
    payload=JSON.stringify({...body,epoch:ui.profile});
  }
  const response=await fetch(url,{method,headers,body:payload,mode:'same-origin',redirect:'error',cache:'no-store',
    credentials:'same-origin',signal:AbortSignal.timeout(30000)});
  if(response.status===401){
    ui.authorized=false;draw();
    throw Error(t('connection.authorize_control_first'));
  }
  if(response.status===204)return null;
  const data=await response.json().catch(()=>null);
  if(!response.ok)throw Error((typeof data==='string'&&data)||t('connection.request_failed_http')+response.status+')');
  return data;
}
async function request(path,method='GET',token=''){
  if(native)return localRequest(path,method);
  const headers={};
  if(method==='POST')headers['X-ECM-Action']='1';
  if(token)headers.Authorization='Bearer '+token;
  return fetch(path,{method,headers,mode:'same-origin',redirect:'error',cache:'no-store',
    credentials:'same-origin',signal:AbortSignal.timeout(5000)});
}
async function json(path){
  const response=await request(path);
  if(!response.ok)throw Error('HTTP '+response.status);
  return response.json();
}
function validate(data){
  if(!Array.isArray(data?.workers)||data.workers.length>64)throw Error(t('error.invalid_snapshot'));
  const ids=new Set();
  for(const w of data.workers){
    if(!Number.isInteger(w.id)||w.id<1||w.id>64||ids.has(w.id))throw Error(t('error.invalid_worker_id'));
    ids.add(w.id);
    w.details=w.details&&typeof w.details==='object'?w.details:{};
    const {type,iteration,iterations}=w.details;
    const validItem=v=>v&&typeof v==='object'&&!Array.isArray(v)&&(v.type==null||typeof v.type==='string');
    if(type!=null&&typeof type!=='string'||iteration!=null&&!validItem(iteration)||
       iterations!=null&&(!Array.isArray(iterations)||!iterations.every(validItem)))
      throw Error(t('error.invalid_worker_iteration_fields'));
    if(w.task!=null&&typeof w.task!=='string'||w.batches!=null&&(!Array.isArray(w.batches)||
       w.batches.some(item=>!item||typeof item!=='object')))throw Error(t('error.invalid_worker_payload'));
    w.batches=Array.isArray(w.batches)?w.batches:[];
    // Stage2 snapshots may contain individual curves or a group with parts.
    // Never show the group's mean as the lead curve's own progress.
    if(w.stage==='stage2')w.batches=w.batches.flatMap(batch=>{
      if(!Array.isArray(batch.parts)||!batch.parts.length)return [batch];
      return batch.parts.slice(0,1024).filter(validItem).map(part=>{
        const details={...part.details};
        if(!present(details.current))details.current=part.curves;
        if(!finite(details.phase_eta_s)&&finite(part.eta_s))details.phase_eta_s=part.eta_s;
        return {label:part.label,details,phases:part.phases,fraction:part.fraction};
      });
    });
    w.lanes=Array.isArray(w.lanes)?w.lanes:[];
    w.history=Array.isArray(w.history)?w.history.slice(-maxSamples).map(v=>finite(v)&&v>0?v:null):[];
    w.state_mark=['active','error','pending','idle'].includes(w.state_mark)?w.state_mark:'idle';
    w.fraction=finite(w.fraction)&&w.progress_known!==false?clamp(w.fraction,0,1):null;
    w.rate_unit=w.details.pm1_stage2?'s/section':w.rate_unit==='iter/s'?'iter/s':'s/curve';
    w.can_start=w.can_start===true;
    w.can_stop=w.can_stop===true;
  }
  return data;
}
// Refresh the instruments independently of the worker heartbeat. A transient
// missing device gets a gap, never a synthetic "last good" measurement.
const sensorAgeLimit=()=>Math.max(4200,(sensorRate()+2)*1000);
function receiveDevices(result){
  if(!result||!Array.isArray(result.devices)||!finite(result.sample_ms)||result.waiting){
    ui.noSensors=!result?.waiting||!!ui.lastMetric;
    return;
  }
  const stamp=result.sample_ms;
  if(stamp===ui.lastMetric){
    if(performance.now()-ui.metricReceived>sensorAgeLimit())ui.noSensors=true;
    return;
  }
  const previous=ui.lastMetric;
  if(stamp<previous){ui.history.clear();ui.devices=[]}
  ui.lastMetric=stamp;
  ui.metricReceived=performance.now();
  const incoming=new Map();
  for(const d of result.devices){
    if(!d||!kinds.includes(d.kind)||typeof d.id!=='string'||incoming.has(d.id))continue;
    if(d.kind==='cpu'?d.id!=='cpu':d.kind==='memory'?d.id!=='ram':
      !d.id.startsWith(d.kind)||!/^\d{1,4}$/.test(d.id.slice(3)))continue;
    if(d.kind==='gpu')d.index=Number(d.id.slice(3));
    incoming.set(d.id,d);
  }
  ui.noSensors=incoming.size===0;
  const next=[];
  for(const old of ui.devices){
    let current=incoming.get(old.id);
    if(current){
      incoming.delete(old.id);
      if(current.name&&old.name&&current.name!==old.name)ui.history.delete(old.id);
    }else{
      const since=old.missingSince??stamp;
      if(stamp-since>=maxSamples*1000){ui.history.delete(old.id);continue}
      current={id:old.id,kind:old.kind,name:old.name,index:old.index,missingSince:since};
    }
    // Keep hardware identity and capacity across gaps, never live counters.
    if(current.name===old.name||!current.name){
      for(const key of ['name','total_mib','cores','threads','nominal_mhz','columns','l1_kib','l2_kib','l3_kib'])
        if(current[key]==null&&old[key]!=null)current[key]=old[key];
    }
    next.push(current);
  }
  ui.devices=next.concat([...incoming.values()]);
  for(const d of ui.devices){
    if(d.kind!=='memory'&&finite(d.used_mib)&&d.total_mib>0)d.memory_pct=100*d.used_mib/d.total_mib;
    if(d.kind==='memory'&&finite(d.commit_mib)&&d.commit_limit_mib>0)d.commit_pct=100*d.commit_mib/d.commit_limit_mib;
    const history=ui.history.get(d.id)||[];
    const sample={at:stamp};
    if(d.kind==='cpu'&&d.logical_load)sample.logical=d.logical_load;
    for(const k of ['load','memory_pct','memory_busy','clock_mhz','memory_clock_mhz','power_w','temp_c','used_mib','commit_pct','commit_mib','cache_mib']){
      if(finite(d[k]))sample[k]=d[k];
    }
    if(history.length&&stamp-previous>2500)history.push({at:previous+1000});
    history.push(sample);
    while(history.length>maxSamples||stamp-history[0].at>maxSamples*1000)history.shift();
    ui.history.set(d.id,history);
  }
  if(!deviceBy(ui.device))ui.device='all';
  if(ui.logical&&(!deviceBy('cpu')||!hasMetric(deviceBy('cpu'),'logical')))ui.logical=null;
}
function receive(data,performanceData){
  validate(data);
  const profile=ui.preview?'review':ui.monitor?'host':String(data.epoch||'legacy');
  const changed=profile!==ui.profile;
  // Saving the same TOML while idle can renew the snapshot epoch. Keep a
  // detached monitor on its page, but never carry a selection into another file.
  const retained=changed&&ui.ready&&onDesktop()&&popout&&!editor.saving&&
    data.local?.path&&data.local.path===ui.snapshot.local?.path?viewSpec('current'):null;
  if(changed){
    clearTimeout(hitTimer);hitWorker=null;
    ui.profile=profile;ui.controlNote=null;
    ui.selection=null;ui.expanded.clear();ui.expandedLanes.clear();ui.drawer=false;ui.watchBoard=false;ui.returnTo=null;
    ui.history.clear();ui.devices=[];ui.lastMetric=null;ui.lastRevision=null;ui.authorized=false;ui.metricSequence=0;
    sensorVisible=null;previewSensors.length=0;
    ui.noSensors=false;ui.device='all';ui.clocks=false;ui.logical=null;ui.logMax=false;ui.savedWorker=null;ui.logScope=false;
    ui.logQuery='';ui.logFilter='all';clearCursor();
    if(ui.ready){
      closeBar();closePopup();
      ui.view='overview';clearWorkerFilter();closeWorkerMenu();
      toast(t('connection.selection_cleared'));
    }
    resetMessages();
    resetWorkspace();
    if(ui.zone==='archive'||ui.zone==='workflow'||ui.zone==='primenet')ui.zone='workers';
    if(ui.preview){
      if(data.workers.length>=2&&innerWidth>=880&&innerHeight>600)ui.expanded.add(2);
      if(innerHeight>=1250&&innerWidth>=1850&&data.workers.length===16){
        ui.expanded.add(1);ui.expanded.add(5);
      }
      review.history().forEach(receiveDevices);
    }
  }
  if(data.revision==null||data.revision!==ui.lastRevision){
    ui.lastRevision=data.revision;
    ui.revisedAt=performance.now();
    ui.lastSeen=finite(data.sample_ms)?data.sample_ms:Date.now();
  }
  const stale=performance.now()-ui.revisedAt>4500&&!ui.paused;
  observe(data,changed,stale);
  const synced=!changed && data.external_revision!=null &&
    data.external_revision!==(ui.snapshot.external_revision??0);
  ui.snapshot=data;ui.stale=stale;ui.offline=false;
  if(synced){
    if(!editor.changes.size){
      editor.scopes.clear();
      editor.externalRevision=data.external_revision;
      if(ui.zone==='workflow'){loadScope(0);if(editor.scope)loadScope(editor.scope)}
    }
    toast(t('workflow.external_synced'));
  }
  const note=ui.controlNote;
  if(note?.phase==='queued'&&(!data.revision||data.revision!==note.revision))ui.controlNote=null;
  if(onDesktop()){
    ui.authorized=true;
    const local=data.local;
    receiveClockFailures(local);
    if(local?.elevation_error&&!elevationShown){
      elevationShown=true;
      const text=t('gpu.elevation_failed')+' (Win32 '+local.elevation_error+')';
      record('state',null,text);
      toast(text);
    }
    if(local?.notice&&local.notice_id!==localNotice){
      localNotice=local.notice_id;toast(local.notice);
    }
  }
  const ids=new Set(workers().map(w=>w.id));
  for(const open of [ui.expanded,ui.expandedLanes])for(const wid of open)if(!ids.has(wid))open.delete(wid);
  if(!ids.has(ui.selection)){
    ui.selection=workers()[0]?.id??null;
    ui.drawer=false;
    if(!ui.selection)ui.view='overview';
  }
  if(retained)restoreView(retained);
  if(performanceData!==undefined){
    if(!ui.preview||changed)receiveDevices(performanceData);
    else if(sensorRate()&&performanceData.sample_ms!==ui.lastMetric){
      previewSensors.push(performanceData);
      if(previewSensors.length>=sensorRate())flushPreviewSensors();
    }
  }
}
// A minimized desktop renews its subscription from the native UI thread. The
// browser subscribes independently, including a final read on visibility change.
let sensorTimer=0, sensorDue=false, sensorVisible=null;
const previewSensors=[];
function flushPreviewSensors(){
  for(const sample of previewSensors)receiveDevices(sample);
  previewSensors.length=0;
}
const sensorRate=()=>pageHidden()||sensorVisible===false?pref.background:pref.foreground;
function syncSensorPanel(visible){
  if(sensorVisible===visible)return;
  sensorVisible=visible;
  if(review)flushPreviewSensors();
  else requestSensors();
}
function sensorPeriod(){
  if(review||ui.paused||!ui.profile)return 0;
  if(pageHidden()&&native)return 0;
  return sensorRate();
}
function updateSensorPolicy(){
  native?.postMessage('window:refresh:'+pref.background);
  requestSensors();
}
function requestSensors(delay=0){
  clearTimeout(sensorTimer);
  if(!sensorPeriod())return;
  if(ui.sensing){sensorDue=true;return}
  if(delay)sensorTimer=setTimeout(pollSensors,delay);
  else pollSensors();
}
async function pollSensors(){
  if(ui.sensing||!sensorPeriod())return;
  const profile=ui.profile,start=performance.now(),keepHistory=pageHidden()||sensorPeriod()>=10;
  ui.sensing=true;
  try{
    const history=ui.snapshot.performance_history===true;
    const cursor=history?'?after='+ui.metricSequence+(keepHistory?'&background=1':''):'';
    const result=await json('/api/performance'+cursor).catch(()=>null);
    if(profile!==ui.profile||!sensorPeriod())return;
    if(history&&Array.isArray(result?.samples)){
      if(result.waiting)ui.noSensors=!!ui.lastMetric;
      else if(!Number.isSafeInteger(result.sequence)||result.sequence<0)ui.noSensors=true;
      else{
        if(result.sequence<ui.metricSequence){ui.history.clear();ui.lastMetric=null;ui.devices=[]}
        ui.metricSequence=result.sequence;
        if(!result.samples.length)ui.noSensors=!ui.lastMetric||performance.now()-ui.metricReceived>sensorAgeLimit();
        for(const sample of result.samples.slice(-maxSamples))receiveDevices(sample);
      }
    }else receiveDevices(result);
    if(ui.ready&&!pageHidden()&&sensorVisible){
      drawSensors();
      if(ui.clocks)refreshKit();
    }
  }finally{
    ui.sensing=false;
    const delay=sensorDue?0:Math.max(100,sensorPeriod()*1000-(performance.now()-start));
    sensorDue=false;
    requestSensors(delay);
  }
}
function setReview(count){
  review=createReview(count);
  ui.preview=true;ui.monitor=false;ui.profile='';ui.count=count;
  ui.paused=false;ui.zone='workers';
  receive(...review.read(false));
}
function schedule(delay=1000){
  clearTimeout(pollTimer);
  if(!pageHidden()&&!ui.paused)pollTimer=setTimeout(poll,delay);
}
async function poll(){
  if((pageHidden()&&ui.ready)||ui.paused)return;
  if(ui.streaming){pollDue=true;return}
  ui.streaming=true;
  let ok=false;
  const started=performance.now();
  try{
    const count=[1,16,32,64].includes(popout?.count)?popout.count:16;
    if(review)receive(...review.read());
    else if(location.protocol==='file:')setReview(count);
    else{
      const data=await json('/api/workers');
      ui.browserAvailable=data.browser_available===true;
      if(data.preview===true){
        if(ui.ready)location.reload();
        else setReview(count);
      }else{
        const old=ui.profile;
        ui.monitor=data.monitor===true;
        if(ui.monitor)ui.zone='devices';
        receive(data);
        const profile=ui.profile;
        if(!native&&old!==profile&&!ui.monitor)request('/api/session').then(response=>{
          if(profile===ui.profile&&!ui.busy&&!ui.authorized){
            if(response.ok)activateSession();
            draw();
          }
        }).catch(()=>{});
      }
    }
    ok=true;
  }catch{
    if(ui.ready&&!ui.offline)record('error',null,t('connection.offline_snapshot'));
    ui.offline=true;
    ui.noSensors=true;
    if(!ui.ready)put('startup',`<strong>ECM-ELF</strong>${t('connection.cannot_read_worker_snapshot')} ${button('refresh',t('connection.retry'),'refresh',t('connection.retry'))}`);
  }finally{
    ui.streaming=false;
    const delay=pollDue?0:ok?Math.max(100,1000-(performance.now()-started)):2500;
    pollDue=false;schedule(delay);
  }
  if(ok||ui.ready){
    const first=!ui.ready;
    ui.ready=true;
    if(first){setVisible('startup',false);setVisible('desktop',true);restoreView()}
    draw();
    if(first){native?.postMessage('ready');native?.postMessage('window:refresh:'+pref.background)}
    if(ui.zone==='archive')fetchArchive();
    if(ui.zone==='tools')refreshKit();
    if(ui.dialog==='console')readConsole();
  }
}
function canSend(action,target){
  if(exitPanel||!available()||!ui.snapshot.control||ui.monitor)return false;
  if(action==='watch')return target===(ui.snapshot.task_watch?'off':'on');
  if(action==='hit')return ui.preview;
  if(!['start','stop'].includes(action))return false;
  const allowed=w=>w['can_'+action]&&ui.controlNote?.target!==String(w.id)&&
    !['stopping','unknown','paused'].includes(lifecycle(w));
  return target==='all'?(action==='stop'?workers().length>0:workers().some(allowed)):
    workers().some(w=>String(w.id)===target&&allowed(w));
}
async function send(action,target){
  if(!canSend(action,target))return;
  if(review){
    receive(...review.command(action,target));draw();
    if(action!=='hit')toast(t('connection.demo_state_updated'));
    return;
  }
  const note=target!=='all'&&action!=='watch'?{target,phase:'sending'}:null;
  if(note)ui.controlNote=note;
  ui.busy=true;draw();
  const epoch=ui.profile;
  try{
    const response=await request('/api/'+action+'/'+target,'POST');
    if(epoch!==ui.profile)return;
    if(response.status===401){
      ui.authorized=false;
      openPopup('login');
      nextAction={action,target,epoch};
    }else if(response.status===202){
      ui.authorized=true;
      toast(onDesktop()?t('connection.applied_refreshing_status'):t('connection.command_queued_awaiting_update'));
      if(note){
        note.phase='queued';note.revision=ui.lastRevision;
        setTimeout(()=>{if(ui.controlNote===note){ui.controlNote=null;draw()}},4500);
      }
      schedule(180);
    }else toast((native&&await response.json())||t('connection.command_unavailable'));
  }catch{toast(t('connection.connection_lost'))}
  finally{
    if(note&&ui.controlNote===note&&note.phase==='sending')ui.controlNote=null;
    ui.busy=false;draw()
  }
}
function activateSession(){
  ui.authorized=true;
  if(ui.zone==='archive')fetchArchive(true);
  if(ui.zone==='primenet')loadPrimeNetState();
  if(ui.zone==='tools')enterKit();
  if(ui.clocks)kitRead('list');
}
async function login(event){
  event.preventDefault();
  if(ui.busy||ui.dialog!=='login'||review)return;
  const input=id('token'), submit=id('authorize');
  const pending=nextAction, form=event.currentTarget;
  ui.busy=true;submit.disabled=true;
  const value=input.value.trim();input.value='';
  let replay=false;
  try{
    const response=await request('/api/session','POST',value);
    if(form!==id('login')||ui.dialog!=='login')return;
    if(!response.ok){
      id('authError').textContent=response.status===429?t('connection.try_again_later'):t('connection.invalid_token');
      input.focus();return;
    }
    activateSession();
    replay=!!pending&&pending.epoch===ui.profile;
    closePopup();
  }catch{if(form===id('login')&&id('authError'))id('authError').textContent=t('connection.connection_failed')}
  finally{ui.busy=false;submit.disabled=false;draw()}
  if(replay)await send(pending.action,pending.target);
}
async function logout(){
  if(ui.busy||review)return;
  ui.busy=true;
  try{
    const response=await request('/api/logout','POST');
    if(response.ok){ui.authorized=false;resetArchive();archiveState.auth=true;resetKit();toast(t('connection.signed_out'))}
    else toast(t('connection.unable_to_sign_out'));
  }catch{toast(t('connection.connection_failed'))}
  finally{ui.busy=false;draw()}
}
