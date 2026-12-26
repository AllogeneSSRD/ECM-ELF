// Transport is the only difference between local review, WebView2 and browser.
let review=null, pollTimer=0, pollDue=false, nextAction=null;
const maxSamples=180;
const kinds=['cpu','memory','gpu','npu'];
// The embedded view has no HTTP origin on the network. The host accepts only
// messages from the document served out of its own embedded resources.
let bridgeID=0,localNotice=0,exitPanel=null;
function showExitProgress(rows){
  if(!exitPanel){
    clearTimeout(pollTimer);
    exitPanel=document.createElement('dialog');
    exitPanel.id='exitProgress';
    exitPanel.setAttribute('aria-labelledby','exitHeading');
    exitPanel.innerHTML=`<div class="popup-top"><h2 id="exitHeading">${t('connection.stopping_workers_safely')}</h2></div>
      <div class="exit-content">
        <p>${t('connection.exit_countdown')}</p>
        <div class="exit-workers"></div>
        <details><summary>${t('connection.cannot_wait')}</summary>
          <p>${t('connection.force_exit_warning')}</p>
          <button type="button">${t('connection.force_stop_and_exit_anyway')}</button>
        </details>
      </div>`;
    exitPanel.oncancel=e=>e.preventDefault();
    exitPanel.onkeydown=e=>e.stopPropagation();
    exitPanel.onclick=e=>e.stopPropagation();
    exitPanel.querySelector('button').onclick=e=>{
      if(!e.isTrusted)return;
      e.currentTarget.disabled=true;native.postMessage('confirm-force-exit');
    };
    document.body.append(exitPanel);
    exitPanel.showModal();
    for(const reply of replies.values()){
      clearTimeout(reply.timer);
      reply.resolve({status:503,ok:false,json:async()=>null});
    }
    replies.clear();
  }
  put(exitPanel.querySelector('.exit-workers'),rows.map(r=>`<div data-key="exit-${r.id}">
    <b>${t('common.worker')} ${r.id}</b><span>${r.stage===2?t('connection.waiting_for_stage_two'):t('connection.waiting_for_stage_one')}</span>
    <strong>${r.seconds} s</strong></div>`).join(''));
}
const replies=new Map();
native?.addEventListener('message',({data})=>{
  if(Array.isArray(data?.closingWorkers)){showExitProgress(data.closingWorkers);return}
  const pending=replies.get(data?.id);
  if(!pending)return;
  replies.delete(data.id);clearTimeout(pending.timer);
  pending.resolve({status:data.status,ok:data.status>=200&&data.status<300,json:async()=>data.data});
});
function localRequest(path,method='GET',body={}){
  return new Promise((resolve,reject)=>{
    if(exitPanel){reject(Error(t('connection.closing')));return}
    if(!native){reject(Error(t('error.desktop_only')));return}
    const id=++bridgeID;
    const message=JSON.stringify({id,path,method,body:{...body,epoch:ui.profile}});
    if(message.length>4194304){reject(Error(t('connection.payload_exceeds_4_mib_limit')));return}
    const timeout=['/local/open','/local/pick','/local/group-order/pick'].includes(path)?600000:
      ['/local/generator/preview','/local/probability/calculate'].includes(path)?30000:10000;
    const timer=setTimeout(()=>{replies.delete(id);reject(Error(t('connection.desktop_not_responding')))},timeout);
    replies.set(id,{resolve,timer});
    native.postMessage(message);
  });
}
async function localCall(path,method='GET',body={}){
  const response=await localRequest('/local/'+path,method,body);
  const data=await response.json();
  if(!response.ok)throw Error(data||t('connection.workflow_changed'));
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
    w.lanes=Array.isArray(w.lanes)?w.lanes:[];
    w.history=Array.isArray(w.history)?w.history.slice(-maxSamples).map(v=>finite(v)&&v>0?v:null):[];
    w.state_mark=['active','error','pending','idle'].includes(w.state_mark)?w.state_mark:'idle';
    w.fraction=finite(w.fraction)&&w.progress_known!==false?clamp(w.fraction,0,1):null;
    w.rate_unit=w.rate_unit==='iter/s'?'iter/s':'s/curve';
    w.can_start=w.can_start===true;
    w.can_stop=w.can_stop===true;
  }
  return data;
}
function receiveDevices(result){
  if(!result||!Array.isArray(result.devices)){
    ui.noSensors=true;
    return;
  }
  if(result.waiting){ui.noSensors=!!ui.lastMetric;return}
  if(!finite(result.sample_ms)){ui.noSensors=true;return}
  const stamp=result.sample_ms;
  if(stamp===ui.lastMetric){
    if(performance.now()-ui.metricReceived>4200)ui.noSensors=true;
    return;
  }
  const previous=ui.lastMetric;
  if(stamp<previous)ui.history.clear();
  ui.lastMetric=stamp;
  ui.metricReceived=performance.now();
  ui.noSensors=false;
  const ids=new Set();
  ui.devices=result.devices.filter(d=>{
    if(!d||!kinds.includes(d.kind)||typeof d.id!=='string'||ids.has(d.id))return false;
    if(d.kind==='cpu'?d.id!=='cpu':d.kind==='memory'?d.id!=='ram':
      !d.id.startsWith(d.kind)||!/^\d{1,4}$/.test(d.id.slice(3)))return false;
    if(d.kind==='gpu')d.index=Number(d.id.slice(3));
    ids.add(d.id);
    return true;
  });
  for(const d of ui.devices){
    if(d.kind!=='memory'&&finite(d.used_mib)&&d.total_mib>0)d.memory_pct=100*d.used_mib/d.total_mib;
    if(d.kind==='memory'&&finite(d.commit_mib)&&d.commit_limit_mib>0)d.commit_pct=100*d.commit_mib/d.commit_limit_mib;
    const history=ui.history.get(d.id)||[];
    const sample={at:stamp};
    if(d.kind==='cpu'&&d.logical_load)sample.logical=d.logical_load;
    for(const k of ['load','memory_pct','memory_busy','clock_mhz','memory_clock_mhz','power_w','temp_c','used_mib','commit_pct','commit_mib','cache_mib']){
      if(finite(d[k]))sample[k]=d[k];
    }
    if(previous&&stamp-previous>2500)history.push({at:previous+1000});
    history.push(sample);
    while(history.length>maxSamples||stamp-history[0].at>maxSamples*1000)history.shift();
    ui.history.set(d.id,history);
  }
  for(const k of ui.history.keys())if(!ids.has(k))ui.history.delete(k);
  if(!ids.has(ui.device))ui.device='all';
  if(ui.logical&&(!deviceBy('cpu')||!hasMetric(deviceBy('cpu'),'logical')))ui.logical=null;
}
function receive(data,performanceData){
  validate(data);
  const profile=ui.preview?'review':ui.monitor?'host':String(data.epoch||'legacy');
  const changed=profile!==ui.profile;
  if(changed){
    clearTimeout(hitTimer);hitWorker=null;
    ui.profile=profile;ui.controlNote=null;
    ui.selection=null;ui.expanded.clear();ui.expandedLanes.clear();ui.drawer=false;ui.returnTo=null;
    ui.history.clear();ui.devices=[];ui.lastMetric=null;ui.lastRevision=null;ui.authorized=false;ui.metricSequence=0;
    ui.noSensors=false;ui.device='all';ui.logical=null;ui.logMax=false;ui.savedWorker=null;ui.logScope=false;
    ui.logQuery='';ui.logFilter='all';clearCursor();
    if(ui.ready){
      closePopup();
      ui.view='overview';clearWorkerFilter();closeWorkerMenu();
      toast(t('connection.selection_cleared'));
    }
    resetMessages();
    resetWorkspace();
    if(ui.zone==='archive'||ui.zone==='workflow')ui.zone='workers';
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
  ui.snapshot=data;ui.stale=stale;ui.offline=false;
  const note=ui.controlNote;
  if(note?.phase==='queued'&&(!data.revision||data.revision!==note.revision))ui.controlNote=null;
  if(onDesktop()){
    ui.authorized=true;
    const local=data.local;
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
  if(performanceData!==undefined)receiveDevices(performanceData);
}
// Slow sensors cannot delay the worker heartbeat or hold up control feedback.
async function pollSensors(){
  if(ui.sensing||review||document.hidden)return;
  const profile=ui.profile;
  ui.sensing=true;
  try{
    const cursor=ui.snapshot.performance_history===true?'?after='+ui.metricSequence:'';
    const result=await json('/api/performance'+cursor).catch(()=>null);
    if(profile!==ui.profile||document.hidden||ui.offline)return;
    if(cursor&&Array.isArray(result?.samples)){
      if(result.waiting)ui.noSensors=!!ui.lastMetric;
      else if(!Number.isSafeInteger(result.sequence)||result.sequence<0)ui.noSensors=true;
      else{
        if(result.sequence<ui.metricSequence){ui.history.clear();ui.lastMetric=null}
        ui.metricSequence=result.sequence;
        if(!result.samples.length)ui.noSensors=!ui.lastMetric||performance.now()-ui.metricReceived>4200;
        for(const sample of result.samples.slice(-maxSamples))receiveDevices(sample);
      }
    }else receiveDevices(result);
    if(ui.ready)drawSensors();
  }finally{ui.sensing=false}
}
function setReview(count){
  review=createReview(count);
  ui.preview=true;ui.monitor=false;ui.profile='';ui.count=count;
  ui.paused=false;ui.zone='workers';
  receive(...review.read(false));
}
function schedule(delay=1000){
  clearTimeout(pollTimer);
  if(!exitPanel&&!document.hidden&&!ui.paused)pollTimer=setTimeout(poll,delay);
}
async function poll(){
  if(exitPanel||(document.hidden&&ui.ready)||ui.paused)return;
  if(ui.streaming){pollDue=true;return}
  ui.streaming=true;
  let ok=false;
  const started=performance.now();
  try{
    if(review)receive(...review.read());
    else if(location.protocol==='file:')setReview(16);
    else{
      const data=await json('/api/workers');
      if(data.preview===true){
        if(ui.ready)location.reload();
        else setReview(16);
      }else{
        const old=ui.profile;
        ui.monitor=data.monitor===true;
        if(ui.monitor)ui.zone='devices';
        receive(data);
        const profile=ui.profile;
        pollSensors();
        if(!native&&old!==profile&&!ui.monitor)request('/api/session').then(response=>{
          if(profile===ui.profile&&!ui.busy&&!ui.authorized){ui.authorized=response.ok;drawCommand()}
        }).catch(()=>{});
      }
    }
    ok=true;
  }catch{
    if(exitPanel)return;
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
    if(first){setVisible('startup',false);setVisible('desktop',true)}
    draw();
    if(first)native?.postMessage('ready');
    if(ui.zone==='archive')fetchArchive();
    if(ui.zone==='tools')refreshKit();
    if(ui.dialog==='console')readConsole();
  }
}
function canSend(action,target){
  if(!available()||!ui.snapshot.control||ui.monitor)return false;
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
    ui.authorized=true;
    if(ui.zone==='archive')fetchArchive(true);
    if(ui.zone==='tools')enterKit();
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
