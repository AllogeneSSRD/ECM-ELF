// The journal is a bounded, per-tab event stream. The inbox persists only
// selected notifications, scoped to this origin and workflow epoch.
const noticeTypes=()=>({hit:t('notice.factor_found'),error:t('notice.restart_failed'),empty:t('message.queue_empty'),clock:t('gpu.clock_failed')});
const eventTypes=()=>({...noticeTypes(),error:t('notice.fault'),empty:t('notice.queue'),hit:t('notice.hit'),
  task:t('notice.task'),progress:t('notice.progress'),state:t('worker.state'),link:t('notice.link')});
let eventId=0, lastTasks=[], memoryOnly=false, lastAlert=0,lastClock='';
const emptyQueues=new Map();
function resetMessages(){
  ui.events=[];ui.logFrozen=null;lastTasks=[];lastAlert=0;
  readMail();
  eventId=Math.max(0,...ui.mail.map(n=>n.key));
}
function readMail(){
  const box=read('mail',{});
  ui.mail=box.profile===ui.profile&&Array.isArray(box.items)?box.items.filter(n=>n&&(n.kind==='clock'?n.wid===null:['hit','error','empty'].includes(n.kind)&&Number.isInteger(n.wid))&&Number.isInteger(n.key)).slice(0,80):[];
  emptyQueues.clear();
  if(box.profile===ui.profile&&Array.isArray(box.emptyQueues)){
    for(const row of box.emptyQueues.slice(0,64)){
      if(Array.isArray(row)&&row.length===4&&Number.isInteger(row[0])&&row[0]>=1&&row[0]<=64&&
          row.every(n=>n===null||Number.isSafeInteger(n)&&n>=0))
        emptyQueues.set(row[0],row.slice(1));
    }
  }
  if(box.profile===ui.profile&&typeof box.lastClock==='string')lastClock=box.lastClock;
  if(box.profile===ui.profile&&Number.isSafeInteger(box.lastAlert))lastAlert=box.lastAlert;
}
function saveMail(){
  memoryOnly=!save('mail',{profile:ui.profile,items:ui.mail,lastAlert,lastClock,
    emptyQueues:Array.from(emptyQueues,([id,counts])=>[id,...counts])});
}
window.addEventListener('storage',event=>{
  if(event.key!=='ecm.v3.mail'||!ui.ready||read('mail',{}).profile!==ui.profile)return;
  readMail();
  eventId=Math.max(eventId,...ui.mail.map(n=>n.key));
  drawCommand();
  if(ui.dialog==='inbox')fillInbox();
});
const unread=()=>ui.mail.filter(n=>!n.read).length;
let hitWorker=null,hitTimer=0;
function markHit(wid){
  if(!ui.ready||!pref.hit||pageHidden())return;
  hitWorker=wid;
  clearTimeout(hitTimer);
  hitTimer=setTimeout(()=>{hitWorker=null;draw()},4200);
}
function hitBadge(){
  if(!hitWorker)return '';
  if(pref.appearance==='native'||motionMode()==='duty'||stillFrame()){
    return `<div data-key="hit-text-${hitWorker}" class="hit-badge hit-text"><b>W${pad(hitWorker)} · ${t('notice.factor_found')}</b></div>`;
  }
  const star=pref.theme==='stellar';
  return `<div data-key="hit-${hitWorker}" class="hit-badge" aria-hidden="true">
    <svg viewBox="-50 -50 100 100">
      <circle r="34" fill="none" stroke="currentColor" stroke-dasharray="1 5"/>
      <circle class="wave" r="26" fill="none" stroke="currentColor"/>
      ${star?`<path d="${fourPoint}" transform="scale(2.1)" fill="currentColor"/>`:
        '<path d="M-20 -11L0 -23L20 -11V11L0 23L-20 11Z" stroke="currentColor" stroke-width="3" fill="none"/><path d="M0 -12L12 7H-12Z" fill="currentColor"/>'}
    </svg>
    <div><small>W${pad(hitWorker)}　 /　 ${t('notice.hit_label')}</small><strong>${t('caption.factor_found')}</strong></div>
  </div>`;
}
function record(kind,w,text,notify=false,stamp='',reportedAt=0){
  const item={key:++eventId,wid:w?.id??null,kind,text,time:stamp||timeOf(Date.now()),read:false};
  ui.events.unshift(item);
  if(ui.events.length>400)ui.events.length=400;
  if(notify&&pref[kind]){
    ui.mail.unshift({...item,day:new Date(reportedAt||Date.now()).toLocaleDateString()});
    if(ui.mail.length>80)ui.mail.length=80;
    if(reportedAt)return;
    if(kind==='hit')markHit(w.id);
    saveMail();
    if(ui.dialog==='inbox')fillInbox();
    if(ui.ready)toast(w?workerNo(w)+'　'+text:text);
  }
}
function receiveClockFailures(local){
  const events=local?.clock_failures;
  if(!Array.isArray(events))return;
  const start=events.findIndex(e=>e.id===lastClock)+1;
  for(const event of events.slice(start)){
    lastClock=event.id;
    record('clock',null,clockFailureText(event,local.elevated),true);
  }
  if(start<events.length&&!pref.clock)saveMail();
}
function receiveAlerts(data,changed){
  const before=lastAlert;
  const titles=noticeTypes();
  let accepted=0;
  for(const event of data.alerts.slice(-96)){
    if(!event||!Number.isSafeInteger(event.id)||event.id<=lastAlert||!Number.isSafeInteger(event.worker)||
       event.worker<1||event.worker>64||event.kind==='clock'||!Object.hasOwn(titles,event.kind)||!Number.isSafeInteger(event.time_ms)||
       event.time_ms<1||event.time_ms>8640000000000000)continue;
    if(lastAlert&&event.id>lastAlert+1)record('link',null,t('notice.earlier_notifications_expired'));
    lastAlert=event.id;
    const suffix=event.kind==='hit'&&Number.isSafeInteger(event.count)&&event.count>0?'　+'+event.count:'';
    const reason=event.kind==='error'&&data.local?.alert_errors?.[event.id];
    const text=reason||titles[event.kind]+suffix;
    record(event.kind,{id:event.worker},text,true,timeOf(event.time_ms),event.time_ms);
    if(!changed&&event.kind==='hit'&&data.sample_ms-event.time_ms<3500)markHit(event.worker);
    if(pref[event.kind])accepted++;
  }
  if(before===lastAlert)return;
  saveMail();
  if(ui.dialog==='inbox')fillInbox();
  if(ui.ready&&accepted)toast(accepted===1?'W'+pad(ui.mail[0].wid)+'　'+(ui.mail[0].kind==='error'?titles.error:ui.mail[0].text):
    t('notice.count_new_notifications').replace('{count}',accepted));
}
// Only snapshots without a replay stream need local queue detection. A watch
// probe can enter starting/running and return empty without claiming any work.
function newEmptyQueue(w,prev,watching){
  const last=emptyQueues.get(w.id);
  // Some older hosts include a zero-work Stage2 summary in the line count.
  // Only a sampled progress line can distinguish real work from that probe.
  const sampled=Number.isFinite(w.sample_age_ms)&&w.sample_age_ms>=0;
  const advanced=sampled&&Number.isSafeInteger(w.progress_lines)&&last?.[1]!=null&&w.progress_lines>last[1];
  if(w.state_code!=='empty'||w.state_mark==='error'){
    if(!watching||advanced)emptyQueues.delete(w.id);
    return false;
  }
  // A missing counter is not a reset. A reported zero is a new baseline,
  // so the next real increment still counts after a Worker restart.
  const counts=[w.done,w.progress_lines,w.hits].map((n,i)=>
    Number.isSafeInteger(n)&&n>=0?n:last?.[i]??null);
  emptyQueues.set(w.id,counts);
  if(!last)return !!prev||!ui.mail.some(n=>n.wid===w.id&&n.kind==='empty');
  return advanced||[0,2].some(i=>last[i]!==null&&counts[i]>last[i]);
}
function observe(data,changed,stale){
  const replay=Array.isArray(data.alerts);
  if(!changed&&ui.offline)record('link',null,t('notice.connection_restored'));
  if(!changed&&ui.stale!==stale)record('link',null,stale?t('notice.snapshot_stalled'):t('notice.snapshot_resumed'));
  if(Array.isArray(data.events)){
    const fresh=data.events.slice(-32).filter(event=>event&&Number.isInteger(event.worker));
    const keys=fresh.map(e=>JSON.stringify([e.time,e.worker,e.completed,e.number]));
    let common=Math.min(keys.length,lastTasks.length);
    while(common&&!keys.slice(0,common).every((k,i)=>k===lastTasks[lastTasks.length-common+i]))common--;
    for(const e of fresh.slice(common)){
      const w=data.workers.find(w=>w.id===e.worker);
      const stamp=String(e.time??'').match(/\d\d:\d\d:\d\d/)?.[0];
      if(w)record('task',w,[e.number,e.completed?t('notice.completed')+' × '+e.completed:t('logs.task_start')].filter(Boolean).join('　'),false,stamp);
    }
    lastTasks=keys;
  }
  const old=new Map(changed?[]:workers().map(w=>[w.id,w]));
  for(const w of data.workers){
    const prev=old.get(w.id);
    old.delete(w.id);
    const stateChanged=prev?.state_code!==w.state_code||prev?.state_mark!==w.state_mark;
    const caption=w.details.number||w.name||workerNo(w);
    if(!replay&&prev&&w.hits>prev.hits)record('hit',w,caption+'　'+t('notice.factor_found')+'　+'+(w.hits-prev.hits),true);
    const emptied=!replay&&newEmptyQueue(w,prev,data.task_watch);
    if(stateChanged||!prev||prev.breaker!==w.breaker||emptied){
      const isError=w.state_mark==='error', empty=w.state_code==='empty';
      const kind=isError?'error':empty?'empty':'state';
      const notify=emptied||isError&&(!!prev||!ui.mail.some(n=>n.wid===w.id&&n.kind===kind));
      if((!replay||kind==='state')&&(prev||!running(w)||!data.events?.length))
        record(kind,w,caption+'　'+(noticeTypes()[kind]||stateName(w))+
          (data.local?.worker_errors?.[w.id]?'\n'+data.local.worker_errors[w.id]:''),notify);
    }else if(prev.done!==w.done)record('task',w,caption+'　'+t('notice.completed_label')+' '+w.done);
    else if(prev.progress!==w.progress&&running(w))record('progress',w,caption+'　'+w.progress+'　 ETA '+(w.eta||dash));
  }
  for(const w of old.values()){
    emptyQueues.delete(w.id);
    record('state',w,t('notice.removed'));
  }
  if(replay)receiveAlerts(data,changed);
}
function journalRows(scope=false,limit=120,detail=false){
  const text=detail?'':ui.logQuery.trim().toLowerCase();
  const source=detail?ui.events:ui.logFrozen||ui.events;
  const lines=source.filter(n=>(!scope||n.wid===ui.selection)&&
    (detail||ui.logFilter==='all'||ui.logFilter===n.kind||ui.logFilter==='alerts'&&['hit','error','empty','clock'].includes(n.kind))&&
    (!text||[n.text,n.wid?'W'+pad(n.wid):'',n.time].join(' ').toLowerCase().includes(text))).slice(0,limit);
  return lines;
}
function logLines(scope=false,limit=120,detail=false){
  const lines=journalRows(scope,limit,detail);
  const types=eventTypes();
  return lines.map(n=>`<button data-key="e${n.key}" class="log-line ${n.kind==='empty'?'empty-event':n.kind}" ${n.wid?'data-action="event:'+n.wid+'"':'disabled'}>
    <time>${esc(n.time)}</time><b>${n.wid?'W'+pad(n.wid):'SYS'}</b><span>${types[n.kind]}</span><em title="${esc(n.text)}">${esc(n.text)}</em></button>`).join('')
    ||empty(t('notice.no_matching_events'));
}
function journal(){
  const w=selected();
  const held=!!ui.logFrozen;
  const follow=held?t('notice.follow_latest_events'):t('notice.hold_event_list');
  const latest=ui.logFrozen?.[0]?.key||0;
  const backlog=held?ui.events.filter(n=>n.key>latest).length:0;
  return resizeHandle('dockHeight')+`<div class="journal-log">
    <div class="subbar"><strong>${icon('events')}${t('notice.events')}</strong>
      ${group('logScope',[[0,t('all')],[1,w?workerNo(w):'—']],+ui.logScope)}
      <select aria-label="${t('notice.event_type')}" id="logKind">${Object.entries({all:t('notice.all_events'),task:t('notice.tasks'),progress:t('notice.progress'),alerts:t('notice.alerts'),state:t('worker.state'),link:t('notice.connection')}).map(([k,v])=>`<option value="${k}" ${ui.logFilter===k?'selected':''}>${v}</option>`).join('')}</select>
      <div class="spacer"></div>${search('logQuery',ui.logQuery,t('notice.filter'))}
      ${ui.logMax?button('logs:journal:copy',t('notice.copy_events'),'copy')+button('logs:journal:export',t('notice.export_events'),'down'):''}
      ${button('logHold',follow,held?'play':'pause',backlog?`<small>+${backlog>99?'99':backlog}</small>`:'','log-hold',held)}
      ${button('logMax',ui.logMax?t('notice.restore'):t('notice.maximize'),ui.logMax?'restore':'full')}
      ${button('journal',t('notice.close_log'),'close')}</div>
    <div class="log-scroll">${logLines(ui.logScope,ui.logMax?400:80)}</div></div>
    ${w&&!ui.logMax&&!showFocus()?`<div class="journal-plot"><div class="subbar">
      ${button('inspect:'+w.id,workerNo(w),'',workerNo(w),'id-button')}<b>${show(w.details.number)}</b>
      <span>${esc(w.rate_unit)}</span><div class="spacer"></div>${scaleButton()}</div>${workerPlot(w,'journal',true)}</div>`:''}`;
}
// Freeze only the rows being read. Worker controls, samples and new alerts stay live.
function toggleLogHold(){
  ui.logFrozen=ui.logFrozen?null:ui.events.slice();
  const list=$('.journal-log .log-scroll');
  if(!ui.logFrozen&&list)list.scrollTop=0;
  draw();
}
id('journal').addEventListener('scroll',event=>{
  if(!ui.logFrozen&&event.target.classList.contains('log-scroll')&&event.target.scrollTop>4)toggleLogHold();
},true);
function fillInbox(absentId){
  const titles=noticeTypes();
  const settings=Object.entries(titles).map(([kind,title])=>button('notify:'+kind,title,pref[kind]?'check':'',title,'tag',pref[kind])).join('');
  const entries=ui.mail.map(n=>`<button data-key="m${n.key}" class="mail-item ${n.read?'seen':''}" data-action="notice:${n.key}">
    ${icon(n.kind==='hit'?'star':['error','clock'].includes(n.kind)?'alarm':'queue')}
    <span><strong>${n.wid?'W'+pad(n.wid):'SYS'}　${titles[n.kind]}</strong><small>${esc(n.text)}</small></span>
    <time>${esc(n.day)}<br>${esc(n.time)}</time></button>`).join('');
  put('inboxContent',`<p>${t('notice.receive_notifications')}</p><div class="options">${settings}</div>
    <div class="mail-summary">${memoryOnly?t('notice.session_only'):t('notice.stored_locally')} / ${ui.mail.length}
    <div class="spacer"></div>${button('readAll',t('notice.mark_all_as_read'),'check',t('notice.mark_all_read'),'',null,!unread())}</div>
    ${absentId?`<p role="status" class="warn">W${pad(absentId)}　${t('notice.no_longer_listed')}</p>`:''}
    <div class="mail-entries">${entries||empty(t('notice.inbox_is_empty'))}</div>`);
}
