// Local file operations stay behind the WebView2 bridge. Browser exports use
// only the already visible rows and never request a file on the host.
function fileDialog(kind){
  const importing=kind==='import',copy=kind==='duplicate';
  const title=importing?t('archive.import_results'):copy?t('workflow.save_workflow_as'):t('workflow.new_workflow');
  const note=importing?t('task.import_hint'):
    copy?t('task.duplicate_hint'):
    t('task.new_workflow_hint');
  modal('file',title,`<form id="fileForm" class="file-form">
    <p>${note}</p><label for="nativePath">${importing?'JSONL / JSON / TXT':'TOML'}　·　${t('task.absolute_path')}</label>
    <div class="path-input"><input id="nativePath" required spellcheck="false" autocomplete="off" placeholder="${importing?'D:\\work\\results.jsonl':'D:\\work\\ecm.toml'}">
    ${button('files:pick',t('go.browse'),'open',t('go.browse'))}</div>
    <small>${importing?t('task.originals_unchanged'):t('task.save_new_hint')}</small>
    <div class="work-error" role="alert"></div>
    <div class="confirm-actions">${button('closePopup',t('pn.cancel'),'',t('pn.cancel'))}
      <button class="ink-button" id="fileCommit" type="submit">${title}</button></div></form>`);
  const form=id('fileForm'),path=id('nativePath');
  path.focus();
  form.querySelector('[data-action="files:pick"]').onclick=async e=>{
    e.stopPropagation();e.preventDefault();
    try{const file=await localCall('pick','POST',{kind});if(file)path.value=file}
    catch(err){form.querySelector('.work-error').textContent=err.message}
  };
  form.onsubmit=async e=>{
    e.preventDefault();
    const commit=id('fileCommit');
    if(commit.disabled)return;
    commit.disabled=true;
    try{
      const data=await localCall(kind,'POST',{file:path.value.trim(),edits:copy?[...editor.changes.values()]:[]});
      if(form===id('fileForm'))closePopup();
      if(importing){
        if(ui.profile!==data.epoch)return;
        useArchive('imports',data);
        toast(t('task.temporary_source_loaded'));
      }else{
        receive(await json('/api/workers'));moveToZone('workflow');
        toast(copy?t('task.workflow_copy_opened'):t('task.workflow_created'));
      }
    }catch(err){
      const msg=err.message.includes('Existing files')?t('task.choose_a_writable_new_filename'):err.message;
      if(form===id('fileForm'))form.querySelector('.work-error').textContent=msg;
      else toast(msg);
    }finally{commit.disabled=false}
  };
}

function downloadText(name,body){
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([body],{type:'text/plain;charset=utf-8'}));
  link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
async function copyLines(body){
  if(!body)return;
  try{await navigator.clipboard.writeText(body);toast(t('task.copied'))}
  catch{
    const el=document.createElement('textarea');
    el.value=body;(id('resultHistory')||(popup.open?popup:document.body)).append(el);el.select();
    const ok=document.execCommand('copy');el.remove();
    toast(ok?t('task.copied'):t('task.clipboard_unavailable_use_export'));
  }
}
const logView={serial:0,worker:0,mode:'raw',query:'',held:false,lines:[],loading:false};
function taskLogRow(line){
  const m=/^(.+?)  W(\d+)  (DONE × \d+|START)  (.*)$/.exec(line);
  if(!m)return '<div>'+esc(line)+'</div>';
  const status=m[3]==='START'?t('history.start'):t('history.done_count')+m[3].slice('DONE × '.length);
  return `<div class="task-log" title="${esc(line)}"><time>${esc(m[1])}</time><b>W${m[2]}</b><strong>${status}</strong><span>${esc(taskSummary(m[4]))} ${historyLink(taskSummary(m[4]))}</span></div>`;
}
function renderConsole(){
  if(ui.dialog!=='console')return;
  const v=logView,q=v.query.trim().toLowerCase(),out=id('rawOutput');
  const lines=q?v.lines.filter(line=>line.toLowerCase().includes(q)||(v.mode==='tasks'&&taskSummary(line).toLowerCase().includes(q))):v.lines;
  id('outputCount').textContent=lines.length+' / '+v.lines.length;
  const body=lines.join('\n')||(v.loading?t('task.loading'):t('task.no_matching_lines'));
  if(out.lastBody!==body){
    out.lastBody=body;
    const tasks=v.mode==='tasks'&&lines.length>0;
    out.classList.toggle('task-lines',tasks);
    if(tasks)out.innerHTML=lines.map(taskLogRow).join('');
    else out.textContent=body;
    out.scrollTop=q||v.mode==='info'?0:out.scrollHeight;
  }
  for(const action of ['copy','export'])popup.querySelector('[data-action="logs:'+action+'"]').disabled=!lines.length;
  return lines.join('\n');
}
function openConsole(worker,mode='raw'){
  const v=logView;
  Object.assign(v,{serial:v.serial+1,worker,mode,query:'',held:false,lines:[],loading:false});
  const tasks=mode==='tasks';
  const nav=[['raw',t('worker.output')],['events',t('task.events')],['tasks',t('nav.task_history')],['info',t('task.effective_settings')]];
  const scope=`<select id="outputWorker" aria-label="${t('common.worker')}">${tasks?`<option value="0">${t('task.all_workers')}</option>`:''}
   ${workers().map(w=>`<option value="${w.id}" ${worker===w.id?'selected':''}>${workerNo(w)} · ${esc(deviceName(w))}</option>`).join('')}</select>`;
  modal('console',t('task.worker_logs_and_inspection'),`<div class="console-tools">
    ${scope}<div class="seg">${nav.map(([k,label])=>button('logs:mode:'+k,label,'',label,'',k===mode)).join('')}</div>
    <div class="spacer"></div>${search('outputSearch','',t('task.find_text'))}
    <small id="outputCount"></small>${button('logs:hold',t('task.pause_or_follow'),'pause','','',false,mode==='info')}
    ${button('logs:copy',t('task.copy_filtered_text'),'copy')}
    ${button('logs:export',t('task.export_filtered_text'),'down',t('archive.export'))}</div>
    <pre id="rawOutput" tabindex="0"></pre>`);
  id('outputWorker').onchange=e=>openConsole(+e.target.value,v.mode);
  id('outputSearch').oninput=e=>{v.query=e.target.value;renderConsole()};
  id('rawOutput').onscroll=e=>{
    const el=e.target;
    if(ui.dialog==='console'&&!v.held&&!v.query&&v.mode!=='info'&&el.scrollHeight-el.scrollTop-el.clientHeight>28)setHold(true);
  };
  readConsole();
}
async function readConsole(){
  const v=logView;
  if(v.loading||v.held||ui.dialog!=='console'||v.mode==='info'&&v.lines.length)return;
  const serial=v.serial;
  v.loading=true;
  try{
    const lines=await localCall('log','GET',{worker:v.worker||workers()[0]?.id,mode:v.mode,all:v.worker?'0':'1'});
    if(serial===v.serial&&!v.held)v.lines=v.mode==='info'?lines.flatMap(line=>line.split(/\r?\n/)):lines;
  }catch(err){if(serial===v.serial)v.lines=[err.message]}
  finally{if(serial===v.serial){v.loading=false;renderConsole()}}
}
function setHold(on){
  logView.held=on;
  const btn=popup.querySelector('[data-action="logs:hold"]');
  btn.setAttribute('aria-pressed',String(on));btn.innerHTML=icon(on?'play':'pause');
  if(!on){id('rawOutput').scrollTop=id('rawOutput').scrollHeight;readConsole()}
}
async function logAction(value,extra){
  if(value==='journal'){
    const body=journalRows(ui.logScope,400).map(n=>[n.time,n.wid?'W'+pad(n.wid):'SYS',eventTypes()[n.kind],n.text].join('\t')).join('\n');
    if(!body){toast(t('notice.no_matching_events'));return}
    if(extra==='copy')await copyLines(body);else downloadText('ecm-events.txt',body);
    return;
  }
  if(ui.dialog!=='console')return;
  const v=logView;
  if(value==='mode')openConsole(v.worker|| (extra==='tasks'?0:workers()[0].id),extra);
  if(value==='hold')setHold(!v.held);
  if(value==='copy')await copyLines(renderConsole());
  if(value==='export')downloadText('ecm-'+(v.worker?'W'+pad(v.worker):'all')+'-'+v.mode+'.txt',renderConsole());
}


function batchDialog(){
  const epoch=ui.profile;
  const items=filtered();
  const count=t('task.selected');
  const start=t('task.start_selected'),stop=t('task.stop_selected');
  modal('batch',t('task.manage_workers'),`<div class="batch-list">
    <label><input type="checkbox" id="batchAll">${t('task.filtered_workers')} <strong id="batchCount"></strong></label>
    ${items.map(w=>`<label><input type="checkbox" value="${w.id}" ${w.can_start||w.can_stop?'':'disabled'}>
     <b>${workerNo(w)}</b><span>${esc(deviceName(w))}</span><small>${esc(stateName(w))}</small></label>`).join('')}</div>
    <div class="confirm-actions"><button id="batchStop">${icon('stop')}${stop}</button>
    <button id="batchStart" class="ink-button">${icon('play')}${start}</button></div>`);
  const all=id('batchAll'),startBtn=id('batchStart'),stopBtn=id('batchStop');
  const boxes=[...popup.querySelectorAll('.batch-list input[value]:enabled')];
  const ids=()=>boxes.filter(el=>el.checked).map(el=>el.value);
  function update(){
    const selected=ids();
    all.checked=!!selected.length&&selected.length===boxes.length;
    all.indeterminate=!!selected.length&&!all.checked;
    id('batchCount').textContent=count+' '+selected.length+' / '+items.length;
    for(const [btn,action,label] of [[startBtn,'start',start],[stopBtn,'stop',stop]]){
      const n=selected.filter(i=>canSend(action,i)).length;
      btn.disabled=!n;btn.innerHTML=icon(action==='start'?'play':'stop')+label+' · '+n;
    }
  }
  all.onchange=()=>{boxes.forEach(el=>el.checked=all.checked);update()};
  boxes.forEach(el=>el.onchange=update);
  async function apply(action){
    if(ui.busy||epoch!==ui.profile)return;
    const targets=ids().filter(i=>canSend(action,i));
    if(!targets.length){update();return}
    closePopup();ui.busy=true;draw();
    let accepted=0;
    try{
      for(const target of targets){
        if(epoch!==ui.profile||ui.stale||ui.offline)break;
        const result=await localRequest('/api/'+action+'/'+target,'POST');
        if(result.status===202)accepted++;
      }
      toast(t('task.accepted')+accepted+' / '+targets.length);
    }catch{toast(t('task.unconfirmed_changes'))}
    finally{ui.busy=false;schedule(180);draw()}
  }
  startBtn.onclick=()=>apply('start');
  stopBtn.onclick=()=>apply('stop');
  update();
}

// The board shares live Worker snapshots. Queue and session history are
// separately scoped, read-only projections and never drive Worker control.
let board;
function resetBoard(){
  board={mode:'active',worker:0,query:'',page:0,rows:[],key:'',next:0,busy:false,error:''};
}
resetBoard();
const boardScope=()=>board.mode==='queue'?board.worker||selected()?.id||workers()[0]?.id:board.worker;
function taskToolbar(){
  const modes=[['active',t('task.active')],['queue',t('task.queue')],['history',t('task.history')],['logs',t('notice.events')]];
  const scope=boardScope(),queue=board.mode==='queue';
  return `<div class="filters">${modes.map(([k,label])=>chip('board:'+k,label,k===board.mode)).join('')}</div>
    <select id="boardScope" aria-label="${t('common.worker')}">${queue?'':`<option value="0">${t('task.all_workers')}</option>`}
    ${workers().map(w=>`<option value="${w.id}" ${scope===w.id?'selected':''}>${workerNo(w)} · ${esc(deviceName(w))}</option>`).join('')}</select>
    <div class="spacer"></div>${search('boardSearch',board.query,t('task.find_tasks_or_events'))}
    ${onDesktop()?button('console:'+scope+':tasks',t('task.task_log'),'events')+
      button('console:'+(scope||selected()?.id||1)+':raw',t('raw_output'),'detail'):''}
    ${queue||board.mode==='history'?button('board:refresh',t('archive.refresh'),'refresh','','',null,board.busy):''}`;
}
function boardAction(mode){
  if(mode==='next'||mode==='prev')board.page=Math.max(0,board.page+(mode==='next'?1:-1));
  else if(mode==='refresh')board.next=0;
  else{
    board.mode=mode;board.page=0;
    if(mode==='queue'&&!board.worker)board.worker=boardScope()||0;
    board.key='';board.next=0;
  }
  id('sheet').scrollTop=0;draw();
}
document.addEventListener('change',e=>{
  if(e.target.id==='boardScope'){board.worker=+e.target.value;board.page=0;board.next=0;id('sheet').scrollTop=0;draw()}
});
document.addEventListener('input',e=>{
  if(e.target.id==='boardSearch'){board.query=e.target.value;board.page=0;id('sheet').scrollTop=0;draw()}
});
async function loadBoard(b,key,worker){
  const ticket=Symbol();
  b.ticket=ticket;b.busy=true;
  try{
    const rows=await toolCall('task-board','POST',{mode:b.mode,worker});
    if(b.ticket===ticket&&b.key===key){b.rows=rows;b.error=''}
  }catch(e){
    if(b.ticket===ticket&&b.key===key){b.error=e.message;b.rows=[]}
  }finally{
    if(b.ticket===ticket){
      b.busy=false;b.next=Date.now()+5000;
      if(board===b&&ui.zone==='workers'&&ui.view==='tasks')draw();
    }
  }
}
function boardData(mode,scope){
  if(mode==='active')return workers().filter(activeReading).map(w=>{
    const d=commonExecution(w);
    return {worker:w.id,label:d.number||w.task,kind:'S'+stage(w),B1:d.B1,B2:d.B2,curves:d.requested,w};
  });
  if(mode==='logs')return ui.events.map(n=>({worker:n.wid,time:n.time,label:n.text,kind:eventTypes()[n.kind]}));
  if(ui.preview){
    if(mode==='history')return workers().map(w=>({time:'09:'+pad(w.id)+':00',worker:w.id,label:w.task,completed:w.id%3?1:0})).reverse();
    return list(9,i=>({worker:scope,line:i+2,kind:i%3?'S1':'S2',label:'M'+[18131,70111,30211,76631][i%4],B1:'44000000',B2:'1300000000',curves:32*(i+1)}));
  }
  const key=ui.profile+'/'+mode+'/'+(mode==='queue'?scope:0);
  if(!canUseTools()){board.rows=[];board.key='';board.ticket=null;board.busy=false;return []}
  if(key!==board.key){board.key=key;board.rows=[];board.next=0;board.error='';board.busy=false}
  if(!board.busy&&!document.hidden&&!ui.offline&&Date.now()>=board.next)loadBoard(board,key,scope);
  return mode==='history'?board.rows.slice().reverse():board.rows;
}
function taskBoard(){
  const b=board,mode=b.mode,scope=boardScope(),queue=mode==='queue',active=mode==='active',logs=mode==='logs';
  const remote=queue||mode==='history',rows=boardData(mode,scope);
  if(remote&&!ui.preview&&!canUseTools())return empty(t('task.authorization_required'),button('login',t('task.sign_in'),'lock',t('task.sign_in')));
  if(remote&&b.error)return empty(esc(b.error),button('board:refresh',t('connection.retry'),'refresh',t('connection.retry')));
  if(remote&&!rows.length&&b.busy)return empty(t('task.reading_records'));
  const query=b.query.trim().toLowerCase();
  const results=rows.filter(r=>(!scope||scope===r.worker)&&(!query||[r.label,r.kind,r.time,r.worker,boundText(r.B1),boundText(r.B2),r.B1,r.B2].join(' ').toLowerCase().includes(query)));
  const pages=Math.max(1,Math.ceil(results.length/80));b.page=Math.min(b.page,pages-1);
  const note=queue?t('task.scheduling_hint'):
    active?t('task.running_and_stopping_workers'):logs?t('task.recent_events'):t('task.session_history');
  const heads=[active?t('worker.device'):queue?t('task.line'):t('time'),t('common.worker'),t('status'),logs?t('task.event'):t('notice.task')];
  if(queue||active)heads.push('B1','B2',t('common.curves'));
  if(active)heads.push(t('notice.progress'));
  return `<section class="task-board"><div class="board-note"><b>${integer(results.length)} / ${integer(rows.length)}</b>${note}</div>
    ${results.length?`<table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join('')}<th></th></tr></thead><tbody>
    ${results.slice(b.page*80,b.page*80+80).map(r=>{
      const w=r.w,status=active?stateName(w):queue?(r.current?t('worker.active'):t('task.listed')):logs?r.kind:r.completed?t('history.done_count')+integer(r.completed):t('history.start');
      return `<tr><td>${active?show(deviceName(w)):queue?'#'+integer(r.line):show(r.time)}</td>
       <td>${r.worker?button('detail:'+r.worker,t('nav.worker_details'),'','W'+pad(r.worker),'board-worker'):'SYS'}</td>
       <td>${esc(status)}</td><td class="board-text">${active||queue?`<b>${esc(r.kind)}</b> `:''}${show(r.label)}</td>
       ${queue||active?`<td title="${esc(r.B1)}">${show(boundText(r.B1))}</td><td title="${esc(r.B2)}">${show(boundText(r.B2))}</td><td>${integer(r.curves)}</td>`:''}
       ${active?`<td><div class="board-percent s${stage(w)}">${finite(w.fraction)?`<progress max="1" value="${w.fraction}"></progress><span>${fmt(100*w.fraction,1)}%</span>`:dash}</div></td>`:''}
       <td>${historyLink(r.label)}</td></tr>`;
    }).join('')}</tbody></table>`:empty(query?t('task.no_matches'):t('task.no_records'))}
    ${pages>1?`<div class="page-controls">${button('board:prev',t('archive.previous'),'prev','','',null,!b.page)}${b.page+1} / ${pages}${button('board:next',t('archive.next'),'next','','',null,b.page+1>=pages)}</div>`:''}</section>`;
}
