// Worker views use only structured presentation fields; no reconstruction of
// missing engine output from a task label or a transform size.
function stateName(w){
  const names={
    running:t('message.running'),starting:t('message.starting'),stopped:t('status.stopped'),
    stopping:t('status.stopping'),restarting:t('message.restarting'),paused:t('worker.scheduled'),
    error:t('worker.error'),empty:t('worker.empty')
  };
  return Object.hasOwn(names,w.state_code)?names[w.state_code]:w.state||dash;
}
const lifeIcons={running:'liveDot',stopped:'stop',starting:'booting',stopping:'clock',restarting:'refresh',paused:'pause',empty:'hollow',error:'fault',unknown:'uncertain'};
const lifecycle=w=>ui.offline||ui.stale||!Object.hasOwn(lifeIcons,w.state_code)?'unknown':w.state_code;
const transitions=['starting','stopping','restarting'];
function lifeLabel(w){
  return lifecycle(w)==='unknown'?t('stage2.source.unknown'):stateName(w);
}
function status(w,interactive=false){
  if(pref.workerStyle==='classic'){
    const symbol={active:'●',error:'◆',pending:'◒',idle:'◇'}[w.state_mark];
    return `<span class="state ${w.state_mark}" title="${esc(stateName(w))}"><i>${symbol}</i>${esc(stateName(w))}</span>`;
  }
  return lifeBadge(lifecycle(w),interactive?w:null);
}
function lifeBadge(code,worker=null){
  const tag=worker?'button':'span';
  const label=code==='unknown'?t('stage2.source.unknown'):stateName({state_code:code});
  const reason=code==='unknown'?t('worker.no_current_data'):worker?.state||label;
  return `<${tag} class="state life" data-life="${code}" title="${esc(reason)}"${worker?' data-action="life:'+worker.id+'"':''}>
    ${icon(lifeIcons[code])}${esc(label)}</${tag}>`;
}
function showLife(wid){
  const w=workers().find(x=>x.id===wid);
  if(!w)return;
  const code=lifecycle(w);
  const notes={
    paused:t('worker.pause_reason'),
    starting:t('worker.starting_hint'),
    stopping:t('worker.stop_pending'),
    restarting:t('worker.waiting_for_automatic_restart'),
    stopped:t('worker.stopped_hint'),
    empty:t('worker.no_queued_tasks'),
    unknown:t('worker.unconfirmed_hint'),
    error:w.breaker?t('worker.restart_limit_reached_check_events'):t('worker.check_events'),
    running:t('worker.stop_help')
  };
  const warnings=[w.duplicate_device?t('worker.duplicate_device'):'',w.old_driver?t('worker.old_worker_version'):''].filter(Boolean);
  modal('life',esc(workerNo(w)+' · '+deviceName(w)),`<section class="life-info">
    ${status(w)}<span>${t('worker.snapshot')}　${ui.lastSeen?timeOf(ui.lastSeen):dash}</span>
    <p>${notes[code]}</p>${w.state&&code!=='unknown'&&w.state!==stateName(w)?'<p>'+esc(w.state)+'</p>':''}
    ${ui.snapshot.local?.worker_errors?.[w.id]?'<p class="worker-error">'+esc(ui.snapshot.local.worker_errors[w.id])+'</p>':''}
    ${pair(t('notice.task'),show(taskName(w)))}${pair(t('worker.restarts'),integer(w.restarts))}
    ${pair(t('worker.task_watch'),ui.snapshot.task_watch?t('worker.on'):t('worker.off'))}
    ${warnings.length?'<p class="warn">'+warnings.join(' · ')+'</p>':''}
    </section>`);
}
function matchesLife(w,key){
  const code=lifecycle(w);
  if(key==='active')return code==='running';
  if(key==='changing')return transitions.includes(code);
  if(key==='warnings')return !!(w.duplicate_device||w.old_driver);
  if(key==='hits')return w.hits>0;
  if(key==='alerts')return needsCare(w);
  return code===key;
}
const iterationTask=d=>d.type==='P-1'||d.type?.startsWith('PRP')||!!d.iteration||!!d.iterations?.length;
const workerType=w=>w.details.pm1_stage2?'P-1 S2':iterationTask(w.details)?w.details.type||w.details.iterations?.[0]?.type||w.details.iteration?.type:
  (w.details.type==='ECM'?'ECM ':'')+'S'+stage(w);
const tag=w=>`<b class="stage">${show(workerType(w))}</b>`;
const activeReading=w=>['running','stopping'].includes(lifecycle(w));
function curveName(d){
  if(['ed','edwards'].includes(d.curve))return 'Edwards';
  if(['mont','montgomery'].includes(d.curve))return 'Montgomery'+(present(d.param)?' / p'+esc(d.param):'');
  return show(d.curve);
}
function engine(w){
  const d=w.details;
  const impl=executionName(d)||w.gpu_backend;
  const name=impl&&impl!=='auto'?String(impl):'';
  return [name,d.threads?d.threads+'T':''].filter(Boolean).join(' / ');
}
function deviceName(w){
  const prefix=w.target==='gpu'?'GPU '+(w.device_index??''):w.target==='cpu'?'CPU':w.target==='npu'?'NPU':'';
  const name=w.name||w.device||prefix;
  return prefix&&name&&!String(name).toUpperCase().startsWith(prefix)?prefix+' / '+name:name||dash;
}
function taskName(w){
  return w.details.number||w.task?.split('\n')[0]||dash;
}
function workProgress(w){
  const d=w.details;
  if(d.pm1_stage2&&!present(d.total))return esc(phaseName(d));
  const item=d.iterations?.[0]||d.iteration;
  if(item?.segment&&laneCount(w)===1)return 'B1';
  return present(d.completed)&&present(d.total)?integer(d.completed)+' / '+integer(d.total):
    present(w.progress)&&w.progress!==pc(w.fraction)?esc(w.progress):dash;
}
const rate=w=>w.rate_unit==='iter/s'?w.rate:w.speed??w.rate;
const sectionTime=w=>Number(rate(w))>0?(Number(rate(w))<.01?'&lt;0.01':fmt(Number(rate(w)),2)):dash;
function orderValue(w,key){
  switch(key){
    case 'device':return deviceName(w);
    case 'state':return stateName(w);
    case 'task':return taskName(w);
    case 'stage':return stage(w);
    case 'speed':return Number.parseFloat(rate(w));
    case 'iterations':return Number.parseFloat(w.iterations);
    default:return w[key];
  }
}
const sorter=new Intl.Collator('en',{numeric:true});
function workerFiltered(){return !!(ui.query||ui.filter!=='all'||ui.stageFilter)}
function clearWorkerFilter(){ui.query='';ui.filter='all';ui.stageFilter=0}
function workerStates(){
  return {all:t('all'),active:t('message.running'),paused:t('worker.paused'),stopped:t('status.stopped'),
    empty:t('worker.empty'),changing:t('worker.changing'),error:t('pn.bad_rows'),warnings:t('worker.warnings'),
    hits:t('worker.with_hits'),alerts:t('worker.attention'),unknown:t('stage2.source.unknown')};
}
function workerChoices(compact){
  const list=workers(),states=workerStates();
  const counts=Object.keys(states).map(key=>{
    const n=key==='all'?list.length:list.filter(w=>matchesLife(w,key)).length;
    if(compact&&key!==ui.filter&&key!=='all'&&(!n||['warnings','hits','alerts'].includes(key)))return '';
    return button('stateFilter:'+key,states[key],'',states[key]+` <b>${n}</b>`,'filter state-'+key,ui.filter===key);
  }).join('');
  const phases=[1,2].map(i=>button('stageFilter:'+i,t('common.stage_prefix')+i,'',
    `${compact?'S':t('common.stage_prefix')}${i} <b>${list.filter(w=>stage(w)===i).length}</b>`,'filter',ui.stageFilter===i)).join('');
  return `<div class="state-choices">${counts}</div><div class="phase-choices">${phases}</div>`;
}
function compactTools(){
  return `${headerMenu('summary',t('worker.status_and_worker_shortcuts'),'down',t('status'),'tally-a')}
    ${workerChoices(true)}<div class="spacer"></div>${workerSearch()}${workerShortcuts()}`;
}
function workerSearch(){
  return search('query',ui.query,t('worker.device_id_number'));
}
const workerMenu=id('workerMenu');
let workerPanel='',workerAnchor=null;
function closeWorkerMenu(restore=false){
  if(!workerPanel)return;
  workerPanel='';
  workerAnchor?.setAttribute('aria-expanded','false');
  if(restore&&workerAnchor?.isConnected)workerAnchor.focus({preventScroll:true});
  workerMenu.hidden=true;
  put(workerMenu,'');
  workerAnchor=null;
}
function toggleWorkerMenu(key,anchor){
  if(workerPanel===key){closeWorkerMenu(true);draw();return}
  if(!workerMenu.contains(anchor))workerAnchor=anchor;
  workerPanel=key;
  draw();
  const focus=workerMenu.querySelector('input,button:not(:disabled)');
  focus?.focus({preventScroll:true});
}
function drawWorkerMenu(){
  if(!workerPanel)return;
  if(!workerAnchor?.isConnected||!workerAnchor.offsetWidth||workbenchLayout()==='original'||popup.open){closeWorkerMenu();return}
  const list=workers(),visible=filtered().length;
  const action=(key,label,glyph)=>button(key,label,glyph,label);
  const clear=action('resetFilter',t('worker.clear_filters'),'refresh');
  let html='';
  if(workerPanel==='search'){
    html=`<h3>${t('worker.find_worker')}</h3>${workerSearch()}<p>${visible} / ${list.length} ${t('common.worker')}</p>${clear}`;
  }else if(workerPanel==='more'){
    html=workerUtilities();
    if(ui.view==='overview'&&!ui.logMax){
      html+=`<hr>${action('workerMenu:filter',t('worker.filters'),'funnel')}${workerListButtons(true)}
        ${action('expandState:active',t('worker.expand_running_only'),'expand')}
        ${action('expandState:error',t('worker.expand_errors_only'),'fault')}`;
    }
    html+=`<hr><h3>${t('appearance.motion')}</h3>${motionChoices()}
      ${action('settings',t('nav.settings'),'style')}
      ${action('theme',t('worker.toggle_theme'),'sun')}${action('fullscreen',t('worker.full_screen'),'full')}
      ${action('help',t('worker.guide'),'help')}`;
  }else{
    html=`<h3>${t('worker.filter_workers')} <small>${visible} / ${list.length}</small></h3>${workerChoices(false)}`;
    if(workerPanel==='summary'){
      const sum=key=>integer(list.reduce((s,w)=>s+(finite(w[key])?w[key]:0),0));
      html+=`<p>${t('worker.completed')} ${sum('done')}　·　${t('worker.hits')} ${sum('hits')}</p>
        <div class="worker-nodes">${list.map(w=>button('locate:'+w.id,workerNo(w)+' / '+deviceName(w)+' / '+lifeLabel(w),
          '',pad(w.id),'node-'+lifecycle(w),w.id===ui.selection)).join('')}</div>`;
    }
    html+=`<hr><div class="menu-end">${clear}${action('closeWorkerMenu',t('settings_done'),'check')}</div>`;
  }
  workerMenu.hidden=false;
  put(workerMenu,html);
  const rect=workerAnchor.getBoundingClientRect();
  workerMenu.style.left=clamp(rect.left,6,innerWidth-workerMenu.offsetWidth-6)+'px';
  workerMenu.style.top=clamp(rect.bottom+4,6,innerHeight-workerMenu.offsetHeight-6)+'px';
}

function filtered(){
  const query=ui.query.trim().toLowerCase();
  const pick=ui.filter;
  return workers().filter(w=>{
    if(ui.stageFilter&&ui.stageFilter!==stage(w))return false;
    if(pick!=='all'&&!matchesLife(w,pick))return false;
    return !query||[workerNo(w),w.id,deviceName(w),engine(w),taskName(w),w.details.sigma,w.details.type,stateName(w)]
      .join(' ').toLowerCase().includes(query);
  }).sort((a,b)=>{
    const av=orderValue(a,ui.sort),bv=orderValue(b,ui.sort);
    const missing=v=>!present(v)||Number.isNaN(v);
    if(missing(av)||missing(bv))return Number(missing(av))-Number(missing(bv))||a.id-b.id;
    const diff=typeof av==='number'?av-bv:sorter.compare(av,bv);
    return (ui.reverse?-diff:diff)||a.id-b.id;
  });
}
function workerTools(){
  if(ui.view==='overview'&&workbenchLayout()==='A')return compactTools();
  const all=workers(), visible=filtered(), isMatrix=ui.view==='matrix';
  if(ui.view==='detail'){
    const w=selected();
    if(!w)return '';
    return `<div class="worker-switch">${workerPicker(w)}</div>${sampleOptions()}${scaleButton()}<div class="spacer"></div>
       ${button('back',t('worker.back'),'back',t('worker.back_label'),'ink-button')}`;
  }
  const tabs=[['all',t('all'),all.length],['active',t('worker.active'),all.filter(w=>matchesLife(w,'active')).length],
    ['s1',t('common.stage1'),all.filter(w=>stage(w)===1).length],['s2',t('common.stage2'),all.filter(w=>stage(w)===2).length],
    ['alerts',t('worker.attention'),all.filter(needsCare).length]];
  const other=[['stopped',t('status.stopped')],['paused',t('worker.scheduled')],['empty',t('worker.empty')],
    ['error',t('worker.error_label')],['changing',t('worker.changing')],['unknown',t('stage2.source.unknown')],['warnings',t('worker.warnings_label')],['hits',t('worker.with_hits')]];
  if(pref.workerStyle!=='classic')other.push(['alerts',t('worker.attention')]);
  const specific=other.some(([k])=>ui.filter===k);
  const more=`<select id="lifeFilter" aria-label="${t('worker.filter_by_state')}" class="${specific?'chosen':''}"><option value="all" ${specific?'':'selected'}>${t('worker.more_states')}</option>
    ${other.map(([k,label])=>`<option value="${k}" ${ui.filter===k?'selected':''}>${label} · ${all.filter(w=>matchesLife(w,k)).length}</option>`).join('')}</select>`;
  if(pref.workerStyle!=='classic')tabs.splice(-1,1,['error',t('pn.bad_rows'),all.filter(w=>matchesLife(w,'error')).length]);
  const warnings=all.filter(w=>matchesLife(w,'warnings')).length;
  return `<div class="filters">${tabs.map(([v,label,n])=>button('filter:'+v,label,'',label+' <b>'+n+'</b>','filter',ui.stageFilter?v==='s'+ui.stageFilter||v!=='all'&&v===ui.filter:v===ui.filter)).join('')}${more}${warnings?button('filter:warnings',t('worker.configuration_warnings'),'fault',String(warnings),'warn',ui.filter==='warnings'):''}</div>
    <div class="spacer"></div>${workerSearch()}
    ${onDesktop()?button('batch',t('worker.manage_filtered_workers'),'grid',t('worker.batch'),'',null,!visible.length||!available()||!ui.snapshot.control):''}
    ${isMatrix?sampleOptions()+scaleButton():
      button('expand',t('worker.expand_filtered_workers'),'expand',t('worker.expand_all'),'',null,!visible.some(w=>!ui.expanded.has(w.id)))+
      button('fold',t('worker.collapse_filtered_workers'),'fold',t('worker.collapse'),'',null,!visible.some(w=>ui.expanded.has(w.id)))}`;
}
function rowHeader(visible){
  const hasSections=visible.some(w=>w.details.pm1_stage2);
  const columns=[['id',t('worker.id')],['',t('worker.action')],['device',t('worker.device_engine')],['state',t('worker.state')],
    ['task',t('worker.type_task')],['fraction',t('worker.progress')],
    ['iterations','iter/s'],['speed','<span class="wide-rate">'+(hasSections?t('worker.rate'):'s/curve')+'</span><span class="short-rate">'+t('worker.rate')+'</span>'],['',t('worker.eta')],['done',t('worker.done_hits')],
    ['',t('worker.trend')]];
  const menus=['B','C'].includes(workbenchLayout());
  return `<div class="data-grid row-header">${columns.map(([k,v])=>{
    if(!k)return `<span>${v}</span>`;
    const sort=button('sort:'+k,k==='speed'?t('worker.rate'):v,'',v+(ui.sort===k?icon(ui.reverse?'down':'up'):''),'sort',ui.sort===k);
    if(!menus||!['state','task'].includes(k))return sort;
    const label=k==='state'?t('worker.filter_state'):t('worker.filter_stage');
    return `<div class="sort-filter">${sort}${headerMenu(k,label,'down')}</div>`;
  }).join('')}</div>`;
}
function toggleRun(w,full=false){
  const code=lifecycle(w),compact=!full&&pref.workerStyle==='classic';
  const stop=w.can_stop||['running','starting','stopping','restarting'].includes(code);
  const key=stop?'stop':'start';
  const title=stop?t('worker.safe_stop'):t('worker.start');
  if(ui.controlNote?.target===String(w.id)){
    const text=ui.controlNote.phase==='sending'?t('worker.sending'):t('worker.queued');
    return button('control:'+key+':'+w.id,text,'clock',compact?'':text,'control waiting',null,true);
  }
  if(code==='paused')return button('life:'+w.id,t('worker.pause_details'),'clock',compact?'':t('worker.plan'),'control plan');
  const waiting=code==='stopping',retry=!stop&&code==='error';
  const label=code==='unknown'?dash:waiting?t('status.stopping'):retry?t('connection.retry'):stop&&!full?t('action.stop'):title;
  const glyph=waiting?'clock':retry?'refresh':stop?'stop':'play';
  return button('control:'+key+':'+w.id,(waiting||retry?label:title)+' '+workerNo(w),glyph,compact?'':label,
    'control '+(waiting?'waiting':retry?'retry':key),null,waiting||code==='unknown'||!canSend(key,String(w.id)));
}
function workerRow(w){
  const open=ui.expanded.has(w.id),picked=ui.selection===w.id;
  const desc=t('worker.inspect')+' '+workerNo(w),device=deviceName(w),backend=engine(w);
  const toggle=(open?t('worker.collapse'):t('worker.expand'))+' '+workerNo(w);
  const d=w.details, iter=!d.pm1_stage2&&(w.rate_unit==='iter/s'||iterationTask(d));
  const classic=pref.workerStyle==='classic',code=lifecycle(w);
  const live=activeReading(w),empty=w.state_code==='empty',parallel=laneCount(w)>1;
  const iterations=live?integer(iter?w.rate:w.iterations):'';
  const name=empty?(w.last_completed?t('worker.last')+w.last_completed:''):
    d.iterations?.[0]?.number||taskName(w);
  const previous=!live&&!empty&&finite(w.fraction)&&['stopped','paused','error'].includes(code);
  const reading=parallel||code==='unknown'||code==='restarting'?'':code==='starting'?`<span>${t('status.waiting')}</span>${progress(null)}<b>${dash}</b>`:
    live?`<span>${workProgress(w)}</span>${progress(w.fraction)}<b>${pc(w.fraction)}</b>`:
    previous?`<small class="previous">${t('worker.last')}${pc(w.fraction)}${classic?'':progress(w.fraction)}</small>`:'';
  const cpu=d.cpu_work;
  const equivalent=finite(cpu?.equivalent_curves)?'　/　'+t('worker.equivalent_label')+fmt(cpu.equivalent_curves,4):'';
  const eta=finite(cpu?.active_eta_s)?t('worker.task_eta')+(w.eta||dash)+'　/　'+
    t('worker.active_batches')+fmt(cpu.active_eta_s,1)+' s':'';
  return `<div class="worker-block s${stage(w)} ${picked?'selected':''} ${hitWorker===w.id?'just-hit':''}" data-key="row-${w.id}" data-worker="${w.id}" data-life="${code}">
    <div class="worker-row data-grid${live&&parallel&&iter?' parallel-rate':''}" data-action="select:${w.id}">
      <button data-action="expandOne:${w.id}" aria-expanded="${open}" aria-label="${toggle}" class="row-id">${icon(open?'down':'next')}${w.id}</button>
      <div class="actions">${toggleRun(w)}${classic?button('inspect:'+w.id,desc,'open','','inspect',ui.drawer&&picked):''}</div>
      <button class="engine" data-action="expandOne:${w.id}" aria-expanded="${open}" title="${esc(device+'　'+backend)}">
        <strong>${esc(device)}</strong>${open?'':'<small>'+esc(backend)+'</small>'}</button>
      ${status(w,true)}
      <${classic?'span':'button'} class="task-label" ${classic?'':'data-action="inspect:'+w.id+'" aria-label="'+esc(desc)+'"'} title="${esc(empty?name:w.task||name)}">${empty?'':tag(w)}<b>${parallel&&live?integer(laneCount(w))+t('worker.parallel'):esc(name||dash)}</b></${classic?'span':'button'}>
      <div class="row-meter" title="${live?esc((w.progress||'')+equivalent):''}">${reading}</div>
      <span class="iterations" title="${iterations&&iterations!==dash?iterations+' iter/s':''}">${iterations}</span>
      <span class="speed" title="${live?esc(rate(w)+' '+w.rate_unit):''}">${live?d.pm1_stage2?(Number(rate(w))>0?sectionTime(w)+'<small> '+t('worker.per_section')+'</small>':dash):`<span class="wide-rate">${iter?dash:show(w.speed??w.rate)}</span>
        <span class="short-rate">${iter&&parallel?iterations:show(rate(w))}<small>${iter?' i/s':' s/c'}</small></span>`:''}</span>
      <span class="eta" title="${live?esc(eta):''}">${live&&!parallel?show(w.eta):''}</span>
      <span class="totals">${integer(w.done)} / <b class="${w.hits?'hit':''}">${integer(w.hits)}</b></span>
      <div class="trend" title="${esc(w.rate_unit)}">${live||classic?spark(w):''}</div>
    </div>
    ${open?expanded(w):''}</div>`;
}
// Match the V2 Stage 2 readout. Preserve integer bounds beyond JS safe integers.
function workerB2(b1,b2){
  const valid=n=>/^[1-9]\d{0,19}$/.test(String(n));
  let ratio='--';
  if(valid(b1)&&valid(b2)){
    const a=BigInt(b1),b=BigInt(b2);
    ratio=b%a===0n?String(b/a):(Number(b)/Number(a)).toFixed(2);
  }
  return '='+ratio+'*B1='+(valid(b2)?integer(b2):'--');
}
// A P-1 extension includes both endpoints. Only promote it to the task
// line if all channels, including those still waiting for a sample, agree.
function iterationSummary(d){
  const lanes=d.iterations;
  if(!(lanes?.length>1))return null;
  const first=lanes[0],type=first.type||d.type;
  const sameType=lanes.every(p=>(p.type||d.type)===type);
  const sharedBound=present(first.target_b1)&&lanes.every(p=>p.valid!==false&&
    String(p.target_b1)===String(first.target_b1)&&String(p.segment?'':p.old_b1??'')===String(first.segment?'':first.old_b1??''));
  return {type:sameType?type:null,bound:sharedBound?first:null};
}
function setupFields(d,compact=false){
  const items=[],group=iterationSummary(d);
  const it=group?group.bound:d.iteration||d.iterations?.[0],type=group?group.type:d.type;
  const field=(label,value,cls='')=>{if(present(value))items.push(pair(label,value,cls))};
  if(group){
    field('',integer(d.iterations.length)+t('worker.parallel'),'parallel-count');
    if(type)field('',esc(type));
  }
  if(compact){
    if(d.has_factors&&!group&&!type?.startsWith('PRP-CF'))field('',t('worker.known_factors'));
    const sources={saved:t('worker.save'),part:t('worker.partial_save'),saved_n:t('worker.n_save')};
    if(Object.hasOwn(sources,d.source))field(t('source'),sources[d.source]);
    if(!iterationTask(d)&&present(d.requested))field(d.source?t('worker.records'):t('worker.request'),integer(d.requested)+t('worker.curves'));
  }
  if(!iterationTask(d)){
    if(present(d.curve))field(t('worker.curve'),curveName({...d,param:null}),'curve-param');
    if(['mont','montgomery'].includes(d.curve)&&present(d.param))field('param',show(d.param));
    if(present(d.sigma))field('σ',show(d.sigma),'sigma');
  }
  if(!type?.startsWith('PRP')){
    const target=it?.target_b1??(group?null:d.B1);
    if(present(target))field('B1',(it?.old_b1&&!it.segment?integer(it.old_b1)+' → ':'')+integer(target));
    if(present(d.B2)&&(!compact||String(d.B2)!=='0'))field('B2',workerB2(target,d.B2),'bound-b2');
  }
  if((compact||group)&&type?.startsWith('PRP'))field(t('pn.target'),type.includes('CF')?t('worker.cofactor'):t('worker.full_number'));
  if(compact)field('S2 →',handoffLabel(d),'handoff');
  return items.length?`<div class="parameters primary-fields">${items.join('')}</div>`:'';
}
function handoffLabel(d){
  const ids=Array.isArray(d.receivers)?d.receivers.filter(n=>Number.isInteger(n)&&n>0&&n<=64):[];
  const route=d.handoff||(ids.length?'ecm_elf':'');
  const names={ecm_elf:'ECM-ELF',prime95:'Prime95',both:'Prime95 / ECM-ELF',
    fallback:'Prime95 → ECM-ELF '+t('worker.fallback'),incompatible:t('worker.incompatible')};
  if(!Object.hasOwn(names,route))return '';
  const state={waiting_width:t('worker.awaiting_width'),unmatched:t('worker.no_match'),invalid:t('worker.invalid_configuration')};
  const note=ids.length?t('worker.candidates')+ids.slice(0,5).map(n=>'W'+pad(n)).join(', ')+(ids.length>5?' …':''):
    Object.hasOwn(state,d.receiver_state)?state[d.receiver_state]:'';
  return names[route]+(d.edwards_only?t('worker.edwards_only'):'')+(note?' · '+note:'');
}
function fftIsa(d){
  const token=String(d.fft_description||'').match(/\b(?:AVX[-_]?512F?|AVX2?|SSE2|FMA3|x87)\b/i)?.[0];
  return token?token.toUpperCase().replace(/^AVX[-_]?512F?$/,'AVX-512'):'';
}
function executionName(d){
  const backend=String(d.backend||'').toLowerCase(),impl=String(d.cpu_impl||'').toUpperCase();
  const platform=String(d.platform||'').toLowerCase();
  const gw=backend==='gwpoly'?'GWPoly':['eds-gw','gweds'].includes(backend)?'GWEDS':
    impl==='GWNUM'||backend==='gwnum'?'GWNUM':'';
  if(gw)return [fftIsa(d),gw].filter(Boolean).join('/');
  if(backend==='ntt')return (platform==='opencl'?'OpenCL/':platform==='cuda'||d.curve?'CUDA/':'')+'NTT';
  if(backend==='cgbn')return 'CUDA/CGBN';
  if(backend==='cuda-thread')return 'CUDA/thread';
  if(impl==='SIMD_IBDWT')return String(d.ibdwt_isa||'CPU').toUpperCase().replace(/^AVX[-_]?512/,'AVX-512')+'/IBDWT';
  if(impl)return 'CPU/'+impl;
  const name=backend==='opencl'?'OpenCL':backend==='cuda'?'CUDA':d.backend;
  return present(d.ntt_length)&&name&&!String(name).toUpperCase().includes('NTT')?name+'/NTT':name;
}
// GWNUM uses binary K/M. Never round a non-integral transform length.
function shortLength(value){
  const n=Number(value);
  if(Number.isSafeInteger(n)&&n>0){
    if(n%1048576===0)return n/1048576+'M';
    if(n%1024===0)return n/1024+'K';
  }
  return present(value)?String(value):'';
}
function transformField(d,name){
  const ntt=d.ntt_length??(d.backend==='ntt'?d.length:null);
  const isNtt=present(ntt);
  const length=isNtt?ntt:d.fft_length??d.fft_len??d.fft;
  const raw=isNtt?'':String(d.fft_description||'');
  const reported=raw.match(/\bFFT\s+length\s+((?:2x)?\d+[KM]?)\b/i)?.[1];
  const size=shortLength(reported||length);
  const pass=raw.match(/\bPass1\s*=\s*(\d+[KM]?)\s*,\s*Pass2\s*=\s*(\d+[KM]?)(?:\s*,\s*clm\s*=\s*(\d+))?/i);
  const shape=isNtt?d.ntt_shape||d.shape||d.ntt_type:d.fft_shape||d.shape;
  const layout=pass?pass[1]+'x'+pass[2]+(pass[3]?':'+pass[3]:''):
    String(shape||raw.replace(/FFT\s+length\s+2x\d+[KM]?/i,'').match(/\b\d+[KM]?\s*[x×]\s*\d+[KM]?(?::\d+)?\b/i)?.[0]||'').replace(/(\d)\s*[x×]\s*(?=\d)/g,'$1x');
  const parts=[size];
  if(layout&&layout!==String(length)&&layout!==size)parts.push(layout);
  if(/\bzero-padded\b/i.test(raw))parts.push('ZP');
  if(/\bnegacyclic\b/i.test(raw))parts.push('NEG');
  if(/\bBarrett reduction\b/i.test(raw))parts.push('Barrett');
  if(/\bMontgomery reduction\b/i.test(raw))parts.push('MMGW');
  if(present(d.ibdwt_lanes))parts.push(d.ibdwt_lanes+t('worker.lanes'));
  if(present(d.ibdwt_p)&&String(d.ibdwt_p)!==String(d.modulus_bits))parts.push('M'+d.ibdwt_p);
  const text=parts.filter(Boolean).join(', ');
  if(!text&&!raw)return '';
  const kind=isNtt?'NTT':'FFT';
  const label=[isNtt&&/NTT$/i.test(name)?'':kind,size?'length':''].filter(Boolean).join(' ');
  const hint=[raw,present(length)?kind+' '+length:'',shape].filter(present).join(' · ');
  return pair(label,esc(text||(raw.length>32?raw.slice(0,31)+'…':raw)),'transform',hint);
}
function runtimeFields(d,second,compact=false){
  const fields=[];
  const add=(label,html,cls='',hint='')=>fields.push(pair(label,html,cls,hint));
  const name=executionName(d);
  const geometry=present(d.kernel_weight)&&present(d.tpi);
  if(name)add('',esc(name)+(geometry?' &lt;'+esc(d.kernel_weight)+','+esc(d.tpi)+'&gt;':''),'algorithm');
  if(!geometry&&present(d.kernel_weight))add(t('worker.kernel'),integer(d.kernel_weight));
  if(!geometry&&present(d.tpi))add('TPI',show(d.tpi));
  fields.push(transformField(d,name));
  if(d.pm1_stage2){
    if(present(d.D))add('D',show(d.D));
    if(d.poly1&&d.poly2)add('Poly',show(d.poly1)+'x'+show(d.poly2));
  }
  if(present(d.polymult_isa)&&d.polymult_isa!==fftIsa(d))add(d.pm1_stage2?'Poly ISA':'Poly',esc(d.polymult_isa),'poly-isa');
  const bits=d.modulus_bits??d.target_bits??d.ntt_bits??d.bits;
  if(present(bits))add(t('worker.width'),integer(bits)+' bit');
  if(!second&&!iterationTask(d)){
    if(present(d.naf)&&String(d.naf)!=='0')add('NAF',show(d.naf));
    else if(present(d.prac))add('PRAC',show(d.prac));
    else if(['binary','ladder'].includes(d.chain||d.algorithm))add('',esc(d.chain||d.algorithm));
    if(!compact&&present(d.prac_entries))add(t('worker.stage1_prac_entries'),integer(d.prac_entries));
  }
  if(second&&!d.pm1_stage2)for(const key of ['D','P'])if(present(d[key]))add(key,integer(d[key]));
  if(compact&&present(d.threads))add(t('worker.threads'),integer(d.threads));
  if(d.parallel_layout)add(t('worker.parallel_layout'),esc(d.parallel_layout),'parallel-layout');
  if(d.active_slots)add(t('worker.active_label'),esc(d.active_slots),'active-slots');
  const mib=v=>/^\d+$/.test(String(v))&&finite(Number(v))?fmt(Number(v)/1048576,1):null;
  const memory=(label,used,budget,hint)=>{
    const n=mib(used),limit=mib(budget);
    if(n!==null||limit!==null)add(label,(n??dash)+(limit!==null?' / '+(String(budget)==='0'?'∞':limit):'')+' MiB','mem',hint);
  };
  const ram=t('worker.ram'),vram=t('device.vram');
  if(d.pm1_stage2&&finite(d.estimated_mib))
    add(t('worker.pm1_memory'),fmt(d.estimated_mib,1)+(d.budget_mib?' / '+integer(d.budget_mib):'')+' MiB','mem');
  if(second&&d.memory_scope){
    const scope=String(d.memory_scope);
    const label=/^RAM$/i.test(scope)?ram:/^(CUDA|OpenCL|VRAM)$/i.test(scope)?vram:esc(scope);
    memory(label,d.used_bytes,d.budget_bytes,scope+t('worker.used_budget'));
  }
  if(!second){
    memory(ram,d.working_set_bytes,null,t('worker.process_working_set'));
    memory(t('worker.vram_curve'),d.ntt_memory_per_curve_bytes,null,t('worker.vram_per_curve'));
    if(present(d.owned_bytes))memory(vram,d.owned_bytes,d.budget_bytes,t('worker.last_batch_vram_budget'));
    if(!compact){
      memory(t('worker.observed'),d.observed_bytes,null,t('worker.last_observed_usage'));
      memory(t('worker.budget'),d.ntt_memory_device_bytes,null,t('worker.device_vram_budget'));
      if(present(d.ntt_memory_config_mib))add(t('worker.config'),String(d.ntt_memory_config_mib)==='0'?t('worker.auto'):integer(d.ntt_memory_config_mib)+' MiB','mem',t('worker.vram_setting'));
    }
  }
  return fields.join('');
}
function parameters(d,second){
  const batch=present(d.batch)?pair(t('batch'),show(d.batch)+(d.batches?' / '+esc(d.batches):'')):'';
  const runtime=runtimeFields(d,second)+batch;
  return setupFields(d)+(runtime?'<div class="parameters runtime-fields">'+runtime+'</div>':'');
}
function cpuWork(d){
  const c=d.cpu_work;
  if(!finite(c?.equivalent_curves))return '';
  const note=t('worker.equivalent_work_hint');
  const hours=c.s_per_curve>0?3600/c.s_per_curve:null;
  return `<div class="cpu-work" title="${note}">
    ${pair(t('worker.completed_curves'),integer(d.completed))}
    ${pair(t('worker.equivalent'),fmt(c.equivalent_curves,4))}
    ${pair(t('worker.active_curves_batches'),integer(c.active_curves)+' / '+integer(c.active_batches))}
    ${pair(t('worker.active_batch_eta'),withUnit(c.active_eta_s,'s',1))}
    ${pair(t('worker.curves_hour'),finite(hours)?fmt(hours,2):dash)}
  </div>`;
}
function phaseName(d){
  if(d.pm1_stage2){
    const phases={read:t('worker.read'),plan:t('worker.plan_label'),lucas:'Lucas',tree:t('worker.pm1_tree'),
      chirp:'Chirp',main:t('worker.pm1_main'),gcd:'GCD',stopped:t('status.stopped'),complete:t('worker.pm1_done')};
    return Object.hasOwn(phases,d.phase)?phases[d.phase]:dash;
  }
  const titles={read:t('worker.read'),plan:t('worker.plan_label'),baby:t('stage2.phase.baby'),
    ftree:t('worker.f_tree'),inverse:t('worker.inverse'),giant:t('worker.giant_points'),
    descent:t('worker.descent'),gcd:t('worker.product_gcd'),check:t('worker.check'),
    factor:t('worker.factor'),publish:t('worker.publish')};
  if(typeof d.phase==='string'&&d.phase.includes('EDS'))return d.phase;
  return Object.hasOwn(titles,d.phase_key)?titles[d.phase_key]:d.phase||d.phase_key;
}
function phaseBreakdown(phases,d,identity){
  if(!phases.length)return '';
  const timed=phases.some(s=>finite(s.seconds)&&s.seconds>0);
  const label=t('worker.phase_timing');
  const hint=timed?t('worker.reference_times'):t('worker.placeholder_widths_awaiting_timing');
  const short={read:t('worker.read_label'),plan:t('worker.plan_short'),baby:t('metric.baby_short'),ftree:t('worker.f_tree_label'),inverse:t('worker.inv'),
    giant:t('metric.giant_short'),descent:t('worker.desc'),gcd:'GCD',check:t('worker.check_label'),factor:t('worker.factor_label'),publish:t('worker.publish_label')};
  const strip=phases.map(s=>{
    const title=phaseName({phase_key:s.key})+' · '+pc(s.weight)+(finite(s.seconds)?' · '+fmt(s.seconds,3)+' s':'');
    return `<span class="${s.key===d.phase_key?'current':''}" title="${esc(title)}">${esc(Object.hasOwn(short,s.key)?short[s.key]:s.key)}</span>`;
  }).join('');
  const rows=phases.map(s=>{
    const source=s.source==='previous'?t('worker.previous'):s.source==='tune'?'tune':dash;
    return `<div class="phase-line${s.key===d.phase_key?' current':''}">
      <strong>${esc(phaseName({phase_key:s.key}))}</strong><span>${pc(s.weight)}</span>
      <b>${finite(s.seconds)?fmt(s.seconds,3)+' s':dash}</b><small>${source}</small></div>`;
  }).join('');
  return `<details class="phase-list" data-key="phases-${esc(identity)}"><summary>${icon('next')}${label}
    <span class="phase-strip">${strip}</span><small>${hint}</small></summary>${rows}</details>`;
}
function sectionProgress(w,detailed){
  const d=w.details;
  const scope=[esc(phaseName(d)),present(d.current_b2)?'B2 '+integer(d.current_b2):''].filter(Boolean).join('　');
  const eta=finite(d.phase_eta_s)?'ETA '+duration(d.phase_eta_s):'';
  const line=subProgress(t('worker.pm1_section'),scope,w.fraction,eta);
  if(!detailed)return line;
  const fields=[];
  if(d.total)fields.push(pair(t('worker.pm1_section'),workProgress(w)));
  if(d.start_b2)fields.push(pair('B2',integer(d.start_b2)+' → '+integer(d.B2)));
  if(present(d.checkpoint_done))fields.push(pair(t('worker.pm1_checkpoint'),integer(d.checkpoint_done)));
  if(d.result){
    fields.push(pair(t('worker.pm1_done'),show(d.result)));
    for(const [key,label] of [['init_s',t('worker.plan_label')],['main_s',t('worker.pm1_main')],['gcd_s','GCD']])
      if(finite(d[key]))fields.push(pair(label,fmt(d[key],3)+' s'));
    if(finite(d.maxerr))fields.push(pair('MaxErr',fmt(d.maxerr,6)));
  }
  return line+(fields.length?'<div class="parameters">'+fields.join('')+'</div>':'');
}
function batches(w,detailed=false){
  if(w.details.pm1_stage2)return sectionProgress(w,detailed);
  const toggle=laneToggle(w,false);
  if(toggle&&w.details.iterations?.some(p=>p.segment))
    return `<div class="parallel-detail">${iterationRows(w,toggle,detailed)}</div>`;
  const body=iterationTask(w.details)||laneCount(w)>1?iterationRows(w,'',detailed):batchDetails(w,detailed);
  return toggle?`<div class="parallel-detail">${toggle}${body}</div>`:body;
}
function batchDetails(w,detailed){
  const lines=visibleBatches(w).map((b,i)=>{
    const d=b.details||{};
    const phases=Array.isArray(b.phases)?b.phases.slice(0,32).filter(s=>typeof s?.key==='string'&&finite(s.weight)&&s.weight>=0&&s.weight<=1):[];
    const phase=[phaseName(d),d.batch&&d.batches?d.batch+' / '+d.batches:''].filter(Boolean).join('　');
    const left=finite(d.phase_eta_s)&&d.phase_eta_s>=0?t('worker.phase_eta')+fmt(d.phase_eta_s,1)+' s':'';
    // Disclosure belongs to the displayed slot. A new curve refreshes its
    // values in place without closing the section being read.
    const id=[w.id,w.stage,w.details.number,i].join('-');
    const eta=left||(finite(b.eta_s)?t('worker.batch_eta')+duration(b.eta_s):'');
    const label=!detailed&&/^#\d/.test(b.label)?t('worker.curve_label')+b.label.slice(1):b.label;
    const scope=b.curves||batchRange(b);
    return `<div class="batch${phases.length?' staged':''}${b.cpuPart?' cpu-batch':''}"><b>${scope?t('worker.curves_label')+esc(scope):show(label)}</b><span title="${esc(d.phase)}">${esc(phase)}</span>
      ${progress(b.fraction,phases)}${!scope&&String(label).includes('%')?'':`<strong>${pc(b.fraction)}</strong>`}
      ${eta?`<span class="batch-eta">${eta}</span>`:''}
      ${present(d.sigma)&&!detailed&&(w.batches.length>1||d.sigma!==w.details.sigma)?`<small>σ　${esc(d.sigma)}</small>`:''}</div>
      ${detailed?phaseBreakdown(phases,d,id)+(present(d.sigma)||present(d.B1)||present(d.fft_length)||present(d.ntt_length)?parameters(d,stage(w)===2):''):''}`;
  });
  return lines.join('')+w.lanes.map(v=>`<div class="lane">${esc(v)}</div>`).join('');
}
function subProgress(title,scope,fraction,eta='',note='',phases=[],cls=''){
  return `<div class="batch${cls}"><b>${title}</b><span class="scope">${scope}${note?'<small>'+note+'</small>':''}</span>
    ${progress(fraction,phases)}<strong>${pc(fraction)}</strong>${eta?'<span class="batch-eta">'+eta+'</span>':''}</div>`;
}
// An iteration lane owns its own meter and ETA. Never combine fractions
// or move worker-wide elapsed time into the first lane.
function laneCount(w){
  const d=w.details;
  return d.iterations?.length||(d.iteration?1:w.lanes.length);
}
// CPU Stage1 emits a summary with parts. Keep the summary in cpu_work,
// and use the actual first batch when the disclosure is closed.
function activeBatches(w){
  return w.batches.filter(b=>b.active!==false).flatMap(b=>{
    if(stage(w)===2||!Array.isArray(b.parts)||!b.parts.length)return [b];
    return b.parts.slice(0,1024).filter(p=>p&&typeof p.label==='string').map(p=>({...p,cpuPart:true}));
  });
}
function parallelCount(w){
  return laneCount(w)||activeBatches(w).length;
}
function visibleRows(w,rows){
  return ui.expandedLanes.has(w.id)?rows:rows.slice(0,1);
}
const visibleBatches=w=>visibleRows(w,activeBatches(w));
function laneToggle(w,overview){
  const count=parallelCount(w);
  if(count<2)return '';
  const open=ui.expandedLanes.has(w.id);
  const hint=(open?t('worker.collapse'):t('worker.expand'))+' · '+integer(count)+t('worker.parallel');
  return `<button type="button" data-action="toggleLanes:${w.id}:${overview?'row':'detail'}" class="lane-toggle"
    aria-expanded="${open}" title="${esc(hint)}" aria-label="${workerNo(w)} · ${esc(hint)}">${icon(open?'up':'down')}</button>`;
}
function segmentRange(p){
  return (p.segment_from==='0'?'Stage0':'Stage1')+' · '+t('worker.segment')+' '+integer(p.segment)+'/'+integer(p.segments)+
    '　B1 '+integer(p.segment_from||0)+' → '+integer(p.segment_to);
}
function segmentReading(p,whole){
  const fraction=whole?p.fraction:p.segment_fraction,eta=whole?p.eta_s:p.segment_eta_s;
  const key=whole?'worker.overall_estimate':p.pm1_phase==='b1'?'worker.build_b1':'worker.current_segment';
  const percent=fraction>0&&fraction<.0001?'&lt;0.01%':fraction>0&&fraction<.01?fmt(fraction*100,2)+'%':
    fraction<1&&fraction>.9995?'&gt;99.9%':pc(fraction);
  return `<span class="segment-reading ${whole?'whole':'local'}" title="${t(key)} · ETA ${duration(eta)}">
    <small>${t(key)}</small>${progress(fraction)}<strong>${percent}</strong><span class="channel-eta">${duration(eta)}</span></span>`;
}
function iterationRows(w,toggle='',detailed=false){
  const d=w.details,items=d.iterations?.length?d.iterations:d.iteration?[d.iteration]:[];
  const parallel=laneCount(w)>1,group=iterationSummary(d);
  if(!items.length)return visibleRows(w,w.lanes.length?w.lanes:w.batches.map(b=>b.label))
    .map((v,i)=>`<div class="lane">${i===0?toggle:''}${esc(v)}</div>`).join('');
  const phases={prepare:t('worker.prepare'),fold:t('worker.fold'),verify:t('worker.verify'),complete:t('worker.complete')};
  const shown=visibleRows(w,items);
  const segmented=shown.filter(p=>p.segment);
  const common=segmented.length&&segmented.length===shown.length&&shown.every(p=>p.segment_from===shown[0].segment_from&&
    p.segment_to===shown[0].segment_to&&p.segment===shown[0].segment&&p.segments===shown[0].segments&&p.pm1_phase===shown[0].pm1_phase);
  const header=segmented.length?`<div class="segment-heading">
    <span>${common?segmentRange(shown[0]):t('worker.segment')} · iter</span>
    <b>${t(common&&shown[0].pm1_phase==='b1'?'worker.build_b1':'worker.current_segment')} · ETA</b>
    <b>${t('worker.overall_estimate')} · ETA</b></div>`:'';
  const rows=shown.map((p,i)=>{
    const label=parallel?t('worker.lane')+show(p.lane??i+1):p.proof_phase?t('worker.proof'):t('worker.iteration');
    const parts=[];
    if(p.segment){
      const build=p.pm1_phase==='b1';
      const range=common?'':segmentRange(p)+(build?' · '+t('worker.build_b1'):'');
      const tag=!range||detailed?'':`<small title="${range}">S${p.segment_from==='0'?0:1}·${integer(p.segment)}/${integer(p.segments)}</small>`;
      const target=parallel&&!group?.bound?'B1 '+integer(p.target_b1):'';
      const note=[detailed?range:'',target].filter(Boolean).join('　');
      return `<div class="channel-row segmented" data-key="channel-${esc(p.lane??i+1)}">
        <b class="channel-id">${i===0?toggle:''}${label}</b><span class="channel-task">${show(p.number)}${tag}</span>
        <span class="channel-count">${build?t('worker.build_b1'):integer(p.done)+' / '+integer(p.total)}</span>
        <span class="channel-rate">${!build&&finite(p.iter_s)?integer(Math.round(p.iter_s))+' iter/s':dash}</span>
        ${segmentReading(p,false)}${segmentReading(p,true)}
        ${note?`<small class="channel-note">${note}</small>`:''}</div>`;
    }
    if(p.valid===false)parts.push(t('worker.awaiting_sample'));
    if(p.pm1_phase){
      if(p.pm1_phase==='b1')parts.push(t('worker.build_b1'));
      else if(p.old_b1)parts.push(p.pm1_phase==='finish_old'?t('worker.finish_previous_range'):t('worker.extend_b1'));
    }
    if(p.proof_phase)parts.push(Object.hasOwn(phases,p.proof_phase)?phases[p.proof_phase]:esc(p.proof_phase));
    if(p.level)parts.push(t('worker.level')+integer(p.level)+' / '+integer(p.power));
    if(p.resumed_levels)parts.push(t('worker.resumed')+integer(p.resumed_levels)+t('worker.levels'));
    const units=p.proof_phase==='prepare'?' bit':p.proof_phase==='fold'?'':' iter';
    const count=p.pm1_phase==='b1'?'':p.level_total>0?t('worker.in_level')+integer(p.level_done)+' / '+integer(p.level_total):
      present(p.total)?integer(p.done)+' / '+integer(p.total)+units:'';
    if(!parallel){
      if(count)parts.push(count);
      if(p.pm1_phase==='b1'&&finite(p.fraction))parts.push(pc(p.fraction));
      const scope=parts.join('　');
      if(p.level_total>0&&p.level_done<=p.level_total)
        return subProgress(label,scope,p.level_done/p.level_total,'',t('worker.level_progress'));
      return scope?`<div class="batch"><b>${label}</b><span>${scope}</span></div>`:'';
    }
    const bound=!group?.bound&&p.target_b1?'B1 '+(p.old_b1?integer(p.old_b1)+' → ':'')+integer(p.target_b1):'';
    const sampled=p.valid!==false;
    const fraction=sampled&&finite(p.fraction)&&p.fraction>=0&&p.fraction<=1?p.fraction:null;
    const eta=sampled?[[p.prepare_eta_s,t('worker.prepare_label')],[p.fold_eta_s,t('worker.fold_label')],[p.eta_s,'ETA ']]
      .find(([seconds])=>finite(seconds)&&seconds>=0):null;
    const speed=sampled&&p.pm1_phase!=='b1'&&finite(p.iter_s)&&p.iter_s>=0?integer(Math.round(p.iter_s))+' iter/s':dash;
    return `<div class="channel-row" data-key="channel-${esc(p.lane??i+1)}">
      <b class="channel-id">${i===0?toggle:''}${label}</b><span class="channel-task">${group?.type?'':show(p.type||d.type)+' '}${show(p.number)}</span>
      <span class="channel-bound">${bound}</span><span class="channel-count">${sampled&&count?count:dash}</span>
      <span class="channel-rate">${speed}</span>${progress(fraction)}<strong>${pc(fraction)}</strong>
      <span class="channel-eta">${eta?eta[1]+duration(eta[0]):dash}</span>
      ${parts.length?`<small class="channel-note">${parts.join('　')}</small>`:''}</div>`;
  }).join('');
  if(!parallel&&!segmented.length)return rows;
  const bounds=!group?.bound&&items.some(p=>!p.segment&&p.target_b1);
  return `<div class="channels"><div class="channel-grid${bounds?' with-bounds':''}${segmented.length&&!common&&!detailed?' mixed-segments':''}">${header}${rows}</div></div>`;
}
const transformKeys=['backend','fft_length','fft_description','polymult_isa','ntt_length'];
const memoryKeys=['memory_scope','used_bytes','budget_bytes'];
const executionGroups=[transformKeys,memoryKeys,['curve','param'],['bits']];
const curveGroups=[...executionGroups,['B1'],['B2'],['D'],['P'],['sigma']];
function commonExecution(w){
  const d=w.details,second=stage(w)===2;
  if(iterationTask(d)||!activeReading(w))return d;
  const rows=activeBatches(w),count=rows.length;
  const slots=second&&Number.isSafeInteger(d.curve_workers)&&d.curve_workers>1?d.curve_workers:0;
  if(!slots&&count<(second?1:2))return d;
  const copy={...d};
  const threads=d.threads_per_curve;
  if(slots||count>1){
    copy.parallel_layout=slots&&Number.isSafeInteger(threads)&&threads>0?
      slots+'×'+threads+'T':String(slots||count);
  }
  if(slots&&count>0&&count<slots)copy.active_slots=count+' / '+slots;
  if(!second||!count)return copy;
  if(count>1)for(const k of ['current','record','phase','phase_key','phase_eta_s','curve_elapsed_s','batch','batches'])delete copy[k];
  // Missing fields are not conflicts. Only promote a part-only value when
  // every active curve confirms it. Never infer a curve's sigma from another.
  for(const keys of curveGroups){
    let conflict=false;
    for(const key of keys){
      const values=rows.map(b=>b.details?.[key]).filter(present);
      if(count===1){
        if(values.length)copy[key]=values[0];
        continue;
      }
      const value=present(d[key])?d[key]:values[0];
      if(values.some(v=>String(v)!==String(value))||
         (key==='sigma'&&values.length<count)){
        conflict=true;break;
      }
      if(values.length===count)copy[key]=value;
    }
    if(conflict)for(const key of keys)delete copy[key];
  }
  // B2 uses a B1-relative label. A different B1 needs its own ratio.
  if(!present(copy.B1)&&rows.some(b=>present(b.details?.B1)))delete copy.B2;
  return copy;
}
function batchRange(b){
  if(!/^\d{1,20}$/.test(b.first)||!/^[1-9]\d{0,19}$/.test(b.count))return '';
  return b.first+(String(b.count)==='1'?'':'–'+String(BigInt(b.first)+BigInt(b.count)-1n));
}
function batchRows(w,d){
  if(d.pm1_stage2)return sectionProgress(w,false);
  const toggle=laneToggle(w,true);
  if(iterationTask(d)||laneCount(w)>1)return iterationRows(w,toggle);
  const second=stage(w)===2;
  const rows=visibleBatches(w).map((b,i)=>{
    const title=(i===0?toggle:'')+(second?t('worker.curve'):t('batch'));
    const v=b.details||{};
    if(second){
      const phase=phaseName(v);
      const step=v.batch&&v.batches?integer(v.batch)+' / '+integer(v.batches):'';
      const scope=[v.current?'#'+integer(v.current):esc(b.label),phase?esc(phase):'',step].filter(Boolean).join('　');
      const notes=[];
      if(present(v.sigma)&&!present(d.sigma))notes.push('σ '+show(v.sigma));
      for(const k of ['D','P'])if(present(v[k])&&!present(d[k]))notes.push(k+' '+integer(v[k]));
      const extras={};
      for(const keys of executionGroups){
        if(keys.some(k=>present(v[k])&&!present(d[k])))
          for(const k of keys)extras[k]=v[k]??d[k];
      }
      if(present(v.B1)&&!present(d.B1))notes.push('B1 '+integer(v.B1));
      if(present(v.B2)&&!present(d.B2)&&String(v.B2)!=='0')
        notes.push('B2'+workerB2(v.B1??d.B1,v.B2));
      const fields=setupFields(extras,true)+runtimeFields(extras,true,true);
      const phases=Array.isArray(b.phases)?b.phases.filter(x=>finite(x?.weight)&&x.weight>=0&&x.weight<=1).slice(0,32):[];
      const eta=finite(v.phase_eta_s)&&v.phase_eta_s>=0?t('worker.phase_eta')+duration(v.phase_eta_s):'';
      return (fields?`<div class="runtime-fields"><span class="line-key">#${integer(v.current??i+1)}</span>${fields}</div>`:'')+
        subProgress(title,scope,b.fraction,eta,notes.join('　'),phases);
    }
    const range=esc(batchRange(b)||b.curves);
    const eta=finite(b.eta_s)&&b.eta_s>=0?t('worker.batch_eta')+duration(b.eta_s):'';
    const scope=range?t('worker.curves_label')+range:esc(b.label);
    return !range&&String(b.label).includes('%')?
      `<div class="batch"><b>${title}</b><span>${scope}</span>${progress(b.fraction)}</div>`:
      subProgress(title,scope,b.fraction,eta,'',[],b.cpuPart?' cpu-batch':'');
  });
  if(w.lanes.length)rows.push(...visibleRows(w,w.lanes).map(v=>`<div class="lane">${esc(v)}</div>`));
  return rows.join('');
}
function expanded(w){
  const d=commonExecution(w),state=w.state_code,live=activeReading(w),empty=state==='empty';
  const history=empty||state==='stopped'||state==='paused'||state==='error';
  const runtime=runtimeFields(d,stage(w)===2,true);
  const summary=setupFields(d,true);
  const last=finite(w.fraction)&&w.progress_known!==false;
  const totalTime=finite(d.elapsed_s)&&d.elapsed_s>0?pair(t('worker.total_time'),duration(d.elapsed_s),'elapsed'):'';
  const recorded=history&&present(rate(w))&&(!d.pm1_stage2||Number(rate(w))>0)?pair(t('worker.last_rate'),(d.pm1_stage2?sectionTime(w):show(rate(w)))+' '+esc(w.rate_unit)):'';
  let info='';
  // The first visible row can be an alert, last task, setup or execution.
  const line=(key,value,cls='setup-line')=>{
    if(!value)return '';
    const fields=`<div class="${cls}"><span class="line-key">${key}</span>${value}</div>`;
    return !info&&totalTime?`<div class="first-line">${fields}${totalTime}</div>`:fields;
  };
  if(state==='error'||state==='restarting'){
    const reason=w.breaker?t('worker.restart_limit_reached'):w.old_driver?t('worker.incompatible_worker_version'):
      state==='restarting'?t('worker.retry_pending'):t('worker.see_event_log');
    info+=line(t('worker.alert'),pair('',reason)+(w.restarts?pair(t('worker.restarts_label'),integer(w.restarts)):''),'setup-line alert-line');
  }
  if(empty){
    if(w.last_completed){
      const total=present(d.total)&&String(d.completed)===String(d.total)?pair(t('worker.done'),integer(d.completed)+' / '+integer(d.total)):'';
      info+=line(t('worker.last_label'),total+recorded||esc(w.last_completed));
      if(summary||runtime)info+=`<details data-key="last-${w.id}"><summary>${t('worker.previous_execution')}</summary>${line(t('notice.task'),summary)}${line(t('worker.run'),runtime)}</details>`;
    }else info+=line(t('worker.config'),pair(t('worker.role'),'S'+stage(w))+(handoffLabel(d)?pair('S2 →',handoffLabel(d)):''));
  }else{
    const parallel=live&&parallelCount(w)>1;
    const task=summary||(parallel?pair('',show(d.number||workerType(w))):
      !live&&!d.number?pair('',t('worker.no_task')):'');
    info+=line(t('notice.task'),task);
    const resume=finite(d.resume_pct)&&history?pair(t('worker.resumed_at'),fmt(d.resume_pct)+'%'):'';
    const note=state==='paused'&&w.scheduled_pause?pair('',t('worker.scheduled_pause')):'';
    const lanes=live?batchRows(w,d):'';
    const run=runtime+recorded+resume+note||(parallel||!last&&live&&!lanes||state==='starting'?pair('',t('worker.awaiting_sample')):'');
    if(run)info+=line(history?t('worker.record'):t('worker.run'),run,'runtime-fields');
    else if(!info&&totalTime)info+=line(t('status'),esc(stateName(w)));
    if(lanes)info+=`<div class="run-lanes">${lanes}</div>`;
  }
  return `<div class="expanded">${info||line(t('status'),esc(stateName(w)))}${button('detail:'+w.id,t('worker.full_details'),'open','','link')}</div>`;
}
const showFocus=()=>ui.watchBoard&&ui.view==='overview'&&!!selected()&&!workerFiltered();
function focusBoard(w){
  const d=w.details;
  const [last,min,avg,max,count]=stats(w);
  const details=t('worker.full_details');
  return `<section class="watch-board s${stage(w)}" data-key="watch-${w.id}">
    <div class="watch-bar">${icon('clock')}<strong>${t('worker.selected_worker')}</strong>
      <b>${workerNo(w)}</b><span>${esc(taskName(w))}</span><div class="spacer"></div>
      ${sampleOptions()}${scaleButton()}${button('detail:'+w.id,details,'open',details,'link')}
      ${button('watchBoard:close',t('window.close')+' · '+t('worker.bottom_panel'),'close')}</div>
    <div class="watch-grid">
      <div class="watch-trace">
        <div class="chart-note"><span>${t('worker.history')}　/　${count||0}</span>
          <b>${show(last)} <small>${w.rate_unit}</small></b></div>
        ${workerPlot(w,'watch')}
        <div class="chart-stats"><span>${t('chart.min')}　${show(min)}</span><span>${t('chart.avg')}　${show(avg)}</span><span>${t('chart.max')}　${show(max)}</span></div>
      </div>
      <div class="watch-state">
        <div class="chart-note">${tag(w)}<strong>${esc(deviceName(w))}</strong>${status(w)}</div>
        <div class="parameters">
          ${pair(t('worker.engine'),show(engine(w)))}${!iterationTask(d)&&d.curve?pair(t('worker.curve'),curveName(d)):''}
          ${pair(t('worker.total_time'),duration(d.elapsed_s))}${pair(t('worker.eta_label'),show(w.eta))}
          ${pair(t('pn.count_progress'),integer(w.progress_lines))}
          ${pair(t('worker.last_update'),finite(w.sample_age_ms)?duration(w.sample_age_ms/1000):dash)}
        </div>
        <div class="watch-report">${show(w.task)}</div>
        ${batches(w)}
      </div>
    </div>
  </section>`;
}
function workerList(){
  const visible=filtered();
  if(!workers().length)return empty(t('worker.no_workers'),t('worker.waiting_for_a_workflow_snapshot'));
  if(!visible.length)return empty(t('worker.no_matching_workers'),button('resetFilter',t('worker.reset_filters'),'refresh',t('worker.reset_filters')));
  if(ui.view==='matrix')return `<div class="matrix ${visible.length<=4?'few':visible.length%4===0?'balanced':''}">${visible.map(matrixCell).join('')}</div>`;
  return `<div class="worker-list">${rowHeader(visible)}${visible.map(workerRow).join('')}</div>`+(showFocus()?focusBoard(selected()):'');
}
function matrixCell(w){
  const [last,min,avg,max,n]=stats(w);
  return `<article data-key="chart-${w.id}" class="chart-cell s${stage(w)} ${ui.selection===w.id?'selected':''} ${hitWorker===w.id?'just-hit':''}">
    <button class="chart-title" data-action="inspect:${w.id}"><b>${workerNo(w)}</b>${tag(w)}
      <strong>${esc(taskName(w))}</strong>${status(w)}${icon('open')}</button>
    <div class="chart-note"><span>${esc(deviceName(w))}</span>
      <b>${show(last)} <small>${w.rate_unit}</small></b></div>
    ${workerPlot(w,'matrix')}
    <div class="chart-stats"><span>${t('chart.min')} <b>${show(min)}</b></span><span>${t('chart.avg')} <b>${show(avg)}</b></span><span>${t('chart.max')} <b>${show(max)}</b></span>
       <span>n = ${n||0}</span></div></article>`;
}
function workerPicker(w){
  return button('move:-1',t('worker.previous_label'),'prev')+
   `<select aria-label="${t('common.worker')}" id="workerPick">${workers().map(v=>`<option value="${v.id}" ${v.id===w.id?'selected':''}>${workerNo(v)}　${esc(deviceName(v))}</option>`).join('')}</select>`+
   button('move:1',t('worker.next'),'next');
}
function reportComparison(w){
  const recent=w.history.slice(-20);
  const unit=w.rate_unit,digits=unit==='iter/s'?0:2;
  const average=(i)=>recent.slice(i,i+10).reduce((sum,n)=>sum+n,0)/10;
  // Never join two runs across a gap or compare incomplete windows.
  const ready=recent.length===20&&recent.every(finite);
  const before=ready?average(0):null,now=ready?average(10):null;
  const delta=before>0?(now-before)*100/before:null;
  const formatMean=v=>finite(v)?fmt(v,digits)+' '+unit:dash;
  const change=finite(delta)?(delta>.049?'+':'')+fmt(delta,1)+'%':dash;
  return `<div class="report-comparison" title="${t('worker.trend_window_hint')}">
    ${pair(t('pn.count_progress'),integer(w.progress_lines))}
    ${pair(t('worker.prior_10_avg'),formatMean(before))}
    ${pair(t('worker.last_10_avg'),formatMean(now))}
    ${pair(t('worker.mean_change'),change)}
  </div>`;
}
function detailsBody(w,full){
  const d=commonExecution(w);
  const names={ntt_type:t('metric.ntt_type'),ntt_bpw:'BPW',bpw:'BPW',ntt_graph_bits:'Graph',max_curves_in_memory:t('worker.max_curves'),
    phase:t('worker.phase'),current:t('worker.current'),record:t('worker.record'),cpu_impl:'CPU',ibdwt_isa:'ISA',
    simd_lanes:'SIMD',ibdwt_lanes:t('worker.ibdwt_lanes'),ibdwt_p:t('worker.fft_exponent'),threads:t('worker.threads'),performance_cores:'P',efficiency_cores:'E',smt:'SMT',
    active:t('worker.active_short'),iter_total:t('metric.iterations'),resume_pct:t('worker.resumed_label'),
    curve_elapsed_s:t('worker.curve_s'),phase_eta_s:t('worker.phase_eta_s')};
  const info=Object.entries(names).filter(([k])=>present(d[k])).map(([k,label])=>pair(label,show(k==='phase'?phaseName(d):d[k]))).join('');
  const [last,min,avg,max,count]=stats(w);
  const viewDetail=t('worker.task_details');
  const samples=t('worker.history');
  const title=(n,label)=>`<h3><span>${n}</span>${label}</h3>`;
  return `<div class="detail-body s${stage(w)} ${full?'full-detail':'side-detail'}" data-key="details-${w.id}">
    <section class="detail-summary">
      <div class="detail-heading"><b>${workerNo(w)}</b>${tag(w)}<strong>${esc(taskName(w))}</strong>${status(w)}${toggleRun(w,true)}</div>
      <p>${esc(deviceName(w))}　${show(executionName(d)||engine(w))}　${handoffLabel(d)}</p>
      <div class="big-meter"><b>${pc(w.fraction)}</b>${progress(w.fraction)}<span>${workProgress(w)}</span></div>
      <div class="parameters">
       ${pair('ETA',show(w.eta))}${pair(t('worker.total_time'),duration(d.elapsed_s))}
       ${d.pm1_stage2?pair('s/section',sectionTime(w)):pair('iter/s',integer(w.rate_unit==='iter/s'?w.rate:w.iterations))}${iterationTask(d)?'':pair('s/curve',show(w.speed))}
       ${pair(t('worker.tasks'),integer(w.done))}${pair(t('worker.hits_label'),integer(w.hits))}
       ${pair(t('worker.restarts_label'),integer(w.restarts))}
       ${pair(t('worker.last_update'),finite(w.sample_age_ms)?duration(w.sample_age_ms/1000):dash)}
      </div>
      ${full?reportComparison(w):''}
      ${w.settings_pending?`<p class="constraint">${t('workflow.pending_launch')}</p>`:''}
      ${w.breaker?`<p class="constraint">${t('worker.repeated_restarts_failed_stopped')}</p>`:''}
      ${w.duplicate_device?`<p class="constraint">${t('worker.device_shared_by_multiple_workers')}</p>`:''}
      ${w.old_driver?`<p class="constraint">${t('worker.unsupported_queue')}</p>`:''}
    </section>
    <section class="detail-trace">
      <div class="subbar">${title('01',samples)}<div class="spacer"></div>${full?'':sampleOptions()+scaleButton()}</div>
      <div class="chart-note"><span>${count||0} ${t('worker.samples')}</span><b>${show(last)} <small>${w.rate_unit}</small></b></div>
      ${workerPlot(w,'detail')}
      <div class="chart-stats"><span>${t('chart.min')}　${show(min)}</span><span>${t('chart.avg')}　${show(avg)}</span><span>${t('chart.max')}　${show(max)}</span></div>
    </section>
    <section class="detail-params">${title('02',viewDetail)}
      ${parameters(d,stage(w)===2)}<div class="parameters">${info}</div>${cpuWork(d)}
      <div class="task-desc">${show(w.task)} ${historyLink(d.number||w.task)}</div><small>${show(d.version)}</small>
    </section>
    <section class="detail-batch">${title('03',t(d.pm1_stage2?'worker.pm1_sections':'worker.batches_and_lanes'))}${batches(w,true)||`<p>${t('worker.no_batch_reported')}</p>`}</section>
    <section class="detail-journal">${full?distribution(w):''}<div class="event-heading">${title('04',t('worker.recent_events'))}
        ${onDesktop()?button('work:worker:'+w.id,t('worker.configure_worker'),'style',t('worker.settings'),'link')+button('console:'+w.id,t('worker.output'),'events',t('worker.output'),'link'):''}</div>
      <div class="log-scroll">${logLines(true,15,true)}</div></section>
  </div>`;
}
function inspector(w){
  return resizeHandle('detailWidth')+`<div class="subbar drawer-head">
    ${workerPicker(w)}<div class="spacer"></div>
    ${button('pin',t('worker.pin_alongside_sensors'),'pin','','',pref.pin)}
    ${button('detail:'+w.id,t('worker.full_detail'),'full')}
    ${button('dismiss',t('worker.close_details'),'close')}</div>`+
    `<div class="drawer-scroll">${detailsBody(w,false)}</div>`;
}
