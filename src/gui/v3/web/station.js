let windowMode=-1;
function captionButtons(){
  if(!native||windowMode===2||document.fullscreenElement)return '';
  const restore=windowMode===1;
  return `<div class="caption-actions" role="group" aria-label="${t('window.actions')}">
    ${button('caption:minimize',t('window.minimize'),'minimize')}
    ${button('caption:maximize',restore?t('window.restore'):t('window.maximize'),restore?'unmaximize':'maximize')}
    ${button('caption:close',t('window.close'),'close','','caption-close')}</div>`;
}
function setWindowState(mode,drag,hidden){
  if(ui.windowHidden!==hidden){
    ui.windowHidden=hidden;
    if(ui.ready)visibilityChanged();
  }
  if(hidden)return;
  windowMode=mode;
  root.dataset.frame=mode===2?'full':mode===1?'maximized':'floating';
  root.dataset.drag=String(drag);
  if(ui.ready)drawCommand();
}
function drawCommand(){drawMenuBar()}
function summaryItem(key,value,tone=''){
  const text=String(value).replace(/<\/?small>/g,'');
  const size=/^[\d,]{6,}$/.test(text)?' long':'';
  return `<div class="counter ${tone}${size}" title="${esc(key+' · '+text)}"><span>${key}</span><b>${value}</b></div>`;
}
function fleetSummary(items,hits){
  const metrics=[
    ['active','running',t('message.running')],['paused','paused',t('worker.paused')],
    ['stopped','stopped',t('status.stopped')],['empty','empty',t('worker.empty')],
    ui.offline||ui.stale?['unknown','unknown',t('stage2.source.unknown')]:['changing','starting',t('worker.changing')],['error','error',t('pn.bad_rows')],
    ['hits','hits',t('worker.hits')]
  ];
  return metrics.map(([key,code,label])=>{
    const count=key==='hits'?hits:items.filter(w=>matchesLife(w,key)).length;
    const value=integer(count)+(key==='active'?`<small> / ${items.length}</small>`:'');
    return `<button class="counter fleet-count" data-action="fleet:${key}" data-life="${code}" aria-pressed="${ui.filter===key}" title="${esc(label+' · '+count)}">
      <span>${label}</span><b>${value}</b></button>`;
  }).join('');
}
function banner(){
  const perf=ui.zone==='devices';
  const items=workers();
  const num=perf?'02':'01',title=perf?t('device.performance'):t('worker.title');
  const n=items.length, active=items.filter(running).length;
  const total=k=>items.reduce((a,w)=>a+(finite(w[k])?w[k]:0),0);
  const cpu=deviceBy('cpu'),ram=deviceBy('ram');
  const cards=perf?
    summaryItem('CPU',withUnit(cpu?.load,'%',0))+summaryItem('RAM',withUnit(ram?.load,'%',0))+
    summaryItem(t('nav.processors'),ui.devices.filter(d=>d.kind!=='memory').length)+
    summaryItem(t('nav.window'),pref.window+' s'):
    pref.workerStyle!=='classic'?fleetSummary(items,total('hits')):
    summaryItem(t('worker.active'),active+`<small> / ${n}</small>`,'on')+
    summaryItem(t('worker.attention'),items.filter(needsCare).length,'care')+
    summaryItem(t('worker.completed'),integer(total('done')))+
    summaryItem(t('worker.hits_label'),integer(total('hits')));
  const array=perf?ui.devices.map(d=>`<button data-key="p-${d.id}" data-action="device:${d.id}" aria-pressed="${ui.device===d.id}">${metricLabel(d)}<b>${withUnit(d.load,'%',0)}</b></button>`).join(''):
    items.map(w=>`<button data-key="node-${w.id}" data-action="locate:${w.id}" data-life="${lifecycle(w)}" class="s${stage(w)} ${w.state_mark}" aria-pressed="${w.id===ui.selection}" title="${esc(workerNo(w)+' / '+deviceName(w)+' / '+lifeLabel(w))}"><i></i><span>${pad(w.id)}</span></button>`).join('');
  return `<div class="sheet-title"><b>${num}</b><div><small>// ${perf?t('caption.performance'):t('caption.workers')}</small><h1>${title}</h1></div></div>
    <div class="counters">${cards}</div>
    <div data-key="art-${pref.theme}" class="visual${hitWorker?' hit-field':''}">${pref.theme==='day'?hexArt:starArt}${hitBadge()}</div>
    <div class="array ${perf?'hardware-array':n>32?'large-array':n>16?'medium-array':''}">
     <small>${perf?t('caption.utilization'):t('caption.worker_array')} <i></i> ${perf?timeOf(ui.lastMetric||Date.now()):pad(n)}</small>
     <div>${array}</div>
    </div>`;
}
// Original keeps the chapter banner. A has separate tabs. B/C combine tabs and tools in the workspace.
function workbenchLayout(){
  return ui.zone==='workers'&&onDesktop()&&!ui.snapshot.workflow?'original':pref.workbench;
}
function fusedBench(){
  const layout=workbenchLayout();
  return layout==='B'||layout==='C';
}
function pageNavigation(){
  let items,active,title;
  switch(ui.zone){
    case 'devices':
      title=t('device.performance');
      active=ui.clocks?'':'device:'+ui.device;
      items=[['device:all',t('device.all_devices'),'monitor'],...ui.devices.map(d=>
        ['device:'+d.id,metricLabel(d),'',ui.noSensors?dash:withUnit(d.load,'%',0),d.name])];
      break;
    case 'archive':
      title=t('nav.archive');
      active='archive:view:'+archiveState.view;
      items=[['archive:view:rows',t('nav.result_table'),'overview'],['archive:view:factors',t('nav.factor_atlas'),'star']];
      break;
    case 'workflow':
      title=t('nav.workflow');
      active=editor.query||editor.changedOnly?'':'edit:group:'+editor.group;
      items=flowGroups().map(([key,label,glyph])=>['edit:group:'+key,label,glyph]);
      break;
    case 'primenet':
      title='PrimeNet';
      items=pnTabs();
      active='pn:sub:'+pnState.subtab;
      break;
    default:return '';
  }
  const links=items.map(([action,label,glyph,reading,hint])=>button(action,hint||label,glyph,
    `<span>${esc(label)}</span>${reading?`<b>${reading}</b>`:''}`,'view-tab',action===active)).join('');
  return `<nav class="page-nav" aria-label="${title}">
    <div class="page-links${ui.zone==='primenet'?' pn-subtabs':''}">${links}</div>
  </nav>`;
}
function workerTabs(){
  const tabs=[['overview',t('nav.overview'),'overview'],['matrix',t('nav.timing_matrix'),'grid'],
    ['detail',t('nav.worker_details'),'detail'],['tasks',t('nav.tasks'),'queue']];
  const classic=workbenchLayout()==='original';
  return '<div class="tabs">'+tabs.map(([k,label,g],i)=>button('view:'+k,label,g,
    classic?`<small>01.${i+1}</small>${label}`:`<span>${label}</span>`,'view-tab',ui.view===k,k==='detail'&&!selected())).join('')+'</div>';
}
function workerActions(){
  const watch=t('worker.task_watch'),all=t('action.start_all'),stop=t('nav.safe_stop_all');
  return `<div class="operations">
    ${button('control:start:all',all,'play',`<span>${all}</span>`,'',null,!canSend('start','all'))}
    ${button('confirmStop',stop,'stop',`<span>${stop}</span>`,'',null,!canSend('stop','all'))}
    ${button('control:watch:'+(ui.snapshot.task_watch?'off':'on'),watch,'queue',`<span>${watch}</span>`,'',ui.snapshot.task_watch===true,!canSend('watch',ui.snapshot.task_watch?'off':'on'))}
  </div>`;
}
function workerUtilities(){
  const monitor=t('nav.sensors'),journal=t('notice.events'),history=t('nav.task_history');
  return `<div class="utilities">
    ${onDesktop()?button('console:0:tasks',history,'detail',`<span class="history-label">${history}</span>`):''}
    ${button('journal',journal,'events',`<span>${journal}</span>`,'',ui.logMax||pref.dock&&ui.view!=='detail')}
    ${button('rail',monitor,'right',`<span>${monitor}</span>`,'',pref.rail!=='hidden')}
  </div>`;
}
function headerMenu(key,label,glyph='',text='',cls=''){
  return `<button type="button" class="header-menu ${cls}" data-action="workerMenu:${key}"
    title="${esc(label)}" aria-label="${esc(label)}" aria-controls="workerMenu" aria-expanded="${workerPanel===key}">
    ${glyph?icon(glyph):''}${text}</button>`;
}
function workerTally(){
  const list=workers(),unknown=ui.offline||ui.stale;
  const active=list.filter(w=>matchesLife(w,'active')).length;
  const title=t('worker.status_and_worker_shortcuts');
  const label=unknown?t('stage2.source.unknown'):t('status.running');
  const status=`<i></i><b>${unknown?'—':active}<small> / ${list.length}</small></b><span>${label}</span>${icon('down')}`;
  let html=headerMenu('summary',`${title} · ${label} ${unknown?'—':active} / ${list.length}`,'',status,'tally'+(unknown?' lost':''));
  for(const [key,title,glyph] of [['empty',t('worker.empty'),'hollow'],['error',t('pn.bad_rows'),'fault'],
    ['warnings',t('worker.warnings'),'fault'],['hits',t('worker.hits'),'star']]){
    const n=key==='hits'?list.reduce((sum,w)=>sum+(finite(w.hits)?w.hits:0),0):list.filter(w=>matchesLife(w,key)).length;
    if(n)html+=button('fleet:'+key,`${title} · ${n}`,glyph,`<span>${title}</span><b>${integer(n)}</b>`,'flag-'+key,ui.filter===key);
  }
  return `<div class="worker-brief">${html}</div>`;
}
function workerBatch(visible){
  return onDesktop()?button('batch',t('worker.manage_filtered_workers'),'grid',`<span>${t('worker.batch')}</span>`,'manage',null,
    !visible.length||!!exitPanel||!available()||!ui.snapshot.control):'';
}
function workerListButtons(inMenu=false){
  const visible=filtered(),allOpen=visible.length&&visible.every(w=>ui.expanded.has(w.id)&&
    (!activeReading(w)||parallelCount(w)<2||ui.expandedLanes.has(w.id)));
  const anyOpen=visible.some(w=>ui.expanded.has(w.id));
  const expand=t('worker.expand_all'),fold=t('nav.collapse_all');
  const text=label=>`<span>${label}</span>`;
  return `<div class="list-buttons">
    ${workerBatch(visible)}
    ${inMenu||!allOpen?button('expand',expand,'expand',text(expand),'',null,!visible.length||allOpen):''}
    ${inMenu||anyOpen?button('fold',fold,'fold',text(fold),'',null,!anyOpen):''}
  </div>`;
}
function workerShortcuts(){
  const overview=ui.view==='overview'&&!ui.logMax;
  const matrix=ui.view==='matrix'&&!ui.logMax;
  const a=workbenchLayout()==='A',c=workbenchLayout()==='C';
  let html='';
  if(overview||matrix){
    if(!a)html+=headerMenu('search',t('nav.find_worker'),'search',ui.query?`<span>${esc(ui.query)}</span>`:`<em>${t('search')}</em><kbd>/</kbd>`,'worker-find');
    const active=ui.filter!=='all'||ui.stageFilter;
    const current=[ui.filter==='all'?'':workerStates()[ui.filter],ui.stageFilter?'S'+ui.stageFilter:''].filter(Boolean).join(' · ');
    if(!c||active||matrix)html+=headerMenu('filter',t('worker.filters')+(current?' · '+current:''),'funnel',current?`<span>${current}</span>`:`<em>${t('tools.filter')}</em>`,'worker-filter');
    if(workerFiltered())html+=button('resetFilter',t('worker.clear_filters'),'close','','clear-worker');
    if(matrix)html+=workerBatch(filtered());
    else if(!c)html+=workerListButtons();
  }
  if(!c&&!a)html+=workerUtilities();
  return `<div class="header-tools">${html}${headerMenu('more',t('nav.more_actions'),'dots')}</div>`;
}
function secondary(){
  if(ui.zone==='devices')return '';
  const lead=workerActions()+workerTabs(),space='<div class="spacer"></div>';
  if(!fusedBench())return lead+space+workerUtilities();
  const tools=ui.logMax?'':ui.view==='tasks'?taskToolbar():ui.view==='matrix'?sampleOptions()+scaleButton():
    ui.view==='detail'?workerTools():'';
  const context=tools?`<div class="worker-context">${tools}</div>`:space;
  return lead+workerTally()+context+workerShortcuts();
}
// Reuse the same assembly for a full draw, sensor refreshes and PrimeNet form edits.
function pageToolbar(){
  if(ui.zone==='workers')return ui.view==='tasks'?taskToolbar():workerTools();
  if(ui.zone==='tools')return toolLocation()+toolActions();
  const actions=ui.zone==='primenet'?pnToolbar():ui.zone==='devices'?deviceToolbar():workspaceTools();
  return (fusedBench()?pageNavigation():'')+actions;
}
function footer(){
  const individual=ui.preview?t('nav.demo_data_local_controls_only'):
    ui.monitor?t('nav.local_sensors_read_only'):
    onDesktop()?t('nav.desktop_native'):ui.authorized?t('nav.authorized'):t('nav.read_access_authorize_to_control');
  const status=ui.offline?t('nav.offline_last_snapshot_label'):ui.stale?t('nav.snapshot_stalled'):individual;
  const file=ui.snapshot.local?.path;
  const title=file?esc(file.split(/[\\/]/).at(-1)):'';
  const session=ui.authorized?t('nav.sign_out'):t('nav.authorize');
  return `<button class="connection ${ui.offline||ui.stale?'warn':''}" data-action="refresh" title="${t('nav.refresh_snapshot')}">${icon('network')}${ui.paused?t('nav.paused'):status}</button>
    ${!native&&!ui.preview&&!ui.monitor?button(ui.authorized?'logout':'login',session,ui.authorized?'exit':'lock',session,'session',null,ui.busy):''}
    ${file?button('work:edit',esc(file),'gear',title+(editor.changes.size?' *':''),'flow-shortcut'):''}
    <span class="desktop-note">${ui.zone==='primenet'?'PrimeNet · Esc '+t('worker.back'):ui.zone==='tools'?t('nav.toolkit_esc_to_return'):ui.zone==='workflow'?t('nav.select_a_field_for_help_ctrl_s_to_save'):ui.zone==='archive'?t('nav.click_a_record_for_details'):ui.zone==='workers'?t('nav.device_expands_row_opens_detail'):t('nav.hover_to_compare_click_to_lock')}</span>
    <div class="spacer"></div>${button('settings',t('appearance.open_look')+'  Ctrl+,','appearance',appearanceName()+' · '+appearanceMode(),'desktop-note look-shortcut')}
    <time>${icon('clock')}${ui.lastSeen?timeOf(ui.lastSeen):dash}</time>`;
}
function effectiveRail(width=id('columns').clientWidth){
  if(ui.zone!=='workers'||pref.rail==='hidden'||innerWidth<880)return 'hidden';
  if(ui.drawer){
    if(innerWidth<1050)return 'hidden';
    if(pref.pin)return innerWidth<1280?'mini':'wide';
    if(pref.layout==='cover')return 'hidden';
    if(pref.layout==='compact')return 'mini';
  }
  // Reserve a one-line worker row, including the scrollbar, in an automatic layout.
  if(pref.rail==='auto')return width-Math.min(pref.railWidth,width*.38)<805?'mini':'wide';
  return pref.rail;
}
function geometry(){
  const columns=id('columns'),width=columns.clientWidth;
  const rail=effectiveRail(width),drawer=ui.drawer&&ui.zone==='workers';
  const float=drawer&&(!pref.pin&&pref.layout==='float'||width<1060);
  const railWidth=rail==='wide'?clamp(pref.railWidth,253,Math.max(253,width*(drawer&&!float?.31:.38))):rail==='mini'?69:0;
  const space=width-railWidth;
  const inspectorWidth=drawer?Math.min(pref.detailWidth,Math.max(0,space-(space>=860?390:space<650?0:215))):0;
  const logShare=innerHeight<=600 ? .35 : .5;
  const logHeight=Math.min(pref.dockHeight,Math.max(92,columns.clientHeight*logShare));
  columns.dataset.rail=rail;columns.dataset.drawer=drawer?(float?'float':'side'):'none';
  columns.style.setProperty('--rail',railWidth+'px');
  columns.style.setProperty('--details',inspectorWidth+'px');
  columns.style.setProperty('--log',logHeight+'px');
  return rail;
}
function drawSensors(){
  for(const [key,plot] of charts)if(plot.stamps)charts.delete(key);
  if(ui.zone==='devices'){
    const layout=workbenchLayout();
    put('primary',navigation());
    if(layout==='original')put('banner',banner());
    else if(layout==='A')put('views',pageNavigation());
    put('tools',pageToolbar());
    put('sheet',devicesPage());
  }else if(!id('rail').hidden)put('rail',performanceRail(effectiveRail()));
  if(cursor)refreshCursor();
}
function draw(){
  if(!ui.ready)return;
  syncReportPolling();
  root.lang=activeLanguage?.code||(pref.lang==='zh'?'zh-CN':'en');
  root.dataset.titleFont=pref.titleFont;
  root.dataset.infoFont=pref.infoFont;
  root.dataset.workerStyle=pref.workerStyle;
  root.dataset.density=pref.density;
  root.dataset.nav=pref.nav;
  root.dataset.navStyle=navigationStyle();
  root.dataset.reference=String(pref.showReference);
  root.style.setProperty('--reference-width',pref.referenceWidth+'px');
  root.dataset.view=ui.zone==='workers'?ui.view:ui.zone;
  root.dataset.silent=String(pageHidden()||ui.paused);
  root.dataset.offline=String(ui.offline||ui.stale);
  const header=workbenchLayout();
  if(header==='original')delete root.dataset.header;
  else root.dataset.header=header;
  root.toggleAttribute('data-fused',fusedBench());
  drawCommand();
  put('primary',navigation());
  const toolsPage=ui.zone==='tools',kitSurface=toolsPage||ui.zone==='primenet';
  const workspace=kitSurface||ui.zone==='workflow'||ui.zone==='archive';
  const welcome=ui.zone==='workers'&&onDesktop()&&!ui.snapshot.workflow;
  put('banner',header!=='original'?'':kitSurface?kitBanner():workspace?workspaceBanner():banner());
  const performancePage=ui.zone==='devices',detail=ui.view==='detail';
  root.dataset.clocks=String(ui.clocks);
  if(toolsPage){
    id('toolNav').setAttribute('aria-label',t('tools.directory'));
    id('toolNav').dataset.expanded=String(kit.expanded);
  }
  setVisible('toolNav',toolsPage&&windowToolsVisible());
  put('toolNav',toolsPage?kitTabs():'');
  const views=toolsPage?'':header==='original'?(ui.zone==='primenet'?pageNavigation():workspace?workspaceTabs():secondary()):
    ui.zone==='workers'?secondary():header==='A'?pageNavigation():'';
  put('views',views);
  setVisible('views',!!views);
  const w=selected(),logs=!welcome&&!workspace&&!performancePage&&(ui.logMax||!detail&&pref.dock);
  const rail=geometry();
  syncSensorPanel(performancePage||rail!=='hidden');
  const max=logs&&ui.logMax;
  charts.clear();
  const toolbar=!max&&!welcome&&!(ui.zone==='workers'&&fusedBench());
  setVisible('tools',toolbar);setVisible('sheet',!max);
  setVisible('journal',logs);
  setVisible('inspector',ui.drawer&&!performancePage&&!!w);
  setVisible('rail',rail!=='hidden');
  id('columns').classList.toggle('maxlog',max);
  if(!max){
    put('tools',toolbar?pageToolbar():'');
    put('sheet',ui.zone==='primenet'?primeNetBody():toolsPage?kitBody():workspace?workspaceBody():welcome?welcomePage():performancePage?devicesPage():detail&&w?detailsBody(w,true):ui.view==='tasks'?taskBoard():workerList());
  }
  if(ui.zone==='archive'&&archiveState.view==='factors')mountAtlas();
  if(ui.zone==='workflow')positionWorkflow();
  if(ui.zone==='primenet'&&id('pnConfigForm'))pnBindSettings();
  if(logs)put('journal',journal());
  put('inspector',id('inspector').hidden?'':inspector(w));
  if(rail!=='hidden'){put('rail',performanceRail(rail));syncInstrument()}
  setVisible('foot',pref.statusBar);
  put('foot',footer());
  drawWorkerMenu();
  if(cursor)refreshCursor();
}
