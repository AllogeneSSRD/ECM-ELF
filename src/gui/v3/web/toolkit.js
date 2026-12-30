// PrimeNet reuses the local file viewer without changing the selected tool.
let kit;

const kitSection=()=>ui.zone==='primenet'?'net':kit.tab;
const kitNames=()=>[
  ['queue','queue',t('tools.queue_gen'),'WORKTODO'],
  ['prob','trends',t('probability.mode'),t('caption.probability')],
  ['order','grid',t('tools.group_order'),t('caption.group_order')],
  ['reports','archive',t('tools.reports'),t('caption.reports')],
  ['ui','toolkit',t('components'),t('caption.design_kit')]
];
const kitPage=()=>ui.zone==='primenet'?['net','globe','PrimeNet','PRIMENET']:
  kitNames().find(row=>row[0]===kit.tab)||kitNames()[0];
const kitTable=()=>({name:'',headers:[],rows:[],filter:'',query:'',sort:-1,desc:false,page:0,origin:'',summary:[],error:''});
function resetKit(){
  kit={tab:'queue',queue:kitTable(),net:kitTable(),reports:kitTable(),ui:kitTable(),gpu:[],index:0,
    drafts:new Map(),autoDrafts:new Map(),clockRequest:0,readingClocks:false,clockError:'',clocksLoaded:false,
    scope:1,busy:false,auto:false,from:null,expanded:true,glyph:'stack',size:24,percent:64};
  if(typeof resetGen==='function')resetGen();
  if(typeof resetProb==='function')resetProb();
  if(typeof resetOrder==='function')resetOrder();
  if(typeof resetPrimeNet==='function')resetPrimeNet();
}
resetKit();

function kitStats(){
  const k=kitSection(),table=kit[k]||kitTable();
  let stats='';
  if(k==='ui')stats=summaryItem(t('tools.icons'),Object.keys(paths).length)+summaryItem(t('tools.size'),kit.size+' px');
  else if(k==='prob'){
    if(probState.engine===1){
      const pr=probState.pm1.result;
      stats=summaryItem('P-1',pr&&!pr.error?fmt(pr.prob_combined*100,2)+'%':'—','on')+
        summaryItem('B1 / B2',pr&&!pr.error?probBoundText(pr.resolved_b1)+' / '+probBoundText(pr.resolved_b2):'—');
    }else{
      const tl=probState.result?.t_level,est=probState.result?.any_factor;
      stats=summaryItem(t('probability.short_chance'),est?.status==='available'?fmt(est.at_least_one*100,2)+'%':'—','on')+
        summaryItem('t-level',finite(tl?.total_level)?fmt(probDispLevel(tl.total_level,probState.levelDigits),1):'—');
    }
  }else if(k==='order'){
    const st=orderState.state;
    stats=summaryItem(t('worker.state'),st?.busy?t('message.running'):st?.succeeded?t('worker.done'):'—',st?.busy?'care':'on')+
      summaryItem(t('tools.files'),orderState.files.length);
  }else if(k==='queue'&&genState.mode==='generate'){
    const info=genInspectInput(genState.input);
    stats=summaryItem(t('pn.input_source'),info.tasks,'on')+
      summaryItem(t('tools.output'),genState.preview?.output_count??0);
  }else if(k==='net'&&pnWorkflowView()&&pnState.data){
    const d=pnState.data;
    stats=summaryItem(t('tools.runner'),d.enabled?d.runner_state.toUpperCase():t('tools.off'),d.runner_state==='running'?'on':'')+
      summaryItem(t('tools.jobs'),d.status?.jobs?.length||0)+
      summaryItem(t('tools.ready'),d.status?.outbox?.ready||'0');
  }else{
    stats=summaryItem(t('worker.records'),integer(reportTotal(table)),'on')+
      summaryItem(t('archive.matches_label'),integer(reportCount(table)));
  }
  return stats;
}
function kitBanner(){
  const stats=kitStats(),table=kit[kitSection()]||kitTable(),pn=ui.zone==='primenet';
  return `<div class="sheet-title"><b>${pn?'06':'05'}</b><div><small>// ${pn?t('caption.assignments'):t('caption.toolkit')}</small><h1>${pn?'PrimeNet':t('tools.toolkit')}</h1></div></div>
    <div class="counters">${stats}</div><div data-key="art-${pref.theme}" class="visual">${pref.theme==='day'?hexArt:starArt}</div>
    <div class="file-block"><small>${kitPage()[3]}</small><strong>${esc(table.name||kitPage()[2])}</strong></div>`;
}

const floatingTools=()=>innerWidth<970;
const windowToolsVisible=()=>kit.expanded||!floatingTools();
function toolLocation(){
  const label=kit.expanded?t('tools.collapse'):t('tools.expand');
  return `<button class="tool-location" data-action="kit:toggle" aria-controls="toolNav" aria-expanded="${kit.expanded}" title="${label}">
    ${icon('panel')}<span>${kitPage()[2]}</span>${icon('down')}</button>`;
}
function kitTabs(){
  const open=kit.expanded;
  const name=open?t('tools.collapse'):t('tools.expand');
  return `<div class="tool-nav-head"><strong>${t('tools.directory')}</strong>${button('kit:toggle',name,open?'left':'right')}</div>
    ${kitNames().map(([key,glyph,title])=>`${key==='reports'?'<hr>':''}${button('kit:tab:'+key,title,glyph,
      `<span>${title}</span>`,'tool-entry',kit.tab===key)}`).join('')}`;
}
function toolAuthGate(title,sub){
  return empty(title,`<p>${esc(sub)}</p>`+button('login',t('nav.authorize'),'lock',t('tools.authorize'),'ink-button'));
}
function toolActions(){
  const table=kit[kitSection()];
  const back=button('kit:back',t('worker.back_label'),'back','','tool-return');
  const controls=kitToolbar();
  if(workbenchLayout()==='original')return back+controls;
  const name=table?.origin==='file'?table.name:'';
  return `${back}${controls}
    ${name?`<span class="tool-file" title="${esc(name)}">${esc(name)}</span>`:''}
    <div class="inline-stats">${kitStats()}</div>`;
}
function queueSource(){
  if(!flowReady()||!hasHostTools())return '';
  if(!canUseTools())return button('login',t('tools.authorize'),'lock',t('nav.authorize')+' · Worktodo');
  return `<select id="kitWorker" aria-label="${t('common.worker')}" title="${t('tools.queue_source')}" ${kit.busy?'disabled':''}>
    ${workers().map(w=>`<option value="${w.id}" ${kit.scope===w.id?'selected':''}>${workerNo(w)} · ${esc(deviceName(w))}</option>`).join('')}</select>
    ${button('kit:refresh',t('tools.queue_source'),'refresh',t('tools.from_workflow'),'',null,kit.busy||!workers().length)}`;
}
function kitToolbar(){
  const k=kitSection(),a=kit[k]||kitTable();
  if(k==='ui')return `${search('kitQuery',a.query,t('tools.find_icon'))}
    ${group('kit:size',[16,20,24,32,48].map(n=>[n,n+' px']),kit.size)}
    <div class="spacer"></div>${button('theme',t('tools.switch_theme'),'style',t('tools.theme'))}`;
  if(k==='prob')return `${group('prob:engine',[[0,'ECM'],[1,'P-1']],probState.engine)}
    ${canUseTools()&&flowReady()?button(probState.engine===1?'prob:pm1ImportModal':'prob:importModal',t(probState.engine===1?'probability.pm1.import_queue':'tools.import_ecm_from_queue'),'open',t('tools.import_queue')):''}
    ${canUseTools()?button('prob:calc',t('tools.calculate_now'),'play',t('tools.calculate'),'ink-button',null,probState.engine===1?probState.pm1.busy:probState.busy):''}
    ${canUseTools()?button('prob:auto',t('probability.auto'),'clock',t('tools.auto_label'),'',probState.autoCalc):''}
    ${canUseTools()?probHeightControl():''}<div class="spacer"></div>`;
  if(k==='order')return `<span class="workspace-note">${icon('grid')} GMP · PARI · Elkies · GP</span><div class="spacer"></div>
    ${canUseTools()?button('order:refreshFiles',t('tools.refresh'),'refresh',t('archive.refresh')):''}`;
  if(k==='queue'){
    const modeSwitch=group('gen:mode',[['generate',t('tools.generator')],['inspect',t('tools.inspect')]],genState.mode);
    if(genState.mode==='generate')return `${modeSwitch}<div class="spacer"></div>
      <span class="workspace-note">ECM · PRP · P-1 / Pfactor</span>`;
    const opts=a.options||(a.options=[...new Set(a.rows.map(r=>r.tag).filter(Boolean))].sort());
    return `${modeSwitch}
      ${queueSource()}
      ${button('kit:open',t('tools.open_file'),'open',t('tools.open'),'ink-button')}
      ${button('kit:paste',t('tools.paste_text'),'copy',t('tools.paste'))}
      ${opts.length?`<select id="kitFilter" aria-label="${t('tools.filter')}"><option value="">${t('tools.all_types')}</option>
        ${opts.map(v=>`<option ${v===a.filter?'selected':''} value="${esc(v)}">${esc(v)}</option>`).join('')}</select>`:''}
      <div class="spacer"></div>${search('kitQuery',a.query,t('tools.find_in_rows'))}
      ${button('kit:export',t('tools.export_matches'),'down',t('archive.export'),'',null,!kitRows(a).length)}
      ${button('kit:clear',t('tools.clear_view'),'close','','',null,!a.name&&!a.error)}`;
  }
  return `${button('kit:open',t('tools.open_file'),'open',t('tools.open'),'ink-button')}
    ${window.showOpenFilePicker?button('kit:linkReport',t('tools.report_link_hint'),'refresh',t('tools.report_link')):''}
    ${button('kit:paste',t('tools.paste_text'),'copy',t('tools.paste'))}
    ${a.source&&!a.phase&&!a.error?button('kit:reverse',a.desc?t('tools.forward_rows'):t('tools.reverse_rows'),'sort',a.desc?t('tools.forward_rows'):t('tools.reverse_rows'),'',a.desc):''}
    <div class="spacer"></div>${a.indexing?'':search('kitQuery',a.query,t('tools.find_in_rows'))}
    ${button('kit:export',t('tools.export_matches'),'down',t('archive.export'),'',null,!!a.phase||!!a.error||!reportCount(a))}
    ${button('kit:clear',t('tools.clear_view'),'close','','',null,!a.name&&!a.error)}`;
}

function queueTable(text){
  const a=kitTable(),seen=new Set(),sections=new Set();
  let section='—',duplicates=0,comments=0;
  a.headers=['#',t('common.worker'),t('type'),t('tools.flag'),t('tools.queue_text')];
  for(const [n,raw] of text.split(/\r\n?|\n/).entries()){
    const line=raw.trim();
    if(!line)continue;
    const group=line.match(/^\[\s*Worker\s*#?\s*(\d+)\s*\]$/i);
    if(group){section='W'+group[1].padStart(2,'0');sections.add(section);continue}
    const comment=/^(;|#|\/\/)/.test(line);
    const type=comment?t('tools.comment'):line.match(/^([a-z0-9_-]{1,40})\s*=/i)?.[1]||t('tools.other');
    const key=section+'\n'+line,repeat=!comment&&seen.has(key);
    if(comment)comments++;else seen.add(key);
    if(repeat)duplicates++;
    a.rows.push({tag:type,cells:[String(n+1),section,type,repeat?t('tools.duplicate'):'—',raw],warn:repeat});
  }
  a.summary=[[t('caption.worker'),sections.size],[t('tools.comments'),comments],[t('tools.repeated_in_section'),duplicates]];
  return a;
}
function primeTable(data,host){
  if(!data||!Array.isArray(data.jobs)||data.jobs.length>50000)throw Error(t('tools.choose_a_primenet_status_json_file'));
  const a=kitTable();
  a.headers=[t('common.worker'),t('notice.queue'),t('target'),t('primenet.phase'),t('tools.reported'),'ETA',t('tools.flag')];
  const clean=v=>['string','number'].includes(typeof v)&&String(v).length<=96?String(v)||'—':'—';
  a.rows=data.jobs.map(job=>{
    const tag=clean(job?.phase),warn=!!(job?.reason||job?.failed||job?.error);
    return {tag,warn,cells:[job?.worker,job?.queue_worker||job?.worker,job?.exponent,tag,job?.reported_percent,job?.reported_eta,
      job?.reason||(warn?t('worker.error_label'):'')].map(clean)};
  });
  a.summary=[[t('source'),host?data.transport:t('caption.file')],...(host?[[t('tools.sync_setting'),data.enabled?t('enabled'):t('workflow.off')]]:[]),[t('tools.updated'),clean(host?data.time:data.summary?.time)],
    [t('tools.mode'),clean(data.communication_mode)],[t('pn.registered'),String(data.registered)==='1'?t('tools.yes'):String(data.registered)==='0'?t('tools.no'):'—'],
    [t('tools.ready_label'),clean(data.outbox?.ready??0)],[t('pn.accepted'),clean(data.outbox?.accepted??0)],
    [t('tools.issues'),host?data.issues:(data.issues?.length||0)]];
  return a;
}

function kitCell(a,i,value){
  if(a.structured&&i===4)return reportLevelName(value);
  if(a===kit.queue&&i===4)return taskSummary(value);
  if(a===kit.reports&&/^B[12]$/i.test(a.headers[i].trim()))return boundText(value);
  return value;
}
function kitRows(a){
  if(a.source)return a.rows;
  if(a.matches)return a.matches;
  const q=a.query.trim().toLowerCase();
  const rows=a.rows.filter(r=>(!a.filter||a.filter===r.tag)&&reportMatch(a,r.cells,q));
  if(a.sort>=0){
    const compare=new Intl.Collator(undefined,{numeric:true});
    rows.sort((r,s)=>(a.desc?-1:1)*compare.compare(r.cells[a.sort]||'',s.cells[a.sort]||''));
  }
  return a.matches=rows;
}
function kitCellPreview(a,i,value,row){
  const display=value&&value.length>1024?value.slice(0,1024)+'…':value;
  return `<td><button data-action="kit:row:${row}" title="${esc(display||'')}">${esc(kitCell(a,i,display||'—'))}</button></td>`;
}
function kitTableBody(tab){
  const a=kit[tab],rows=kitRows(a),local=canUseTools()&&flowReady();
  const notes={
    queue:t('tools.inspect_file_hint'),
    net:t('tools.inspect_status_hint'),
    reports:a.name?t('tools.report_hint'):t('tools.report_local')
  };
  const pageSize=kitPageSize,pages=Math.max(1,Math.ceil(reportCount(a)/pageSize));
  a.page=clamp(a.page,0,pages-1);
  const start=a.source?0:a.page*pageSize;
  const columns=a.structured?a.headers.slice(0,-1):a.headers;
  return `<section class="kit-view" data-key="tool-${tab}">
    ${tab==='reports'?reportSources(a):''}
    <div class="kit-strip">${tab==='reports'?reportFormat(a):''}
    ${tab==='queue'&&a.origin==='host'?`<span class="kit-source" title="${esc(a.name)}">${t('tools.from_workflow')}<b>W${pad(a.scope)} · ${esc(a.name)}</b></span>`:''}
    ${a.summary.map(([key,val])=>`<span>${esc(key)}<b>${esc(val)}</b></span>`).join('')}
    ${tab==='reports'&&a.resume?reportControls(a):`<small>${a.source?t('tools.search_note'):esc(notes[tab])}</small>`}</div>
    ${a.structured&&!a.indexing?reportFilters(a):''}
    ${a.error?`<p class="kit-alert" role="alert">${esc(a.error)}</p>`:''}
    ${a.phase?`<div class="read-progress" role="status"><span>${a.phase}</span><strong>${a.percent}%</strong>${progress(a.percent/100)}
      ${a.job===reportPage?'':button('kit:cancelReport',t('pn.cancel'),'close',t('pn.cancel'))}</div>`:
      !a.name&&tab==='reports'?reportLanding():
      !a.name?`<div class="kit-landing">${icon(kitPage()[1])}<small>${tab==='net'?'06':'05'}　/　${kitPage()[3]}</small>
      <h2>${kitPage()[2]}</h2><p>${t('tools.drop_file_hint')}　UTF-8 · ≤ 4 MiB</p>
      <div>${local&&tab==='queue'?button('gen:mode:generate',t('tools.open_worktodo_generator'),'play',t('generator')):''}
      ${local?button('kit:refresh',t('tools.from_workflow'),'refresh',t('tools.from_workflow'),'',null,kit.busy):''}
      ${button('kit:open',t('tools.open'),'open',t('tools.open'),'ink-button')}</div></div>`:
      a.error?'':!rows.length?empty(t('tools.no_matching_rows')):
      `<div class="kit-grid" data-key="table-${a.page}"><table class="kt-${tab}${a.structured?' kt-events':''}"><thead><tr>
        ${columns.map((h,i)=>`<th>${a.source?`<span>${esc(h)}</span>`:button('kit:sort:'+i,h,'',esc(tab==='queue'&&i===4?t('tools.task_summary'):h)+(a.sort===i?(a.desc?' ↓':' ↑'):''))}</th>`).join('')}
        </tr></thead><tbody>${rows.slice(start,start+pageSize).map((r,n)=>`<tr class="${r.warn?'kt-warn':''}"${a.structured?` data-level="${r.cells[4]}"`:''}>
        ${columns.map((_,i)=>kitCellPreview(a,i,r.cells[i],n+start)).join('')}</tr>`).join('')}</tbody></table></div>
        ${tab==='reports'?reportPager(a,pages):`<div class="page-controls">${button('kit:prev',t('archive.previous'),'prev','','',null,!a.page)}
        <b>${a.page+1} / ${pages}</b>${button('kit:next',t('archive.next'),'next','','',null,a.page+1>=pages)}</div>`}`}
    </section>`;
}

function kitBody(){
  if(kit.tab==='queue'&&genState.mode==='generate')return genBody();
  if(kit.tab==='prob')return probBody();
  if(kit.tab==='order')return orderBody();
  if(kit.tab==='ui')return designPage();
  return kitTableBody(kit.tab);
}

function designPage(){
  const keys=Object.keys(paths).filter(k=>k.includes(kit.ui.query.toLowerCase()));
  const states=[t('normal'),t('hover'),t('pressed'),t('tools.disabled'),t('focus'),t('selected')];
  return `<section class="kit-layout"><aside class="kit-side">
    <small>05.6　 /　 ${t('caption.components')}</small><h2>${t('components')}</h2>
    <div class="kit-emblem">${icon(kit.glyph)}</div><strong>${kit.glyph}</strong>
    ${button('kit:copyIcon',t('tools.copy_icon_name'),'copy',t('tools.copy_name'))}
    <h3>${t('tools.current_theme')}</h3><div class="kit-swatches">
    ${[t('kit.signal'),t('common.stage1'),t('common.stage2'),t('kit.warning')].map(v=>`<span>${v}</span>`).join('')}</div>
    <small>${t('tools.preview_only')}</small>
    <input id="kitProgress" type="range" min="0" max="100" value="${kit.percent}" aria-label="${t('kit.demo_progress')}">
    <div class="kit-progress">${progress(kit.percent/100)}<b>${kit.percent}%</b></div>
    </aside><article class="kit-main">
      <h3>01　/　${t('tools.control_states')}</h3>
      <div class="kit-states">${states.map((v,i)=>button('kit:demo',v,kit.glyph,v,'',i===5,i===3)).join('')}</div>
      <h3>02　/　${t('tools.vector_icons')}　·　${keys.length}</h3>
      <div class="kit-icons s${kit.size}">${keys.map(k=>button('kit:icon:'+k,k,k,k,'',kit.glyph===k)).join('')||empty(t('tools.no_icons'))}</div>
    </article></section>`;
}

function clockRange(g){
  const savedRange=g.saved_low&&g.saved_high?{low:g.saved_low,high:g.saved_high}:null;
  const fallback=savedRange||{low:g.low||g.min,high:g.high||g.max};
  const range=kit.drafts.get(g.uuid)||fallback;
  if(!Number.isInteger(range?.low)||!Number.isInteger(range?.high)||range.low<g.min||range.high>g.max||range.low>range.high)
    return {low:clamp(fallback.low||g.min,g.min,g.max),high:clamp(Math.max(fallback.high||g.max,fallback.low||g.min),g.min,g.max)};
  return range;
}
function clockAuto(g){
  if(kit.autoDrafts.has(g.uuid))return kit.autoDrafts.get(g.uuid);
  return !!(g.auto_enabled||g.saved_auto);
}
const clockReasonLabel=r=>({
  startup:t('tools.startup_auto_apply'),hourly:t('tools.hourly_check'),
  deviation:t('tools.5s_deviation_recovery'),manual:t('tools.manual_apply'),
  reset:t('tools.reset_to_defaults')
})[r]||r||'—';

function clockFailureText(g,elevated){
  const action=g.action==='query'?t('tools.query_driver'):g.action==='auto'?t('tools.auto_clock_policy'):
    g.action==='apply'?t('tools.apply_range'):clockReasonLabel(g.action);
  const range=g.id&&g.low&&g.high?' '+g.low+'–'+g.high+' MHz':'';
  const hint=g.error===4&&elevated?t('gpu.clock_denied_admin'):t(g.hint||'gpu.clock_failed');
  const driver=g.error?'NVML '+g.error+(g.detail?' · '+g.detail:''):'';
  return ['GPU '+g.index+' · '+action+range,hint,driver].filter(Boolean).join(' — ');
}
function clockStatus(g){
  const active=g.auto_enabled;
  const outside=active&&!kit.clockError&&finite(g.deviation_mhz)&&g.deviation_mhz!==0&&
    finite(g.deviation_ms)&&g.deviation_ms>=0;
  const at=finite(g.last_applied_ms)?new Date(g.last_applied_ms):null;
  const time=at&&finite(at.getTime())?`<time title="${esc(at.toLocaleString())}">${timeOf(at.getTime())}</time>`:'';
  const delta=outside?(g.deviation_mhz>0?'+':'')+g.deviation_mhz+' MHz':'';
  // Count only observed samples. A paused or stale page cannot advance a policy.
  const seconds=outside?(Math.floor(g.deviation_ms/100)/10).toFixed(1):'';
  return `<div class="clock-status">
    <div class="tool-badges">
      ${active?`<span class="pill ok">${t('tools.auto_active')} · ${g.auto_low}–${g.auto_high} MHz</span>`:`<span class="pill">${t('tools.manual')}</span>`}
      ${outside?`<span class="pill warn clock-deviation">${t('tools.clock_outside')} ${delta} · ${seconds}${g.deviation_fired?' s · '+t('tools.clock_triggered'):' / 5 s'}
        <progress aria-label="${t('tools.clock_outside')}" max="5000" value="${Math.min(5000,g.deviation_ms)}"></progress></span>`:''}
    </div>
    <div class="clock-last">${icon('clock')}${t('tools.clock_last_apply')}<b>${esc(clockReasonLabel(g.last_reason))}</b>${time}</div>
  </div>`;
}
function clockPage(){
  if(!canUseTools()){
    if(hasHostTools())return toolAuthGate(t('tools.authorize_to_manage_gpu_clocks'),
      t('tools.clock_auth_hint'));
    return empty(t('tools.host_clock_control_unavailable'),
      t('tools.see_performance_for_live_telemetry'));
  }
  const g=kit.gpu.find(d=>d.index===kit.index);
  if(!kit.clocksLoaded&&!kit.clockError)return empty(t('device.awaiting_sensors'));
  if(!g&&kit.clockError)return empty(esc(kit.clockError));
  if(!g)return empty(t('tools.no_nvidia_devices_available'),
    t('tools.see_performance_for_live_telemetry'));
  const range=clockRange(g),auto=clockAuto(g),valid=g.min>0&&g.max>=g.min&&!!g.uuid,locked=g.busy||kit.busy||!!kit.clockError;
  const label=t('tools.query_driver');
  const sourceTag=g.smi_range?'nvidia-smi':g.pstate_range?'NVML P-State':'NVML';
  return `<section class="kit-layout"><aside class="kit-side">
    <small>02　 /　 ${t('caption.gpu_control')}</small><h2>${t('tools.devices_label')}</h2>
    ${kit.gpu.map(d=>button('kit:gpuSelect:'+d.index,d.name,'gpu',
      `GPU ${d.index} · ${esc(d.name)}${d.auto_enabled?' ★':''}`,'',d===g)).join('')}
    <div class="tool-card">
      <small>${t('tools.auto_clock_policy')}</small>
      <p class="tool-hint">${t('tools.clock_policy_hint')}</p>
      <p class="tool-hint">${g.elevated?t('gpu.admin'):t('gpu.standard')}</p>
    </div></aside>
    <article class="kit-main" data-key="gpu-${g.index}">
    <div class="tool-card-head">
      <div><small>NVIDIA　 /　 GPU ${g.index}</small><h2>${esc(g.name)}</h2></div>
      ${clockStatus(g)}
    </div>
    <p class="tool-mono">${esc(g.uuid||'—')}</p>
    ${kit.clockError?`<p class="kit-alert" role="alert">${t('device.stale')} · ${esc(kit.clockError)}</p>`:''}

    <div class="kpi-row">
      <div class="kpi accent"><span>${t('tools.live_sm_clock')}</span><b>${finite(g.live_sm_mhz)?g.live_sm_mhz+' MHz':'—'}</b></div>
      <div class="kpi"><span>${t('tools.mem_clock')}</span><b>${finite(g.live_mem_mhz)?g.live_mem_mhz+' MHz':'—'}</b></div>
      <div class="kpi"><span>${t('tools.power_temp')}</span><b>${finite(g.live_power_w)?fmt(g.live_power_w,1)+' W':'—'} · ${finite(g.live_temp_c)?g.live_temp_c+'°C':'—'}</b></div>
      <div class="kpi"><span>${t('tools.saved_in_toml')}</span><b>${g.saved_low?g.saved_low+'–'+g.saved_high+' MHz':'—'}</b><small>${g.saved_auto?t('tools.with_auto'):''}</small></div>
    </div>

    <div class="kit-strip">${button('kit:query',label,'refresh',g.busy?t('pn.pending'):label,'',null,locked)}
    <span>${t('tools.supported')} (${sourceTag})<b>${valid?g.min+' – '+g.max+' MHz':'—'}</b></span>
    <span>${t('tools.last_accepted')}<b>${g.restored?t('tools.driver_defaults'):g.low?g.low+' – '+g.high+' MHz':'—'}</b></span></div>

    ${g.error?`<p class="kit-alert" role="alert">${esc(clockFailureText(g,g.elevated))}</p>`:''}
    ${!g.profiles_valid?`<p class="kit-alert">${t('tools.invalid_clock_ranges')}</p>`:''}

    ${valid?`<h3>${t('tools.graphics_clock_limits_automation')}　/　MHz</h3>
    ${['low','high'].map((key,i)=>`<label class="kit-clock"><b>${i?t('tools.max'):t('tools.min')}</b>
    ${['range','number'].map(type=>`<input data-bound="${key}" type="${type}" min="${g.min}" max="${g.max}" value="${range[key]}" ${locked?'disabled':''}>`).join('')}</label>`).join('')}
    <label class="tool-check gpu-auto-check"><input type="checkbox" id="kitClockAuto" ${auto?'checked':''} ${locked?'disabled':''}>
      ${t('tools.confirm_clock_policy')}</label>`:''}

    <p>${t('tools.save_clock_hint')}</p>
    <div class="kit-states">
    ${button('kit:saveRange',t('tools.save_to_workflow'),'pin',t('tools.save_to_workflow'),'',null,locked||!valid||!g.workflow_ready||!g.profiles_valid)}
    ${button('kit:reset',t('tools.reset_to_driver_defaults'),'refresh',t('tools.reset_to_defaults_label'),'',null,locked||!g.reset)}
    ${button('kit:apply',t('tools.apply_range'),'check',t('tools.apply_range'),'ink-button',null,locked||!valid||!g.apply)}</div></article></section>`;
}

function enterKit(){
  if(!canUseTools())return;
  if(kit.tab==='queue'&&genState.mode==='generate'&&flowReady()&&!genState.loaded)loadGenInfo();
  if(kit.tab==='prob'&&!probState.result&&!probState.busy)runProbCalc();
  if(kit.tab==='order')loadOrderState(true);
}
function leaveKit(){
  const from=kit.from;
  moveToZone(from?.zone||'workers',from?.device);
  if(from?.clocks){
    ui.clocks=true;draw();kitRead('list');
  }
  if(from?.zone!=='workers')id('sheet').scrollTop=from?.top||0;
}
function refreshKit(){
  if(kit.busy||popup.open||!canUseTools())return;
  if(ui.clocks){kitRead('list');return}
  if(kit.tab==='order'&&orderState.busy)loadOrderState(false);
}
function validateKitText(text){
  if(text.length>4194304||new Blob([text]).size>4194304||text.includes('\0')||text.split(/\r\n?|\n/,50001).length>50000)
    throw Error(t('tools.use_utf_8_text_up_to_4_mib_and'));
  return text.replace(/^\uFEFF/,'');
}
function kitAccept(a,name,origin){
  const k=kitSection(),prev=kit[k];
  if(prev.name===name&&prev.origin===origin&&prev.scope===a.scope){
    for(const field of ['query','page','desc'])a[field]=prev[field];
    if(prev.sort<a.headers.length)a.sort=prev.sort;
    if(a.rows.some(r=>r.tag===prev.filter))a.filter=prev.filter;
  }else id('sheet').scrollTop=0;
  if(origin!=='host'&&k==='net'){kit.auto=false;pnState.subtab='overview'}
  kit[k]=Object.assign(a,{name,origin});
  if(k==='net')schedulePnPoll();
  draw();
}
function kitImport(text,name){
  const k=kitSection();
  if(k==='reports')return openReport(new Blob([text]),name);
  text=validateKitText(text);
  const table=k==='queue'?queueTable(text):primeTable(JSON.parse(text),false);
  kitAccept(table,name,'file');
}
function pickKitFile(k){
  // Keep the input connected across live redraws, including while WebView2
  // is waiting for the native picker. Open it in the original click gesture.
  const picker=id('kitFileInput'),owner=kit,mode=genState.mode;
  picker.accept=k==='net'?'.json':k==='reports'?'.log,.txt,.jsonl,.csv,.tsv,.ini':'.txt,.ini,.worktodo,.csv,.tsv,.log,.jsonl';
  picker.value='';
  picker.onchange=()=>{
    const file=picker.files[0];
    picker.value='';
    if(kit===owner&&kitSection()===k&&(k!=='queue'||mode===genState.mode))kitFile(file);
  };
  if(picker.showPicker)picker.showPicker();
  else picker.click();
}
async function kitFile(file){
  const owner=kit,k=kitSection();
  try{
    if(!file)return;
    if(k==='reports')return openReport(file,file.name);
    if(file.size>4194304)throw Error(t('tools.file_exceeds_4_mib'));
    const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    if(kit===owner&&k===kitSection()){
      if(k==='queue'&&genState.mode==='generate'){genState.input=validateKitText(text);draw()}
      else kitImport(text,file.name);
    }
  }catch(e){toast(e.message)}
}
async function kitRead(action='',body={}){
  if(!canUseTools()||kit.busy)return;
  const owner=kit,k=ui.clocks?'gpu':kit.tab,scope=kit.scope;
  // Passive clock reads must never disable a field being edited or swallow
  // an explicit command. A newer operation supersedes any outstanding list.
  const passive=k==='gpu'&&(!action||action==='list');
  if(passive&&owner.readingClocks)return;
  const ticket=k==='gpu'?++owner.clockRequest:0;
  const queue=owner.queue;
  const same=()=>kit===owner&&(k==='gpu'?ui.clocks&&ticket===owner.clockRequest:kitSection()===k&&kit.scope===scope&&kit.queue===queue);
  if(passive)owner.readingClocks=true;
  else owner.busy=true;
  if(k==='queue'||action&&action!=='list')draw();
  try{
    if(k==='gpu'){
      const cards=await toolCall('clocks','POST',{action:action||'list',index:kit.index,...body});
      if(owner!==kit||owner.clockRequest!==ticket)return;
      if(!Array.isArray(cards))throw Error(t('device.telemetry_unavailable'));
      kit.gpu=cards;kit.clocksLoaded=true;kit.clockError='';
      if(!cards.some(d=>d.index===kit.index))kit.index=cards[0]?.index??0;
      if(action==='save')toast(t('tools.saved_to_workflow_toml'));
    }else if(k==='queue'){
      const file=await toolCall('queue-file','GET',{worker:scope});
      if(same()){
        const table=queueTable(validateKitText(file.text));
        table.scope=scope;
        kitAccept(table,file.name,'host');
      }
    }
  }catch(e){
    if(same()){
      if(passive)kit.clockError=e.message;
      else if(k==='gpu')toast(e.message);
      else kit[k]=Object.assign(kitTable(),{error:e.message});
    }
  }finally{
    if(passive)owner.readingClocks=false;
    else owner.busy=false;
    if(owner===kit&&(ui.zone==='tools'||ui.clocks))draw();
  }
}
async function kitAction(action,key){
  const k=kitSection(),a=kit[k]||kitTable();
  if(action==='gpu'){
    if(ui.zone!=='devices')return;
    if(ui.clocks)return kitAction('devices');
    const current=deviceBy(key==null?ui.device:'gpu'+key);
    if(current?.kind==='gpu')kit.index=current.index;
    kit.monitorScroll=id('sheet').scrollTop;
    ui.clocks=true;clearCursor();draw();id('sheet').scrollTop=0;
    return kitRead('list');
  }
  if(action==='devices'){
    ui.clocks=false;draw();id('sheet').scrollTop=kit.monitorScroll||0;return;
  }
  if(action==='toggle'){
    kit.expanded=!kit.expanded;draw();return;
  }
  if(action==='back'){leaveKit();return}
  if(action==='tab'){
    if(!kitNames().some(([id])=>id===key))return;
    if(floatingTools())kit.expanded=false;
    if(key!==kit.tab){
      kit.tab=key;id('sheet').scrollTop=0;enterKit();
    }
  }
  if(action==='open')return pickKitFile(k);
  if(action==='paste'){
    modal('kitPaste',t('tools.paste_text'),`<div class="kit-paste"><textarea id="kitPaste" spellcheck="false" ${k==='reports'?'':'maxlength="4194304"'} aria-label="${t('common.text')}"></textarea>
      <p class="work-error"></p>${button('kit:parse',t('worker.read_label'),'check',t('worker.read_label'),'ink-button')}</div>`);
    id('kitPaste').focus();return;
  }
  if(action==='parse'){
    try{kitImport(id('kitPaste').value,t('tools.pasted_text'));closePopup()}
    catch(e){popup.querySelector('.work-error').textContent=e.message}
    return;
  }
  if(action==='refresh')return k==='net'?loadPrimeNetState():kitRead();
  if(action==='auto'){
    kit.auto=!kit.auto;
    if(kit.auto){draw();await loadPrimeNetState()}else schedulePnPoll();
  }
  if(action==='clear'){kit[k]=kitTable();if(k==='net')kit.auto=false;if(k==='net'&&canUseTools()&&flowReady())await loadPrimeNetState(true)}
  if(k==='reports'){
    if(action==='linkReport')return linkReport();
    if(action==='refreshReport')return refreshReport(a);
    if(action==='autoReport'){a.auto=!a.auto;draw();return}
    if(action==='followReport'){
      ++a.ticket;a.follow=!a.follow;
      if(a.follow)return followReport(a);
      draw();return;
    }
    if(action==='sort'){a.follow=false;++a.ticket}
    if(action==='report')return readConfiguredReport(key);
    if(action==='resetFilters'){a.filters={};a.query='';return filterReport(a)}
    if(action==='cancelReport')return cancelReport(a);
    if(action==='reverse'){a.desc=!a.desc;return jumpReport(a,0)}
    if(action==='export'&&a.source)return reportJob(a,t('tools.exporting'),exportReport);
    if(action==='first')return jumpReport(a,0);
    if(action==='last')return jumpReport(a,Math.ceil(reportCount(a)/kitPageSize)-1);
    if(action==='prev'||action==='next')return jumpReport(a,a.page+(action==='prev'?-1:1));
  }
  if(action==='sort'){a.desc=a.sort===+key&&!a.desc;a.sort=+key;a.matches=null;a.page=0}
  if(action==='prev'||action==='next')a.page+=action==='prev'?-1:1;
  if(action==='row'){
    const row=kitRows(a)[Number(key)];
    modal('kitRecord',esc(a.name),`<div class="kit-record">${a.headers.map((h,i)=>`<div><b>${esc(h)}</b><span>${esc(row.cells[i]||'—')}</span></div>`).join('')}
      ${k==='queue'?historyLink(taskSummary(row.cells[4])):''}
      ${button('kit:copy',t('archive.copy_row'),'copy',t('archive.copy_row'),'ink-button')}</div>`);
    popup.querySelector('[data-action="kit:copy"]').onclick=e=>{e.stopPropagation();copyLines(a.structured?row.cells.at(-1):row.cells.join('\t'))};return;
  }
  if(action==='export'){
    const text=[a.headers,...kitRows(a).map(r=>r.cells)].map(tsvLine).join('\n');
    downloadText('ecm-'+k+'.txt',text);return;
  }
  if(action==='size')kit.size=Number(key);
  if(action==='icon')kit.glyph=key;
  if(action==='demo')toast(t('tools.component_preview'));
  if(action==='copyIcon')return copyLines(kit.glyph);
  if(action==='gpuSelect')kit.index=Number(key);
  if(action==='query')return kitRead('query');
  if(['saveRange','apply','reset'].includes(action)){
    const g=kit.gpu.find(d=>d.index===kit.index),range=clockRange(g),automatic=clockAuto(g);
    if(action==='saveRange'){
      return kitRead('save',{index:g.index,uuid:g.uuid,revision:g.revision,automatic,...range});
    }
    const msg=action==='apply'?`${range.low} – ${range.high} MHz${automatic?t('tools.with_auto_policy'):''}`
      :t('tools.restore_clock_hint');
    confirmWork(t('tools.confirm_device_change'),esc(g.name+' · '+g.uuid)+'<br>'+msg,'kit:confirm');
    popup.querySelector('[data-action="kit:confirm"]').onclick=e=>{
      e.stopPropagation();closePopup();
      if(action==='reset')kit.autoDrafts.set(g.uuid,false);
      kitRead(action,{index:g.index,uuid:g.uuid,revision:g.revision,confirm:'yes',automatic,...range});
    };
    return;
  }
  draw();
}
document.addEventListener('input',e=>{
  if(!['tools','primenet'].includes(ui.zone))return;
  const el=e.target,a=kit[kitSection()];
  if(el.id==='kitQuery'&&a){
    a.query=el.value;
    if(a===kit.reports)return filterReport(a);
    a.matches=null;a.page=0;
    if(a.source)reportJob(a,t('tools.searching'),searchReport);else draw();
  }
  if(el.id==='kitProgress'){kit.percent=Number(el.value);draw()}
});
document.addEventListener('change',e=>{
  if(ui.zone!=='tools'&&!ui.clocks)return;
  const el=e.target,a=kit[kit.tab];
  if(el.id==='reportRate'&&reportRates.includes(+el.value)){
    reportRate=+el.value;save('reportRate',reportRate);scheduledReport=null;syncReportPolling();
  }
  if(el.id==='reportFormat'&&!a.phase){
    if(a.file)openReport(a.file,a.name,el.value,a.preset);
    else a.format=el.value;
  }
  if(el.id==='reportJump')jumpReport(a,Number(el.value)-1);
  if(el.id==='kitFilter'&&a){a.filter=el.value;a.matches=null;a.page=0;draw()}
  if(el.id==='kitWorker'){kit.scope=+el.value;kit.queue=kitTable();draw();kitRead()}
  if(el.id==='reportWorker')kit.reportScope=Number(el.value);
  if(el.id==='reportKind')kit.reportKind=el.value;
  if(el.dataset.reportFilter&&a.structured){a.filters[el.dataset.reportFilter]=el.value;filterReport(a)}
  if(el.id==='kitClockAuto'){
    const g=kit.gpu.find(d=>d.index===kit.index);
    if(g?.uuid){kit.autoDrafts.set(g.uuid,el.checked);draw()}
  }
  if(el.dataset.bound){
    const g=kit.gpu.find(d=>d.index===kit.index),range={...clockRange(g)};
    const n=el.valueAsNumber,key=el.dataset.bound;
    if(Number.isInteger(n)&&n>=g.min&&n<=g.max&&(key==='low'?n<=range.high:n>=range.low)){
      range[key]=n;kit.drafts.set(g.uuid,range);
    }else toast(t('tools.invalid_limits'));
    for(const input of document.querySelectorAll('[data-bound]'))input.value=range[input.dataset.bound];
    draw();
  }
});
for(const event of ['dragover','drop'])document.addEventListener(event,e=>{
  if(!['tools','primenet'].includes(ui.zone)||!e.dataTransfer.types.includes('Files'))return;
  e.preventDefault();
  if(event==='drop'&&!popup.open){
    const file=e.dataTransfer.files[0];
    if(ui.zone==='primenet'&&pnState.subtab==='log')pnLogImport(file);
    else if(['queue','net','reports'].includes(kitSection()))kitFile(file);
  }
});
