// The toolbox hosts Worktodo generation/inspection, PrimeNet management,
// ECM probability, Group order analysis, GPU clock control, Reports and Components.
let kit;

const kitNames=()=>[
  ['queue','queue',t('tools.queue_gen'),'WORKTODO'],
  ['net','network','PrimeNet','PRIMENET'],
  ['prob','trends',t('probability.mode'),t('caption.probability')],
  ['order','grid',t('tools.group_order'),t('caption.group_order')],
  ['gpu','gpu',t('tools.gpu_clocks'),t('caption.gpu_control')],
  ['reports','archive',t('tools.reports'),t('caption.reports')],
  ['ui','toolkit',t('components'),t('caption.design_kit')]
];
const kitPage=()=>kitNames().find(row=>row[0]===kit.tab)||kitNames()[0];
const kitTable=()=>({name:'',headers:[],rows:[],filter:'',query:'',sort:-1,desc:false,page:0,origin:'',summary:[],error:''});
function resetKit(){
  kit={tab:'queue',queue:kitTable(),net:kitTable(),reports:kitTable(),ui:kitTable(),gpu:[],index:0,
    drafts:new Map(),autoDrafts:new Map(),scope:1,busy:false,updated:0,auto:false,from:null,glyph:'stack',size:24,percent:64};
  if(typeof resetGen==='function')resetGen();
  if(typeof resetProb==='function')resetProb();
  if(typeof resetOrder==='function')resetOrder();
  if(typeof resetPrimeNet==='function')resetPrimeNet();
}
resetKit();

function kitStats(){
  const k=kit.tab,table=kit[k]||kitTable();
  let stats='';
  if(k==='ui')stats=summaryItem(t('tools.icons'),Object.keys(paths).length)+summaryItem(t('tools.size'),kit.size+' px');
  else if(k==='gpu')stats=summaryItem(t('tools.devices'),kit.gpu.length)+
    summaryItem(t('tools.auto'),kit.gpu.filter(g=>g.auto_enabled).length,'on');
  else if(k==='prob'){
    const tl=probState.result?.t_level,est=probState.result?.any_factor;
    stats=summaryItem(t('probability.short_chance'),est?.status==='available'?fmt(est.at_least_one*100,2)+'%':'—','on')+
      summaryItem('t-level',finite(tl?.total_level)?fmt(probDispLevel(tl.total_level,probState.levelDigits),1):'—');
  }else if(k==='order'){
    const st=orderState.state;
    stats=summaryItem(t('worker.state'),st?.busy?t('message.running'):st?.succeeded?t('worker.done'):'—',st?.busy?'care':'on')+
      summaryItem(t('tools.files'),orderState.files.length);
  }else if(k==='queue'&&genState.mode==='generate'){
    const info=genInspectInput(genState.input);
    stats=summaryItem(t('pn.input_source'),info.tasks,'on')+
      summaryItem(t('tools.output'),genState.preview?.output_count??0);
  }else if(k==='net'&&canUseTools()&&flowReady()&&pnState.data){
    const d=pnState.data;
    stats=summaryItem(t('tools.runner'),d.enabled?d.runner_state.toUpperCase():t('tools.off'),d.runner_state==='running'?'on':'')+
      summaryItem(t('tools.jobs'),d.status?.jobs?.length||0)+
      summaryItem(t('tools.ready'),d.status?.outbox?.ready||'0');
  }else{
    stats=summaryItem(t('worker.records'),integer(table.rows.length),'on')+
      summaryItem(t('archive.matches_label'),integer(kitRows(table).length));
  }
  return stats;
}
function kitBanner(){
  const stats=kitStats(),table=kit[kit.tab]||kitTable();
  return `<div class="sheet-title"><b>05</b><div><small>// ${t('caption.toolkit')}</small><h1>${t('tools.toolkit')}</h1></div></div>
    <div class="counters">${stats}</div><div data-key="art-${pref.theme}" class="visual">${pref.theme==='day'?hexArt:starArt}</div>
    <div class="file-block"><small>${kitPage()[3]}</small><strong>${esc(table.name||kitPage()[2])}</strong></div>`;
}

function kitTabs(){
  return `<div class="tabs">${kitNames().map(([key,glyph,title],i)=>button('kit:tab:'+key,title,glyph,
    `<small>05.${i+1}</small>${title}`,'view-tab',kit.tab===key)).join('')}</div><div class="spacer"></div>
    ${button('kit:back',t('worker.back_label'),'back',t('worker.back_label'))}`;
}

function toolAuthGate(title,sub){
  return empty(title,`<p>${esc(sub)}</p>`+button('login',t('nav.authorize'),'lock',t('tools.authorize'),'ink-button'));
}
function toolActions(){
  const controls=kitToolbar();
  if(workbenchLayout()==='original')return controls;
  const back=t('worker.back_label'),name=kit[kit.tab]?.name;
  return `${button('kit:back',back,'back','','tool-return')}${controls}
    ${name?`<span class="tool-file" title="${esc(name)}">${esc(name)}</span>`:''}
    <div class="inline-stats">${kitStats()}</div>`;
}
function kitToolbar(){
  const k=kit.tab,a=kit[k]||kitTable(),local=canUseTools()&&flowReady();
  if(k==='ui')return `${search('kitQuery',a.query,t('tools.find_icon'))}
    ${group('kit:size',[16,20,24,32,48].map(n=>[n,n+' px']),kit.size)}
    <div class="spacer"></div>${button('theme',t('tools.switch_theme'),'style',t('tools.theme'))}`;
  if(k==='gpu')return `<span class="workspace-note">${icon('gpu')} NVIDIA　/　NVML　·　${t('tools.manual_auto_policy')}</span><div class="spacer"></div>
    ${button('kit:devices',t('tools.performance'),'monitor',t('tools.performance'))}
    ${canUseTools()?button('kit:refresh',t('tools.refresh_devices'),'refresh',t('archive.refresh')):''}`;
  if(k==='prob')return `${canUseTools()&&flowReady()?button('prob:importModal',t('tools.import_ecm_from_queue'),'open',t('tools.import_queue')):''}
    ${canUseTools()?button('prob:calc',t('tools.calculate_now'),'play',t('tools.calculate'),'ink-button',null,probState.busy):''}
    ${canUseTools()?button('prob:auto',t('probability.auto'),'clock',t('tools.auto_label'),'',probState.autoCalc):''}
    <div class="spacer"></div><span class="workspace-note">Dickman ρ · t-level · Poisson</span>`;
  if(k==='order')return `<span class="workspace-note">${icon('grid')} GMP · PARI · Elkies · GP</span><div class="spacer"></div>
    ${canUseTools()?button('order:refreshFiles',t('tools.refresh'),'refresh',t('archive.refresh')):''}`;
  if(k==='queue'){
    const modeSwitch=group('gen:mode',[['inspect',t('tools.inspect')],['generate',t('tools.generator')]],genState.mode);
    if(genState.mode==='generate')return `${modeSwitch}<div class="spacer"></div>
      <span class="workspace-note">ECM · PRP · P-1 / Pfactor</span>`;
    const opts=a.options||(a.options=[...new Set(a.rows.map(r=>r.tag).filter(Boolean))].sort());
    return `${modeSwitch}
      ${local?`<select id="kitWorker" aria-label="${t('common.worker')}" ${kit.busy?'disabled':''}>${workers().map(w=>`<option value="${w.id}" ${kit.scope===w.id?'selected':''}>${workerNo(w)} · ${esc(deviceName(w))}</option>`).join('')}</select>`:''}
      ${local?button('kit:refresh',t('tools.read_queue'),'refresh',t('tools.read_queue'),'',null,kit.busy):''}
      ${button('kit:open',t('tools.open_file'),'open',t('tools.open'),'ink-button')}
      ${button('kit:paste',t('tools.paste_text'),'copy',t('tools.paste'))}
      ${opts.length?`<select id="kitFilter" aria-label="${t('tools.filter')}"><option value="">${t('tools.all_types')}</option>
        ${opts.map(v=>`<option ${v===a.filter?'selected':''} value="${esc(v)}">${esc(v)}</option>`).join('')}</select>`:''}
      <div class="spacer"></div>${search('kitQuery',a.query,t('tools.find_in_rows'))}
      ${button('kit:export',t('tools.export_matches'),'down',t('archive.export'),'',null,!kitRows(a).length)}
      ${button('kit:clear',t('tools.clear_view'),'close','','',null,!a.name&&!a.error)}`;
  }
  if(k==='net'){
    return `${local?button('kit:refresh',t('tools.refresh_status'),'refresh',t('tools.refresh_label'),'',null,kit.busy):''}
      ${local?button('kit:auto',t('tools.poll_every_5_seconds'),'clock','5 s','',kit.auto):''}
      ${button('kit:open',t('tools.open_local_status_json'),'open',t('tools.open_file'))}
      ${kit.net.origin==='file'&&local?button('kit:clear',t('tools.return_to_workflow_primenet'),'back',t('tools.workflow')):''}
      <div class="spacer"></div><span class="workspace-note">${local?t('tools.credentials_local'):hasHostTools()?t('tools.authorize_to_manage_primenet'):t('tools.read_only_snapshot')}</span>`;
  }
  const opts=a.options||(a.options=[...new Set(a.rows.map(r=>r.tag).filter(Boolean))].sort());
  return `${button('kit:open',t('tools.open_file'),'open',t('tools.open'),'ink-button')}
    ${button('kit:paste',t('tools.paste_text'),'copy',t('tools.paste'))}
    ${opts.length?`<select id="kitFilter" aria-label="${t('tools.filter')}"><option value="">${t('tools.all_types')}</option>
      ${opts.map(v=>`<option ${v===a.filter?'selected':''} value="${esc(v)}">${esc(v)}</option>`).join('')}</select>`:''}
    <div class="spacer"></div>${search('kitQuery',a.query,t('tools.find_in_rows'))}
    ${button('kit:export',t('tools.export_matches'),'down',t('archive.export'),'',null,!kitRows(a).length)}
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

function reportTable(text,name){
  const a=kitTable(),first=text.split(/\r?\n/,1)[0];
  const sep=/\.tsv$/i.test(name)||first.includes('\t')?'\t':/\.csv$/i.test(name)||first.includes(',')?',':null;
  const rows=[];
  if(!sep){
    a.headers=['#',t('tools.report_text')];
    text.split(/\r\n?|\n/).forEach((v,i)=>{if(v)rows.push([String(i+1),v])});
  }else{
    let row=[],item='',quoted=false;
    for(let i=0;i<=text.length;i++){
      const c=text[i];
      if(quoted){
        if(c==='"'&&text[i+1]==='"'){item+='"';i++}
        else if(c==='"')quoted=false;
        else if(c===undefined)throw Error(t('tools.unclosed_quote'));
        else item+=c;
      }else if(c==='"'&&!item)quoted=true;
      else if(c===sep||c==='\n'||c==='\r'||c===undefined){
        row.push(item);item='';
        if(row.length>96)throw Error(t('tools.maximum_96_columns'));
        if(c!==sep){
          if(c==='\r'&&text[i+1]==='\n')i++;
          if(row.length>1||row[0])rows.push(row);
          row=[];
        }
      }else item+=c;
    }
    a.headers=rows.shift()||[];
    const width=rows.reduce((n,row)=>Math.max(n,row.length),a.headers.length);
    while(a.headers.length<width)a.headers.push('#'+(a.headers.length+1));
  }
  a.rows=rows.map(cells=>({cells,warn:cells.length!==a.headers.length}));
  a.summary=[[t('tools.columns'),a.headers.length],[t('tools.uneven_rows'),a.rows.filter(r=>r.warn).length]];
  return a;
}
function kitCell(a,i,value){
  if(a===kit.queue&&i===4)return taskSummary(value);
  if(a===kit.reports&&/^B[12]$/i.test(a.headers[i].trim()))return boundText(value);
  return value;
}
function kitRows(a){
  if(a.matches)return a.matches;
  const q=a.query.trim().toLowerCase();
  const rows=a.rows.filter(r=>(!a.filter||a.filter===r.tag)&&(!q||r.cells.some((c,i)=>c.toLowerCase().includes(q)||kitCell(a,i,c).toLowerCase().includes(q))));
  if(a.sort>=0){
    const compare=new Intl.Collator(undefined,{numeric:true});
    rows.sort((r,s)=>(a.desc?-1:1)*compare.compare(r.cells[a.sort]||'',s.cells[a.sort]||''));
  }
  return a.matches=rows;
}
function kitTableBody(tab){
  const a=kit[tab],rows=kitRows(a),local=canUseTools()&&flowReady();
  const notes={
    queue:t('tools.inspect_file_hint'),
    net:t('tools.inspect_status_hint'),
    reports:t('tools.report_hint')
  };
  const pageSize=60,pages=Math.max(1,Math.ceil(rows.length/pageSize));
  a.page=clamp(a.page,0,pages-1);
  const start=a.page*pageSize;
  return `<section class="kit-view" data-key="tool-${tab}">
    <div class="kit-strip">${a.summary.map(([key,val])=>`<span>${esc(key)}<b>${esc(val)}</b></span>`).join('')}
    <small>${esc(notes[tab])}</small></div>
    ${a.error?`<p class="kit-alert" role="alert">${esc(a.error)}</p>`:''}
    ${!a.name?`<div class="kit-landing">${icon(kitPage()[1])}<small>05　/　${kitPage()[3]}</small>
      <h2>${kitPage()[2]}</h2><p>${t('tools.drop_file_hint')}　UTF-8 · ≤ 4 MiB</p>
      <div>${local&&tab==='queue'?button('gen:mode:generate',t('tools.open_worktodo_generator'),'play',t('generator')):''}
      ${local&&tab!=='reports'?button('kit:refresh',t('tools.from_workflow'),'refresh',t('tools.from_workflow')):''}
      ${button('kit:open',t('tools.open'),'open',t('tools.open'),'ink-button')}</div></div>`:
      !rows.length?empty(t('tools.no_matching_rows')):
      `<div class="kit-grid" data-key="table-${a.page}"><table class="kt-${tab}"><thead><tr>
        ${a.headers.map((h,i)=>`<th>${button('kit:sort:'+i,h,'',esc(tab==='queue'&&i===4?t('tools.task_summary'):h)+(a.sort===i?(a.desc?' ↓':' ↑'):''))}</th>`).join('')}
        </tr></thead><tbody>${rows.slice(start,start+pageSize).map((r,n)=>`<tr class="${r.warn?'kt-warn':''}">
        ${a.headers.map((_,i)=>`<td><button data-action="kit:row:${n+start}" title="${esc(r.cells[i])}">${esc(kitCell(a,i,r.cells[i]||'—'))}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
        <div class="page-controls">${button('kit:prev',t('archive.previous'),'prev','','',null,!a.page)}
        <b>${a.page+1} / ${pages}</b>${button('kit:next',t('archive.next'),'next','','',null,a.page+1>=pages)}</div>`}
    </section>`;
}

function kitBody(){
  if(kit.tab==='queue'&&genState.mode==='generate')return genBody();
  if(kit.tab==='net')return primeNetBody();
  if(kit.tab==='prob')return probBody();
  if(kit.tab==='order')return orderBody();
  if(kit.tab==='gpu')return clockPage();
  if(kit.tab==='ui')return designPage();
  return kitTableBody(kit.tab);
}

function designPage(){
  const keys=Object.keys(paths).filter(k=>k.includes(kit.ui.query.toLowerCase()));
  const states=[t('normal'),t('hover'),t('pressed'),t('tools.disabled'),t('focus'),t('selected')];
  return `<section class="kit-layout"><aside class="kit-side">
    <small>05.7　 /　 ${t('caption.components')}</small><h2>${t('components')}</h2>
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

function clockPage(){
  if(!canUseTools()){
    if(hasHostTools())return toolAuthGate(t('tools.authorize_to_manage_gpu_clocks'),
      t('tools.clock_auth_hint'));
    return empty(t('tools.host_clock_control_unavailable'),
      t('tools.see_performance_for_live_telemetry'));
  }
  const g=kit.gpu.find(d=>d.index===kit.index);
  if(!g)return empty(t('tools.no_nvidia_devices_available'),
    t('tools.see_performance_for_live_telemetry'));
  const range=clockRange(g),auto=clockAuto(g),valid=g.min>0&&g.max>=g.min&&!!g.uuid,locked=g.busy||kit.busy;
  const label=t('tools.query_driver');
  const sourceTag=g.smi_range?'nvidia-smi':g.pstate_range?'NVML P-State':'NVML';
  return `<section class="kit-layout"><aside class="kit-side">
    <small>05.5　 /　 ${t('caption.gpu_control')}</small><h2>${t('tools.devices_label')}</h2>
    ${kit.gpu.map(d=>button('kit:gpuSelect:'+d.index,d.name,'gpu',
      `GPU ${d.index} · ${esc(d.name)}${d.auto_enabled?' ★':''}`,'',d===g)).join('')}
    <div class="tool-card">
      <small>${t('tools.auto_clock_policy')}</small>
      <p class="tool-hint">${t('tools.clock_policy_hint')}</p>
    </div></aside>
    <article class="kit-main" data-key="gpu-${g.index}">
    <div class="tool-card-head">
      <div><small>NVIDIA　 /　 GPU ${g.index}</small><h2>${esc(g.name)}</h2></div>
      <div class="tool-badges">
        ${g.auto_enabled?`<span class="pill ok">${t('tools.auto_active')} · ${g.auto_low}–${g.auto_high} MHz</span>`:`<span class="pill">${t('tools.manual')}</span>`}
        ${g.last_reason?`<span class="pill accent">${esc(clockReasonLabel(g.last_reason))}</span>`:''}
      </div>
    </div>
    <p class="tool-mono">${esc(g.uuid||'—')}</p>

    <div class="kpi-row">
      <div class="kpi accent"><span>${t('tools.live_sm_clock')}</span><b>${finite(g.live_sm_mhz)?g.live_sm_mhz+' MHz':'—'}</b></div>
      <div class="kpi"><span>${t('tools.mem_clock')}</span><b>${finite(g.live_mem_mhz)?g.live_mem_mhz+' MHz':'—'}</b></div>
      <div class="kpi"><span>${t('tools.power_temp')}</span><b>${finite(g.live_power_w)?fmt(g.live_power_w,1)+' W':'—'} · ${finite(g.live_temp_c)?g.live_temp_c+'°C':'—'}</b></div>
      <div class="kpi"><span>${t('tools.saved_in_toml')}</span><b>${g.saved_low?g.saved_low+'–'+g.saved_high+' MHz':'—'}</b><small>${g.saved_auto?t('tools.with_auto'):''}</small></div>
    </div>

    <div class="kit-strip">${button('kit:query',label,'refresh',g.busy?t('pn.pending'):label,'',null,locked)}
    <span>${t('tools.supported')} (${sourceTag})<b>${valid?g.min+' – '+g.max+' MHz':'—'}</b></span>
    <span>${t('tools.last_accepted')}<b>${g.restored?t('tools.driver_defaults'):g.low?g.low+' – '+g.high+' MHz':'—'}</b></span></div>

    ${g.error?`<p class="kit-alert">NVML ${g.error}　${esc(g.detail||t('tools.unsupported_or_access_denied'))}</p>`:''}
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
  if(kit.tab==='gpu')kitRead('list');
  if(kit.tab==='queue'&&genState.mode==='generate'&&flowReady()&&!genState.loaded)loadGenInfo();
  if(kit.tab==='net'&&flowReady()&&kit.net.origin!=='file')loadPrimeNetState();
  if(kit.tab==='prob'&&!probState.result&&!probState.busy)runProbCalc();
  if(kit.tab==='order')loadOrderState(true);
}
function leaveKit(){
  const from=kit.from;kit.from=null;
  if(from)moveToZone('devices',from);else moveToZone('workers');
}
function refreshKit(){
  if(kit.busy||popup.open||!canUseTools())return;
  if(kit.tab==='gpu')kitRead('list');
  if(kit.tab==='order'&&orderState.busy)loadOrderState(false);
  if(kit.tab==='net'&&flowReady()&&kit.net.origin!=='file'&&(kit.auto||pnState.data?.command_busy||pnState.data?.runner_state==='running')&&Date.now()-kit.updated>2500){
    kit.updated=Date.now();loadPrimeNetState(true);
  }
}
function validateKitText(text){
  if(text.length>4194304||new Blob([text]).size>4194304||text.includes('\0')||text.split(/\r\n?|\n/,50001).length>50000)
    throw Error(t('tools.use_utf_8_text_up_to_4_mib_and'));
  return text.replace(/^\uFEFF/,'');
}
function kitAccept(a,name,origin){
  const prev=kit[kit.tab];
  if(prev.name===name&&prev.origin===origin){
    for(const field of ['query','page','desc'])a[field]=prev[field];
    if(prev.sort<a.headers.length)a.sort=prev.sort;
    if(a.rows.some(r=>r.tag===prev.filter))a.filter=prev.filter;
  }else id('sheet').scrollTop=0;
  if(origin!=='host')kit.auto=false;
  kit[kit.tab]=Object.assign(a,{name,origin});
  draw();
}
function kitImport(text,name){
  text=validateKitText(text);
  const table=kit.tab==='queue'?queueTable(text):kit.tab==='net'?primeTable(JSON.parse(text),false):reportTable(text,name);
  kitAccept(table,name,'file');
}
async function kitFile(file){
  const owner=kit,k=kit.tab;
  try{
    if(!file)return;
    if(file.size>4194304)throw Error(t('tools.file_exceeds_4_mib'));
    const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    if(kit===owner&&k===kit.tab){
      if(k==='queue'&&genState.mode==='generate'){genState.input=validateKitText(text);draw()}
      else kitImport(text,file.name);
    }
  }catch(e){toast(e.message)}
}
async function kitRead(action='',body={}){
  if(!canUseTools()||kit.busy)return;
  const owner=kit,k=kit.tab,scope=kit.scope;
  const same=()=>kit===owner&&kit.tab===k&&kit.scope===scope;
  kit.busy=true;kit.updated=Date.now();
  if(k==='queue'||action&&action!=='list')draw();
  try{
    if(k==='gpu'){
      const cards=await toolCall('clocks','POST',{action:action||'list',index:kit.index,...body});
      if(owner!==kit)return;
      kit.gpu=cards;
      if(!cards.some(d=>d.index===kit.index))kit.index=cards[0]?.index??0;
      if(action==='save')toast(t('tools.saved_to_workflow_toml'));
    }else if(k==='queue'){
      const file=await toolCall('queue-file','GET',{worker:scope});
      if(same())kitAccept(queueTable(validateKitText(file.text)),file.name,'host');
    }else if(k==='net'){
      kit.net.origin='host';
      await loadPrimeNetState(false);
    }
  }catch(e){
    if(same()){
      if(k==='gpu')toast(e.message);
      else kit[k]=Object.assign(kitTable(),{error:e.message});
    }
  }finally{
    owner.busy=false;
    if(owner===kit&&ui.zone==='tools')draw();
  }
}
async function kitAction(action,key){
  const k=kit.tab,a=kit[k]||kitTable();
  if(action==='gpu'){kit.from=ui.device;kit.tab='gpu';moveToZone('tools');return}
  if(action==='devices'){kit.from=null;moveToZone('devices');return}
  if(action==='back'){leaveKit();return}
  if(action==='tab'){
    if(kit.busy)return;
    kit.tab=key;id('sheet').scrollTop=0;enterKit();
  }
  if(action==='open'){
    const picker=document.createElement('input');
    picker.type='file';picker.accept=k==='net'?'.json':'.txt,.ini,.csv,.tsv,.log,.jsonl';
    picker.onchange=()=>kitFile(picker.files[0]);picker.click();return;
  }
  if(action==='paste'){
    modal('kitPaste',t('tools.paste_text'),`<div class="kit-paste"><textarea id="kitPaste" spellcheck="false" maxlength="4194304" aria-label="${t('common.text')}"></textarea>
      <p class="work-error"></p>${button('kit:parse',t('worker.read_label'),'check',t('worker.read_label'),'ink-button')}</div>`);
    id('kitPaste').focus();return;
  }
  if(action==='parse'){
    try{kitImport(id('kitPaste').value,t('tools.pasted_text'));closePopup()}
    catch(e){popup.querySelector('.work-error').textContent=e.message}
    return;
  }
  if(action==='refresh')return kitRead();
  if(action==='auto'){kit.auto=!kit.auto;if(kit.auto)await kitRead()}
  if(action==='clear'){kit[k]=kitTable();kit.auto=false;if(k==='net'&&canUseTools()&&flowReady())await loadPrimeNetState(true)}
  if(action==='sort'){a.desc=a.sort===+key&&!a.desc;a.sort=+key;a.matches=null;a.page=0}
  if(action==='prev'||action==='next')a.page+=action==='prev'?-1:1;
  if(action==='row'){
    const row=kitRows(a)[Number(key)];
    modal('kitRecord',esc(a.name),`<div class="kit-record">${a.headers.map((h,i)=>`<div><b>${esc(h)}</b><span>${esc(row.cells[i]||'—')}</span></div>`).join('')}
      ${k==='queue'?historyLink(taskSummary(row.cells[4])):''}
      ${button('kit:copy',t('archive.copy_row'),'copy',t('archive.copy_row'),'ink-button')}</div>`);
    popup.querySelector('[data-action="kit:copy"]').onclick=e=>{e.stopPropagation();copyLines(row.cells.join('\t'))};return;
  }
  if(action==='export'){
    const text=[a.headers,...kitRows(a).map(r=>r.cells)].map(cols=>cols.map(v=>String(v).replace(/[\t\r\n]+/g,' ')).join('\t')).join('\n');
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
  if(ui.zone!=='tools')return;
  const el=e.target,a=kit[kit.tab];
  if(el.id==='kitQuery'&&a){a.query=el.value;a.matches=null;a.page=0;draw()}
  if(el.id==='kitProgress'){kit.percent=Number(el.value);draw()}
});
document.addEventListener('change',e=>{
  if(ui.zone!=='tools')return;
  const el=e.target,a=kit[kit.tab];
  if(el.id==='kitFilter'&&a){a.filter=el.value;a.matches=null;a.page=0;draw()}
  if(el.id==='kitWorker'){kit.scope=+el.value;kit.queue=kitTable();draw();kitRead()}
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
  if(ui.zone!=='tools'||!e.dataTransfer.types.includes('Files'))return;
  e.preventDefault();
  if(event==='drop'&&!popup.open&&['queue','net','reports'].includes(kit.tab))kitFile(e.dataTransfer.files[0]);
});
