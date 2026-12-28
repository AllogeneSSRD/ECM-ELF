// Full PrimeNet management console reusing GUI v2 PrimeNetManager protocol.
let pnState,pnPollTimer=0;
function resetPrimeNet(){
  clearTimeout(pnPollTimer);pnPollTimer=0;
  pnState={
    loaded:false,busy:false,reading:false,checkedAt:0,data:null,subtab:'overview',showUploaded:false,
    previewWorker:1,previewText:'',selectedPlan:0,
    histPeriod:'day',histFrom:'',histTo:'',
    draft:null,query:'',alertsOnly:false,page:0,actions:[],delivery:'queue',error:''
  };
}
const pnWorkflowView=()=>kit.net.origin!=='file'&&canUseTools()&&flowReady();
function pnTabs(){
  const host=pnWorkflowView()&&pnState.data;
  const tabs=[
    ['pn:sub:overview',t('pnui.overview'),'overview'],
    ...(host?[
      ['pn:sub:outbox',t('pnui.delivery'),'inbox'],
      ['pn:sub:comm',t('pnui.comm'),'network'],
      ['pn:sub:preview',t('primenet.b1_preview'),'detail']
    ]:[]),
    ['pn:sub:log',t('pnui.log'),'events'],
    ...(host?[['pn:sub:settings',t('pnui.settings'),'gear']]:[])
  ];
  return tabs;
}
function pnSwitch(tab){
  restoringNet='';
  if(!pnTabs().some(([key])=>key==='pn:sub:'+tab))return;
  pnState.subtab=tab;
  draw();id('sheet').scrollTop=0;
  if(tab==='log')pnLogRefresh();
  const active=$('.pn-subtabs [aria-pressed=true]');
  if(active)active.scrollIntoView({block:'nearest',inline:'nearest'});
}
function pnToolbar(){
  const s=pnState,d=pnWorkflowView()?s.data:null,tab=s.subtab,file=kit.net.origin==='file';
  if(tab==='settings'&&d)return pnSettingsTools();
  const overview=tab==='overview',blocked=s.busy||d?.command_busy;
  const fileButton=button('kit:open',t('tools.open_local_status_json'),'open',t('pnui.open_status'));
  const back=button('back',t('worker.back_label'),'back','','tool-return');
  if(overview&&file){
    return `${button('kit:clear',t('tools.return_to_workflow_primenet'),'back',t('tools.workflow'))}
      ${fileButton}<span class="tool-file" title="${esc(kit.net.name)}">${esc(kit.net.name)}</span>
      <div class="spacer"></div>${search('kitQuery',kit.net.query,t('tools.find_in_rows'))}
      ${button('kit:export',t('tools.export_matches'),'download',t('archive.export'),'',null,!kitRows(kit.net).length)}`;
  }
  if(!pnWorkflowView()||tab==='log'&&s.log?.file)return `${back}<strong class="pn-title">PrimeNet</strong>
    ${overview?fileButton:''}<span class="workspace-note">${t('tools.read_only_snapshot')}</span>`;
  return `${back}<strong class="pn-title">PrimeNet</strong>
    ${overview&&d?(d.enabled?
      `${d.runner_state==='idle'?button('pn:act:run',t('primenet.start_runner'),'play',t('primenet.start'),'',null,blocked):''}
       ${button('pn:act:sync',t('pn.sync'),'refresh',t('pn.sync'),'ink-button',null,blocked)}`:
      button('pn:setup',t('primenet.setup_primenet'),'gear',t('primenet.setup_enable'),'ink-button')):''}
    ${tab==='outbox'&&d?.enabled?group('pn:delivery',[['queue',t('primenet.result_outbox')],['history',t('primenet.history')]],s.delivery):''}
    ${d?.command_busy?`<span class="pn-busy" role="status">${icon('booting')}${t('primenet.running_label')}${esc(d.command_action)}</span>`:''}
    <div class="spacer"></div>
    ${overview?fileButton:''}
    ${tab==='log'?'':`<span class="pn-local-time" title="${t('tools.status_note')}">${t('tools.read_at')} <time>${s.checkedAt?timeOf(s.checkedAt):dash}</time></span>`}
    ${button('kit:refresh',t('tools.status_note'),'refresh',t('pnui.read'),'',null,s.busy)}
    <button type="button" role="switch" aria-checked="${kit.auto}" data-action="kit:auto" class="status-auto" title="${t('tools.poll_every_5_seconds')}"><i></i>${t('tools.status_auto')}</button>`;
}
function pnTimestamp(stamp){
  return stamp?`<time title="${esc(stamp)}">${esc(String(stamp).replace('T',' ').replace(/Z$/,' UTC'))}</time>`:dash;
}
function pnCode(code){
  if(!code)return dash;
  const key='pnui.code.'+code;
  return knownIDs.has(key)?`<span title="${esc(code)}">${t(key)}</span>`:esc(code);
}
function pnWarn(j){return !!(j.reason||j.failed||j.error||j.phase==='blocked')}
function pnJob(j){
  const warn=pnWarn(j),queue=j.queue_worker||j.worker;
  const note=[j.reason?pnCode(j.reason):'',esc(j.error),j.received_type?t('primenet.type_prefix')+esc(j.received_type):''].filter(Boolean).join(' · ');
  const reported=j.reported_percent;
  const pct=reported==null||reported===''?null:Number(reported);
  const eta=Number(j.reported_eta)||Number(j.eta);
  const detail=j.prp?`${j.prp} · ${fmt(Number(j.percent),3)}%${j.proof_phase?' · '+j.proof_phase+(j.proof_total?` ${j.proof_done}/${j.proof_total}`:''):''}`:
    j.b1?`B1 ${boundText(j.b1)} · S1 ${j.stage1||0}/${j.curves||0} · S2 ${j.stage2||0}/${j.curves||0}`:'';
  return `<tr class="${warn?'kt-warn':''}">
    <td data-label="${t('common.worker')}">${show(j.worker)}</td><td data-label="${t('notice.queue')}">${show(queue)}</td>
    <td><b>${j.exponent?'M'+esc(j.exponent):dash}</b></td><td class="pn-phase" data-phase="${esc(j.phase)}">${pnCode(j.phase)}</td>
    <td class="pn-detail">${detail?esc(detail):dash}</td><td data-label="${t('tools.reported')}">${finite(pct)?`<div class="pn-reported">${progress(pct/100)}<span>${fmt(pct,2)}%</span></div>`:dash}</td>
    <td data-label="ETA">${eta>0?duration(eta):dash}</td><td class="pn-note${note?'':' blank'}">${note||dash}</td></tr>`;
}
function pnOverview(d,st){
  const s=pnState,all=st.jobs||[],list=st.workers||[],settings=d.settings||{};
  const problem=all.filter(pnWarn).length,issues=st.issues?.length||0;
  const q=s.query.trim().toLowerCase();
  const jobs=all.filter(j=>(!s.alertsOnly||pnWarn(j))&&(!q||
    [j.worker,j.queue_worker,j.exponent&&'M'+j.exponent,j.phase,j.prp,j.reason,j.error,
      languageText('pnui.code.'+j.phase),j.reason&&languageText('pnui.code.'+j.reason)]
      .some(v=>v!=null&&String(v).toLowerCase().includes(q))));
  const pageSize=100,pages=Math.max(1,Math.ceil(jobs.length/pageSize));
  s.page=clamp(s.page,0,pages-1);
  const runner={running:t('primenet.running'),restarting:t('primenet.restarting'),idle:t('primenet.idle')};
  return `<div class="pn-status">
    <div><span>${t('pnui.service')}</span><strong class="${d.enabled&&d.runner_state==='running'?'pn-on':''}">${d.enabled?runner[d.runner_state]||dash:t('primenet.disabled')}</strong>
      <small>${esc(d.transport)}${d.enabled?' · '+(settings.manual?t('primenet.manual'):t('primenet.auto')):''}</small></div>
    <div><span>${t('primenet.account_host_identity')}</span>
      <strong title="${esc(settings.user)}">${show(settings.user)}</strong>
      <small>${show(settings.computer)}${d.enabled?' · '+(String(st.registered)==='1'?t('pn.registered'):t('primenet.unconfirmed')):''}</small></div>
    <div><span>${t('pnui.last_sync')}</span><strong>${pnTimestamp(st.last_sync_utc)}</strong>
      <small>${t('pnui.contact')}　${pnTimestamp(st.activity?.last_contact_utc)}</small></div>
    <button data-action="pn:queue"><span>${t('primenet.result_outbox')}${icon('next')}</span>
      <strong>${t('primenet.ready')}　${show(st.outbox?.ready)}</strong>
      <small>${t('pn.accepted')} ${show(st.outbox?.accepted)}　${t('tools.issues')} ${issues}</small></button>
    </div>
    ${pnRenderSummaryCounts(st.latest_summary)}
    <div class="tool-card pn-jobs">
      <div class="tool-card-head">
        <h3>${t('primenet.tracked_assignments')} <small>${jobs.length} / ${all.length}</small></h3>
        <div class="tool-badges">
          ${button('pn:alerts',t('pnui.alerts'),'fault',`${t('pnui.alerts')} ${problem}`,'',s.alertsOnly)}
          ${search('pnQuery',s.query,t('pnui.search'))}
        </div>
      </div>
      ${jobs.length?`<div class="kit-grid" data-key="pn-jobs-${s.page}"><table class="kt-net"><thead><tr>
        <th>${t('common.worker')}</th><th>${t('notice.queue')}</th><th>${t('pn.target')}</th><th>${t('primenet.phase')}</th>
        <th>${t('primenet.progress_details')}</th><th>${t('tools.reported')}</th><th>ETA</th><th>${t('primenet.note')}</th>
      </tr></thead><tbody>${jobs.slice(s.page*pageSize,(s.page+1)*pageSize).map(pnJob).join('')}</tbody></table></div>`:
        `<p class="tool-hint">${all.length?t('tools.no_matching_rows'):d.status_exists?t('primenet.no_tracked_primenet_assignments'):t('primenet.no_local_status_json_yet')}</p>`}
      ${pages>1?`<div class="page-controls">${button('pn:prev',t('archive.previous'),'prev','','',null,!s.page)}
        <b>${s.page+1} / ${pages}</b>${button('pn:next',t('archive.next'),'next','','',null,s.page+1>=pages)}</div>`:''}
    </div>
    ${list.length?`<div class="tool-card">
      <div class="tool-card-head"><h3>${t('primenet.worker_scheduling')} <small>${list.length}</small></h3></div>
      <div class="kit-grid"><table class="pn-workers-table"><thead><tr>
        <th>${t('common.worker')}</th><th>${t('primenet.local_pref')}</th><th>${t('primenet.last_pref')}</th>
        <th>${t('primenet.pref_status')}</th><th>${t('primenet.queued')}</th><th>${t('primenet.duration')}</th><th>${t('primenet.state')}</th>
      </tr></thead><tbody>${list.map(w=>`<tr>
        <td data-label="${t('common.worker')}">${show(w.worker)}</td>
        <td data-label="${t('primenet.local_pref')}">${esc(pnPrefLabel(w.work_preference))}</td>
        <td data-label="${t('primenet.last_pref')}">${esc(pnPrefLabel(w.last_preference))}</td>
        <td data-label="${t('primenet.pref_status')}">${pnCode(w.preference_status)}</td>
        <td data-label="${t('primenet.queued')}">${show(w.worktodo_tasks)}</td>
        <td data-label="${t('primenet.duration')}">${show(w.eta_text)}</td><td>${pnCode(w.status)}${w.timing_wait?' · '+esc(w.timing_wait):''}</td>
      </tr>`).join('')}</tbody></table></div>
    </div>`:''}`;
}
function schedulePnPoll(){
  clearTimeout(pnPollTimer);pnPollTimer=0;
  if(ui.zone!=='primenet'||pageHidden()||pnState.busy||!pnWorkflowView())return;
  // Only an in-flight manual command needs a fast status check.
  const delay=pnState.data?.command_busy?(pnState.error?5000:350):kit.auto?5000:0;
  if(delay)pnPollTimer=setTimeout(()=>{
    if(ui.zone==='primenet'&&!pageHidden())loadPrimeNetState();
  },delay);
}
resetPrimeNet();

const pnPrefs=()=>[
  ['5',t('primenet.pref_ecm')],
  ['8',t('primenet.pref_ecm_cf')],
  ['150',t('primenet.pref_prp')],
  ['151',t('primenet.pref_prp_check')],
  ['160',t('primenet.pref_prp_cf')],
  ['161',t('primenet.pref_prp_cf_check')]
];
const pnPrefLabel=v=>pnPrefs().find(p=>p[0]===String(v))?.[1]||show(v);
const pnUtcStamp=d=>d.toISOString().replace(/\.\d{3}Z$/,'Z');

function pnSetHistWindow(period){
  const now=new Date();
  pnState.histPeriod=period;
  if(period==='custom')return;
  pnState.histTo=pnUtcStamp(now);
  if(period==='all')pnState.histFrom='1970-01-01T00:00:00Z';
  else if(period==='today')pnState.histFrom=pnState.histTo.slice(0,11)+'00:00:00Z';
  else{
    const days=period==='week'?7:period==='month'?30:1;
    pnState.histFrom=pnUtcStamp(new Date(now.getTime()-days*86400000));
  }
}

async function submitPrimeNet(path,body){
  // An older status read must not overwrite the command reply. Even without
  // periodic refresh, keep checking a submitted command until it completes.
  const owner=pnState;
  if(owner.busy||!pnWorkflowView())return false;
  owner.busy=true;
  clearTimeout(pnPollTimer);
  try{
    const data=await toolCall(path,'POST',body);
    if(owner!==pnState||kit.net.origin==='file')return false;
    owner.data=data;owner.checkedAt=Date.now();owner.error='';
    return true;
  }finally{
    owner.busy=false;
    if(owner===pnState)schedulePnPoll();
  }
}

async function loadPrimeNetState(){
  if(!pnWorkflowView()||pnState.reading||pnState.busy)return;
  const owner=pnState,previous=owner.data;
  const valid=()=>owner===pnState&&!owner.busy&&owner.data===previous&&kit.net.origin!=='file';
  owner.reading=true;clearTimeout(pnPollTimer);
  try{
    const data=await toolCall('primenet/state');
    if(!valid())return;
    if(!data.enabled)pnState.delivery='queue';
    pnState.data=data;pnState.loaded=true;pnState.error='';pnState.checkedAt=Date.now();
    if(!pnState.histFrom)pnSetHistWindow('day');
    if(ui.zone==='primenet'){
      restoreNetTab();
      draw();
      if(pnState.subtab==='log')pnLogRefresh();
    }
  }catch(e){
    if(valid()){
      owner.error=e.message;
      if(ui.zone==='primenet')draw();
    }
  }
  finally{owner.reading=false;if(owner===pnState)schedulePnPoll()}
}

function pnRenderSummaryCounts(summary){
  if(!summary?.time)return '';
  const keys=[['computer',t('primenet.computer_label')],['preferences',t('primenet.prefs')],['moved',t('primenet.moved')],
    ['progress',t('notice.progress')],['results',t('results')],['proofs',t('primenet.proofs')],
    ['fetched',t('primenet.fetched')],['matched',t('primenet.matched')],['recovered',t('primenet.recovered')],
    ['blocked',t('primenet.blocked')],['skipped',t('primenet.skipped')]];
  const pills=keys.filter(([k])=>summary[k]&&summary[k]!=='0').map(([k,lbl])=>`<span class="pill">${lbl} <b>${esc(summary[k])}</b></span>`).join('');
  return `<div class="pn-summary-bar"><small>${t('primenet.latest_sync')} · ${pnTimestamp(summary.time)}</small>
    ${summary.error?`<span class="pill warn">${esc(summary.error)}</span>`:pills||`<span class="tool-hint">${t('primenet.no_changes')}</span>`}</div>`;
}

// A one-shot request uses the saved policy. Reconciliation by itself must
// never implicitly submit results or request new assignments.
const pnTasks=[
  ['sync','last_sync_utc'],['computer','last_computer_update_utc'],['preferences','last_preferences_utc'],
  ['progress','last_progress_utc'],['reconcile','last_reconcile_utc']
];
function pnCommunication(d,st){
  const choices=pnState.actions,blocked=!d.enabled||pnState.busy||d.command_busy;
  return `<form id="pnCommForm" class="tool-card">
    <div class="tool-card-head">
      <h3>${t('primenet.one_shot_actions')}</h3>
      ${button('pn:policy',t('primenet.communication_policy'),'gear',
        `${t('primenet.communication_policy')} · ${d.settings?.manual?t('primenet.manual'):t('primenet.auto')}`)}
    </div>
    ${!d.enabled?`<p class="tool-warn">${t('pnui.enable_first')}</p>`:''}
    <div class="pn-choices">
      ${pnTasks.map(([op,key])=>`<button type="button" data-action="pn:choose:${op}" aria-pressed="${choices.includes(op)}" ${blocked?'disabled':''}>
        <i>${icon('check')}</i>
        <span><strong>${t('pnui.task.'+op)}</strong><small>${t('pnui.help.'+op)}</small></span>
        <span class="pn-last"><small>${t('pnui.last')}</small>${pnTimestamp(op==='sync'?st.last_sync_utc:st.activity?.[key])}</span>
      </button>`).join('')}
    </div>
    <div class="tool-actions">
      <button type="submit" class="ink-button" ${!choices.length||blocked?'disabled':''}>${icon('play')}${t('pnui.execute')} · ${choices.length}</button>
      ${button('pn:clearActions',t('pn.clear_preview'),'close',t('pn.clear_preview'),'',null,!choices.length||blocked)}
      <span class="tool-hint">${t('pnui.once')} · ${esc(d.transport)}</span>
    </div>
    </form>
    ${pnRenderSummaryCounts(st.latest_summary)}
    <div class="pn-activity">${[['pnui.contact','last_contact_utc'],['primenet.result_outbox','last_result_utc'],['primenet.prp_proofs','last_proof_upload_utc']]
      .map(([label,key])=>`<span>${t(label)}　${pnTimestamp(st.activity?.[key])}</span>`).join('')}</div>`;
}
function pnHistoryMatches(h){
  return !!h?.has_token&&Number(h.count)>0&&h.from===pnState.histFrom.trim()&&h.to===pnState.histTo.trim();
}
function primeNetBody(){
  const state=pnState,tab=state.subtab;
  if(tab==='log')return pnLogPage();
  if(kit.net.origin==='file'||!flowReady())return kitTableBody('net');
  if(!canUseTools())return hasHostTools()?toolAuthGate(t('primenet.auth_required'),t('primenet.auth_hint')):kitTableBody('net');
  const d=state.data;
  if(!d)return empty(state.error?esc(state.error):t('primenet.loading_primenet_status'));
  if(tab==='settings')return pnSettingsBody();
  const st=d.status||{},proofs=st.proofs||[],issues=st.issues||[];
  const pendingProofs=proofs.filter(p=>p.state!=='uploaded').length;
  const history=tab==='outbox'&&state.delivery==='history'&&d.enabled;
  const errors=[...new Set([state.error,d.error,st.error,st.preference_error].filter(Boolean))];
  return `<section class="tool-panel pn-panel" data-key="pn-${tab}">
    ${errors.map(err=>`<p class="kit-alert" role="alert">${esc(err)}</p>`).join('')}
    ${st.worker_count_unconfirmed?`<p class="tool-warn">${t('primenet.worker_count_pending')}</p>`:''}
    ${tab==='overview'?pnOverview(d,st):''}
    ${tab==='comm'?pnCommunication(d,st):''}
    ${tab==='outbox'&&!history?`<div class="pn-stack">
      <div class="tool-card">
        <div class="tool-card-head"><div><small>${t('caption.outbox')}</small><h3>${t('primenet.result_outbox')}</h3></div></div>
        <div class="kpi-row">
          <div class="kpi accent"><span>${t('pn.accepted')}</span><b>${esc(st.outbox?.accepted||'0')}</b></div>
          <div class="kpi"><span>${t('primenet.ready')}</span><b>${esc(st.outbox?.ready||'0')}</b></div>
          <div class="kpi"><span>${t('pnui.pending')}</span><b>${show(st.outbox?.pending??0)}</b></div>
          <div class="kpi"><span>${t('pnui.rejected')}</span><b>${show(st.outbox?.rejected??0)}</b></div>
          <div class="kpi"><span>${t('pn.excluded')}</span><b>${esc(st.excluded||'0')}</b></div>
          <div class="kpi"><span>${t('pn.invalid')}</span><b>${esc(st.invalid||'0')}</b></div>
        </div>
      </div>
      <div class="tool-card">
        <div class="tool-card-head">
          <div><small>${t('caption.proofs')}</small><h3>${t('primenet.prp_proofs')} (${pendingProofs} ${t('primenet.pending')} / ${proofs.length})</h3></div>
          <div class="tool-badges">
            ${pendingProofs&&d.enabled&&d.settings?.upload&&d.settings?.proofs?button('pn:act:proofs',t('primenet.retry_proofs'),'up',t('primenet.retry_proofs_label'),'',null,d.command_busy):''}
            <button type="button" class="status-auto" role="switch" aria-checked="${pnState.showUploaded}" data-action="pn:uploaded"><i></i>${t('pn.show_uploaded')}</button>
          </div>
        </div>
        ${proofs.filter(p=>pnState.showUploaded||p.state!=='uploaded').map(p=>{
          const b=Number(p.bytes)||0,rec=Number(p.received)||0;
          return `<div class="pn-proof-row"><b>M${esc(p.exponent)}</b><span class="pill">${esc(p.state)}</span>
            <span>${(rec/1048576).toFixed(2)} / ${(b/1048576).toFixed(2)} MiB</span>${progress(b?rec/b:0)}
            ${p.error?`<small class="kit-alert">${esc(p.error)}</small>`:''}</div>`;
        }).join('')||`<p class="tool-hint">${t('primenet.no_pending_proof_uploads')}</p>`}
      </div>
      ${issues.length?`<div class="tool-card"><div class="tool-card-head"><div><small>${t('caption.issues')}</small><h3>${t('primenet.issues')} (${issues.length})</h3></div></div>
        ${issues.map(i=>`<div class="pn-issue-row"><span class="pill warn">${esc(i.state||'issue')}</span>
          <b>${esc(i.kind||'')} ${i.exponent?'M'+esc(i.exponent):''}</b>
          <span>${esc(i.reason||[i.error,i.detail].filter(Boolean).join(' · ')||'—')}</span></div>`).join('')}
      </div>`:''}
    </div>`:''}

    ${pnState.subtab==='preview'?`<div class="tool-card">
      <div class="tool-card-head">
        <div><small>${t('caption.preview')}</small><h3>${t('primenet.b1_mapping_assignment_preview')}</h3></div>
        <div class="tool-badges">
          ${workers().length<=6?group('pn:previewWorker',workers().map(w=>[w.id,'W'+pad(w.id)]),state.previewWorker):`<select id="pnPreviewWorker" aria-label="${t('common.worker')}">${workers().map(w=>`<option value="${w.id}" ${pnState.previewWorker===w.id?'selected':''}>W${pad(w.id)}</option>`).join('')}</select>`}
          ${button('pn:act:preview_queue',t('primenet.preview_current_queue'),'queue',t('primenet.preview_queue'),'',null,d.command_busy)}
        </div>
      </div>
      <textarea id="pnPreviewInput" data-pn-input="pn-preview" class="tool-mono" rows="5" spellcheck="false" placeholder="${t('primenet.mapping_hint')}">${esc(pnState.previewText)}</textarea>
      <div class="tool-actions">
        ${button('pn:act:preview',t('primenet.calculate_preview'),'play',t('primenet.calculate'),'ink-button',null,d.command_busy||!pnState.previewText.trim())}
        ${button('pn:clearPreview',t('pn.clear_preview'),'close',t('pn.clear_preview'))}
      </div>
      ${Array.isArray(d.plans)&&d.plans.length?`<div class="kit-grid"><table class="pn-plan-table"><thead><tr>
        <th>#</th><th>${t('common.worker')}</th><th>${t('primenet.kind')}</th><th>${t('pn.target')}</th><th>${t('parameters')}</th>
      </tr></thead><tbody>${d.plans.map((p,i)=>`<tr class="${p.error?'kt-warn':''} ${i===pnState.selectedPlan?'selected-row':''}">
        <td><button data-action="pn:plan:${i}">${esc(p.row||String(i+1))}</button></td>
        <td><button data-action="pn:plan:${i}">${esc(p.worker||'—')}</button></td>
        <td><button data-action="pn:plan:${i}">${esc(p.kind||'—')}</button></td>
        <td><button data-action="pn:plan:${i}">${esc(p.target||'—')}</button></td>
        <td><button data-action="pn:plan:${i}">${esc(p.error||(p.original_b1?`B1 ${boundText(p.original_b1)} → ${boundText(p.b1)} × ${p.curves}`:p.b1?`B1 ${boundText(p.b1)} B2 ${boundText(p.b2)}`:p.save||p.line||'—'))}</button></td>
      </tr>`).join('')}</tbody></table></div>
      ${d.plans[pnState.selectedPlan]?`<div class="pn-plan-detail">
        ${d.plans[pnState.selectedPlan].original_b1?`<p>B1 ${esc(d.plans[pnState.selectedPlan].original_b1)} → ${esc(d.plans[pnState.selectedPlan].scaled)} → <b>${esc(d.plans[pnState.selectedPlan].b1)}</b> (${esc(d.plans[pnState.selectedPlan].source)}) · ×${esc(d.plans[pnState.selectedPlan].mapping_ratio)} / ×${esc(d.plans[pnState.selectedPlan].total_ratio)}</p>`:''}
        <pre class="tool-output">${esc(d.plans[pnState.selectedPlan].line||d.plans[pnState.selectedPlan].error||'')}</pre>
        ${d.plans[pnState.selectedPlan].line?button('pn:copyPlan',t('primenet.copy_line'),'copy',t('primenet.copy_line_label')):''}
      </div>`:''}`:''}
    </div>`:''}

    ${history?`<div class="tool-card">
      <div class="tool-card-head"><div><small>${t('caption.history')}</small><h3>${t('primenet.historical_result_submission')}</h3></div></div>
      <p class="tool-warn">${t('primenet.submit_preview_hint')}</p>
      <div class="tool-inline-row">${group('pn:histPeriod',[['day',t('primenet.24h')],['week',t('primenet.7d')],['month',t('primenet.30d')],
        ['today',t('pn.today')],['all',t('all')],['custom',t('custom')]],pnState.histPeriod)}</div>
      <div class="tool-form-2">
        <div class="tool-field"><label>${t('primenet.from_utc')}</label><input type="text" id="pnHistFrom" data-pn-input="pn-from" class="tool-mono" value="${esc(pnState.histFrom)}"></div>
        <div class="tool-field"><label>${t('primenet.to_utc')}</label><input type="text" id="pnHistTo" data-pn-input="pn-to" class="tool-mono" value="${esc(pnState.histTo)}"></div>
      </div>
      <div class="tool-actions">
        ${button('pn:act:history',t('primenet.preview_range'),'search',t('primenet.preview_range_label'),'ink-button',null,d.command_busy)}
        ${pnHistoryMatches(d.history)?button('pn:confirmHist',t('primenet.submit_matched_records'),'check',t('primenet.submit')+d.history.count,'',null,d.command_busy):''}
      </div>
      ${d.history?`<p class="tool-hint">${esc(d.history.from)} — ${esc(d.history.to)} · ${t('primenet.matched_label')}<b>${esc(d.history.count)}</b></p>
        ${d.history.rows?.length?`<div class="kit-grid"><table><thead><tr><th>UTC</th><th>${t('primenet.kind')}</th><th>${t('pn.target')}</th></tr></thead>
          <tbody>${d.history.rows.map(r=>`<tr><td>${esc(r.time)}</td><td>${esc(r.kind)}</td><td>M${esc(r.exponent)}</td></tr>`).join('')}</tbody></table></div>`:''}`:''}
    </div>`:''}
  </section>`;
}

async function pnAction(action,extra){
  const s=pnState;
  if(action==='log')return pnLogAction(extra);
  if(action==='sub')return pnSwitch(extra);
  if(action==='setup')return pnSwitch('settings');
  if(action==='policy'){pnSwitch('settings');return pnSettingsAction('group','sync')}
  if(action==='queue'){s.delivery='queue';pnSwitch('outbox');return}
  if(action==='delivery'){s.delivery=extra;draw();id('sheet').scrollTop=0;return}
  if(action==='uploaded'){s.showUploaded=!s.showUploaded;draw();return}
  if(action==='alerts'){s.alertsOnly=!s.alertsOnly;s.page=0;draw();return}
  if(action==='next'||action==='prev'){s.page+=action==='prev'?-1:1;draw();return}
  if(action==='previewWorker'){s.previewWorker=Number(extra);draw();return}
  if(action==='clearActions'){s.actions=[];draw();return}
  if(action==='choose'&&pnTasks.some(([k])=>k===extra)){
    s.actions=s.actions.includes(extra)?s.actions.filter(k=>k!==extra):[...s.actions,extra];
    draw();return;
  }
  if(action==='communicate'){
    if(!s.data?.enabled||s.busy||s.data.command_busy||!s.actions.length)return;
    const acts=pnTasks.map(([key])=>key).filter(k=>s.actions.includes(k)||k==='computer'&&s.actions.includes('progress'));
    if(await submitPrimeNet('primenet/action',{action:'communicate',contact:true,actions:acts.join(',')})){
      s.actions=[];toast(t('primenet.communication_started'));draw();
    }
    return;
  }
  if(action==='plan'){s.selectedPlan=Number(extra);draw();return}
  if(action==='clearPreview'){
    s.previewText='';s.selectedPlan=0;
    if(s.data)s.data.plans=[];
    const input=id('pnPreviewInput');
    if(input){input.value='';input.dispatchEvent(new Event('input',{bubbles:true}))}
    draw();return;
  }
  if(action==='copyPlan'){const line=s.data?.plans?.[s.selectedPlan]?.line;if(line)await copyLines(line);return}
  if(action==='histPeriod'){pnSetHistWindow(extra);draw();return}
  if(action==='disable'){
    confirmWork(t('primenet.disable_primenet'),t('primenet.stop_before_edit'),'pn:disableYes');
    popup.querySelector('[data-action="pn:disableYes"]').onclick=async e=>{
      e.stopPropagation();closePopup();
      try{if(!await submitPrimeNet('primenet/save',{enable:false}))return;s.draft=null;s.delivery='queue';s.actions=[];toast(t('primenet.primenet_disabled'));pnSwitch('overview')}
      catch(err){toast(err.message)}
    };
    return;
  }
  if(action==='confirmHist'){
    const h=s.data?.history;if(!pnHistoryMatches(h))return;
    confirmWork(t('pn.confirm'),
      `${esc(h.from)} — ${esc(h.to)}<br>${t('primenet.total')}<b>${esc(h.count)}</b>${t('primenet.records')}`,'pn:confirmHistYes');
    popup.querySelector('[data-action="pn:confirmHistYes"]').onclick=async e=>{
      e.stopPropagation();closePopup();
      const current=pnState.data?.history;
      if(!pnHistoryMatches(current)||current.count!==h.count||current.from!==h.from||current.to!==h.to){
        toast(t('primenet.submit_preview_hint'));return;
      }
      try{if(!await submitPrimeNet('primenet/action',{action:'confirm',confirm:'yes',from:h.from,to:h.to,count:h.count}))return;toast(t('primenet.history_submission_started'));draw()}
      catch(err){toast(err.message)}
    };
    return;
  }
  if(action==='act'){
    try{
      const body={action:extra};
      if(extra==='preview'||extra==='preview_queue'){body.worker=s.previewWorker;body.text=s.previewText;s.selectedPlan=0}
      if(extra==='history'){body.from=s.histFrom.trim();body.to=s.histTo.trim()}
      if(!await submitPrimeNet('primenet/action',body))return;
      toast(t('primenet.primenet_action_started'));
    }catch(e){toast(e.message)}
    draw();
  }
}

document.addEventListener('submit',e=>{
  if(e.target.id!=='pnCommForm')return;
  e.preventDefault();pnAction('communicate').catch(err=>toast(err.message));
});
document.addEventListener('input',e=>{
  if(ui.zone!=='primenet')return;
  const el=e.target;
  if(el.id==='pnQuery'){pnState.query=el.value;pnState.page=0;draw();return}
  if(el.id==='pnPreviewInput'){
    pnState.previewText=el.value;
    const submit=id('sheet').querySelector('[data-action="pn:act:preview"]');
    if(submit)submit.disabled=!!pnState.data?.command_busy||!el.value.trim();
  }
  else if(el.id==='pnHistFrom'){pnState.histFrom=el.value;pnState.histPeriod='custom';draw()}
  else if(el.id==='pnHistTo'){pnState.histTo=el.value;pnState.histPeriod='custom';draw()}
});
document.addEventListener('change',e=>{
  if(ui.zone!=='primenet')return;
  const el=e.target;
  if(el.id==='pnPreviewWorker'){pnState.previewWorker=Number(el.value)}
});
