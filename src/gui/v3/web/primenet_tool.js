// Full PrimeNet management console reusing GUI v2 PrimeNetManager protocol.
let pnState,pnPollTimer=0;
function resetPrimeNet(){
  clearTimeout(pnPollTimer);pnPollTimer=0;
  pnState={
    loaded:false,busy:false,data:null,subtab:'overview',showUploaded:false,
    previewWorker:1,previewText:'',selectedPlan:0,
    histPeriod:'day',histFrom:'',histTo:'',
    draft:null,ack:false,error:''
  };
}
function schedulePnPoll(){
  clearTimeout(pnPollTimer);pnPollTimer=0;
  if(pnState.data?.command_busy&&canUseTools()&&flowReady())pnPollTimer=setTimeout(()=>loadPrimeNetState(true),350);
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

async function loadPrimeNetState(silent=false){
  if(!canUseTools()||!flowReady())return;
  const owner=pnState;
  try{
    const data=await toolCall('primenet/state');
    if(owner!==pnState)return;
    pnState.data=data;pnState.loaded=true;pnState.error='';
    if(!pnState.histFrom)pnSetHistWindow('day');
    // Also mirror job rows into kit.net so existing table filters/export work smoothly.
    if(data.status_exists&&Array.isArray(data.status?.jobs)){
      kit.net=Object.assign(primeTable({
        transport:data.transport,enabled:data.enabled,
        time:data.status.time||data.status.last_sync_utc,
        communication_mode:data.status.communication_mode,
        registered:data.status.registered,
        outbox:data.status.outbox,
        issues:data.status.issues?.length||0,
        jobs:data.status.jobs
      },true),{name:'status.json',origin:'host'});
    }
    if(ui.zone==='tools'&&kit.tab==='net')draw();
    if(pnState.data?.command_busy)schedulePnPoll();
  }catch(e){if(!silent&&owner===pnState)pnState.error=e.message}
}

function pnOpenConfigModal(editing){
  const s=pnState.data?.settings||{user:'',has_user_id:false,computer:'',live:false,manual:false,keep:false,upload:true,proofs:true,types:[true,true,true,false],options:{}};
  pnState.draft={
    user:s.user||'',user_id:'',computer:s.computer||'',live:!!s.live,manual:!!s.manual,
    keep:!!s.keep,upload:!!s.upload,proofs:!!s.proofs,types:[...(s.types||[true,true,true,false])],
    options:{auto_fetch:'true',work_preference:'5',assignment_guard:'normal',stage2_backlog_guard:'normal',
      ecm_b1_map:'builtin',ecm_b1_fallback:'builtin',...(s.options||{})}
  };
  pnState.ack=false;
  const d=pnState.draft;
  const uploadTypes=['F','NF','PRP','S1-NF'];
  const advKeys=[
    ['work_preference',t('pn.work_preference'),'pref'],
    ['assignment_guard',t('pn.assignment_guard'),'guard'],
    ['stage2_backlog_guard',t('primenet.stage_2_backlog_guard'),'guard'],
    ['stage2_backlog_hours',t('primenet.stage_2_backlog_hours'),'text'],
    ['work_cache_hours',t('primenet.work_cache_hours'),'text'],
    ['max_assignments',t('primenet.max_assignments'),'text'],
    ['min_exponent',t('primenet.min_exponent'),'text'],
    ['max_exponent',t('max_exponent'),'text'],
    ['ecm_bounds_multiplier',t('primenet.ecm_bounds_multiplier'),'text'],
    ['ecm_b1_map',t('primenet.ecm_b1_map'),'b1map'],
    ['ecm_b1_levels',t('pn.ecm_b1_levels'),'text'],
    ['ecm_b1_min_ratio',t('primenet.b1_min_ratio'),'text'],
    ['ecm_b1_max_ratio',t('primenet.b1_max_ratio'),'text'],
    ['ecm_b1_fallback',t('primenet.b1_fallback'),'b1fb'],
    ['ecm_min_curves',t('primenet.ecm_min_curves'),'text'],
    ['ecm_max_curves',t('primenet.ecm_max_curves'),'text'],
    ['proof_chunk_mib',t('primenet.proof_chunk_mib'),'text'],
    ['prp_checkin_minutes',t('primenet.prp_checkin_min'),'text'],
    ['computer_update_hours',t('primenet.computer_update_hours'),'text'],
    ['checkin_hours',t('primenet.checkin_hours'),'text']
  ];
  const control=([k,lbl,kind])=>{
    const v=d.options[k]??'';
    if(kind==='pref')return `<div class="tool-field"><label>${esc(lbl)}</label><select data-pn-opt="${k}">${pnPrefs().map(([c,n])=>`<option value="${c}" ${String(v)===c?'selected':''}>${esc(n)}</option>`).join('')}</select></div>`;
    if(kind==='guard')return `<div class="tool-field"><label>${esc(lbl)}</label><select data-pn-opt="${k}">${['off','normal','strict'].map(c=>`<option value="${c}" ${v===c?'selected':''}>${c}</option>`).join('')}</select></div>`;
    if(kind==='b1map')return `<div class="tool-field"><label>${esc(lbl)}</label><select data-pn-opt="${k}">${['builtin','custom','off'].map(c=>`<option value="${c}" ${v===c?'selected':''}>${c}</option>`).join('')}</select></div>`;
    if(kind==='b1fb')return `<div class="tool-field"><label>${esc(lbl)}</label><select data-pn-opt="${k}">${['builtin','keep'].map(c=>`<option value="${c}" ${v===c?'selected':''}>${c}</option>`).join('')}</select></div>`;
    return `<div class="tool-field"><label>${esc(lbl)}</label><input type="text" data-pn-opt="${k}" value="${esc(v)}"></div>`;
  };
  modal('pnConfig',editing?t('primenet.edit_primenet_settings'):t('primenet.configure_primenet'),`<form id="pnConfigForm" class="pn-form">
    <div class="tool-subhead">${t('primenet.account_host_identity')}</div>
    <div class="tool-form-3">
      <div class="tool-field"><label>${t('primenet.user')}</label><input id="pnUser" required value="${esc(d.user)}" ${editing?'disabled':''}></div>
      <div class="tool-field"><label>${t('primenet.user_id')}</label><input id="pnUserId" type="password" autocomplete="off" placeholder="${s.has_user_id?t('primenet.keep_existing'):''}" ${editing?'disabled':''}></div>
      <div class="tool-field"><label>${t('primenet.computer')}</label><input id="pnComputer" required value="${esc(d.computer)}" ${editing?'disabled':''}></div>
    </div>
    <div class="tool-subhead">${t('primenet.transport_sync_policy')}</div>
    <div class="tool-checks">
      ${!editing?`<label class="tool-check"><input type="checkbox" id="pnLive" ${d.live?'checked':''}>${t('primenet.live_primenet_https')}</label>`:''}
      <label class="tool-check"><input type="checkbox" id="pnFetch" ${d.options.auto_fetch==='true'||d.options.auto_fetch==='1'?'checked':''}>${t('primenet.auto_fetch')}</label>
      <label class="tool-check"><input type="checkbox" id="pnUpload" ${d.upload?'checked':''}>${t('primenet.auto_submit')}</label>
      <label class="tool-check"><input type="checkbox" id="pnProofs" ${d.proofs?'checked':''}>${t('primenet.auto_upload_proofs')}</label>
      <label class="tool-check"><input type="checkbox" id="pnKeep" ${d.keep?'checked':''}>${t('primenet.keep_running_after_exit')}</label>
      <label class="tool-check"><input type="checkbox" id="pnManual" ${d.manual?'checked':''}>${t('primenet.manual_communication_only')}</label>
    </div>
    <div class="tool-inline-row"><span>${t('primenet.upload_types')}</span>
      <div class="tool-checks">${uploadTypes.map((u,i)=>`<label class="tool-check"><input type="checkbox" data-pn-type="${i}" ${d.types[i]?'checked':''}>${u}</label>`).join('')}</div></div>
    <details class="tool-details"><summary>${t('primenet.advanced_options_20')}</summary>
      <div class="tool-form-2">${advKeys.map(control).join('')}</div>
    </details>
    <div id="pnLiveNotice" ${d.live?'':'hidden'}>
      <p class="tool-warn">${t('primenet.live_warning')}</p>
      <label class="tool-check"><input type="checkbox" id="pnAck">${t('primenet.confirm_live')}</label>
    </div>
    <p class="work-error" role="alert"></p>
    <div class="confirm-actions">
      ${button('closePopup',t('pn.cancel'),'',t('pn.cancel'))}
      <button type="submit" class="ink-button">${editing?t('primenet.save_settings'):t('primenet.save_enable')}</button>
    </div>
  </form>`);
  const form=id('pnConfigForm');
  const liveBox=id('pnLive');
  if(liveBox)liveBox.onchange=()=>{id('pnLiveNotice').hidden=!liveBox.checked};
  form.onsubmit=async e=>{
    e.preventDefault();
    const opts={...d.options,auto_fetch:id('pnFetch').checked?'true':'false'};
    form.querySelectorAll('[data-pn-opt]').forEach(el=>{opts[el.dataset.pnOpt]=el.value.trim()});
    const types=[0,1,2,3].map(i=>form.querySelector(`[data-pn-type="${i}"]`).checked);
    const live=liveBox?liveBox.checked:d.live;
    try{
      const data=await toolCall('primenet/save','POST',{
        enable:true,acknowledged:!live||!!id('pnAck')?.checked,
        settings:{user:id('pnUser').value,user_id:id('pnUserId').value,computer:id('pnComputer').value,
          live,manual:id('pnManual').checked,keep:id('pnKeep').checked,upload:id('pnUpload').checked,
          proofs:id('pnProofs').checked,types,options:opts}
      });
      pnState.data=data;closePopup();toast(t('primenet.primenet_settings_saved'));draw();
    }catch(err){form.querySelector('.work-error').textContent=err.message}
  };
}

function pnOpenCommModal(reconcile=false){
  const s=pnState.data?.settings||{};
  modal('pnComm',t('primenet.primenet_communication'),`<form id="pnCommForm" class="pn-form">
    <div class="tool-subhead">${t('primenet.communication_policy')}</div>
    <div class="tool-checks">
      <label class="tool-check"><input type="radio" name="pnMode" value="auto" ${!s.manual?'checked':''}>${t('pn.automatic')}</label>
      <label class="tool-check"><input type="radio" name="pnMode" value="manual" ${s.manual?'checked':''}>${t('pn.manual_only')}</label>
    </div>
    <div class="tool-subhead">${t('primenet.one_shot_actions')}</div>
    <div class="tool-checks">
      <label class="tool-check"><input type="checkbox" id="pnDoContact" checked>${t('primenet.contact_server_now')}</label>
      <label class="tool-check"><input type="checkbox" id="pnActSync" ${!reconcile?'checked':''}>${t('primenet.routine_sync')}</label>
      <label class="tool-check"><input type="checkbox" id="pnActComp">${t('primenet.update_computer_info')}</label>
      <label class="tool-check"><input type="checkbox" id="pnActPref">${t('primenet.update_work_preferences')}</label>
      <label class="tool-check"><input type="checkbox" id="pnActProg">${t('primenet.force_progress_update')}</label>
      <label class="tool-check"><input type="checkbox" id="pnActRec" ${reconcile?'checked':''}>${t('primenet.reconcile_recover_jobs')}</label>
    </div>
    <p class="work-error" role="alert"></p>
    <div class="confirm-actions">
      ${button('closePopup',t('pn.cancel'),'',t('pn.cancel'))}
      <button type="submit" class="ink-button">${t('primenet.execute')}</button>
    </div>
  </form>`);
  id('pnCommForm').onsubmit=async e=>{
    e.preventDefault();
    const manual=id('pnCommForm').querySelector('input[name=pnMode]:checked').value==='manual';
    const contact=id('pnDoContact').checked;
    const acts=[];
    if(contact){
      if(id('pnActSync').checked)acts.push('sync');
      if(id('pnActComp').checked||id('pnActProg').checked)acts.push('computer');
      if(id('pnActPref').checked)acts.push('preferences');
      if(id('pnActProg').checked)acts.push('progress');
      if(id('pnActRec').checked)acts.push('reconcile');
    }
    try{
      pnState.data=await toolCall('primenet/action','POST',{action:'communicate',manual,contact,actions:acts.join(',')});
      closePopup();toast(contact?t('primenet.communication_started'):t('primenet.communication_mode_saved'));draw();
    }catch(err){id('pnCommForm').querySelector('.work-error').textContent=err.message}
  };
}

function pnRenderSummaryCounts(summary){
  if(!summary?.time)return '';
  const keys=[['computer',t('primenet.computer_label')],['preferences',t('primenet.prefs')],['moved',t('primenet.moved')],
    ['progress',t('notice.progress')],['results',t('results')],['proofs',t('primenet.proofs')],
    ['fetched',t('primenet.fetched')],['matched',t('primenet.matched')],['recovered',t('primenet.recovered')],
    ['blocked',t('primenet.blocked')],['skipped',t('primenet.skipped')]];
  const pills=keys.filter(([k])=>summary[k]&&summary[k]!=='0').map(([k,lbl])=>`<span class="pill">${lbl} <b>${esc(summary[k])}</b></span>`).join('');
  return `<div class="pn-summary-bar"><small>${t('primenet.latest_sync')} · ${esc(summary.time)}</small>
    ${summary.error?`<span class="pill warn">${esc(summary.error)}</span>`:pills||`<span class="tool-hint">${t('primenet.no_changes')}</span>`}</div>`;
}

function primeNetBody(){
  // When user explicitly opened a local file or no workflow is loaded, show the read-only snapshot table.
  if(kit.net.origin==='file'||!flowReady())return kitTableBody('net');
  if(!canUseTools())return hasHostTools()?
    toolAuthGate(t('primenet.auth_required'),
      t('primenet.auth_hint')):
    kitTableBody('net');
  const d=pnState.data;
  if(!d)return empty(t('primenet.loading_primenet_status'));
  const st=d.status||{},s=d.settings||{};
  const runnerBadge={running:[t('primenet.running'),'ok'],restarting:[t('primenet.restarting'),'warn'],idle:[t('primenet.idle'),'']}[d.runner_state]||['—',''];
  const subtabs=[['overview',t('primenet.overview_jobs')],['outbox',t('primenet.outbox_proofs')],
    ['preview',t('primenet.b1_preview')],...(d.enabled?[['history',t('primenet.history')]]:[])];
  if(!subtabs.some(x=>x[0]===pnState.subtab))pnState.subtab='overview';

  const jobs=st.jobs||[];
  const workersList=st.workers||[];
  const proofs=st.proofs||[];
  const pendingProofs=proofs.filter(p=>p.state!=='uploaded').length;
  const issues=st.issues||[];

  return `<section class="tool-panel pn-panel" data-key="pn-view">
    <div class="tool-card pn-header-card">
      <div class="tool-card-head">
        <div class="tool-badges wrap-badges">
          <span class="pill accent">${esc(d.transport)}</span>
          <span class="pill ${d.enabled?runnerBadge[1]:''}">${d.enabled?runnerBadge[0]:t('primenet.disabled')}</span>
          ${d.enabled?`<span class="pill">${s.manual?t('primenet.manual'):t('primenet.auto')}</span>`:''}
          ${st.registered==='1'?`<span class="pill ok">${t('pn.registered')}</span>`:d.enabled?`<span class="pill warn">${t('primenet.unconfirmed')}</span>`:''}
          ${s.user?`<span class="pill">${esc(s.user)} / ${esc(s.computer||'—')}</span>`:''}
          ${d.command_busy?`<span class="pill accent">${t('primenet.running_label')}${esc(d.command_action)}</span>`:''}
        </div>
        <div class="tool-badges">
          ${!d.enabled?button('pn:setup',t('primenet.setup_primenet'),'play',t('primenet.setup_enable'),'ink-button'):
            `${d.runner_state==='idle'?button('pn:act:run',t('primenet.start_runner'),'play',t('primenet.start')):''}
             ${button('pn:act:sync',t('pn.sync'),'refresh',t('primenet.sync'),'ink-button',null,d.command_busy)}
             ${button('pn:comm',t('primenet.communication_options'),'network',t('primenet.communicate'),'',null,d.command_busy)}
             ${button('pn:reconcile',t('primenet.reconcile'),'queue',t('primenet.reconcile_label'),'',null,d.command_busy)}
             ${pendingProofs&&s.upload&&s.proofs?button('pn:act:proofs',t('primenet.retry_proofs'),'up',t('primenet.retry_proofs_label'),'',null,d.command_busy):''}
             ${button('pn:edit',t('pn.edit'),'style',t('worker.settings'),'',null,d.command_busy)}
             ${button('pn:disable',t('primenet.disable_primenet'),'stop',t('pn.disable'),'',null,d.command_busy)}`}
        </div>
      </div>
      ${d.error?`<p class="kit-alert">${esc(d.error)}</p>`:''}
      ${st.error?`<p class="kit-alert">${esc(st.error)}</p>`:''}
      ${st.preference_error?`<p class="tool-warn">${esc(st.preference_error)}</p>`:''}
      ${st.worker_count_unconfirmed?`<p class="tool-warn">${t('primenet.worker_count_pending')}</p>`:''}
      ${pnRenderSummaryCounts(st.latest_summary)}
      <div class="pn-subtabs">
        ${subtabs.map(([k,lbl])=>button('pn:sub:'+k,lbl,'',esc(lbl),'chip',pnState.subtab===k)).join('')}
        <div class="spacer"></div>
        <small class="tool-hint">${t('primenet.last_sync')}${esc(st.last_sync_utc||st.time||'—')}</small>
      </div>
    </div>

    ${pnState.subtab==='overview'?`<div class="pn-stack">
      ${workersList.length?`<div class="tool-card">
        <div class="tool-card-head"><div><small>${t('caption.workers')}</small><h3>${t('primenet.worker_scheduling')}</h3></div></div>
        <div class="kit-grid"><table class="pn-workers-table"><thead><tr>
          <th>${t('common.worker')}</th><th>${t('primenet.local_pref')}</th><th>${t('primenet.last_pref')}</th>
          <th>${t('primenet.pref_status')}</th><th>${t('primenet.queued')}</th><th>${t('primenet.duration')}</th><th>${t('primenet.state')}</th>
        </tr></thead><tbody>${workersList.map(w=>`<tr>
          <td>W${pad(w.worker)}</td><td>${esc(pnPrefLabel(w.work_preference))}</td><td>${esc(pnPrefLabel(w.last_preference))}</td>
          <td>${esc(w.preference_status||'—')}</td><td>${esc(w.worktodo_tasks||'—')}</td>
          <td>${esc(w.eta_text||'—')}</td><td>${esc(w.status||'—')}${w.timing_wait?' · '+esc(w.timing_wait):''}</td>
        </tr>`).join('')}</tbody></table></div>
      </div>`:''}

      <div class="tool-card">
        <div class="tool-card-head">
          <div><small>${t('caption.assignments')}</small><h3>${t('primenet.tracked_assignments')} (${jobs.length})</h3></div>
          ${st.activity?`<details class="pn-stamps"><summary>${t('primenet.timestamps')}</summary><div>
            ${['last_computer_update_utc','last_contact_utc','last_preferences_utc','last_progress_utc','last_result_utc','last_proof_upload_utc','last_reconcile_utc']
              .map(k=>`<span>${k.replace(/^last_|_utc$/g,'')}: <b>${esc(st.activity[k]||'—')}</b></span>`).join('')}
          </div></details>`:''}
        </div>
        ${jobs.length?`<div class="kit-grid"><table class="kt-net"><thead><tr>
          <th>${t('common.worker')}</th><th>${t('notice.queue')}</th><th>${t('pn.target')}</th><th>${t('primenet.phase')}</th>
          <th>${t('primenet.progress_details')}</th><th>ETA</th><th>${t('primenet.note')}</th>
        </tr></thead><tbody>${jobs.map(j=>{
          const warn=!!(j.reason||j.failed||j.error);
          const detail=j.prp?`${j.prp} · ${fmt(Number(j.percent),3)}%${j.proof_phase?' · '+j.proof_phase+(j.proof_total?` ${j.proof_done}/${j.proof_total}`:''):''}`:
            j.b1?`B1 ${boundText(j.b1)} · S1 ${j.stage1||0}/${j.curves||0} · S2 ${j.stage2||0}/${j.curves||0}`:
            j.reported_percent?j.reported_percent+'%':'—';
          return `<tr class="${warn?'kt-warn':''}">
            <td>${esc(j.worker||'—')}</td><td>${esc(j.queue_worker||j.worker||'—')}</td>
            <td>${j.exponent?'M'+esc(j.exponent):'—'}</td><td>${esc(j.phase||'—')}</td>
            <td>${esc(detail)}</td><td>${esc(j.reported_eta||(j.eta?duration(Number(j.eta)):'—'))}</td>
            <td>${esc(j.reason||j.error||(j.received_type?t('primenet.type_prefix')+j.received_type:'—'))}</td>
          </tr>`;
        }).join('')}</tbody></table></div>`:
        `<p class="tool-hint">${d.status_exists?t('primenet.no_tracked_primenet_assignments'):t('primenet.no_local_status_json_yet')}</p>`}
      </div>
    </div>`:''}

    ${pnState.subtab==='outbox'?`<div class="pn-stack">
      <div class="tool-card">
        <div class="tool-card-head"><div><small>${t('caption.outbox')}</small><h3>${t('primenet.result_outbox')}</h3></div></div>
        <div class="kpi-row">
          <div class="kpi accent"><span>${t('pn.accepted')}</span><b>${esc(st.outbox?.accepted||'0')}</b></div>
          <div class="kpi"><span>${t('primenet.ready')}</span><b>${esc(st.outbox?.ready||'0')}</b></div>
          <div class="kpi"><span>${t('pn.excluded')}</span><b>${esc(st.excluded||'0')}</b></div>
          <div class="kpi"><span>${t('pn.invalid')}</span><b>${esc(st.invalid||'0')}</b></div>
        </div>
      </div>
      <div class="tool-card">
        <div class="tool-card-head">
          <div><small>${t('caption.proofs')}</small><h3>${t('primenet.prp_proofs')} (${pendingProofs} ${t('primenet.pending')} / ${proofs.length})</h3></div>
          <label class="tool-check"><input type="checkbox" id="pnShowUploaded" ${pnState.showUploaded?'checked':''}>${t('pn.show_uploaded')}</label>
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
          <select id="pnPreviewWorker">${workers().map(w=>`<option value="${w.id}" ${pnState.previewWorker===w.id?'selected':''}>W${pad(w.id)}</option>`).join('')}</select>
          ${button('pn:act:preview_queue',t('primenet.preview_current_queue'),'queue',t('primenet.preview_queue'),'',null,d.command_busy)}
        </div>
      </div>
      <textarea id="pnPreviewInput" class="tool-mono" rows="5" spellcheck="false" placeholder="${t('primenet.mapping_hint')}">${esc(pnState.previewText)}</textarea>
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

    ${pnState.subtab==='history'&&d.enabled?`<div class="tool-card">
      <div class="tool-card-head"><div><small>${t('caption.history')}</small><h3>${t('primenet.historical_result_submission')}</h3></div></div>
      <p class="tool-warn">${t('primenet.submit_preview_hint')}</p>
      <div class="tool-inline-row">${group('pn:histPeriod',[['day',t('primenet.24h')],['week',t('primenet.7d')],['month',t('primenet.30d')],
        ['today',t('pn.today')],['all',t('all')],['custom',t('custom')]],pnState.histPeriod)}</div>
      <div class="tool-form-2">
        <div class="tool-field"><label>${t('primenet.from_utc')}</label><input type="text" id="pnHistFrom" class="tool-mono" value="${esc(pnState.histFrom)}"></div>
        <div class="tool-field"><label>${t('primenet.to_utc')}</label><input type="text" id="pnHistTo" class="tool-mono" value="${esc(pnState.histTo)}"></div>
      </div>
      <div class="tool-actions">
        ${button('pn:act:history',t('primenet.preview_range'),'search',t('primenet.preview_range_label'),'ink-button',null,d.command_busy)}
        ${d.history?.has_token?button('pn:confirmHist',t('primenet.submit_matched_records'),'check',t('primenet.submit')+d.history.count,'',null,d.command_busy):''}
      </div>
      ${d.history?`<p class="tool-hint">${esc(d.history.from)} — ${esc(d.history.to)} · ${t('primenet.matched_label')}<b>${esc(d.history.count)}</b></p>
        ${d.history.rows?.length?`<div class="kit-grid"><table><thead><tr><th>UTC</th><th>${t('primenet.kind')}</th><th>${t('pn.target')}</th></tr></thead>
          <tbody>${d.history.rows.map(r=>`<tr><td>${esc(r.time)}</td><td>${esc(r.kind)}</td><td>M${esc(r.exponent)}</td></tr>`).join('')}</tbody></table></div>`:''}`:''}
    </div>`:''}
  </section>`;
}

async function pnAction(action,extra){
  const s=pnState;
  if(action==='sub'){s.subtab=extra;draw();return}
  if(action==='setup'){pnOpenConfigModal(false);return}
  if(action==='edit'){pnOpenConfigModal(true);return}
  if(action==='comm'){pnOpenCommModal(false);return}
  if(action==='reconcile'){pnOpenCommModal(true);return}
  if(action==='plan'){s.selectedPlan=Number(extra);draw();return}
  if(action==='clearPreview'){s.previewText='';if(s.data)s.data.plans=[];draw();return}
  if(action==='copyPlan'){const line=s.data?.plans?.[s.selectedPlan]?.line;if(line)await copyLines(line);return}
  if(action==='histPeriod'){pnSetHistWindow(extra);draw();return}
  if(action==='disable'){
    confirmWork(t('primenet.disable_primenet'),t('primenet.stop_before_edit'),'pn:disableYes');
    popup.querySelector('[data-action="pn:disableYes"]').onclick=async e=>{
      e.stopPropagation();closePopup();
      try{s.data=await toolCall('primenet/save','POST',{enable:false});toast(t('primenet.primenet_disabled'));draw()}
      catch(err){toast(err.message)}
    };
    return;
  }
  if(action==='confirmHist'){
    const h=s.data?.history;if(!h?.has_token)return;
    confirmWork(t('pn.confirm'),
      `${esc(h.from)} — ${esc(h.to)}<br>${t('primenet.total')}<b>${esc(h.count)}</b>${t('primenet.records')}`,'pn:confirmHistYes');
    popup.querySelector('[data-action="pn:confirmHistYes"]').onclick=async e=>{
      e.stopPropagation();closePopup();
      try{s.data=await toolCall('primenet/action','POST',{action:'confirm',confirm:'yes'});toast(t('primenet.history_submission_started'));draw()}
      catch(err){toast(err.message)}
    };
    return;
  }
  if(action==='act'){
    try{
      const body={action:extra};
      if(extra==='preview'||extra==='preview_queue'){body.worker=s.previewWorker;body.text=s.previewText;s.selectedPlan=0}
      if(extra==='history'){body.from=s.histFrom.trim();body.to=s.histTo.trim()}
      s.data=await toolCall('primenet/action','POST',body);
      toast(t('primenet.primenet_action_started'));
      schedulePnPoll();
    }catch(e){toast(e.message)}
    draw();
  }
}

document.addEventListener('input',e=>{
  if(ui.zone!=='tools'||kit.tab!=='net')return;
  const el=e.target;
  if(el.id==='pnPreviewInput')pnState.previewText=el.value;
  else if(el.id==='pnHistFrom'){pnState.histFrom=el.value;pnState.histPeriod='custom'}
  else if(el.id==='pnHistTo'){pnState.histTo=el.value;pnState.histPeriod='custom'}
});
document.addEventListener('change',e=>{
  if(ui.zone!=='tools'||kit.tab!=='net')return;
  const el=e.target;
  if(el.id==='pnShowUploaded'){pnState.showUploaded=el.checked;draw()}
  else if(el.id==='pnPreviewWorker'){pnState.previewWorker=Number(el.value)}
});
