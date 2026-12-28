// Worktodo generator UI: shares the Queue tab with read-only queue inspection.
let genState;
function resetGen(){
  genState={
    mode:'generate',workers:[],loaded:false,busy:false,error:'',
    input:'',split:false,worker:1,targets:new Set(),
    curve:'e',ecmToPm1:false,useRec:true,blocksPerSm:2,curvesFixed:-1,
    b1:'',b2Mode:0,b2Abs:'',b2Ratio:'',savePattern:'{curve}_{target}_{b1}.save',aidMode:0,
    dedup:true,sortBy:'n',sortDesc:false,sortFactors:false,skipCurves:0,
    minN:'',maxN:'',minCurves:'',maxCurves:'',
    pm1Convert:true,pm1DropDepth:true,pm1B1:'',pm1Aid:0,
    preview:null,previewSig:'',textSize:13
  };
}
resetGen();

function genInspectInput(text){
  let ecm=0,prp=0,pm1=0,pfactor=false;
  for(const raw of text.split(/\r\n?|\n/)){
    const line=raw.trim();
    if(!line||/^(;|#|\/\/|\[)/.test(line))continue;
    if(/^(ECM2|ECM)=/i.test(line))ecm++;
    else if(/^(PRP|PRPDC|PRPCF|PRPCFDC)=/i.test(line))prp++;
    else if(/^PFACTOR=/i.test(line)){pm1++;pfactor=true}
    else if(/^(PFACTOR|PMINUS1|P-1)=/i.test(line))pm1++;
  }
  const kinds=(ecm>0)+(prp>0)+(pm1>0);
  return {family:kinds>1?'mixed':ecm?'ecm':prp?'prp':pm1?'pm1':'empty',tasks:ecm+prp+pm1,pfactor};
}

function genSelectedTargets(){
  const g=genState;
  if(g.split)return [...g.targets].sort((a,b)=>a-b);
  return g.worker?[g.worker]:[];
}

function genHasCpu(){
  const sel=new Set(genSelectedTargets());
  return genState.workers.some(w=>sel.has(w.id)&&w.stage1_target==='cpu');
}

function genSignature(){
  const g=genState;
  return JSON.stringify([g.input,genSelectedTargets(),g.curve,g.ecmToPm1,g.useRec,g.blocksPerSm,g.curvesFixed,
    g.b1,g.b2Mode,g.b2Abs,g.b2Ratio,g.savePattern,g.aidMode,g.dedup,g.sortBy,g.sortDesc,
    g.sortFactors,g.skipCurves,g.minN,g.maxN,g.minCurves,g.maxCurves,g.pm1Convert,g.pm1DropDepth,g.pm1B1,g.pm1Aid]);
}

async function loadGenInfo(){
  if(!canUseTools()||!flowReady())return;
  const owner=genState;
  try{
    const data=await toolCall('generator/info');
    if(owner!==genState)return;
    genState.workers=data.workers||[];
    genState.loaded=true;
    const s1=genState.workers.filter(w=>w.accepts_stage1);
    if(!genState.targets.size)s1.forEach(w=>genState.targets.add(w.id));
    if(!s1.some(w=>w.id===genState.worker))genState.worker=s1[0]?.id||0;
    if(genHasCpu())genState.useRec=false;
    if(ui.zone==='tools'&&kit.tab==='queue')draw();
  }catch(e){if(owner===genState)genState.error=e.message}
}

function genWorkerTag(w){
  const dev=w.stage1_target==='npu'?'NPU':w.stage1_target==='cpu'?'CPU':w.stage1_device!=null?'GPU '+w.stage1_device:'';
  return ['#'+w.id,dev,w.name].filter(Boolean).join(' · ');
}

function genBody(){
  const g=genState;
  if(!flowReady())return empty(t('queue.no_workflow_loaded'),
    button('gen:mode:inspect',t('tools.inspect'),'open',t('tools.inspect'))+
    (onDesktop()?button('work:edit',t('nav.toml'),'gear',t('nav.workflow'),'ink-button'):''));
  if(ui.preview&&!g.loaded){
    g.workers=workers().map(({id,device})=>({id,name:device,accepts_stage1:true}));
    g.targets=new Set(g.workers.map(w=>w.id));g.loaded=true;
  }
  if(!ui.preview&&!canUseTools())return hasHostTools()?
    toolAuthGate(t('queue.auth_required'),
      t('queue.auth_hint')):
    empty(t('queue.worktodo_generator_unavailable'),
      t('queue.inspect_hint'));
  const info=genInspectInput(g.input);
  const ecm=info.family==='ecm'||info.family==='empty',pm1=info.family==='pm1',prp=info.family==='prp',mixed=info.family==='mixed';
  const ecmPm1=ecm&&g.ecmToPm1;
  const cpu=genHasCpu();
  if(cpu&&g.useRec)g.useRec=false;
  const current=g.preview&&g.previewSig===genSignature();
  const s1=g.workers.filter(w=>w.accepts_stage1);
  const sel=genSelectedTargets();
  const nonGpuSel=g.workers.some(w=>sel.includes(w.id)&&w.stage1_target&&w.stage1_target!=='gpu');
  const curves=[['e','Edwards Z2 × Z8 (Prime95)',false],['m0','Montgomery param 0 (Suyama)',false],
    ['m2','Montgomery param 2',true],['m3','Montgomery param 3',true]];
  const b2Modes=[[0,t('queue.keep')],[1,t('queue.absolute')],[2,t('queue.ratio')],[3,t('queue.zero')]];
  const aidModes=[[0,t('queue.keep')],[1,t('t_level.remove_history')],[2,t('queue.replace_n_a')]];
  const famBadge={empty:t('queue.ready'),ecm:ecmPm1?'ECM → P-1':'ECM',prp:'PRP',pm1:info.pfactor?'P-1 / Pfactor':'P-1',mixed:t('queue.mixed')}[info.family];
  const needsB1=pm1&&info.pfactor&&g.pm1Convert&&!g.pm1B1.trim();

  return `<section class="tool-panel gen-panel" data-key="gen-view">
    <div class="tool-grid-2">
      <div class="tool-col">
        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>01 / ${t('caption.input')}</small><h3>${t('queue.paste_assignments')}</h3></div>
            <div class="tool-badges">
              <span class="pill ${mixed?'warn':'accent'}">${famBadge}</span>
              <span class="pill">${t('queue.tasks')}<b>${info.tasks}</b></span>
              ${group('gen:font',[[12,'12px'],[13,'13px'],[15,'15px']],g.textSize)}
            </div>
          </div>
          <p class="tool-hint">${t('queue.supported_tasks')}</p>
          <textarea id="genInput" class="tool-mono fs-${g.textSize}" rows="7" spellcheck="false"
            placeholder="ECM2=1,2,18049,-1,110e6,0,100&#10;PRP=AID,1,2,136279841,-1,72,0">${esc(g.input)}</textarea>
          ${mixed?`<p class="kit-alert">${t('queue.mixed_families')}</p>`:''}
        </div>

        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>02 / ${t('caption.targets')}</small><h3>${t('queue.target_workers_curve')}</h3></div>
            <label class="tool-check"><input type="checkbox" id="genSplit" ${g.split?'checked':''}>${t('queue.split_across_workers')}</label>
          </div>
          ${g.split?`<div class="worker-pick-bar">
            ${button('gen:allWorkers',t('generator.all'),'',t('queue.all'))}
            ${button('gen:noWorkers',t('pn.clear_preview'),'',t('queue.none'))}
            <span class="tool-hint">${t('queue.selected')}${sel.length} / ${s1.length}</span>
          </div><div class="worker-chips">
            ${g.workers.map(w=>`<button type="button" class="chip" data-action="gen:toggleWorker:${w.id}" aria-pressed="${g.targets.has(w.id)}" ${w.accepts_stage1?'':'disabled'} title="${esc(w.worktodo)}">${esc(genWorkerTag(w))}${w.accepts_stage1?'':' · S2'}</button>`).join('')}
          </div>`:`<div class="tool-field"><label for="genWorker">${t('queue.target_worker')}</label>
            <select id="genWorker">${g.workers.map(w=>`<option value="${w.id}" ${g.worker===w.id?'selected':''} ${w.accepts_stage1?'':'disabled'}>${esc(genWorkerTag(w))}${w.accepts_stage1?'':' ('+t('queue.stage_2_only')+')'}</option>`).join('')}</select></div>`}

          ${ecm?`<div class="tool-checks">
            <label class="tool-check" title="${esc(t('generator.ecm_to_pm1_hint'))}"><input type="checkbox" id="genEcmToPm1" ${g.ecmToPm1?'checked':''}>${t('generator.ecm_to_pm1')}</label>
          </div>`:''}

          ${ecm&&!ecmPm1?`<div class="tool-subhead">${t('queue.curve_construction')}</div>
          <div class="curve-row">${curves.map(([k,lbl,gpuOnly])=>button('gen:curve:'+k,lbl,'',esc(lbl),'chip',g.curve===k,cpu&&gpuOnly)).join('')}</div>
          <div class="tool-form-2">
            <div class="tool-field">
              <label>${g.useRec?t('blocks_per_sm'):t('queue.fixed_curves_1_keep')}</label>
              ${g.useRec?`<input type="number" id="genBlocks" min="1" max="1024" value="${g.blocksPerSm}">`:
                `<input type="number" id="genFixed" min="-1" max="10000000" value="${g.curvesFixed}">`}
            </div>
            <label class="tool-check align-end"><input type="checkbox" id="genUseRec" ${g.useRec?'checked':''} ${cpu?'disabled':''}>${t('queue.use_gpu_recommended_curves')}</label>
          </div>`:''}

          ${ecm||pm1?`<div class="tool-subhead">${t('queue.bounds_identifiers')}</div>
          <div class="tool-form-2">
            <div class="tool-field"><label>B1</label>
              <input type="text" id="genB1" value="${esc(pm1?g.pm1B1:g.b1)}" placeholder="${pm1&&info.pfactor&&g.pm1Convert?t('queue.required'):t('queue.keep_original')}"></div>
            <div class="tool-field"><label>B2 ${g.b2Mode===2?'(B1 ×)':''}</label>
              <div class="inline-field">
                ${g.b2Mode===1?`<input type="text" id="genB2Val" value="${esc(g.b2Abs)}" placeholder="B2">`:
                  g.b2Mode===2?`<input type="text" id="genB2Val" value="${esc(g.b2Ratio)}" placeholder="B2/B1">${button('gen:readRatio',t('queue.read_saved_b2_ratio'),'refresh',t('queue.read'),'',null,ui.preview)}`:
                  `<input type="text" disabled value="${g.b2Mode===3?'0':t('queue.keep_label')}">`}
              </div>
            </div>
          </div>
          <div class="tool-inline-row"><span>B2 ${t('queue.mode')}</span>${group('gen:b2Mode',b2Modes,g.b2Mode)}</div>
          <div class="tool-inline-row"><span>AID</span>${group('gen:aid',aidModes,pm1?g.pm1Aid:g.aidMode)}</div>`:''}

          ${ecm&&!ecmPm1?`<div class="tool-field"><label for="genPattern">${t('queue.save_filename_pattern')}</label>
            <input type="text" id="genPattern" value="${esc(g.savePattern)}"></div>`:''}

          ${ecmPm1&&nonGpuSel?`<p class="tool-warn">${t('generator.pm1_gpu')}</p>`:''}

          ${pm1?`<div class="tool-checks">
            ${info.pfactor?`<label class="tool-check"><input type="checkbox" id="genPm1Convert" ${g.pm1Convert?'checked':''}>${t('generator.convert')}</label>`:''}
            <label class="tool-check"><input type="checkbox" id="genPm1Drop" ${g.pm1DropDepth?'checked':''} ${g.b2Mode===0?'disabled':''}>${t('queue.drop_tf_depth_on_b2_override')}</label>
          </div>`:''}

          ${ecm?`<details class="tool-details"><summary>${t('queue.filters_dedup_ordering')}</summary>
            <div class="tool-checks">
              <label class="tool-check"><input type="checkbox" id="genDedup" ${g.dedup?'checked':''}>${t('deduplicate')}</label>
              <label class="tool-check"><input type="checkbox" id="genSortDesc" ${g.sortDesc?'checked':''}>${t('descending')}</label>
              <label class="tool-check"><input type="checkbox" id="genSortFactors" ${g.sortFactors?'checked':''}>${t('sort_known_factors')}</label>
            </div>
            <div class="tool-form-3">
              <div class="tool-field"><label>${t('sort_keys')}</label><input type="text" id="genSortBy" value="${esc(g.sortBy)}" placeholder="n,k,b,c"></div>
              ${!ecmPm1?`<div class="tool-field"><label>${t('skip_curves')}</label><input type="number" id="genSkip" min="0" value="${g.skipCurves}"></div>`:''}
              <div class="tool-field"><label>${t('queue.min_n')}</label><input type="text" id="genMinN" value="${esc(g.minN)}" placeholder="—"></div>
              <div class="tool-field"><label>${t('queue.max_n')}</label><input type="text" id="genMaxN" value="${esc(g.maxN)}" placeholder="—"></div>
              <div class="tool-field"><label>${t('queue.min_curves')}</label><input type="text" id="genMinC" value="${esc(g.minCurves)}" placeholder="—"></div>
              <div class="tool-field"><label>${t('queue.max_curves')}</label><input type="text" id="genMaxC" value="${esc(g.maxCurves)}" placeholder="—"></div>
            </div>
          </details>`:''}

        </div>
      </div>

      <div class="tool-col">
        <div class="tool-card tool-fill">
          <div class="tool-card-head">
            <div><small>03 / ${t('caption.preview')}</small><h3>${t('queue.queue_preview_distribution')}</h3></div>
            ${g.preview?`<span class="pill ${current?'ok':'warn'}">${current?t('queue.current'):t('queue.expired')}</span>`:''}
          </div>
          <div class="tool-actions">
            ${button('gen:preview',t('generate_preview'),'play',g.busy?t('queue.working'):t('generate_preview'),'ink-button',null,ui.preview||!g.loaded||g.busy||!sel.length||mixed||needsB1||!g.input.trim())}
            ${button('gen:apply',t('append_to_queue'),'check',t('append_to_queue'),'',null,ui.preview||g.busy||!current||!!g.preview.copy_only)}
            ${button('gen:copy',t('queue.copy_preview'),'copy',t('queue.copy'),'',null,!g.preview?.text)}
            ${button('gen:clear',t('queue.clear'),'close',t('pn.clear_preview'))}
          </div>
          ${g.error?`<p class="kit-alert" role="alert">${esc(g.error)}</p>`:''}
          ${g.preview?`<div class="kpi-row">
            <div class="kpi"><span>${t('worker.read_label')}</span><b>${g.preview.read}</b></div>
            <div class="kpi accent"><span>${t('queue.output')}</span><b>${g.preview.output_count}</b></div>
            <div class="kpi"><span>${t('queue.duplicates')}</span><b>${g.preview.duplicates}</b></div>
            ${g.preview.converted?`<div class="kpi"><span>${t('queue.converted')}</span><b>${g.preview.converted}</b></div>`:''}
          </div>
          ${g.preview.segments?.length?`<div class="dist-chips">${g.preview.segments.map(s=>`<span class="pill">W${pad(s.worker)} × <b>${s.count}</b></span>`).join('')}</div>`:''}
          ${g.preview.b2_overrides?`<p class="tool-hint">B2 ${t('queue.override')}: ${integer(g.preview.b2_min)}${g.preview.b2_max!==g.preview.b2_min?' – '+integer(g.preview.b2_max):''} (${g.preview.b2_overrides})</p>`:''}
          ${g.preview.copy_only?`<p class="kit-alert">${t('queue.copy_only_batch')}${esc(g.preview.copy_only)}</p>`:''}
          ${(g.preview.parse_errors||[]).map(e=>`<p class="kit-alert">${esc(e)}</p>`).join('')}
          ${(g.preview.warnings||[]).map(w=>`<p class="tool-warn">${esc(w)}</p>`).join('')}
          <pre class="tool-output fs-${g.textSize}" tabindex="0">${esc(g.preview.text||t('queue.no_output_lines'))}</pre>`:
          `<div class="tool-empty-box">${icon('queue')}<p>${ui.preview?t('queue.preview_only'):t('queue.preview_hint')}</p></div>`}
        </div>
      </div>
    </div>
  </section>`;
}

async function genAction(action,extra){
  const g=genState;
  if(action==='mode'){g.mode=extra;if(extra==='generate'&&!g.loaded)loadGenInfo();draw();id('sheet').scrollTop=0;return}
  if(action==='font'){g.textSize=Number(extra);draw();return}
  if(action==='curve'){g.curve=extra;draw();return}
  if(action==='b2Mode'){g.b2Mode=Number(extra);draw();return}
  if(action==='aid'){if(genInspectInput(g.input).family==='pm1')g.pm1Aid=Number(extra);else g.aidMode=Number(extra);draw();return}
  if(action==='allWorkers'){g.workers.filter(w=>w.accepts_stage1).forEach(w=>g.targets.add(w.id));draw();return}
  if(action==='noWorkers'){g.targets.clear();draw();return}
  if(action==='toggleWorker'){
    const n=Number(extra);
    if(g.targets.has(n))g.targets.delete(n);else g.targets.add(n);
    draw();return;
  }
  if(action==='clear'){g.input='';g.preview=null;g.previewSig='';g.error='';draw();return}
  if(action==='copy'){if(g.preview?.text)await copyLines(g.preview.text);return}
  if(action==='readRatio'){
    try{
      g.error='';
      const data=await toolCall('generator/ratio','POST',{targets:genSelectedTargets()});
      g.b2Ratio=data.ratio;toast(t('queue.loaded_b2_ratio')+data.ratio);
    }catch(e){g.error=e.message;toast(e.message)}
    draw();return;
  }
  if(action==='preview'){
    if(g.busy)return;
    g.busy=true;g.error='';draw();
    const sig=genSignature();
    try{
      const body={
        input:g.input,targets:genSelectedTargets(),curve_type:g.curve,ecm_to_pm1:g.ecmToPm1,use_recommended:g.useRec,
        blocks_per_sm:g.blocksPerSm,curves_fixed:g.curvesFixed,b1:g.b1,b2_mode:g.b2Mode,
        b2_absolute:g.b2Abs,b2_ratio:g.b2Ratio,save_pattern:g.savePattern,aid_mode:g.aidMode,
        dedup:g.dedup,sort_by:g.sortBy,sort_desc:g.sortDesc,sort_factors:g.sortFactors,
        skip_curves:g.skipCurves,min_n:g.minN.trim(),max_n:g.maxN.trim(),
        min_curves:g.minCurves.trim(),max_curves:g.maxCurves.trim(),
        pm1_convert:g.pm1Convert,pm1_drop_depth:g.pm1DropDepth,pm1_b1:g.pm1B1,pm1_aid_mode:g.pm1Aid
      };
      const res=await toolCall('generator/preview','POST',body);
      g.preview=res;g.previewSig=sig;
      toast(t('message.preview_ready')+res.output_count+t('queue.lines'));
    }catch(e){g.error=e.message;g.preview=null}
    finally{g.busy=false;draw()}
    return;
  }
  if(action==='apply'){
    if(g.busy||!g.preview||g.previewSig!==genSignature())return;
    g.busy=true;g.error='';draw();
    try{
      const res=await toolCall('generator/apply','POST',{token:g.preview.token});
      g.previewSig='';
      toast(t('queue.appended_to_queue')+res.count+t('queue.lines'));
    }catch(e){g.error=e.message;toast(e.message)}
    finally{g.busy=false;draw()}
  }
}

document.addEventListener('input',e=>{
  if(ui.zone!=='tools'||kit.tab!=='queue'||genState.mode!=='generate')return;
  const g=genState,el=e.target;
  if(el.id==='genInput'){g.input=el.value;draw()}
  else if(el.id==='genB1'){if(genInspectInput(g.input).family==='pm1')g.pm1B1=el.value;else g.b1=el.value}
  else if(el.id==='genB2Val'){if(g.b2Mode===1)g.b2Abs=el.value;else if(g.b2Mode===2)g.b2Ratio=el.value}
  else if(el.id==='genPattern')g.savePattern=el.value;
  else if(el.id==='genBlocks')g.blocksPerSm=Math.max(1,Number(el.value)||2);
  else if(el.id==='genFixed')g.curvesFixed=Number(el.value);
  else if(el.id==='genSortBy')g.sortBy=el.value;
  else if(el.id==='genSkip')g.skipCurves=Math.max(0,Number(el.value)||0);
  else if(el.id==='genMinN')g.minN=el.value;
  else if(el.id==='genMaxN')g.maxN=el.value;
  else if(el.id==='genMinC')g.minCurves=el.value;
  else if(el.id==='genMaxC')g.maxCurves=el.value;
});
document.addEventListener('change',e=>{
  if(ui.zone!=='tools'||kit.tab!=='queue'||genState.mode!=='generate')return;
  const g=genState,el=e.target;
  if(el.id==='genSplit'){g.split=el.checked;draw()}
  else if(el.id==='genWorker'){g.worker=Number(el.value);draw()}
  else if(el.id==='genEcmToPm1'){g.ecmToPm1=el.checked;draw()}
  else if(el.id==='genUseRec'){g.useRec=el.checked;if(g.useRec)g.curvesFixed=-1;draw()}
  else if(el.id==='genDedup'){g.dedup=el.checked;draw()}
  else if(el.id==='genSortDesc'){g.sortDesc=el.checked;draw()}
  else if(el.id==='genSortFactors'){g.sortFactors=el.checked;draw()}
  else if(el.id==='genPm1Convert'){g.pm1Convert=el.checked;draw()}
  else if(el.id==='genPm1Drop'){g.pm1DropDepth=el.checked;draw()}
});
