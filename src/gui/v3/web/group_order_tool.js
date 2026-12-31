// Group order & smoothness analyzer reusing GUI v2 GroupOrderJob & native/PARI/Elkies/GP backends.
let orderState,orderPollTimer=0,orderCurveMap=new Map();
function resetOrder(){
  clearTimeout(orderPollTimer);orderPollTimer=0;orderCurveMap.clear();
  orderState={
    loaded:false,busy:false,constructing:false,factor:'',sigma:'',profile:1,backend:0,gp:'',
    state:null,constructed:null,files:[],selectedFile:'',records:[],recordQuery:'',fileError:'',error:''
  };
}
function scheduleOrderPoll(){
  clearTimeout(orderPollTimer);orderPollTimer=0;
  if(orderState.busy&&canUseTools())orderPollTimer=setTimeout(()=>loadOrderState(false),220);
}
resetOrder();

const orderProfiles=[
  [1,'Edwards Z2 × Z8 (Prime95)'],
  [0,'Montgomery param 0 (Suyama)'],
  [3,'Montgomery param 1'],
  [5,'Montgomery param 2'],
  [4,'Montgomery param 3']
];
const orderBackends=()=>[
  [0,t('group.auto')],
  [1,'PARI/GP'],
  [2,t('group.native')],
  [3,'Elkies (≤ 512 bit)']
];
const orderStatusLabel=s=>({
  complete:t('group.complete'),partial:t('go.status.partial'),
  resource_limit:t('go.status.resource_limit'),invalid_input:t('go.status.invalid_input')
})[s]||s||'—';

async function loadOrderState(silent=false){
  if(!canUseTools())return;
  const owner=orderState;
  try{
    const data=await toolCall('group-order/state');
    if(owner!==orderState)return;
    const wasBusy=orderState.state?.busy;
    orderState.state=data;
    orderState.busy=!!data.busy;
    if(!orderState.loaded){orderState.gp=data.gp||'';orderState.loaded=true}
    orderState.files=data.files||[];
    if(wasBusy&&!data.busy&&!silent)
      toast(data.succeeded?t('group.group_order_analysis_complete'):t('group.group_order_analysis_finished'));
    if(ui.zone==='tools'&&kit.tab==='order')draw();
    if(orderState.busy)scheduleOrderPoll();
  }catch(e){if(!silent&&owner===orderState)orderState.error=e.message}
}

function orderCurveProfileLabel(c){
  if(!c)return '';
  if(c.family==='edwards')return 'Edwards Z2 × Z8 (Prime95)';
  const map={0:'Montgomery param 0 (Suyama)',1:'Montgomery param 1',2:'Montgomery param 2',3:'Montgomery param 3'};
  return map[c.parameter]||('Montgomery param '+c.parameter);
}

function orderPointText(pt){
  if(!pt||pt.infinity)return t('group.point_infinity');
  return `(${pt.x}, ${pt.y})`;
}

function orderCurveLines(c){
  if(!c)return [];
  if(c.discovered_factor)return [`${t('group.lucky_factor')}: ${c.discovered_factor}`,c.note||''].filter(Boolean);
  if(!c.valid)return [];
  const dom=c.rational?'Q':c.composite?'Z/NZ':'F_p';
  const mod=c.rational?'(over Q)':c.composite?`(mod N)`:`(mod ${c.prime})`;
  const eq=c.rational?'=':'≡';
  const nat=c.native||{},w=c.weierstrass||{};
  const lines=[`${t('group.curve_equations')} [${dom} · ${orderCurveProfileLabel(c)} · sigma = ${c.sigma}${c.modulus_expr?' · N = '+c.modulus_expr:''}]`];
  if(c.composite&&c.prime)lines.push(`  N = ${c.prime}`);
  if(c.family==='edwards'){
    lines.push(`  ${t('group.native_equation')}: x^2 + y^2 ${eq} 1 + d*x^2*y^2 ${mod}`);
    lines.push(`    d = ${nat.d}`);
  }else{
    lines.push(`  ${t('group.native_equation')}: B*y^2 ${eq} x^3 + A*x^2 + x ${mod}`);
    lines.push(`    A = ${nat.A}`);
    lines.push(`    B = ${nat.B}`);
    if(nat.a24)lines.push(`    a24 = ${nat.a24}`);
  }
  lines.push(`    ${t('group.starting_point')} P0 = ${orderPointText(nat.point)}`);
  lines.push(`  ${t('group.weierstrass_equation')}: Y^2 ${eq} X^3 + a*X + b ${mod}`);
  lines.push(`    a = ${w.a}`);
  lines.push(`    b = ${w.b}`);
  lines.push(`    ${t('group.starting_point')} P_W = ${orderPointText(w.point)}`);
  return lines;
}

function orderGpSnippet(c){
  if(!c?.valid)return '';
  const w=c.weierstrass||{},wp=w.point||{};
  if(c.rational){
    const pt=wp.infinity?'[0]':`[${wp.x}, ${wp.y}]`;
    return `E = ellinit([${w.a}, ${w.b}]);\nP = ${pt};\nellisoncurve(E, P)`;
  }
  if(c.composite){
    if(wp.infinity)return `N = ${c.prime};\na = Mod(${w.a}, N); b = Mod(${w.b}, N);\n/* P_W = O (point at infinity) */`;
    return `N = ${c.prime};\na = Mod(${w.a}, N); b = Mod(${w.b}, N);\nX = Mod(${wp.x}, N); Y = Mod(${wp.y}, N);\nY^2 - (X^3 + a*X + b)`;
  }
  const pt=wp.infinity?'[0]':`[Mod(${wp.x}, p), Mod(${wp.y}, p)]`;
  return `p = ${c.prime};\nE = ellinit([${w.a}, ${w.b}], p);\nP = ${pt};\nellisoncurve(E, P)`;
}

function renderOrderCurve(c,copyKey,defaultOpen=true){
  if(!c)return '';
  if(c.discovered_factor){
    orderCurveMap.set(copyKey,c);
    return `<div class="order-curve-box">
      <div class="order-curve-head">
        <span class="pill ok">${t('group.lucky_factor')}</span>
        ${button('order:useFactor:'+copyKey,t('group.use_factor'),'play',t('group.use_factor'))}
      </div>
      <pre class="order-math">${esc(c.discovered_factor)}</pre>
      ${c.note?`<p class="tool-hint">${esc(c.note)}</p>`:''}
    </div>`;
  }
  if(!c.valid)return '';
  orderCurveMap.set(copyKey,c);
  const mod=c.rational?'(over ℚ)':c.composite?'(mod N)':'(mod p)';
  const eq=c.rational?'=':'≡';
  const domPill=c.rational?t('group.field_rational'):c.composite?t('group.field_ring'):t('group.field_prime');
  const nat=c.native||{},w=c.weierstrass||{};
  const natFormula=c.family==='edwards'?`x² + y² ${eq} 1 + d·x²·y² ${mod}`:`B·y² ${eq} x³ + A·x² + x ${mod}`;
  const wFormula=`Y² ${eq} X³ + a·X + b ${mod}`;
  const natText=c.family==='edwards'
    ?`d = ${nat.d}\n${t('group.starting_point')} P₀ = ${orderPointText(nat.point)}`
    :`A = ${nat.A}\nB = ${nat.B}${nat.a24?'\na₂₄ = '+nat.a24:''}\n${t('group.starting_point')} P₀ = ${orderPointText(nat.point)}`;
  const wText=`a = ${w.a}\nb = ${w.b}\n${t('group.starting_point')} P_W = ${orderPointText(w.point)}`;
  const huge=(w.a?.length||0)+(w.b?.length||0)>360;
  const open=defaultOpen&&!huge;
  const modLabel=c.modulus_expr
    ?` · N = ${c.modulus_expr}${c.modulus_bits?' ('+c.modulus_bits+' bit)':''}`
    :c.prime?` · ${c.composite?'N':'p'} = ${c.prime.length>40?c.prime.slice(0,20)+'…'+c.prime.slice(-12):c.prime}${c.modulus_bits?' ('+c.modulus_bits+' bit)':''}`:'';
  return `<details class="order-curve-box" ${open?'open':''}>
    <summary>
      <span>${t('group.curve_equations')}</span>
      <span class="pill accent">${domPill}</span>
      <span class="pill">${esc(orderCurveProfileLabel(c))}</span>
    </summary>
    <div class="order-curve-body">
      <div class="order-curve-head">
        <span class="tool-hint">sigma = ${esc(c.sigma)}${esc(modLabel)}</span>
        ${button('order:copyGp:'+copyKey,t('group.copy_gp'),'copy',t('group.copy_gp'))}
      </div>
      <div class="order-curve-sec">
        <small>${t('group.native_equation')}</small>
        <p class="order-eq-formula">${esc(natFormula)}</p>
        <pre class="order-math">${esc(natText)}</pre>
      </div>
      <div class="order-curve-sec">
        <small>${t('group.weierstrass_equation')}</small>
        <p class="order-eq-formula">${esc(wFormula)}</p>
        <pre class="order-math">${esc(wText)}</pre>
      </div>
      ${c.note?`<p class="tool-warn">${esc(c.note)}</p>`:''}
    </div>
  </details>`;
}

function orderCopyText(){
  const st=orderState.state;
  if(!st?.has_result){
    return orderState.constructed?.curve?orderCurveLines(orderState.constructed.curve).join('\n'):'';
  }
  const r=st.result,snap=st.snapshot||{};
  const curve=orderProfiles.find(p=>p[0]===snap.profile)?.[1]||(t('report.profile')+snap.profile);
  const lines=[`${st.composite?'n':'p'} = ${snap.factor} | sigma = ${snap.sigma} | ${curve}`,
    `${t('report.digits')}: ${fmt(st.input_digits,2)} | ${t('report.bits')}: ${fmt(st.input_bits,2)}`,
    `${r.status} | ${r.backend} | ${r.all_proven?t('report.proven'):r.status==='complete'?t('report.conditional'):t('report.incomplete')}`];
  if(st.composite){
    lines.push('n = '+(st.input_factorization||'—'));
    for(const c of (st.formatted_components||[])){
      lines.push(`\np = ${c.prime}${c.exponent!=='1'?' | e = '+c.exponent:''} | ${c.status}`);
      if(c.curve?.valid)lines.push(...orderCurveLines(c.curve));
      lines.push(t('report.group_order')+(c.group_computed?c.group_order:t('report.incomplete')));
      if(c.group_computed)lines.push('    = '+(c.group_factorization||t('report.incomplete')));
      lines.push(t('report.point_order')+(c.point_ok?c.point_order:t('report.incomplete')));
      if(c.point_ok)lines.push('    = '+(c.point_factorization||t('report.incomplete')));
      if(c.reason)lines.push(c.reason);
    }
  }else{
    if(r.curve?.valid)lines.push(...orderCurveLines(r.curve));
    lines.push(t('report.group_order')+(r.group_computed?r.group_order:t('report.incomplete')));
    if(r.group_computed)lines.push('    = '+(st.group_factorization||t('report.incomplete')));
    const ptOk=r.status==='complete'&&r.point_minimality;
    lines.push(t('report.point_order')+(ptOk?r.point_order:t('report.incomplete')));
    if(ptOk)lines.push('    = '+(st.point_factorization||t('report.incomplete')));
  }
  if(r.reason)lines.push(r.reason);
  return lines.join('\n');
}

function orderBody(){
  const o=orderState,st=o.state;
  if(!canUseTools())return hasHostTools()?
    toolAuthGate(t('group.auth_required'),
      t('group.auth_hint')):
    empty(t('group.group_order_analysis_unavailable'),
      t('group.host_required'));
  const running=!!st?.busy,r=st?.has_result?st.result:null,snap=st?.snapshot||{};
  const stale=r&&(snap.factor!==o.factor.trim()||snap.sigma!==o.sigma.trim()||snap.profile!==o.profile);
  const cSnap=o.constructed;
  const cStale=cSnap&&(cSnap.factor!==o.factor.trim()||cSnap.sigma!==o.sigma.trim()||cSnap.profile!==o.profile);
  const q=o.recordQuery.trim().toLowerCase();
  const recs=o.records.filter(rec=>!q||rec.label.toLowerCase().includes(q));
  orderCurveMap.clear();

  return `<section class="tool-panel order-panel" data-key="order-view">
    <div class="tool-grid-2">
      <div class="tool-col">
        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>01 / ${t('caption.curve_input')}</small><h3>${t('group.curve_group_point_order')}</h3></div>
            ${running?`<span class="pill accent">${t('group.running')}</span>`:''}
          </div>
          <p class="tool-hint">${t('group.order_help')}</p>
          <div class="curve-row">${orderProfiles.map(([id,label])=>button('order:profile:'+id,label,'',esc(label),'chip',o.profile===id,running)).join('')}</div>
          <div class="tool-field"><label for="orderFactor">${t('group.factor_limit')}</label>
            <textarea id="orderFactor" class="tool-mono" rows="3" spellcheck="false" ${running?'disabled':''} placeholder="13367">${esc(o.factor)}</textarea>
            <span class="tool-hint">${t('group.factor_optional_hint')}</span></div>
          <div class="tool-form-2">
            <div class="tool-field"><label for="orderSigma">sigma (${o.profile===0?'≥ 6':'≥ 1'})</label>
              <input type="text" id="orderSigma" class="tool-mono" value="${esc(o.sigma)}" ${running?'disabled':''} placeholder="${o.profile===0?'6 .. 2⁶⁴−1':'1 .. 2⁶⁴−1'}"></div>
            <div class="tool-field"><label for="orderBackend">${t('group.backend')}</label>
              <select id="orderBackend" ${running?'disabled':''}>${orderBackends().map(([id,lbl])=>`<option value="${id}" ${o.backend===id?'selected':''}>${esc(lbl)}</option>`).join('')}</select></div>
          </div>
          ${onDesktop()?`<div class="tool-field"><label for="orderGp">PARI/GP ${t('group.path_optional')}</label>
            <div class="inline-field">
              <input type="text" id="orderGp" value="${esc(o.gp)}" ${running?'disabled':''} placeholder="gp.exe">
              ${button('order:pickGp',t('group.browse_gp_exe'),'open',t('go.browse'),'',null,running)}
              ${button('order:saveGp',t('group.save_path_to_workflow'),'pin',t('pn.save_mode'),'',null,running||!st?.workflow_ready)}
            </div>
          </div>`:`<p class="tool-hint">PARI/GP: ${st?.gp_configured?t('group.configured_on_host_desktop_managed'):t('group.default_backend')}</p>`}
          ${o.error?`<p class="kit-alert">${esc(o.error)}</p>`:''}
          ${st?.error?`<p class="kit-alert">${esc(st.error)}</p>`:''}
          <div class="tool-actions">
            ${button('order:start',t('group.calculate'),'play',running?t('group.running_label'):t('group.calculate'),'ink-button',null,running||!o.factor.trim()||!o.sigma.trim())}
            ${button('order:construct',t('group.construct_curve'),'grid',o.constructing?t('group.constructing'):t('group.construct_curve'),'',null,running||o.constructing||!o.sigma.trim())}
            ${button('order:cancel',t('group.cancel'),'stop',t('pn.cancel'),'',null,!running)}
            ${st?.native_limited?button('order:retryAuto',t('go.auto_retry'),'refresh',t('group.retry_auto'),'',null,running):''}
          </div>
        </div>

        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>02 / ${t('caption.result_files')}</small><h3>${t('group.load_factor_from_result_files')}</h3></div>
            <div class="tool-badges">
              ${button('order:refreshFiles',t('group.refresh'),'refresh',t('archive.refresh'))}
              ${onDesktop()?button('order:pickFile',t('group.browse_file'),'open',t('group.browse')):''}
            </div>
          </div>
          <div class="tool-form-2">
            <select id="orderFile"><option value="">${t('group.choose_a_result_file')}</option>
              ${o.files.map(f=>`<option value="${esc(f)}" ${o.selectedFile===f?'selected':''}>${esc(f.split(/[\\/]/).at(-1))}</option>`).join('')}</select>
            ${search('orderRecQuery',o.recordQuery,t('group.filter_factors'))}
          </div>
          ${o.fileError?`<p class="tool-warn">${esc(o.fileError)}</p>`:''}
          <div class="order-records">
            ${recs.length?recs.slice(0,200).map((rec,i)=>`<button type="button" class="order-rec-row" data-action="order:useRec:${i}">
              <span title="${esc(rec.label)}">${esc(rec.factor?rec.label.replace(rec.factor,identifierText(rec.factor)):rec.label)}</span></button>`).join(''):
              `<p class="tool-hint">${o.selectedFile?t('group.no_records'):t('group.pick_result_hint')}</p>`}
          </div>
        </div>
      </div>

      <div class="tool-col">
        <div class="tool-card tool-fill">
          <div class="tool-card-head">
            <div><small>03 / ${t('caption.factorization')}</small><h3>${t('group.order_factorization_proof')}</h3></div>
            <div class="tool-badges">
              ${r||cSnap?.curve?.valid||cSnap?.curve?.discovered_factor?button('order:copy',t('group.copy_full_report'),'copy',t('group.copy')):''}
            </div>
          </div>
          ${(cSnap?.curve?.valid||cSnap?.curve?.discovered_factor)&&(!r||stale)?`<div class="order-block">
            ${cStale?`<div class="tool-badges wrap-badges"><span class="pill warn">${t('group.inputs_changed')}</span></div>`:''}
            ${renderOrderCurve(cSnap.curve,'constructed',true)}
          </div>`:''}
          ${r?`<div class="tool-badges wrap-badges">
            <span class="pill ${st.succeeded?'ok':'warn'}">${esc(orderStatusLabel(r.status))}</span>
            <span class="pill accent">${esc(r.backend||'—')}</span>
            <span class="pill ${r.all_proven?'ok':''}">${r.all_proven?t('go.proven'):r.status==='complete'?t('go.conditional'):t('group.incomplete')}</span>
            <span class="pill">${t('group.size')}${fmt(st.input_digits,2)} d / ${fmt(st.input_bits,2)} bit</span>
            ${r.modulus_primality?`<span class="pill">${t('group.modulus')}${esc(r.modulus_primality)}</span>`:''}
            ${stale?`<span class="pill warn">${t('group.inputs_changed')}</span>`:''}
          </div>
          ${r.native_failure||r.fallback?`<p class="tool-hint">${esc([r.native_engine&&(t('report.engine')+r.native_engine),r.native_failure,r.fallback&&(t('report.fallback')+r.fallback)].filter(Boolean).join(' · '))}</p>`:''}
          ${st.composite?`<div class="order-block">
            <small>${t('group.composite_input')}</small>
            <pre class="order-math">n = ${esc(st.input_factorization||'—')}</pre>
          </div>
          ${(st.formatted_components||[]).map((c,idx)=>`<div class="order-block">
            <div class="order-comp-head"><b>p = ${esc(c.prime)}${c.exponent!=='1'?' ^ '+esc(c.exponent):''}</b><span class="pill ${c.status==='complete'?'ok':'warn'}">${esc(orderStatusLabel(c.status))}</span></div>
            <div class="order-pair"><span>${t('group.group_order')}</span><pre class="order-math">${esc(c.group_computed?c.group_order:t('group.incomplete'))}${c.group_computed?'\n= '+esc(c.group_factorization||'—'):''}</pre></div>
            <div class="order-pair"><span>${t('group.point_order')}</span><pre class="order-math">${esc(c.point_ok?c.point_order:t('group.incomplete'))}${c.point_ok?'\n= '+esc(c.point_factorization||'—'):''}</pre></div>
            ${renderOrderCurve(c.curve,'comp-'+idx,false)}
            ${c.reason?`<p class="tool-warn">${esc(c.reason)}</p>`:''}
          </div>`).join('')}`:
          `<div class="order-block">
            <div class="order-pair"><span>${t('group.group_order_label')}</span>
              <pre class="order-math">${esc(r.group_computed?r.group_order:t('group.incomplete'))}${r.group_computed?'\n= '+esc(st.group_factorization||'—'):''}</pre></div>
            <div class="order-pair"><span>${t('group.point_order')}</span>
              <pre class="order-math">${esc(r.status==='complete'&&r.point_minimality?r.point_order:t('group.incomplete'))}${r.status==='complete'&&r.point_minimality?'\n= '+esc(st.point_factorization||'—'):''}</pre></div>
            ${renderOrderCurve(r.curve,'prime',true)}
          </div>`}
          ${r.reason?`<p class="kit-alert">${esc(r.reason)}</p>`:''}`:
          cSnap?.curve?.valid||cSnap?.curve?.discovered_factor?'':`<div class="tool-empty-box">${icon('grid')}<p>${t('group.input_hint')}</p></div>`}
        </div>
      </div>
    </div>
  </section>`;
}

async function orderAction(action,extra){
  const o=orderState;
  if(action==='profile'){o.profile=Number(extra);draw();return}
  if(action==='refreshFiles'){await loadOrderState();return}
  if(action==='copy'){await copyLines(orderCopyText());return}
  if(action==='copyGp'){
    const c=orderCurveMap.get(extra);
    if(c){await copyLines(orderGpSnippet(c));toast(t('group.copied_gp'))}
    return;
  }
  if(action==='useFactor'){
    const c=orderCurveMap.get(extra);
    if(c?.discovered_factor){o.factor=c.discovered_factor;draw()}
    return;
  }
  if(action==='construct'){
    if(o.constructing||o.busy)return;
    o.constructing=true;o.error='';draw();
    const factor=o.factor.trim(),sigma=o.sigma.trim(),profile=o.profile;
    try{
      const res=await toolCall('group-order/construct','POST',{factor,sigma,profile});
      o.constructed={curve:res.curve,factor,sigma,profile};
      toast(t('group.curve_constructed'));
    }catch(e){o.error=e.message;toast(e.message)}
    finally{o.constructing=false;draw()}
    return;
  }
  if(action==='cancel'){
    try{o.state=await toolCall('group-order/cancel','POST');o.busy=false;toast(t('go.cancelled'))}
    catch(e){toast(e.message)}
    draw();return;
  }
  if(action==='pickGp'||action==='pickFile'){
    try{
      const picked=await localCall('group-order/pick','POST',{kind:action==='pickGp'?'gp':'results'});
      if(!picked)return;
      if(action==='pickGp'){o.gp=picked;draw()}
      else{
        if(!o.files.includes(picked))o.files.push(picked);
        o.selectedFile=picked;
        await loadOrderRecords(picked);
      }
    }catch(e){toast(e.message)}
    return;
  }
  if(action==='saveGp'){
    try{
      o.state=await localCall('group-order/save-gp','POST',{gp:o.gp});
      toast(t('group.saved_gp_path_to_workflow'));
    }catch(e){toast(e.message)}
    draw();return;
  }
  if(action==='useRec'){
    const q=o.recordQuery.trim().toLowerCase();
    const rec=o.records.filter(r=>!q||r.label.toLowerCase().includes(q))[Number(extra)];
    if(!rec)return;
    o.factor=rec.factor;o.sigma=rec.sigma;o.profile=rec.profile;
    toast(t('group.loaded_record'));draw();return;
  }
  if(action==='retryAuto'){o.backend=0;action='start'}
  if(action==='start'){
    try{
      o.error='';
      o.state=await toolCall('group-order/start','POST',{
        factor:o.factor,sigma:o.sigma,profile:o.profile,backend:o.backend,gp:onDesktop()?o.gp:''
      });
      o.busy=!!o.state.busy;
      if(o.busy)scheduleOrderPoll();
      else if(o.state.succeeded)toast(t('group.group_order_analysis_complete'));
    }catch(e){o.error=e.message;toast(e.message)}
    draw();
  }
}

async function loadOrderRecords(file){
  const o=orderState;
  o.records=[];o.fileError='';
  if(!file){draw();return}
  try{
    const res=await toolCall('group-order/records','POST',{file});
    o.records=res.records||[];o.fileError=res.error||'';
  }catch(e){o.fileError=e.message}
  draw();
}

async function openArchiveInGroupOrder(recordId){
  try{
    const list=await toolCall('group-order/from-archive','POST',{source:archiveState.source,id:recordId});
    if(!list?.length)return;
    closePopup();
    kit.tab='order';
    orderState.factor=list[0].factor;
    orderState.sigma=list[0].sigma;
    orderState.profile=list[0].profile;
    moveToZone('tools');
    await loadOrderState(true);
    await orderAction('start');
  }catch(e){toast(e.message)}
}

document.addEventListener('input',e=>{
  if(ui.zone!=='tools'||kit.tab!=='order')return;
  const o=orderState,el=e.target;
  if(el.id==='orderFactor'||el.id==='orderSigma'){
    if(el.id==='orderFactor')o.factor=el.value;
    else o.sigma=el.value;
    const running=!!o.state?.busy;
    const bStart=document.querySelector('[data-action="order:start"]');
    const bConst=document.querySelector('[data-action="order:construct"]');
    if(bStart)bStart.disabled=running||!o.factor.trim()||!o.sigma.trim();
    if(bConst)bConst.disabled=running||o.constructing||!o.sigma.trim();
  }
  else if(el.id==='orderGp')o.gp=el.value;
  else if(el.id==='orderRecQuery'){o.recordQuery=el.value;draw()}
});
document.addEventListener('change',e=>{
  if(ui.zone!=='tools'||kit.tab!=='order')return;
  const o=orderState,el=e.target;
  if(el.id==='orderBackend'){o.backend=Number(el.value);draw()}
  else if(el.id==='orderFile'){o.selectedFile=el.value;loadOrderRecords(el.value)}
});
