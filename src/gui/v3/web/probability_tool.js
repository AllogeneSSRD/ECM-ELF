// ECM Probability, t-level & Any-Factor estimator reusing GUI v2 probability_planner.
const probPresets=[
  {id:1,family:'ed',label:'Z2 × Z8 (Prime95)',emp:26.408122,theo:26.408122/20.902115*Math.exp(3.134)},
  {id:2,family:'ed',label:'Z12',emp:25.690791,theo:25.690791/20.902115*Math.exp(3.134)},
  {id:6,family:'ed',label:'Z2 × Z4',emp:14.162006,theo:14.162006/20.902115*Math.exp(3.134)},
  {id:7,family:'ed',label:'Z4',emp:8.510017,theo:8.510017/20.902115*Math.exp(3.134)},
  {id:0,family:'mont',label:'param 0 (Suyama)',emp:20.902115,theo:Math.exp(3.134)},
  {id:3,family:'mont',label:'param 1',emp:8.258987,theo:0.416384512396064*Math.exp(3.134)},
  {id:5,family:'mont',label:'param 2',emp:20.156674,theo:Math.exp(3.134)},
  {id:4,family:'mont',label:'param 3',emp:6.405914,theo:0.330484606500389*Math.exp(3.134)}
];
const probPresetById=n=>probPresets.find(p=>p.id===n);
const probDivisor=(id,emp)=>{const p=probPresetById(id);return p?(emp?p.emp:p.theo):Math.exp(3.134)};
const probToDigits=bits=>(bits-0.5)*Math.log10(2)+0.5;
const probFromDigits=digits=>(digits-0.5)/Math.log10(2)+0.5;
const probDispLevel=(bits,digits,inc=false)=>!digits||!bits?bits:inc?bits/Math.log2(10):probToDigits(bits);
const probInLevel=(val,digits,inc=false)=>!digits||!val?val:inc?val*Math.log2(10):probFromDigits(val);
const probBoundText=v=>{
  if(!finite(v)||v<=0)return '0';
  if(v>=1e9)return fmt(v/1e9,2)+'G';
  if(v>=1e6)return fmt(v/1e6,2)+'M';
  if(v>=1e3)return fmt(v/1e3,2)+'k';
  return String(Math.round(v));
};

const probRoundRatio=r=>Math.round(r*10000)/10000;
const probHeight={min:140,max:360,step:10,key:'ecm.prob.chartH'};
const probLoadChartH=()=>{
  const {min,max,step,key}=probHeight;
  try{
    const v=Number(localStorage.getItem(key));
    if(v>=min&&v<=max&&(v-min)%step===0)return v;
  }catch{}
  return 200;
};
const probHeightFill=h=>(h-probHeight.min)*100/(probHeight.max-probHeight.min)+'%';
function probHeightControl(){
  const {min,max,step}=probHeight,h=probState.chartHeight;
  return `<label class="intensity prob-height" data-key="prob-height">
    <span>${t('probability.chart_height')}</span>
    <input id="probChartHeight" type="range" min="${min}" max="${max}" step="${step}" value="${h}"
      aria-label="${t('probability.chart_height')}" aria-valuetext="${h} px" style="--rail-fill:${probHeightFill(h)}">
    <output for="probChartHeight">${h} px</output></label>`;
}

let probState,probTimer=0;
function resetProb(){
  probState={
    engine:0,
    chartHeight:probLoadChartH(),
    mode:0,goal:0,historyMode:0,trialMode:0,
    exponent:'',factors:'',tfDepth:68,tfTarget:74,tfIncrease:4,
    startingLevel:0,levelTarget:140,levelIncrease:5,levelSolve:1,
    profile:1,empirical:false,
    batch:{factor_bits:130,b1:110e6,b2:11e9,b2_ratio:100,curves:960,
      effective_divisor:probDivisor(1,false),stage2:true,ratio_mode:true,scope:1},
    historyBatches:[],
    factorSolve:0,factorTarget:95,cumulativeTarget:true,decimalDigits:false,
    levelDigits:false,autoCalc:true,autoCurvesRange:true,sizeMin:60,sizeMax:200,curvesMax:1920,
    chartKind:1,busy:false,dirty:true,result:null,error:'',tasks:[],
    pm1:{
      exponent:'19402879',factors:'',k:1,base:2,c:-1,
      b1:2000000,b2:2582099520,b2_ratio:probRoundRatio(2582099520/2000000),stage2:true,ratio_mode:false,
      use_tf:true,tf_bits:68,use_ecm_t_level:false,ecm_t_level_bits:100,
      solve:0,target_prob:15,
      busy:false,dirty:true,result:null,error:'',tasks:[]
    }
  };
}
resetProb();

function probScheduleCalc(immediate=false){
  if(probState.engine===1){
    probState.pm1.dirty=true;
    clearTimeout(probTimer);
    if(!immediate&&!probState.autoCalc){draw();return}
    probTimer=setTimeout(()=>runPm1Calc(),immediate?0:280);
    return;
  }
  probState.dirty=true;
  clearTimeout(probTimer);
  if(!immediate&&!probState.autoCalc){draw();return}
  probTimer=setTimeout(()=>runProbCalc(),immediate?0:280);
}

async function runPm1Calc(){
  if(!canUseTools()||probState.pm1.busy)return;
  const s=probState,p=s.pm1;
  p.busy=true;p.error='';draw();
  try{
    const body={
      exponent:p.exponent.trim(),factors:p.factors.trim(),
      k:p.k,base:p.base,c:p.c,
      b1:p.b1,b2:p.b2,b2_ratio:p.b2_ratio,stage2:p.stage2,ratio_mode:p.ratio_mode,
      use_tf:p.use_tf,tf_bits:p.tf_bits,
      use_ecm_t_level:p.use_ecm_t_level,ecm_t_level_bits:p.ecm_t_level_bits,
      solve:p.solve,target_probability:p.target_prob/100
    };
    const res=await toolCall('probability/pm1','POST',body);
    if(s!==probState)return;
    p.result=res;p.dirty=false;
  }catch(e){if(s===probState)p.error=e.message}
  finally{if(s===probState){p.busy=false;if(ui.zone==='tools'&&kit.tab==='prob')draw()}}
}

async function runProbCalc(){
  if(!canUseTools()||probState.busy)return;
  const s=probState;
  s.busy=true;s.error='';draw();
  try{
    const body={
      mode:s.mode,goal:s.goal,history_mode:s.historyMode,trial_mode:s.trialMode,
      exponent:s.exponent.trim(),factors:s.factors.trim(),
      tf_depth:s.tfDepth,tf_target:s.tfTarget,tf_increase:s.tfIncrease,
      starting_level:s.startingLevel,level_target:s.levelTarget,level_increase:s.levelIncrease,level_solve:s.levelSolve,
      profile:s.profile,empirical:s.empirical,batch:s.batch,history_batches:s.historyBatches,
      factor_solve:s.factorSolve,factor_target:s.factorTarget/100,cumulative_target:s.cumulativeTarget,
      decimal_digits:s.decimalDigits,auto_curves_range:s.autoCurvesRange,
      size_min:s.sizeMin,size_max:s.sizeMax,curves_max:s.curvesMax
    };
    const res=await toolCall('probability/calculate','POST',body);
    if(s!==probState)return;
    s.result=res;s.dirty=false;
  }catch(e){if(s===probState)s.error=e.message}
  finally{if(s===probState){s.busy=false;if(ui.zone==='tools'&&kit.tab==='prob')draw()}}
}

function probPlotSvg(key,xs,seriesList,xLabel,yMax=100,markerX=null){
  if(!xs.length)return `<div class="plot-empty">${t('probability.no_curve_data')}</div>`;
  const xMin=xs[0],xMax=xs[xs.length-1],span=xMax-xMin||1;
  const xAt=i=>(xs[i]-xMin)/span;
  const allVals=seriesList.flatMap(s=>s.data).filter(finite);
  if(!allVals.length)return `<div class="plot-empty">${t('no_valid_samples')}</div>`;
  const hi=yMax||Math.max(...allVals)*1.12||1;
  const y0=0;
  const traces=seriesList.map((s,idx)=>{
    const {path,fill}=lines(s.data,400,110,y0,hi,xAt);
    return `<g class="ink-${s.color}">${idx===0?`<path class="shade" d="${fill}"/>`:''}<path class="trace" d="${path}"/></g>`;
  }).join('');
  let markLine='';
  if(finite(markerX)&&markerX>=xMin&&markerX<=xMax){
    const mx=Math.round(400*(markerX-xMin)/span*10)/10;
    markLine=`<line class="prob-marker" x1="${mx}" x2="${mx}" y1="0" y2="110"/>`;
  }
  charts.set(key,{series:seriesList,xs:xs.map((_,i)=>xAt(i)),stamps:null,caption:xLabel,xValues:xs,key});
  return `<div class="prob-legend">${seriesList.map(s=>`<span class="ink-${s.color}"><i></i>${esc(s.label)}</span>`).join('')}<small>${esc(xLabel)}</small></div>
  <div class="plot axes" data-chart="${key}">
    <div class="y-labels"><span>${fmt(hi,1)}%</span><span>${fmt(hi/2,1)}%</span><span>0%</span></div>
    <div class="graph"><svg viewBox="0 0 400 110" preserveAspectRatio="none">${traces}${markLine}</svg><i class="cross"></i></div>
    <div class="x-labels"><span>${fmt(xMin,1)}</span><span>${fmt((xMin+xMax)/2,1)}</span><span>${fmt(xMax,1)}</span></div>
  </div>`;
}

const probReasonText=key=>({
  'probability.bad_exponent':t('probability.exponent_must_be_an_integer_2'),
  'probability.bad_factors':t('probability.invalid_known_factors'),
  'probability.bad_depth':t('probability.tf_depth_must_be_positive'),
  'probability.need_tf':t('probability.set_tf_depth'),
  'probability.bad_target':t('probability.depth_must_increase'),
  'probability.any_factor.need_tf':t('probability.tf_depth_required'),
  'probability.any_factor.need_exponent':t('probability.exponent_required'),
  'probability.any_factor.need_tf_or_ecm':t('probability.estimate_inputs'),
  'probability.any_factor.bad_cofactor':t('probability.factor_bits_exceeded'),
  't_level.error.invalid_starting_level':t('probability.starting_t_level_must_be_0'),
  'probability.pm1.invalid_form':t('probability.pm1.invalid_form'),
  'probability.pm1.need_prior':t('probability.pm1.need_prior'),
  'probability.pm1.invalid_bounds':t('probability.pm1.invalid_bounds'),
  'probability.pm1.invalid_target':t('probability.pm1.invalid_target')
})[key]||key;

function probTargetFields(pm1){
  const s=probState,values=pm1?s.pm1:s,prefix=pm1?'pm1':'prob';
  return `<div class="tool-card-head">
    <div><small>01 / ${t('caption.completed')}</small><h3>${pm1?t('probability.pm1.form_card'):t('probability.completed_work')}</h3></div>
    <label class="tool-check"><input type="checkbox" id="probLevelDigits" ${s.levelDigits?'checked':''}>${t('probability.t_level_in_digits')}</label>
  </div>
  <div class="tool-form-2">
    <div class="tool-field"><label for="${prefix}Exp">${pm1?t('probability.pm1.exponent'):t('probability.mersenne_exponent_p')}</label>
      <input type="text" id="${prefix}Exp" value="${esc(values.exponent)}" placeholder="${pm1?'762557':t('example.exponent')}"></div>
    <div class="tool-field"><label for="${prefix}Factors">${t('probability.known_factors')}</label>
      <input type="text" id="${prefix}Factors" value="${esc(values.factors)}" placeholder="q1, q2, ..."></div>
  </div>`;
}

function pm1Body(){
  const s=probState,p=s.pm1,r=p.result;
  const ok=r&&!r.error;
  const effB2=p.stage2?(p.ratio_mode?p.b1*p.b2_ratio:p.b2):p.b1;
  const curRatio=ok?Math.max(1,r.resolved_b2/Math.max(1,r.resolved_b1)):1;
  return `<section class="tool-panel prob-panel" data-key="prob-pm1-view" style="--plot-h:${s.chartHeight}px">
    <div class="tool-grid-prob">
      <div class="tool-col">
        <div class="tool-card">
          ${probTargetFields(true)}
          <div class="prob-prior">
            <label class="tool-check"><input type="checkbox" id="pm1UseTf" ${p.use_tf?'checked':''}>${t('probability.pm1.use_tf')}</label>
            <div class="tool-field"><input type="number" step="0.5" id="pm1TfBits" aria-label="${t('probability.completed_tf_depth_bit')}" value="${p.tf_bits}" ${p.use_tf?'':'disabled'}></div>
            <span>bit</span>
          </div>
          <div class="prob-prior">
            <label class="tool-check"><input type="checkbox" id="pm1UseEcm" ${p.use_ecm_t_level?'checked':''}>${t('probability.pm1.use_ecm')}</label>
            <div class="tool-field"><input type="number" step="0.5" id="pm1EcmLvl" aria-label="${t('probability.pm1.ecm_t_level')}" value="${fmt(probDispLevel(p.ecm_t_level_bits,s.levelDigits),4)}" ${p.use_ecm_t_level?'':'disabled'}></div>
            <span>${s.levelDigits?'digits':'bit'}</span>
          </div>
        </div>

        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>02 / ${t('caption.plan')}</small><h3>${t('probability.pm1.bounds_card')}</h3></div>
            ${group('prob:pm1Solve',[[0,t('forward')],[1,'B1'],[2,'B2']],p.solve)}
          </div>
          <div class="tool-form-2">
            <div class="tool-field"><label>B1</label><input type="number" id="pm1B1" min="2" step="100000" value="${Math.round(p.b1)}" ${p.solve===1?'disabled':''}></div>
            <div class="tool-field"><label>${p.ratio_mode?'B2 / B1':'B2'} ${p.stage2&&p.ratio_mode?`<small>= ${probBoundText(effB2)}</small>`:''}</label>
              <input type="number" step="${p.ratio_mode?'any':'1000000'}" id="pm1B2" ${(!p.stage2||p.solve===2)?'disabled':''} value="${p.ratio_mode?probRoundRatio(p.b2_ratio):Math.round(p.b2)}"></div>
          </div>
          ${p.solve!==0?`<div class="tool-field"><label>${t('probability.target_label')}</label>
            <input type="number" step="0.5" min="0.01" max="99.9" id="pm1Target" value="${p.target_prob}"></div>`:''}
          <div class="tool-checks">
            <label class="tool-check"><input type="checkbox" id="pm1Stage2" ${p.stage2?'checked':''} ${p.solve===2?'disabled':''}>${t('probability.stage_2')}</label>
            <label class="tool-check"><input type="checkbox" id="pm1RatioMode" ${p.ratio_mode?'checked':''} ${(!p.stage2||p.solve===2)?'disabled':''}>${t('use_b2_b1_ratio')}</label>
          </div>
          <div class="tool-subhead">${t('probability.pm1.number_form')} (${p.k}·${p.base}^${esc(p.exponent||'N')}${p.c>=0?'+':''}${p.c})</div>
          <div class="tool-form-3">
            <div class="tool-field"><label>K</label><input type="number" id="pm1K" min="1" step="1" value="${p.k}"></div>
            <div class="tool-field"><label>B</label><input type="number" id="pm1Base" min="2" max="1000" step="1" value="${p.base}"></div>
            <div class="tool-field"><label>C</label><input type="number" id="pm1C" step="1" value="${p.c}"></div>
          </div>
        </div>
      </div>

      <div class="tool-col">
        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>03 / ${t('caption.analysis')}</small><h3>${t('probability.pm1.summary_card')}</h3></div>
            <div class="tool-badges">
              ${p.busy?`<span class="pill accent">${t('probability.computing')}</span>`:p.dirty?`<span class="pill warn">${t('probability.pending')}</span>`:`<span class="pill ok">${t('probability.ready')}</span>`}
              ${button('prob:copySum',t('probability.copy_summary'),'copy',t('probability.summary'),'',null,!ok)}
              ${button('prob:csvPm1',t('probability.export_factor_csv'),'down','CSV','',null,!ok||!r?.csv)}
            </div>
          </div>
          ${p.error?`<p class="kit-alert">${esc(p.error)}</p>`:''}
          ${r?.error?`<p class="kit-alert">${esc(probReasonText(r.error))}</p>`:''}
          ${ok?`<div class="kpi-row">
            <div class="kpi accent">
              <span>${t('probability.pm1.prob_total')}</span>
              <b>${fmt(r.prob_combined*100,4)}%</b>
              <small>E[N] ${fmt(r.expected_count,4)} · ${fmt(r.effective_lower_bits,1)}–${fmt(r.upper_bits,1)} bit</small>
            </div>
            <div class="kpi">
              <span>${t('probability.pm1.prob_s1')}</span>
              <b>${fmt(r.prob_stage1*100,4)}%</b>
              <small>B1 ${probBoundText(r.resolved_b1)}</small>
            </div>
            <div class="kpi">
              <span>${t('probability.pm1.prob_s2_gain')}</span>
              <b>+${fmt(r.prob_stage2_gain*100,4)}%</b>
              <small>S2|!S1 ${fmt(r.prob_stage2_conditional*100,3)}% · B2 ${probBoundText(r.resolved_b2)}</small>
            </div>
            <div class="kpi">
              <span>${t('probability.pm1.take_away')}</span>
              <b>${fmt(r.take_away_bits,2)} bit</b>
              <small>${p.k}·${p.base}^${esc(p.exponent||'N')}${p.c>=0?'+':''}${p.c}</small>
            </div>
          </div>
          <div class="prob-meta-bar">
            <span>B1 <b>${Math.round(r.resolved_b1).toLocaleString('en-US')}</b></span>
            <span>B2 <b>${Math.round(r.resolved_b2).toLocaleString('en-US')}</b> (${fmt(curRatio,1)}×)</span>
            <span>P(=1) <b>${fmt(r.exact_one*100,4)}%</b></span>
            <span>P(≥2) <b>${fmt(r.two_or_more*100,4)}%</b></span>
            ${r.cofactor_capped?`<span class="pill warn">${t('probability.cofactor_capped')}</span>`:''}
            ${r.lower_clamped_by_p?`<span class="pill">${t('probability.clamped_by_2p_1')}</span>`:''}
          </div>`:`<div class="tool-empty-box">${icon('trends')}<p>${t('probability.calculate_hint')}</p></div>`}
        </div>

        ${ok&&r.by_size?.length?`<div class="tool-card">
          <div class="tool-card-head"><div><small>${t('caption.chart')} 01</small><h3>${t('probability.pm1.chart_size')}</h3></div></div>
          ${probPlotSvg('prob-pm1-size',r.by_size.map(pt=>pt[0]),
            [series(t('common.stage1'),r.by_size.map(pt=>pt[1]*100),'s1','%',3),
             series('S1 + S2',r.by_size.map(pt=>pt[2]*100),'s2','%',3),
             ...(p.use_ecm_t_level?[series(t('probability.pm1.weighted_s12'),r.by_size.map(pt=>pt[3]*100),'power','%',3)]:[])],
            t('factor_bits'),100,p.use_ecm_t_level?p.ecm_t_level_bits:null)}
        </div>`:''}

        ${ok&&r.sweep?.length?`<div class="tool-card">
          <div class="tool-card-head"><div><small>${t('caption.chart')} 02</small><h3>${t('probability.pm1.chart_sweep')}</h3></div></div>
          ${probPlotSvg('prob-pm1-sweep',r.sweep.map(pt=>pt[0]),
            [series('S1 + S2',r.sweep.map(pt=>pt[2]*100),'s2','%',3),
             series(t('common.stage1'),r.sweep.map(pt=>pt[1]*100),'s1','%',3)],
            'log10(B2 / B1)',0,Math.log10(curRatio))}
        </div>`:''}
      </div>
    </div>
  </section>`;
}

function probBody(){
  const s=probState;
  if(!canUseTools())return hasHostTools()?
    toolAuthGate(t('probability.auth_required'),
      t('probability.auth_hint')):
    empty(t('probability.planner_unavailable'),
      t('probability.host_required'));
  if(s.engine===1)return pm1Body();
  const tfOnly=s.mode!==0&&s.goal===1;
  const r=s.result,est=r?.any_factor,tl=r?.t_level,fac=r?.factor;
  const unit=d=>d?t('probability.d'):' bit';
  const levelOk=tl?.ready&&!tl.error;
  const factorOk=fac?.ready&&!fac.error;
  const effB2=s.batch.stage2?(s.batch.ratio_mode?s.batch.b1*s.batch.b2_ratio:s.batch.b2):0;

  return `<section class="tool-panel prob-panel" data-key="prob-view" style="--plot-h:${s.chartHeight}px">
    <div class="tool-grid-prob">
      <div class="tool-col">
        <div class="tool-card">
          ${probTargetFields(false)}
          <div class="tool-inline-row"><span>${t('probability.trial_factoring')}</span>
            ${group('prob:trial',[[0,t('stage2.source.unknown')],[1,t('probability.none')],[2,t('probability.known')]],s.trialMode)}
            ${s.trialMode===2?`<div class="tool-field"><input type="number" step="0.5" id="probTfDepth" aria-label="${t('probability.completed_tf_depth_bit')}" value="${s.tfDepth}"></div><small>bit</small>`:''}
          </div>
          <div class="tool-inline-row"><span>${t('probability.prior_ecm')}</span>
            ${group('prob:hist',[[0,t('workflow.none')],[1,t('probability.known_level')],[2,t('probability.batch_list')]],s.historyMode)}
            ${s.historyMode===1?`<div class="tool-field"><input type="number" step="0.5" id="probStartLvl" aria-label="${t('probability.starting_t_level')}" value="${fmt(probDispLevel(s.startingLevel,s.levelDigits),4)}"></div><small>${s.levelDigits?'digits':'bit'}</small>`:''}
          </div>
          ${s.historyMode===2?`<div class="prob-history">
            ${s.historyBatches.length?s.historyBatches.map((b,i)=>`<div class="prob-hist-row">
              <b>#${i+1}</b><span>${Math.round(b.curves)} × B1 ${probBoundText(b.b1)} / B2 ${probBoundText(b.stage2?(b.ratio_mode?b.b1*b.b2_ratio:b.b2):0)}</span>
              ${button('prob:loadHist:'+i,t('probability.load_batch'),'',t('probability.load_batch'))}
              ${button('prob:delHist:'+i,t('probability.remove'),'close')}</div>`).join(''):
              `<p class="tool-hint">${t('probability.no_prior_batches')}</p>`}
            ${button('prob:addHist',t('probability.add_current_batch_to_history'),'play',t('probability.add_current_batch'),'',null,s.historyBatches.length>=32||tfOnly)}
          </div>`:''}
        </div>

        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>02 / ${t('caption.plan')}</small><h3>${t('probability.planned_target_batch')}</h3></div>
            ${group('prob:mode',[[0,t('probability.batch')],[1,t('probability.target')],[2,t('probability.gain')]],s.mode)}
          </div>
          ${s.mode!==0?`<div class="tool-inline-row"><span>${t('probability.goal')}</span>
            ${group('prob:goal',[[0,'t-level'],[1,t('probability.tf_depth')]],s.goal)}</div>
            ${tfOnly?`<div class="tool-field"><label>${s.mode===2?t('probability.tf_increase_bit'):t('probability.target_tf_depth_bit')}</label>
              <input type="number" step="0.5" id="probTfGoal" value="${s.mode===2?s.tfIncrease:s.tfTarget}"></div>`:
            `<div class="tool-form-2">
              <div class="tool-field"><label>${s.mode===2?t('probability.t_level_gain'):t('probability.target_t_level')} (${s.levelDigits?'digits':'bit'})</label>
                <input type="number" step="0.5" id="probLvlGoal" value="${fmt(probDispLevel(s.mode===2?s.levelIncrease:s.levelTarget,s.levelDigits,s.mode===2),4)}"></div>
              <div class="tool-field"><label>${t('probability.solve')}</label>
                ${group('prob:lvlSolve',[[1,t('curves')],[2,'B1'],[3,'B2'],[4,t('probability.auto_label')]],s.levelSolve)}</div>
            </div>`}`:''}

          ${!tfOnly?`<div class="tool-form-2">
            <div class="tool-field"><label>B1</label><input type="number" id="probB1" min="2" step="1000000" value="${Math.round(s.batch.b1)}"></div>
            <div class="tool-field"><label>${s.batch.ratio_mode?'B2 / B1':'B2'} ${s.batch.stage2&&s.batch.ratio_mode?`<small>= ${probBoundText(effB2)}</small>`:''}</label>
              <input type="number" step="${s.batch.ratio_mode?'any':'1000000'}" id="probB2" ${s.batch.stage2?'':'disabled'} value="${s.batch.ratio_mode?probRoundRatio(s.batch.b2_ratio):Math.round(s.batch.b2)}"></div>
            <div class="tool-field"><label>${t('curves')}</label><input type="number" id="probCurves" min="1" step="10" value="${Math.round(s.batch.curves)}"></div>
            <div class="tool-field"><label>${s.decimalDigits?t('probability.factor_digits'):t('factor_bits')}</label>
              <input type="number" step="1" id="probSize" value="${fmt(s.decimalDigits?probToDigits(s.batch.factor_bits):s.batch.factor_bits,3)}"></div>
          </div>
          <div class="tool-checks">
            <label class="tool-check"><input type="checkbox" id="probStage2" ${s.batch.stage2?'checked':''}>${t('probability.stage_2')}</label>
            <label class="tool-check"><input type="checkbox" id="probRatioMode" ${s.batch.ratio_mode?'checked':''} ${s.batch.stage2?'':'disabled'}>${t('use_b2_b1_ratio')}</label>
            <label class="tool-check"><input type="checkbox" id="probDecDigits" ${s.decimalDigits?'checked':''}>${t('probability.factor_in_digits')}</label>
          </div>
          <div class="tool-subhead">Edwards</div>
          <div class="curve-row">${probPresets.filter(p=>p.family==='ed').map(p=>button('prob:preset:'+p.id,p.label,'',esc(p.label),'chip',s.profile===p.id)).join('')}</div>
          <div class="tool-subhead">Montgomery</div>
          <div class="curve-row">${probPresets.filter(p=>p.family==='mont').map(p=>button('prob:preset:'+p.id,p.label,'',esc(p.label),'chip',s.profile===p.id)).join('')}</div>
          <details class="tool-details"><summary>${t('probability.target_context_advanced')}</summary>
            <div class="tool-form-2">
              <div class="tool-field"><label>D_eff</label><input type="number" step="0.1" id="probDeff" value="${fmt(s.batch.effective_divisor,6)}"></div>
              <label class="tool-check align-end"><input type="checkbox" id="probEmp" ${s.empirical?'checked':''}>${t('probability.empirical_s1_calibration')}</label>
            </div>
            ${s.batch.stage2?`<div class="tool-inline-row"><span>${t('probability.scope')}</span>
              ${group('prob:scope',[[0,t('common.stage1')],[1,t('probability.combined')],[2,t('probability.s2_s1')]],s.batch.scope)}</div>`:''}
            ${s.mode===0?`<div class="tool-inline-row"><span>${t('probability.solver')}</span>
              ${group('prob:fSolve',[[0,t('forward')],[1,t('curves')],[2,t('probability.size')],[3,'B1'],[4,'B2'],[5,'D_eff']],s.factorSolve)}</div>
              ${s.factorSolve!==0?`<div class="tool-form-2">
                <div class="tool-field"><label>${t('probability.target_label')}</label><input type="number" step="1" min="0.01" max="99.999" id="probFTarget" value="${s.factorTarget}"></div>
                <label class="tool-check align-end"><input type="checkbox" id="probCum" ${s.cumulativeTarget?'checked':''}>${t('cumulative_target')}</label>
              </div>`:''}`:''}
            <div class="tool-form-3">
              <div class="tool-field"><label>${t('probability.min_size')}</label><input type="number" id="probMinS" value="${fmt(s.sizeMin,2)}"></div>
              <div class="tool-field"><label>${t('probability.max_size')}</label><input type="number" id="probMaxS" value="${fmt(s.sizeMax,2)}"></div>
              <div class="tool-field"><label>${t('probability.max_curves')}</label><input type="number" id="probMaxC" value="${Math.round(s.curvesMax)}" ${s.autoCurvesRange?'disabled':''}></div>
            </div>
            <label class="tool-check"><input type="checkbox" id="probAutoC" ${s.autoCurvesRange?'checked':''}>${t('probability.auto_curves_axis')}</label>
          </details>`:''}
        </div>
      </div>

      <div class="tool-col">
        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>03 / ${t('caption.analysis')}</small><h3>${t('probability.probability_coverage_summary')}</h3></div>
            <div class="tool-badges">
              ${s.busy?`<span class="pill accent">${t('probability.computing')}</span>`:s.dirty?`<span class="pill warn">${t('probability.pending')}</span>`:`<span class="pill ok">${t('probability.ready')}</span>`}
              ${button('prob:copySum',t('probability.copy_summary'),'copy',t('probability.summary'),'',null,!r)}
              ${button('prob:csvLevel',t('probability.export_t_level_csv'),'down',t('report.level_csv'),'',null,!levelOk||!tl?.csv)}
              ${button('prob:csvFactor',t('probability.export_factor_csv'),'down',t('report.factor_csv'),'',null,!factorOk||!fac?.csv)}
            </div>
          </div>
          ${s.error?`<p class="kit-alert">${esc(s.error)}</p>`:''}
          ${r?.error?`<p class="kit-alert">${esc(probReasonText(r.error))}</p>`:''}
          ${tl?.ready&&tl.error?`<p class="kit-alert">t-level: ${esc(probReasonText('t_level.error.'+tl.error))}</p>`:''}
          ${fac?.ready&&fac.error?`<p class="kit-alert">${t('probability.specified_factor')}${esc(fac.error)}</p>`:''}

          ${r&&!r.error?`<div class="kpi-row">
            <div class="kpi accent">
              <span>${t('probability.new_factor_p_1')}</span>
              <b>${est?.status==='available'?fmt(est.at_least_one*100,4)+'%':est?.status==='zero'?'0%':'—'}</b>
              <small>${est?.status==='available'?`E[N] ${fmt(est.expected_count,4)} · ${fmt(est.effective_lower_bits,1)}–${fmt(est.upper_bits,1)} bit`:est?.reason?esc(probReasonText(est.reason)):''}</small>
            </div>
            ${factorOk?`<div class="kpi">
              <span>${t('probability.factor_detection')}</span>
              <b>${fmt(fac.probability.cumulative_selected*100,4)}%</b>
              <small>${t('probability.total')}${finite(r.specified_total)?fmt(r.specified_total*100,4)+'%':s.historyMode===0?fmt(fac.probability.cumulative_selected*100,4)+'%':'—'} · ${t('probability.1_curve')}${fmt(fac.probability.selected*100,4)}%</small>
            </div>`:''}
            ${levelOk?`<div class="kpi">
              <span>${t('probability.total_t_level')}</span>
              <b>${finite(tl.total_level)?fmt(probDispLevel(tl.total_level,s.levelDigits),2)+unit(s.levelDigits):'—'}</b>
              <small>${finite(tl.previous_level)&&finite(tl.total_level)?(tl.total_level>=tl.previous_level?'+':'')+fmt(probDispLevel(tl.total_level-tl.previous_level,s.levelDigits,true),2)+unit(s.levelDigits):tl.already_sufficient?t('probability.already_sufficient'):''}</small>
            </div>`:''}
            ${finite(r.planned_tf)?`<div class="kpi">
              <span>${t('probability.planned_tf')}</span>
              <b>${fmt(r.planned_tf,2)} bit</b>
              <small>${s.trialMode===2?fmt(s.tfDepth,1)+' → '+fmt(r.planned_tf,1)+' bit':''}</small>
            </div>`:''}
          </div>
          <div class="prob-meta-bar">
          ${levelOk&&!tl.already_sufficient?`
            <span>${t('probability.resolved_batch')}: <b>${Math.round(tl.batch.curves)}</b> ${t('probability.curves')}</span>
            <span>B1 <b>${probBoundText(tl.batch.b1)}</b></span>
            <span>B2 <b>${probBoundText(tl.batch.effective_b2)}</b></span>
            <span>D_eff <b>${fmt(tl.batch.effective_divisor,3)}</b></span>
            ${factorOk?`<span>S1 <b>${fmt(fac.probability.stage1*100,3)}%</b> · S1+S2 <b>${fmt(fac.probability.combined*100,3)}%</b> · S2|!S1 <b>${fmt(fac.probability.conditional*100,3)}%</b></span>`:''}
          `:''}
          ${est?.status==='available'?`
            <span>P(=1) <b>${fmt(est.exact_one*100,4)}%</b></span>
            <span>P(≥2) <b>${fmt(est.two_or_more*100,4)}%</b></span>
            ${est.tf_unknown_used_ecm?`<span class="pill">${t('probability.prior_ecm_baseline')}</span>`:''}
            ${est.cofactor_capped?`<span class="pill warn">${t('probability.cofactor_capped')}</span>`:''}
            ${est.lower_clamped_by_p?`<span class="pill">${t('probability.clamped_by_2p_1')}</span>`:''}
          `:''}
          </div>`:`<div class="tool-empty-box">${icon('trends')}<p>${t('probability.calculate_hint')}</p></div>`}
        </div>

        ${est?.status==='available'&&est.curve?.length?`<div class="tool-card">
          <div class="tool-card-head"><div><small>${t('caption.chart')} 01</small><h3>${t('probability.probability_by_depth')}</h3></div></div>
          ${probPlotSvg('prob-any',est.curve.map(pt=>probDispLevel(pt[0],s.levelDigits)),
            [series(est.method==='tf'?t('probability.tf_range'):t('probability.ecm_integral'),est.curve.map(pt=>pt[1]*100),'s2','%',3),
             ...(est.method!=='tf'?[series(t('probability.ln_t_t_approx'),est.curve.map(pt=>finite(pt[2])?pt[2]*100:null),'s1','%',3)]:[])],
            t('probability.depth'),0,est.has_marker?probDispLevel(est.marker_bits,s.levelDigits):null)}
        </div>`:''}

        ${levelOk&&tl.points?.length?`<div class="tool-card">
          <div class="tool-card-head"><div><small>${t('caption.chart')} 02</small><h3>${t('probability.t_level_miss_probability')}</h3></div></div>
          ${probPlotSvg('prob-tlevel',tl.points.map(pt=>probDispLevel(pt[0],s.levelDigits)),
            [series(t('probability.prior_miss'),tl.points.map(pt=>pt[1]*100),'s1','%',2),
             series(t('probability.total_miss'),tl.points.map(pt=>pt[2]*100),'s2','%',2)],
            't-level',100,finite(tl.total_level)?probDispLevel(tl.total_level,s.levelDigits):null)}
        </div>`:''}

        ${factorOk?`<div class="tool-card">
          <div class="tool-card-head">
            <div><small>${t('caption.chart')} 03</small><h3>${t('probability.specified_factor_probability')}</h3></div>
            ${group('prob:chartKind',[[0,t('probability.1_curve_size')],[1,t('probability.cumul_size')],[2,t('probability.cumul_curves')]],s.chartKind)}
          </div>
          ${(()=>{
            const pts=[fac.sizes,fac.size_totals,fac.curve_counts][s.chartKind]||[];
            return probPlotSvg('prob-factor',pts.map(pt=>pt[0]),
              [series(t('common.stage1'),pts.map(pt=>pt[1]*100),'s1','%',3),
               series('S1 + S2',pts.map(pt=>pt[2]*100),'s2','%',3),
               series('S2 | !S1',pts.map(pt=>pt[3]*100),'power','%',3)],
              s.chartKind===2?t('curves'):t('factor_size'),100);
          })()}
        </div>`:''}
      </div>
    </div>
  </section>`;
}

function probSummaryText(){
  const s=probState;
  if(s.engine===1){
    const p=s.pm1,r=p.result;
    if(!r||r.error)return '';
    const lines=[`${p.k}*${p.base}^${p.exponent||'N'}${p.c>=0?'+':''}${p.c}`];
    if(p.use_tf)lines.push(`TF ${p.tf_bits} bit`);
    if(p.use_ecm_t_level)lines.push(`ECM t-level ${fmt(probDispLevel(p.ecm_t_level_bits,s.levelDigits),2)}${s.levelDigits?'d':' bit'}`);
    lines.push(`B1=${Math.round(r.resolved_b1)} B2=${Math.round(r.resolved_b2)} (take-away ${fmt(r.take_away_bits,2)} bit)`);
    lines.push(`P-1 P(>=1)=${fmt(r.prob_combined*100,6)}% (S1=${fmt(r.prob_stage1*100,4)}%, S2 gain=+${fmt(r.prob_stage2_gain*100,4)}%, E[N]=${fmt(r.expected_count,4)})`);
    return lines.join('\n');
  }
  const r=s.result;
  if(!r)return '';
  const lines=[];
  if(s.exponent)lines.push('M'+s.exponent);
  if(s.trialMode===2)lines.push('TF '+s.tfDepth+' bit');
  if(finite(r.planned_tf))lines.push(t('report.plan_tf')+fmt(r.planned_tf,2)+' bit');
  if(r.t_level?.ready&&!r.t_level.error){
    const u=s.levelDigits?t('report.unit_digits'):' bit';
    lines.push('t-level '+(finite(r.t_level.previous_level)?fmt(probDispLevel(r.t_level.previous_level,s.levelDigits),2)+u+' -> ':'')+
      (finite(r.t_level.total_level)?fmt(probDispLevel(r.t_level.total_level,s.levelDigits),2)+u:'—'));
  }
  if(r.factor?.ready&&!r.factor.error){
    const p=r.factor.parameters;
    lines.push('B1='+probBoundText(p.b1)+(p.stage2?' B2='+probBoundText(p.effective_b2):'')+' curves='+Math.round(p.curves)+' D_eff='+fmt(p.effective_divisor,4));
    lines.push(t('report.detection_batch')+fmt(r.factor.probability.cumulative_selected*100,4)+'%'+(finite(r.specified_total)?t('report.total')+fmt(r.specified_total*100,4)+'%':''));
  }
  if(r.any_factor?.status==='available')
    lines.push(t('report.new_factor')+fmt(r.any_factor.at_least_one*100,4)+'% (E[N]='+fmt(r.any_factor.expected_count,4)+', '+fmt(r.any_factor.lower_bits,1)+'->'+fmt(r.any_factor.upper_bits,1)+' bit)');
  return lines.join('\n');
}

async function probAction(action,extra){
  const s=probState;
  if(action==='engine'){
    s.engine=Number(extra);
    if(s.engine===1&&s.pm1.dirty&&s.autoCalc)runPm1Calc();
    else if(s.engine===0&&s.dirty&&s.autoCalc)runProbCalc();
    draw();return;
  }
  if(action==='pm1Solve'){s.pm1.solve=Number(extra);if(s.pm1.solve===2)s.pm1.stage2=true;probScheduleCalc();return}
  if(action==='csvPm1'){if(s.pm1.result?.csv)downloadText('pm1-probability.csv',s.pm1.result.csv);return}
  if(action==='pm1ImportModal'){
    try{
      const data=await toolCall('probability/pm1-tasks');
      s.pm1.tasks=data.tasks||[];
      modal('probPm1Import',t('probability.pm1.import_queue'),`<div class="prob-import-list">
        <p class="tool-hint">${data.incomplete?t('probability.queue_preview'):t('probability.pm1.select_task')}</p>
        ${s.pm1.tasks.length?s.pm1.tasks.map((tk,i)=>`<button type="button" class="prob-import-row" data-action="prob:pickPm1Task:${i}">
          <b>W${pad(tk.worker)}</b><span>${tk.k===1&&tk.base===2&&tk.c===-1?'M'+tk.exponent:tk.k+'·'+tk.base+'^'+tk.exponent+(tk.c>=0?'+':'')+tk.c}</span>
          <span>B1 ${tk.b1>0?probBoundText(tk.b1):'—'} · B2 ${tk.b2>0?probBoundText(tk.b2):'—'}${tk.tf_bits>0?' · TF '+fmt(tk.tf_bits,1):''}</span>
          <small>${tk.pfactor?'Pfactor':'Pminus1'} · #${tk.line}</small></button>`).join(''):
          empty(t('probability.pm1.import_empty'))}
      </div>`);
    }catch(e){toast(e.message)}
    return;
  }
  if(action==='pickPm1Task'){
    const tk=s.pm1.tasks[Number(extra)];
    if(!tk)return;
    const p=s.pm1;
    p.exponent=String(tk.exponent);p.k=tk.k;p.base=tk.base;p.c=tk.c;p.factors=tk.factors||'';
    p.solve=0;
    if(tk.b1>0)p.b1=tk.b1;
    if(tk.b2>0){p.b2=tk.b2;p.stage2=true;p.ratio_mode=false;if(p.b1>0)p.b2_ratio=probRoundRatio(p.b2/p.b1);}
    else if(tk.b1>0){p.b2=tk.b1;p.stage2=false;p.ratio_mode=false;p.b2_ratio=1;}
    if(tk.tf_bits>0){p.use_tf=true;p.tf_bits=tk.tf_bits;}
    closePopup();draw();runPm1Calc();return;
  }
  if(action==='calc'){if(s.engine===1)runPm1Calc();else runProbCalc();return}
  if(action==='auto'){s.autoCalc=!s.autoCalc;if(s.autoCalc&&s.dirty)runProbCalc();draw();return}
  if(action==='trial'){s.trialMode=Number(extra);probScheduleCalc();return}
  if(action==='hist'){s.historyMode=Number(extra);probScheduleCalc();return}
  if(action==='mode'){s.mode=Number(extra);probScheduleCalc();return}
  if(action==='goal'){s.goal=Number(extra);probScheduleCalc();return}
  if(action==='lvlSolve'){s.levelSolve=Number(extra);probScheduleCalc();return}
  if(action==='scope'){s.batch.scope=Number(extra);probScheduleCalc();return}
  if(action==='fSolve'){s.factorSolve=Number(extra);probScheduleCalc();return}
  if(action==='chartKind'){s.chartKind=Number(extra);draw();return}
  if(action==='preset'){
    s.profile=Number(extra);
    s.batch.effective_divisor=probDivisor(s.profile,s.empirical);
    probScheduleCalc();return;
  }
  if(action==='addHist'){
    if(s.historyBatches.length<32){s.historyBatches.push({...s.batch});probScheduleCalc()}
    return;
  }
  if(action==='loadHist'){
    const b=s.historyBatches[Number(extra)];
    if(b){s.batch={...b,factor_bits:s.batch.factor_bits};s.profile=8;probScheduleCalc()}
    return;
  }
  if(action==='delHist'){s.historyBatches.splice(Number(extra),1);probScheduleCalc();return}
  if(action==='copySum'){await copyLines(probSummaryText());return}
  if(action==='csvLevel'){if(s.result?.t_level?.csv)downloadText('ecm-t-level.csv',s.result.t_level.csv);return}
  if(action==='csvFactor'){if(s.result?.factor?.csv)downloadText('ecm-probability.csv',s.result.factor.csv);return}
  if(action==='importModal'){
    try{
      const data=await toolCall('probability/tasks');
      s.tasks=data.tasks||[];
      modal('probImport',t('probability.import_ecm_task_from_queue'),`<div class="prob-import-list">
        <p class="tool-hint">${data.incomplete?t('probability.queue_preview'):t('probability.select_batch')}</p>
        ${s.tasks.length?s.tasks.map((tk,i)=>`<button type="button" class="prob-import-row" data-action="prob:pickTask:${i}">
          <b>W${pad(tk.worker)}</b><span>M${tk.exponent}</span>
          <span>B1 ${probBoundText(tk.b1)} · B2 ${tk.b2?probBoundText(tk.b2):'—'} · ×${tk.curves}</span>
          <small>${esc(probPresetById(tk.profile)?.label||'param 0')} · #${tk.line}</small></button>`).join(''):
          empty(t('probability.queue_empty'))}
      </div>`);
    }catch(e){toast(e.message)}
    return;
  }
  if(action==='pickTask'){
    const tk=s.tasks[Number(extra)];
    if(!tk)return;
    s.exponent=String(tk.exponent);s.factors=tk.factors||'';
    s.mode=0;s.factorSolve=0;s.profile=tk.profile;
    s.batch={...s.batch,b1:tk.b1,b2:tk.b2,stage2:tk.b2>0,ratio_mode:false,
      scope:tk.b2>0?1:0,curves:tk.curves,effective_divisor:probDivisor(tk.profile,s.empirical)};
    closePopup();runProbCalc();
  }
}

document.addEventListener('input',e=>{
  if(ui.zone!=='tools'||kit.tab!=='prob')return;
  const s=probState,p=s.pm1,el=e.target,n=el.valueAsNumber;
  if(el.id==='probChartHeight'){
    // Only resize the existing SVGs. Keep the slider focused and the calculation untouched.
    s.chartHeight=n;
    el.style.setProperty('--rail-fill',probHeightFill(n));
    el.setAttribute('aria-valuetext',n+' px');
    el.nextElementSibling.value=n+' px';
    id('sheet').querySelector('.prob-panel')?.style.setProperty('--plot-h',n+'px');
    return;
  }
  if(s.engine===1){
    if(el.id==='pm1Exp'){p.exponent=el.value;probScheduleCalc()}
    else if(el.id==='pm1Factors'){p.factors=el.value;probScheduleCalc()}
    else if(el.id==='pm1K'&&finite(n)){p.k=Math.round(n);probScheduleCalc()}
    else if(el.id==='pm1Base'&&finite(n)){p.base=Math.round(n);probScheduleCalc()}
    else if(el.id==='pm1C'&&finite(n)){p.c=Math.round(n);probScheduleCalc()}
    else if(el.id==='pm1TfBits'&&finite(n)){p.tf_bits=n;probScheduleCalc()}
    else if(el.id==='pm1EcmLvl'&&finite(n)){p.ecm_t_level_bits=probInLevel(n,s.levelDigits);probScheduleCalc()}
    else if(el.id==='pm1B1'&&finite(n)){
      p.b1=n;
      if(p.b1>0){if(p.ratio_mode)p.b2=Math.round(p.b1*p.b2_ratio);else p.b2_ratio=probRoundRatio(p.b2/p.b1);}
      probScheduleCalc();
    }
    else if(el.id==='pm1B2'&&finite(n)){
      if(p.ratio_mode){p.b2_ratio=n;if(p.b1>0)p.b2=Math.round(p.b1*n);}
      else{p.b2=n;if(p.b1>0)p.b2_ratio=probRoundRatio(n/p.b1);}
      probScheduleCalc();
    }
    else if(el.id==='pm1Target'&&finite(n)){p.target_prob=n;probScheduleCalc()}
    return;
  }
  if(el.id==='probTfDepth'&&finite(n)){s.tfDepth=n;probScheduleCalc()}
  else if(el.id==='probStartLvl'&&finite(n)){s.startingLevel=probInLevel(n,s.levelDigits);probScheduleCalc()}
  else if(el.id==='probTfGoal'&&finite(n)){if(s.mode===2)s.tfIncrease=n;else s.tfTarget=n;probScheduleCalc()}
  else if(el.id==='probLvlGoal'&&finite(n)){const bits=probInLevel(n,s.levelDigits,s.mode===2);if(s.mode===2)s.levelIncrease=bits;else s.levelTarget=bits;probScheduleCalc()}
  else if(el.id==='probCurves'&&finite(n)){s.batch.curves=n;probScheduleCalc()}
  else if(el.id==='probB1'&&finite(n)){
    s.batch.b1=n;
    if(s.batch.b1>0){if(s.batch.ratio_mode)s.batch.b2=Math.round(s.batch.b1*s.batch.b2_ratio);else s.batch.b2_ratio=probRoundRatio(s.batch.b2/s.batch.b1);}
    probScheduleCalc();
  }
  else if(el.id==='probB2'&&finite(n)){
    if(s.batch.ratio_mode){s.batch.b2_ratio=n;if(s.batch.b1>0)s.batch.b2=Math.round(s.batch.b1*n);}
    else{s.batch.b2=n;if(s.batch.b1>0)s.batch.b2_ratio=probRoundRatio(n/s.batch.b1);}
    probScheduleCalc();
  }
  else if(el.id==='probSize'&&finite(n)){s.batch.factor_bits=s.decimalDigits?probFromDigits(n):n;probScheduleCalc()}
  else if(el.id==='probExp'){s.exponent=el.value;probScheduleCalc()}
  else if(el.id==='probFactors'){s.factors=el.value;probScheduleCalc()}
  else if(el.id==='probDeff'&&finite(n)){s.batch.effective_divisor=n;s.profile=8;probScheduleCalc()}
  else if(el.id==='probFTarget'&&finite(n)){s.factorTarget=n;probScheduleCalc()}
  else if(el.id==='probMinS'&&finite(n)){s.sizeMin=n;probScheduleCalc()}
  else if(el.id==='probMaxS'&&finite(n)){s.sizeMax=n;probScheduleCalc()}
  else if(el.id==='probMaxC'&&finite(n)){s.curvesMax=n;probScheduleCalc()}
});
document.addEventListener('change',e=>{
  if(ui.zone!=='tools'||kit.tab!=='prob')return;
  const s=probState,p=s.pm1,el=e.target;
  if(el.id==='probChartHeight'){
    try{localStorage.setItem(probHeight.key,String(s.chartHeight))}catch{}
    return;
  }
  if(el.id==='probLevelDigits'){s.levelDigits=el.checked;draw();return}
  if(s.engine===1){
    if(el.id==='pm1UseTf'){p.use_tf=el.checked;probScheduleCalc()}
    else if(el.id==='pm1UseEcm'){p.use_ecm_t_level=el.checked;probScheduleCalc()}
    else if(el.id==='pm1Stage2'){p.stage2=el.checked;probScheduleCalc()}
    else if(el.id==='pm1RatioMode'){
      const prev=p.ratio_mode?(p.b1*p.b2_ratio):p.b2;
      p.ratio_mode=el.checked;
      if(finite(prev)&&p.b1>0){
        if(p.ratio_mode){p.b2_ratio=probRoundRatio(prev/p.b1);p.b2=Math.round(p.b1*p.b2_ratio);}
        else{p.b2=Math.round(prev);p.b2_ratio=probRoundRatio(p.b2/p.b1);}
      }
      draw();
      const inp=document.getElementById('pm1B2');
      if(inp)inp.value=String(p.ratio_mode?probRoundRatio(p.b2_ratio):Math.round(p.b2));
      probScheduleCalc();
    }
    return;
  }
  else if(el.id==='probStage2'){s.batch.stage2=el.checked;s.batch.scope=el.checked?1:0;probScheduleCalc()}
  else if(el.id==='probRatioMode'){
    const prev=s.batch.ratio_mode?(s.batch.b1*s.batch.b2_ratio):s.batch.b2;
    s.batch.ratio_mode=el.checked;
    if(finite(prev)&&s.batch.b1>0){
      if(s.batch.ratio_mode){s.batch.b2_ratio=probRoundRatio(prev/s.batch.b1);s.batch.b2=Math.round(s.batch.b1*s.batch.b2_ratio);}
      else{s.batch.b2=Math.round(prev);s.batch.b2_ratio=probRoundRatio(s.batch.b2/s.batch.b1);}
    }
    draw();
    const inp=document.getElementById('probB2');
    if(inp)inp.value=String(s.batch.ratio_mode?probRoundRatio(s.batch.b2_ratio):Math.round(s.batch.b2));
    probScheduleCalc();
  }else if(el.id==='probDecDigits'){
    const d=el.checked;
    if(s.decimalDigits!==d){
      s.sizeMin=d?probToDigits(s.sizeMin):probFromDigits(s.sizeMin);
      s.sizeMax=d?probToDigits(s.sizeMax):probFromDigits(s.sizeMax);
      s.decimalDigits=d;probScheduleCalc();
    }
  }else if(el.id==='probEmp'){
    s.empirical=el.checked;
    if(s.profile<8)s.batch.effective_divisor=probDivisor(s.profile,s.empirical);
    probScheduleCalc();
  }else if(el.id==='probCum'){s.cumulativeTarget=el.checked;probScheduleCalc()}
  else if(el.id==='probAutoC'){s.autoCurvesRange=el.checked;probScheduleCalc()}
});
