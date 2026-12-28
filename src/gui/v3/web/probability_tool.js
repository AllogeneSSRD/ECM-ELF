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

let probState,probTimer=0;
function resetProb(){
  probState={
    mode:0,goal:0,historyMode:0,trialMode:0,
    exponent:'',factors:'',tfDepth:68,tfTarget:74,tfIncrease:4,
    startingLevel:0,levelTarget:140,levelIncrease:5,levelSolve:1,
    profile:1,empirical:false,
    batch:{factor_bits:130,b1:110e6,b2:11e9,b2_ratio:100,curves:960,
      effective_divisor:probDivisor(1,false),stage2:true,ratio_mode:true,scope:1},
    historyBatches:[],
    factorSolve:0,factorTarget:95,cumulativeTarget:true,decimalDigits:false,
    levelDigits:false,autoCalc:true,autoCurvesRange:true,sizeMin:60,sizeMax:200,curvesMax:1920,
    chartKind:1,busy:false,dirty:true,result:null,error:'',tasks:[]
  };
}
resetProb();

function probScheduleCalc(immediate=false){
  probState.dirty=true;
  clearTimeout(probTimer);
  if(!immediate&&!probState.autoCalc){draw();return}
  probTimer=setTimeout(()=>runProbCalc(),immediate?0:280);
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
  't_level.error.invalid_starting_level':t('probability.starting_t_level_must_be_0')
})[key]||key;

function probBody(){
  const s=probState;
  if(!canUseTools())return hasHostTools()?
    toolAuthGate(t('probability.auth_required'),
      t('probability.auth_hint')):
    empty(t('probability.planner_unavailable'),
      t('probability.host_required'));
  const tfOnly=s.mode!==0&&s.goal===1;
  const r=s.result,est=r?.any_factor,tl=r?.t_level,fac=r?.factor;
  const unit=d=>d?t('probability.d'):' bit';
  const levelOk=tl?.ready&&!tl.error;
  const factorOk=fac?.ready&&!fac.error;
  const effB2=s.batch.stage2?(s.batch.ratio_mode?s.batch.b1*s.batch.b2_ratio:s.batch.b2):0;

  return `<section class="tool-panel prob-panel" data-key="prob-view">
    <div class="tool-grid-prob">
      <div class="tool-col">
        <div class="tool-card">
          <div class="tool-card-head">
            <div><small>01 / ${t('caption.completed')}</small><h3>${t('probability.completed_work')}</h3></div>
            <label class="tool-check"><input type="checkbox" id="probLevelDigits" ${s.levelDigits?'checked':''}>${t('probability.t_level_in_digits')}</label>
          </div>
          <div class="tool-inline-row"><span>${t('probability.trial_factoring')}</span>
            ${group('prob:trial',[[0,t('stage2.source.unknown')],[1,t('probability.none')],[2,t('probability.known')]],s.trialMode)}</div>
          ${s.trialMode===2?`<div class="tool-field"><label>${t('probability.completed_tf_depth_bit')}</label>
            <input type="number" step="0.5" id="probTfDepth" value="${s.tfDepth}"></div>`:''}
          <div class="tool-inline-row"><span>${t('probability.prior_ecm')}</span>
            ${group('prob:hist',[[0,t('workflow.none')],[1,t('probability.known_level')],[2,t('probability.batch_list')]],s.historyMode)}</div>
          ${s.historyMode===1?`<div class="tool-field"><label>${t('probability.starting_t_level')} (${s.levelDigits?'digits':'bit'})</label>
            <input type="number" step="0.5" id="probStartLvl" value="${fmt(probDispLevel(s.startingLevel,s.levelDigits),4)}"></div>`:''}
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

          ${!tfOnly?`<div class="tool-subhead">Edwards</div>
          <div class="curve-row">${probPresets.filter(p=>p.family==='ed').map(p=>button('prob:preset:'+p.id,p.label,'',esc(p.label),'chip',s.profile===p.id)).join('')}</div>
          <div class="tool-subhead">Montgomery</div>
          <div class="curve-row">${probPresets.filter(p=>p.family==='mont').map(p=>button('prob:preset:'+p.id,p.label,'',esc(p.label),'chip',s.profile===p.id)).join('')}</div>

          <div class="tool-form-2">
            <div class="tool-field"><label>${t('curves')}</label><input type="number" id="probCurves" min="1" step="10" value="${Math.round(s.batch.curves)}"></div>
            <div class="tool-field"><label>B1</label><input type="number" id="probB1" min="2" step="1000000" value="${Math.round(s.batch.b1)}"></div>
            <div class="tool-field"><label>${s.batch.ratio_mode?'B2 / B1':'B2'} ${s.batch.stage2&&s.batch.ratio_mode?`<small>= ${probBoundText(effB2)}</small>`:''}</label>
              <input type="number" id="probB2" ${s.batch.stage2?'':'disabled'} value="${s.batch.ratio_mode?s.batch.b2_ratio:Math.round(s.batch.b2)}"></div>
            <div class="tool-field"><label>${s.decimalDigits?t('probability.factor_digits'):t('factor_bits')}</label>
              <input type="number" step="1" id="probSize" value="${fmt(s.decimalDigits?probToDigits(s.batch.factor_bits):s.batch.factor_bits,3)}"></div>
          </div>
          <div class="tool-checks">
            <label class="tool-check"><input type="checkbox" id="probStage2" ${s.batch.stage2?'checked':''}>${t('probability.stage_2')}</label>
            <label class="tool-check"><input type="checkbox" id="probRatioMode" ${s.batch.ratio_mode?'checked':''} ${s.batch.stage2?'':'disabled'}>${t('use_b2_b1_ratio')}</label>
            <label class="tool-check"><input type="checkbox" id="probDecDigits" ${s.decimalDigits?'checked':''}>${t('probability.factor_in_digits')}</label>
          </div>`:''}

          <details class="tool-details"><summary>${t('probability.target_context_advanced')}</summary>
            <div class="tool-form-2">
              <div class="tool-field"><label>${t('probability.mersenne_exponent_p')}</label><input type="text" id="probExp" value="${esc(s.exponent)}" placeholder="${t('example.exponent')}"></div>
              <div class="tool-field"><label>${t('probability.known_factors')}</label><input type="text" id="probFactors" value="${esc(s.factors)}" placeholder="q1, q2, ..."></div>
            </div>
            ${!tfOnly?`<div class="tool-form-2">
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
            <label class="tool-check"><input type="checkbox" id="probAutoC" ${s.autoCurvesRange?'checked':''}>${t('probability.auto_curves_axis')}</label>`:''}
          </details>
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
          ${levelOk&&!tl.already_sufficient?`<div class="prob-meta-bar">
            <span>${t('probability.resolved_batch')}: <b>${Math.round(tl.batch.curves)}</b> ${t('probability.curves')}</span>
            <span>B1 <b>${probBoundText(tl.batch.b1)}</b></span>
            <span>B2 <b>${probBoundText(tl.batch.effective_b2)}</b></span>
            <span>D_eff <b>${fmt(tl.batch.effective_divisor,3)}</b></span>
            ${factorOk?`<span>S1 <b>${fmt(fac.probability.stage1*100,3)}%</b> · S1+S2 <b>${fmt(fac.probability.combined*100,3)}%</b> · S2|!S1 <b>${fmt(fac.probability.conditional*100,3)}%</b></span>`:''}
          </div>`:''}
          ${est?.status==='available'?`<div class="prob-meta-bar">
            <span>P(=1) <b>${fmt(est.exact_one*100,4)}%</b></span>
            <span>P(≥2) <b>${fmt(est.two_or_more*100,4)}%</b></span>
            ${est.tf_unknown_used_ecm?`<span class="pill">${t('probability.prior_ecm_baseline')}</span>`:''}
            ${est.cofactor_capped?`<span class="pill warn">${t('probability.cofactor_capped')}</span>`:''}
            ${est.lower_clamped_by_p?`<span class="pill">${t('probability.clamped_by_2p_1')}</span>`:''}
          </div>`:''}`:`<div class="tool-empty-box">${icon('trends')}<p>${t('probability.calculate_hint')}</p></div>`}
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
  const s=probState,r=s.result;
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
  if(action==='calc'){runProbCalc();return}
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
  const s=probState,el=e.target,n=el.valueAsNumber;
  if(el.id==='probTfDepth'&&finite(n)){s.tfDepth=n;probScheduleCalc()}
  else if(el.id==='probStartLvl'&&finite(n)){s.startingLevel=probInLevel(n,s.levelDigits);probScheduleCalc()}
  else if(el.id==='probTfGoal'&&finite(n)){if(s.mode===2)s.tfIncrease=n;else s.tfTarget=n;probScheduleCalc()}
  else if(el.id==='probLvlGoal'&&finite(n)){const bits=probInLevel(n,s.levelDigits,s.mode===2);if(s.mode===2)s.levelIncrease=bits;else s.levelTarget=bits;probScheduleCalc()}
  else if(el.id==='probCurves'&&finite(n)){s.batch.curves=n;probScheduleCalc()}
  else if(el.id==='probB1'&&finite(n)){s.batch.b1=n;probScheduleCalc()}
  else if(el.id==='probB2'&&finite(n)){if(s.batch.ratio_mode)s.batch.b2_ratio=n;else s.batch.b2=n;probScheduleCalc()}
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
  const s=probState,el=e.target;
  if(el.id==='probLevelDigits'){s.levelDigits=el.checked;draw()}
  else if(el.id==='probStage2'){s.batch.stage2=el.checked;s.batch.scope=el.checked?1:0;probScheduleCalc()}
  else if(el.id==='probRatioMode'){
    const prev=s.batch.ratio_mode?s.batch.b1*s.batch.b2_ratio:s.batch.b2;
    s.batch.ratio_mode=el.checked;
    if(finite(prev)&&s.batch.b1>0){if(s.batch.ratio_mode)s.batch.b2_ratio=prev/s.batch.b1;else s.batch.b2=Math.round(prev)}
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
