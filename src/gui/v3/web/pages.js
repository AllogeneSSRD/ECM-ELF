function metricSpecs(d,rail=false){
  return {
    load:[t('device.utilization'),'%','s1',1,100],
    memory_pct:[t('device.vram_used'),'%','s2',1,100],
    memory_busy:[t('device.memory_busy'),'%','s2',0,100],
    used_mib:[t('device.memory_used'),'MiB','s2',0,0],
    commit_pct:[t('device.committed'),'%','s2',1,100],
    commit_mib:[t('device.commit_charge'),'MiB','s2',0,0],
    cache_mib:[t('device.system_cache'),'MiB','s1',0,0],
    logical:[t('device.processor')+' '+(ui.logical||'').replace(/^0,/,''),'%','s2',0,100],
    power_w:[t('power'),'W','power',d.kind==='npu'?3:1,0],
    power_mw:[t('power'),'mW','power',1,0],
    temp_c:[t('device.temperature'),'°C','power',0,0],
    clock_mhz:[t('device.core_clock'),'MHz',rail?'clock':'s1',0,0],
    memory_clock_mhz:[t('device.memory_clock'),'MHz','s2',0,0]
  };
}
const metricLabel=d=>d.kind==='cpu'?'CPU':d.kind==='memory'?'RAM':d.kind==='gpu'?'GPU '+d.index:'NPU';
const shortName=d=>String(d.name||metricLabel(d)).replace(/^(NVIDIA GeForce |AMD |Intel\(R\) |NVIDIA )/,'').replace(/\s+\d+-Core Processor$/,'');
function sensorValue(row,key){
  if(key==='logical')return (row.logical_load||row.logical)?.[ui.logical];
  if(key==='power_mw')return finite(row.power_w)?1000*row.power_w:null;
  return row[key];
}
const gib=v=>finite(v)?fmt(v/1024)+' GiB':dash;
const withUnit=(v,unit,digits=0)=>finite(v)?fmt(v,digits)+' '+unit:dash;
const deviceIcon=d=>d.kind==='memory'?'memory':d.kind==='npu'?'grid':'gpu';
const activeSamples=d=>(ui.history.get(d.id)||[]).filter(s=>s.at>=ui.lastMetric-pref.window*1000);
// Choose one unit for the complete visible window, including labels and the cursor.
const powerField=d=>d.kind==='npu'&&!activeSamples(d).some(s=>s.power_w>=1)?'power_mw':'power_w';
// Keep a chart in its slot when an optional counter skips a reading. Its
// current value stays unknown and the trace breaks at the missing sample.
const hasMetric=(d,k)=>finite(sensorValue(d,k))||activeSamples(d).some(s=>finite(sensorValue(s,k)));
function devicePlot(d,fields,name,axis=false){
  const gpuPower=d.kind==='gpu'&&name==='power';
  const specs=metricSpecs(d,gpuPower),samples=activeSamples(d);
  const traces=fields.map(k=>{
    const [label,unit,color,p]=specs[k];
    const trace=series(label,samples.map(v=>sensorValue(v,k)),color,unit,p);
    // Keep native values for linked cursors. Watts and MHz share time only.
    if(gpuPower){
      const range=extent([trace],!pref.autoSensors);
      if(range&&!pref.autoSensors){
        const peak=Math.max(...trace.data.filter(finite));
        const step=k==='power_w'?10:500;
        range[1]=k==='power_w'&&finite(d.limit_w)&&d.limit_w>0&&peak<=d.limit_w?
          d.limit_w:Math.max(step,Math.ceil(peak/step)*step);
      }
      trace.range=range;
    }
    return trace;
  });
  const ceiling=specs[fields[0]][4];
  return linePlot(name+'-'+d.id+'-'+fields[0],traces,axis,
    {stamps:samples.map(s=>s.at),ceiling,caption:metricLabel(d)});
}
function meterTitle(d,fields,rail=false){
  const specs=metricSpecs(d,rail);
  return fields.map(k=>{
    const [label,unit,color,p]=specs[k];
    const short=d.kind==='gpu'&&(rail||fields.length===2)?
      ({load:'GPU',memory_pct:'VRAM',clock_mhz:t('device.clock_short')})[k]:'';
    const key=short?`<span class="full-name">${label}</span><span class="short-name">${short}</span>`:label;
    const reading=withUnit(sensorValue(d,k),unit,p);
    return `<span class="metric ink-${color}" title="${label}"><i></i>${key}<b>${reading===dash&&d.kind==='npu'?dash+' '+unit:reading}</b></span>`;
  }).join('');
}
function deviceTitle(d,full=false){
  let point=d.kind==='memory'?t('device.physical_memory'):shortName(d);
  if(d.kind==='npu'&&point==='NPU')point=t('device.neural_processor');
  const temp=finite(d.temp_c)?' '+fmt(d.temp_c,0)+'°C':'';
  return `<button class="sensor-title" data-action="device:${d.id}" title="${esc(d.name)}">
    <b>${metricLabel(d)}</b><strong>${esc(point)}</strong>
    ${ui.noSensors||d.missingSince!=null||d.age_ms>3500?`<em>${t('device.stale')}</em>`:`<span>${temp}</span>`}${icon(full&&ui.device===d.id?'fold':'open')}</button>`;
}
function sensorCard(d){
  const gpu=d.kind==='gpu', memory=d.kind==='memory';
  const power=powerField(d),secondary=[];
  if(hasMetric(d,'power_w'))secondary.push(power);
  if(gpu&&hasMetric(d,'clock_mhz'))secondary.push('clock_mhz');
  const fields=gpu?['load','memory_pct']:['load'];
  const note=memory||gpu?(finite(d.total_mib)?
    (finite(d.used_mib)?fmt(d.used_mib/1024):dash)+' / '+gib(d.total_mib):gib(d.used_mib)):
    d.kind==='cpu'?`${show(d.cores)} C　${show(d.threads)} T`:gib(d.used_mib);
  return `<section class="sensor${gpu?' rail-gpu':''}" data-key="sensor-${d.id}">${deviceTitle(d)}
    <div class="sensor-info">${meterTitle(d,fields,true)}${gpu?'':`<small>${note}</small>`}</div>
    ${devicePlot(d,fields,'rail')}
    ${secondary.length?`<div class="sensor-info">${meterTitle(d,secondary,true)}
      ${gpu?'':`<small>${finite(d.limit_w)?' / '+withUnit(d.limit_w,'W'):d.kind==='npu'?t('device.estimated'):''}</small>`}</div>
      ${devicePlot(d,secondary,'power')}`:''}
    ${gpu?`<div class="sensor-capacity"><span>${t('device.vram')} <b>${note}</b></span>
      ${finite(d.limit_w)?`<span title="${t('device.power_limit')}"><span class="full-name">${t('device.power_limit')}</span><span class="short-name">${t('device.limit_short')}</span> <b>${withUnit(d.limit_w,'W')}</b></span>`:''}</div>`:''}
    ${d.throttle?`<div class="constraint">${esc(d.throttle)}</div>`:''}
  </section>`;
}
function performanceRail(size){
  const open=t('device.expand_sensors'),close=t('device.hide_sensors');
  if(size==='mini')return `<div class="mini-rail">
    ${button('railSize',open,'left')}
    ${ui.devices.map(d=>`<button data-key="mini-${d.id}" data-action="device:${d.id}" title="${esc(d.name)}">
      <span>${metricLabel(d).replace('GPU ','G')}</span><b>${!ui.noSensors&&finite(d.load)?fmt(d.load,0)+'<small>%</small>':dash}</b>${progress(!ui.noSensors&&finite(d.load)?d.load/100:null)}</button>`).join('')}
    ${button('rail',close,'close')}</div>`;
  return resizeHandle('railWidth')+`<div class="subbar">
    <strong>${icon('monitor')}${t('device.performance')}</strong>
    <div class="spacer"></div>${refreshShortcut(true)}${button('zone:devices',t('device.open_performance'),'open')}
    ${button('railSize',t('device.collapse_sensors'),'right')}${button('rail',close,'close')}</div>
    ${focusInstrument()}
    <div class="rail-range" data-key="rail-range"><span class="${ui.noSensors?'warn':''}">${ui.noSensors?t('device.stale_label'):ui.lastMetric?timeOf(ui.lastMetric):dash}</span>${periodOptions()}</div>
    <div class="sensor-scroll" data-key="sensor-scroll">${ui.devices.map(sensorCard).join('')||noDevices()}</div>
    <div class="rail-note">${icon('clock')}${t('device.shared_axis_click_to_lock')}</div>`;
}
function noDevices(){
  return empty(ui.noSensors?t('device.no_telemetry_received'):t('device.awaiting_sensors'),
    ui.noSensors?button('refresh',t('device.retry'),'refresh',t('device.retry')):'');
}
function refreshShortcut(compact=false){
  const rate=pref.foreground+' s',back=pref.background?pref.background+' s':t('device.refresh_off');
  const hint=t('device.foreground')+' '+rate+' · '+t('device.background')+' '+back;
  return button('refreshPolicy',t('device.refresh_help')+' — '+hint,'clock',
    compact?`<span>${rate}</span>`:`<span>${t('device.refresh_short')} ${rate}</span>`,'refresh-policy');
}
function deviceToolbar(){
  const chartTools=()=>`<div class="spacer"></div>${refreshShortcut()}${scaleButton()}${periodOptions()}`;
  if(ui.clocks){
    const back=button('kit:devices',t('device.performance'),'back',t('device.performance'),'back-workers');
    if(!hasHostTools())return `${back}<strong>${t('device.gpu_clocks_label')}</strong>${chartTools()}`;
    return `${back}<div class="view-label">${icon('gpu')}<span>${t('device.gpu_clocks')}</span></div>
      <span class="workspace-note">NVIDIA · NVML</span><div class="spacer"></div>
      ${canUseTools()?button('kit:refresh',t('tools.refresh_devices'),'refresh',t('archive.refresh'),'',null,kit.busy):''}`;
  }
  const back=t('device.back_to_workers');
  const title=ui.noSensors?t('device.telemetry_unavailable'):
    !ui.lastMetric?t('device.awaiting_sensors'):t('device.device_telemetry');
  const status=`<div class="view-label${ui.noSensors?' warn':''}" title="${title}">${icon('monitor')}<span>${title}</span></div>`;
  const exit=ui.monitor?'':button('zone:workers',back,'back',`<span>${back}</span>`,'back-workers');
  const clocks=hasHostTools()||ui.devices.some(d=>d.kind==='gpu')?
    button('kit:gpu',t(hasHostTools()?'device.gpu_clocks':'device.gpu_clocks_label'),'gpu',t('device.gpu_clocks_label'),'clock-tool'):'';
  if(workbenchLayout()!=='original'){
    const stamp=ui.lastMetric?timeOf(ui.lastMetric):dash;
    return `${exit}${clocks}${status}<time class="sample-time">${stamp}</time>${chartTools()}`;
  }
  return `${exit}${clocks}${status}
    <div class="filters">${chip('device:all',t('device.all_devices'),ui.device==='all')}
    ${ui.devices.map(d=>chip('device:'+d.id,metricLabel(d),ui.device===d.id)).join('')}</div>
    ${chartTools()}`;
}
function formatDeviceInfo(d){
  const items=[];
  if(d.kind==='cpu'){
    items.push([t('device.cores'),show(d.cores)],
      [t('device.threads'),show(d.threads)],[t('device.nominal_clock'),withUnit(d.nominal_mhz,'MHz')]);
    for(const n of [1,2,3]){
      const kib=d['l'+n+'_kib'];
      if(finite(kib))items.push(['L'+n,kib>=1024?withUnit(kib/1024,'MiB',1):withUnit(kib,'KiB')]);
    }
  }
  if(d.kind==='memory')items.push([t('device.total'),gib(d.total_mib)],
    [t('device.used'),gib(d.used_mib)],[t('device.available'),gib(d.available_mib)]);
  if(d.kind==='gpu')items.push([t('device.cores_label'),integer(d.cores)],
    [t('device.vram'),gib(d.used_mib)+' / '+gib(d.total_mib)],[t('device.power_limit'),withUnit(d.limit_w,'W')]);
  if(d.kind==='npu'){
    const field=powerField(d),[,unit,,digits]=metricSpecs(d)[field];
    items.push([t('device.columns'),show(d.columns)],[t('device.resident'),gib(d.used_mib)],
      [t('device.est_power'),withUnit(sensorValue(d,field),unit,digits)]);
  }
  return items.map(([name,value])=>pair(name,value)).join('');
}
function cores(d,full){
  const samples=activeSamples(d);
  const latest=d.logical_load||samples.findLast(s=>s.logical)?.logical||{};
  const entries=Object.entries(latest).filter(([k,v])=>/^\d{1,5}(,\d{1,5})?$/.test(k)&&finite(v))
    .sort(([a],[b])=>sorter.compare(a,b));
  if(!entries.length)return '';
  const x=i=>1-(ui.lastMetric-samples[i].at)/(pref.window*1000);
  return `<section class="cpu-map"><div class="core-title">${t('device.logical_processors')} <b> / ${entries.length}</b>
     <small>${t('device.select_a_processor_to_compare')}</small></div><div class="cores">
   ${entries.map(([name])=>{
     const value=d.logical_load?.[name];
     const path=lines(samples.map(v=>v.logical?.[name]),110,27,0,100,x).path;
     return `<button data-key="core-${name}" data-action="logical:${name}" title="CPU ${name}　${withUnit(value,'%',0)}"
         aria-pressed="${name===ui.logical}"><small>${name.replace(/^0,/,'')}</small><span>${withUnit(value,'%',0)}</span>
       <svg viewBox="0 0 110 27" class="spark" preserveAspectRatio="none" aria-hidden="true"><path d="${path}"/></svg>
       ${full?'':progress(finite(value)?value/100:null)}</button>`;
   }).join('')}</div></section>`;
}
function memoryInfo(d){
  const items=[
    [t('device.committed_label'),gib(d.commit_mib)+' / '+gib(d.commit_limit_mib),d.commit_mib],
    [t('device.peak_commit'),gib(d.commit_peak_mib),d.commit_peak_mib],
    [t('device.system_cache'),gib(d.cache_mib),d.cache_mib],
    [t('device.kernel'),gib(d.kernel_mib),d.kernel_mib]
  ].filter(v=>finite(v[2]));
  return items.length?`<div class="ram-strip">${items.map(([key,value])=>pair(key,value)).join('')}</div>`:'';
}
function metricBlock(d,fields){
  const field=fields[0], values=activeSamples(d).map(s=>sensorValue(s,field)).filter(finite);
  const precision=metricSpecs(d)[field][3];
  const stat=values.length?`<small><span>${t('chart.min')} ${fmt(Math.min(...values),precision)}</span><span>${t('chart.avg')} ${fmt(values.reduce((sum,v)=>sum+v,0)/values.length,precision)}</span><span>${t('chart.max')} ${fmt(Math.max(...values),precision)}</span></small>`:'';
  return `<section class="metric-block"><div class="sensor-info">${meterTitle(d,fields)}</div>
    ${devicePlot(d,fields,'device',true)}${stat}</section>`;
}
function gpuReadings(d){
  const specs=metricSpecs(d);
  return `<div class="gpu-readings">${['clock_mhz','memory_clock_mhz'].map(k=>
    `<span>${specs[k][0]} <b>${withUnit(d[k],'MHz')}</b></span>`).join('')}</div>`;
}
function devicePanel(d,full){
  const fields=[['load']];
  if(d.kind==='gpu'){
    if(hasMetric(d,'memory_pct')){
      if(full)fields.push(['memory_pct']);
      else fields[0].push('memory_pct');
    }
    for(const k of ['power_w','temp_c','clock_mhz','memory_clock_mhz','memory_busy']){
      if((full||k==='power_w')&&hasMetric(d,k))fields.push([k]);
    }
  }else if(d.kind==='memory'){
    if(hasMetric(d,'commit_pct'))fields[0].push('commit_pct');
    if(full){
      fields.push(['used_mib']);
      if(hasMetric(d,'commit_mib'))fields.push(['commit_mib']);
      if(hasMetric(d,'cache_mib'))fields.push(['cache_mib']);
    }
  }else if(d.kind==='cpu'&&ui.logical&&hasMetric(d,'logical'))fields[0].push('logical');
  else if(d.kind==='npu'){
    if(hasMetric(d,'power_w'))fields.push([powerField(d)]);
    if(full&&hasMetric(d,'used_mib'))fields.push(['used_mib']);
  }
  return `<article class="device-panel ${d.kind}" data-key="panel-${d.id}">
    ${deviceTitle(d,true)}
    <div class="device-head">${deviceSymbol(d.kind)}<div class="capacity">${formatDeviceInfo(d)}</div>
      ${hasHostTools()&&d.kind==='gpu'?button('kit:gpu:'+d.index,t('device.gpu_clocks')+' · '+metricLabel(d),'gear','','device-clock'):''}</div>
    ${d.kind==='gpu'&&!full?gpuReadings(d):''}
    ${d.throttle?`<div class="constraint">${t('device.clock_limits')}　${esc(d.throttle)}</div>`:''}
    <div class="measurements"><div class="metrics">${fields.map(keys=>metricBlock(d,keys)).join('')}</div>
    ${d.kind==='cpu'?cores(d,full):d.kind==='memory'?memoryInfo(d):''}</div>
  </article>`;
}
function devicesPage(){
  if(ui.clocks){
    if(hasHostTools())return clockPage();
    const cards=ui.devices.filter(d=>d.kind==='gpu').map(d=>
      `<article class="device-panel gpu" data-key="frequency-${d.id}">${deviceTitle(d,true)}
        <div class="metrics">${metricBlock(d,['clock_mhz'])}${metricBlock(d,['memory_clock_mhz'])}</div></article>`);
    return `<div class="device-grid frequency-grid">${cards.join('')||noDevices()}</div>`;
  }
  const device=deviceBy(ui.device);
  return `<div class="device-grid ${device?'solo':'group-'+ui.devices.length}">
    ${(device?[device]:ui.devices).map(d=>devicePanel(d,!!device)).join('')||noDevices()}</div>`;
}
