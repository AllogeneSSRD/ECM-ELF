// Gaps are pen-up segments. Never interpolate through missing sensor values.
const charts=new Map();
let cursor=null, pointerFrame=0;
function lines(values,width,height,min,max,xAt){
  let path='',fill='',x0=null,last=0;
  function end(){
    if(x0===null)return;
    if(last===x0)path+='h.5';
    fill+='L'+last+','+height+'H'+x0+'Z';
    x0=null;
  }
  for(let i=0;i<values.length;i++){
    const n=values[i];
    if(!finite(n)){end();continue}
    const x=Math.round(width*xAt(i)*10)/10;
    const y=Math.round((height-3-(height-6)*clamp((n-min)/(max-min),0,1))*10)/10;
    const point=x+','+y;
    if(x0===null){x0=x;path+='M'+point;fill+='M'+point}
    else{path+='L'+point;fill+='L'+point}
    last=x;
  }
  end();
  return {path,fill};
}
function extent(lines,zero=false,ceiling=0){
  const values=lines.flatMap(s=>s.data).filter(finite);
  if(!values.length)return null;
  const low=Math.min(...values), high=Math.max(...values);
  const room=(high-low)*.12||Math.abs(high)*.06||1;
  return [zero?0:Math.max(0,low-room),ceiling||high+room];
}
function spark(w){
  const values=w.history.slice(-45);
  const bounds=extent([{data:values}]);
  if(!bounds)return '<span class="no-line">—</span>';
  const {path}=lines(values,96,22,...bounds,i=>values.length===1?.5:i/(values.length-1));
  return `<svg class="spark" viewBox="0 0 96 22" preserveAspectRatio="none" aria-hidden="true"><path d="${path}"/></svg>`;
}
const series=(label,data,color,unit='',precision=1)=>({label,data,color,unit,precision});
const scaleButton=()=>button('autoscale',t('chart.scale_vertical_axis_to_data'),'axis',t('chart.auto_y'),'axis',
  ui.zone==='devices'?pref.autoSensors:pref.autoscale);
const sampleOptions=()=>group('samples',choices.samples.map(v=>[v,String(v)]),pref.samples);
const periodOptions=()=>group('window',choices.window.map(v=>[v,v+'s']),pref.window);
function linePlot(key,series,axis,{stamps=null,ceiling=0,caption=''}={}){
  const timed=stamps!==null;
  const automatic=timed?pref.autoSensors:pref.autoscale;
  const bounds=extent(series,!automatic,automatic?0:ceiling);
  const length=series[0].data.length;
  if(!bounds||!length)return `<div class="plot-empty">${t('chart.awaiting_samples')}</div>`;
  const [min,upper]=bounds;
  const max=automatic&&ceiling&&min<ceiling?Math.min(ceiling,upper):upper;
  const xAt=i=>timed?Math.max(0,1-(stamps.at(-1)-stamps[i])/(pref.window*1000)):
    length===1?.5:i/(length-1);
  const xs=list(length,xAt);
  charts.set(key,{series,xs,stamps,caption,key});
  const values=series.map((s,i)=>{
    const [low,high]=s.range||[min,max];
    const {path,fill}=lines(s.data,400,110,low,high,xAt);
    return `<g class="ink-${s.color}">${i===0?`<path class="shade" d="${fill}"/>`:''}<path class="trace" d="${path}"/></g>`;
  }).join('');
  const precision=series[0].precision;
  const places=Math.max(0,Math.ceil(-Math.log10((max-min)/2)));
  const tick=n=>Math.abs(n)>=10000?fmt(n/1000,clamp(places+1,1,3))+'k':
    fmt(n,clamp(Math.max(places,Math.min(precision,Math.abs(n)>=1000?0:Math.abs(n)>=100?1:2)),0,5));
  const labels=timed?['−'+pref.window+'s','−'+pref.window/2+'s',t('chart.now')]:
    ['#1',length>3?'#'+Math.round(length/2):'',length>1?'#'+length:''];
  return `<div class="plot ${axis?'axes':''}" data-chart="${key}" title="">
     ${axis?`<div class="y-labels"><span>${tick(max)}</span><span>${tick((min+max)/2)}</span><span>${tick(min)}</span></div>`:''}
     <div class="graph"><svg viewBox="0 0 400 110" preserveAspectRatio="none" role="img" aria-label="${esc(caption)}">${values}</svg><i class="cross"></i></div>
     ${axis?`<div class="x-labels"><span>${labels[0]}</span><span>${labels[1]}</span><span>${labels[2]}</span></div>`:''}
  </div>`;
}
function workerPlot(w,name,axis=true){
  const iter=w.rate_unit==='iter/s';
  return linePlot(name+'-'+w.id,[series(iter?t('chart.iterations'):w.details.pm1_stage2?t('worker.pm1_section'):t('worker.curve_time'),
    w.history.slice(-pref.samples),'s'+stage(w),w.rate_unit,iter?0:2)],axis,{caption:workerNo(w)+' / '+w.rate_unit});
}
function stats(w){
  const values=w.history.slice(-pref.samples).filter(finite);
  if(!values.length)return [];
  const sum=values.reduce((n,v)=>n+v,0);
  const digits=w.rate_unit==='iter/s'?0:2;
  return [fmt(values.at(-1),digits),fmt(Math.min(...values),digits),fmt(sum/values.length,digits),fmt(Math.max(...values),digits),values.length];
}
// Only the selected worker's visible window contributes to the distribution.
// The slower tail is on the left for iteration rates and on the right for times.
function distribution(w){
  const values=w.history.slice(-pref.samples).filter(finite);
  const count=values.length;
  if(count<2)return '';
  const last=values.at(-1);
  values.sort((a,b)=>a-b);
  const lo=values[0],hi=values.at(-1);
  const rate=w.rate_unit==='iter/s';
  const median=(values[(count-1)>>1]+values[count>>1])/2;
  const percentile=rate?5:95;
  const tail=values[Math.ceil(count*percentile/100)-1];
  const digits=rate?0:2;
  const bins=hi===lo?1:Math.min(20,Math.ceil(Math.sqrt(count)*1.5));
  const step=(hi-lo)/bins;
  const position=value=>step?clamp(Math.floor((value-lo)/step),0,bins-1):0;
  const totals=Array(bins).fill(0);
  for(const value of values)totals[position(value)]++;
  const peak=Math.max(...totals);
  const caption=t('chart.distribution');
  const key=t('chart.latest_sample');
  const bucket=totals.map((n,i)=>{
    const start=fmt(lo+step*i,digits),end=fmt(lo+step*(i+1),digits);
    const title=(step?start+' – '+end:start)+' '+w.rate_unit+'　 /　 '+n+t('chart.samples')+'　'+pc(n/count);
    const height=clamp(100*n/peak,0,100);
    return `<span class="bin${i===position(last)?' latest':''}" data-count="${n}" title="${esc(title)}">
      <svg width="100%" height="100%" preserveAspectRatio="none" viewBox="0 0 20 100" aria-hidden="true">
      <rect width="20" y="${100-height}" height="${height}"/></svg></span>`;
  }).join('');
  return `<div class="spread">
    <div class="chart-note"><strong>${caption}　/　${w.rate_unit}　·　n = ${count}</strong><small>${key}</small></div>
    <div class="bins" role="img" aria-label="${caption}　${count}">${bucket}</div>
    <div class="chart-stats"><span>${fmt(lo,digits)}</span>
      <span>${t('chart.median')}　<b>${fmt(median,digits)}</b></span>
      <span>P${pad(percentile)}　<b>${fmt(tail,digits)}</b></span><span>${fmt(hi,digits)}</span>
    </div></div>`;
}
function clearCursor(){
  document.querySelectorAll('.graph.tracking').forEach(el=>el.classList.remove('tracking'));
  cursor=null;setVisible('readout',false);
}
function trackCursor(plot,event,locked=false){
  const info=charts.get(plot.dataset.chart);
  if(!info)return;
  const box=plot.querySelector('.graph').getBoundingClientRect();
  if(box.width<1)return;
  const ratio=clamp((event.clientX-box.left)/box.width,0,1);
  cursor={key:info.key,ratio,x:event.clientX,y:event.clientY,locked};
  refreshCursor();
}
function refreshCursor(){
  if(!cursor)return;
  const info=charts.get(cursor.key);
  const target=document.querySelector('[data-chart="'+cursor.key+'"]');
  if(!info||!target||!target.offsetWidth){clearCursor();return}
  const {xs,stamps,series,caption}=info;
  let index=xs.reduce((best,x,i)=>Math.abs(x-cursor.ratio)<Math.abs(xs[best]-cursor.ratio)?i:best,0);
  if(cursor.saved){
    // A lock belongs to the captured sample, not its old pixel position. For
    // sample-only charts find the overlap between consecutive sliding windows.
    const saved=cursor.saved;
    if(stamps)index=stamps.indexOf(saved.at);
    else{
      const next=series[0].data,prev=saved.values;
      let overlap=Math.min(prev.length,next.length);
      while(overlap&&prev.slice(-overlap).some((v,i)=>v!==next[i]))overlap--;
      index=saved.index-(prev.length-overlap);
      saved.values=next;saved.index=index;
    }
  }
  if(!cursor.saved){
    const label=stamps?timeOf(stamps[index]):info.xValues?fmt(info.xValues[index],2):'#'+(index+1);
    const body=series.map(s=>`<div class="ink-${s.color}"><span>${esc(s.label)}${s.range?` <small>${fmt(s.range[0],s.precision)}–${fmt(s.range[1],s.precision)}</small>`:''}</span>
      <b>${fmt(s.data[index],s.precision)} ${esc(s.unit)}</b></div>`).join('');
    put('readout',`<strong>${esc(caption)}　 /　 ${label}${cursor.locked?'　◆':''}</strong>${body}`);
    if(cursor.locked)cursor.saved={index,at:stamps?.[index],values:series[0].data};
  }
  const tip=id('readout');setVisible(tip,true);
  tip.style.left=Math.max(5,Math.min(innerWidth-tip.offsetWidth-6,cursor.x+13))+'px';
  tip.style.top=Math.max(5,cursor.y+tip.offsetHeight+24<innerHeight?cursor.y+15:cursor.y-tip.offsetHeight-12)+'px';
  document.querySelectorAll('[data-chart]').forEach(node=>{
    const other=charts.get(node.dataset.chart);
    const graph=node.querySelector('.graph');
    const sync=index>=0&&other&&(other===info||stamps&&other.stamps||!stamps&&!other.stamps&&ui.zone==='workers'&&ui.view==='matrix');
    graph.classList.toggle('tracking',!!sync);
    if(sync){
      const relative=stamps?xs[index]:other.xs[other.xs.length-(xs.length-index)];
      if(finite(relative))graph.style.setProperty('--at',relative*100+'%');
      else graph.classList.remove('tracking');
    }
  });
}
document.addEventListener('pointermove',event=>{
  if(cursor?.locked||event.pointerType==='touch'||!event.target.closest)return;
  const plot=event.target.closest('[data-chart]');
  cancelAnimationFrame(pointerFrame);
  if(plot)pointerFrame=requestAnimationFrame(()=>{if(!cursor?.locked)trackCursor(plot,event)});
  else if(cursor)clearCursor();
});
document.addEventListener('pointerout',e=>{if(!e.relatedTarget&&!cursor?.locked)clearCursor()});
document.addEventListener('scroll',()=>{if(cursor)clearCursor()},true);
