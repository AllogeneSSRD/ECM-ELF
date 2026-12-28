// A workflow returns sanitized primenet.log headers over the authorized tools
// bridge. Imported files stay in this client; never forward or render raw text.
const pnLogKinds={
  uc:'primenet.computer_label',po:'primenet.prefs',ga:'pnlog.fetch',ap:'pnlog.progress',ar:'pnlog.report',
  proof:'pnlog.proof',background:'primenet.auto',communicate:'primenet.communicate',sync:'primenet.sync',
  recover:'primenet.reconcile',register:'pnlog.register',fetch:'pnlog.fetch',progress:'pnlog.progress',
  adopt_prp:'pnlog.adopt',assignments:'pnlog.assignments',proofs:'primenet.proofs',retry_prp:'pnlog.retry_prp',
  history:'primenet.history',assign:'pnlog.assign',unassign:'pnlog.unassign',bench:'pnlog.bench',
  network:'pnlog.net',system:'pnlog.system'
};
const pnLogLevels={all:'all',ERROR:'pnlog.error',WARN:'kit.warning',OK:'pnlog.success',INFO:'pnlog.info'};
const pnLogFileLimit=4*1024*1024,pnLogPageSize=80;
function pnLogRecord(line){
  const head=line.split(' | ',1)[0];
  const m=head.match(/^\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\] (simulation|https) (OK|WARN|ERROR) ([a-z_]+)((?: [a-z]+=\d+){0,5})$/);
  if(!m||!Object.hasOwn(pnLogKinds,m[4]))return;
  const stamp=new Date(m[1]);
  if(!Number.isFinite(stamp.getTime())||stamp.toISOString().replace('.000Z','Z')!==m[1])return;
  const row={stamp:m[1],source:m[2],level:m[3],kind:m[4]};
  for(const entry of m[5].matchAll(/ ([a-z]+)=(\d+)/g)){
    const [,key,value]=entry;
    if(!['worker','exponent','code','contacted','requests'].includes(key)||Object.hasOwn(row,key)||
      value.length>10||+value>4294967295||key==='contacted'&&+value>1||key==='worker'&&+value===0)return;
    row[key]=String(+value);
  }
  return row;
}

// Prime95 writes a group timestamp and version, then a sequence of messages.
// Request text is informational. Only an explicit acknowledgement counts as OK.
const pnLogPrime95=[
  [/^Updating computer information/i,'uc'],[/^Exchanging program options/i,'po'],
  [/^Getting assignment/i,'ga'],[/^Got assignment/i,'ga','OK'],
  [/^Registering assignment/i,'assign'],[/^Assignment registered as/i,'assign','OK'],
  [/^Sending (?:interim residue|expected completion date)/i,'ap'],[/^Unreserving /i,'unassign'],
  [/^Sending result to server/i,'ar'],[/^Sending benchmark/i,'bench'],
  [/^PrimeNet success code/i,'network','OK'],
  [/^(?:PrimeNet error|CURL library error|PnError(?:Result|Detail) .*missing)/i,'network','ERROR'],
  [/^(?:ERROR:|Error (?:opening|writing)|Corrupt spool file|Memory allocation error)/i,'system','ERROR'],
  [/^Deleting unprocessed message/i,'system','WARN']
];
function pnLogParse(text){
  const rows=[];
  let skipped=0,stamp='',version='';
  for(const [raw] of text.matchAll(/[^\r\n]+/g)){
    const line=raw.trim();
    if(!line||line==='Prior log file entries removed.')continue;
    if(line.length>8192){skipped++;continue}
    if(line.startsWith('[')){
      const group=line.match(/^\[([\w ,:./+\-]{0,64}) - ver ([\d.]{1,16}(?:b\d+)?)\]$/i);
      if(group){
        stamp=/^(?:(?:[A-Za-z]{3} )?[A-Za-z]{3} +\d{1,2} |\d{4}-\d\d-\d\d )?\d\d:\d\d(?::\d\d)?(?: \d{4})?$/.test(group[1])?group[1]:'';
        version=group[2];
        continue;
      }
      const row=pnLogRecord(line);
      if(row)rows.push(row);
      else skipped++;
      continue;
    }
    if(line.length<6){skipped++;continue}
    const event=pnLogPrime95.find(([pattern])=>pattern.test(line));
    if(!event){skipped++;continue}
    const row={stamp,version,source:'Prime95',kind:event[1],level:event[2]||'INFO'};
    const exponent=line.match(/\bM(\d{1,10})\b|\b2\^(\d{1,10})-1\b/i);
    if(exponent)row.exponent=exponent[1]||exponent[2];
    const code=line.match(/^PrimeNet error (\d{1,10})\b/i);
    if(code)row.code=code[1];
    rows.push(row);
  }
  const counts={all:rows.length,OK:0,WARN:0,ERROR:0,INFO:0};
  for(const row of rows)counts[row.level]++;
  return {rows:rows.reverse(),counts,skipped};
}

function pnLogState(){
  return pnState.log??={...pnLogParse(''),file:'',busy:false,error:false,query:'',filter:'all',page:0,readAt:0};
}
async function pnLogRefresh(){
  if(ui.zone!=='primenet'||pnState.subtab!=='log'||!pnWorkflowView())return;
  const log=pnLogState();
  if(log.file||log.busy)return;
  log.busy=true;
  try{
    const result=await toolCall('primenet/log');
    if(log!==pnState.log||!pnWorkflowView())return;
    const text=result.text||'';
    if(log.text!==text){
      Object.assign(log,pnLogParse(text),{text});
      log.matches=null;
    }
    log.truncated=!!result.truncated;
    log.ignored=result.skipped||0;
    log.readAt=Date.now();log.error=false;
  }catch{log.error=true}
  finally{
    log.busy=false;
    if(log===pnState.log&&ui.zone==='primenet'&&pnState.subtab==='log')draw();
  }
}
async function pnLogImport(file){
  if(!file)return;
  const owner=pnState,log=owner.log={...pnLogParse(''),file:file.name,busy:true,error:false,query:'',filter:'all',page:0};
  draw();
  try{
    const start=Math.max(0,file.size-pnLogFileLimit-1);
    let text=await file.slice(start).text();
    if(log!==pnState.log)return;
    if(text.includes('\x00'))throw Error();
    if(start){
      const lf=text.indexOf('\n');
      text=lf<0?'':text.slice(lf+1);
    }
    Object.assign(log,pnLogParse(text),{truncated:!!start,matches:null});
  }catch{log.error=true}
  finally{log.busy=false;if(log===pnState.log&&ui.zone==='primenet'&&pnState.subtab==='log')draw()}
}

function pnLogDetails(row){
  const details=[];
  if(row.code!=null)details.push(t('pnlog.code')+' '+row.code);
  if(row.source!=='Prime95'){
    if(row.kind==='ga'&&row.code==='40'&&row.level==='WARN')details.push(t('pnlog.no_work'));
    if(row.kind==='proof'&&row.level==='WARN')details.push(t('pnlog.retry'));
    if(row.level==='ERROR'&&['uc','po','ga','ap','ar','proof'].includes(row.kind))
      details.push(row.code!=null?t('pnlog.rejected'):t('pnlog.no_ack'));
    if(row.contacted==='0')details.push(t('pnlog.local'));
    if(row.requests!=null)details.push(t('pnlog.requests')+' '+integer(row.requests));
  }
  return details.join(' · ')||dash;
}
function pnLogMatches(log){
  if(log.matches&&log.language===activeLanguage)return log.matches;
  const query=log.query.trim().toLowerCase();
  log.language=activeLanguage;
  log.matches=log.rows.filter(row=>{
    if(log.filter!=='all'&&log.filter!==row.level)return false;
    if(!query)return true;
    return [row.stamp,row.source,row.kind,row.level,row.code,row.worker?'W'+pad(row.worker):'',
      row.exponent?'M'+row.exponent:'',t(pnLogKinds[row.kind]),t(pnLogLevels[row.level]),pnLogDetails(row)]
      .join(' ').toLowerCase().includes(query);
  });
  return log.matches;
}
function pnLogRow(row){
  const isPrime=row.source==='Prime95';
  const stamp=isPrime?row.stamp||dash:row.stamp.replace('T',' ').replace('Z',' UTC');
  const src=isPrime?'Prime95'+(row.version?' '+row.version:''):row.source==='https'?'HTTPS':t('pnlog.sim');
  const details=pnLogDetails(row);
  return '<div class="pn-log-row" role="row" data-level="'+row.level+'">'+
    '<time role="cell">'+esc(stamp)+'</time><span role="cell"><b>'+t(pnLogLevels[row.level])+'</b></span>'+
    '<div role="cell">'+t(pnLogKinds[row.kind])+(isPrime?'':' <small>'+esc(row.kind)+'</small>')+'</div>'+
    '<span role="cell">'+(row.worker?'W'+pad(row.worker):'')+'</span>'+
    '<strong role="cell">'+(row.exponent?'M'+row.exponent:'')+'</strong>'+
    '<span role="cell">'+(details===dash?'':details)+'</span><small role="cell">'+src+'</small></div>';
}
function pnLogPage(){
  const live=pnWorkflowView();
  if(!live&&pnState.log&&!pnState.log.file)pnState.log=null;
  const log=pnLogState();
  if(live&&!log.file&&!log.readAt&&!log.busy&&!log.error)queueMicrotask(pnLogRefresh);
  const matches=pnLogMatches(log),pages=Math.max(1,Math.ceil(matches.length/pnLogPageSize));
  log.page=Math.max(0,Math.min(pages-1,log.page));
  const offset=log.page*pnLogPageSize;
  const skipped=log.skipped+(log.ignored||0);
  const hint=log.busy?t('task.loading'):log.rows.length?t('task.no_matching_lines'):
    log.file?t('pnlog.empty_file'):live?t('pnlog.noentries'):t('pnlog.offline');
  const columns=[t('time'),t('status'),t('task.events'),t('common.worker'),t('pn.target'),t('pnlog.details'),t('source')];
  return `<div class="pn-log" data-key="pn-log">
    <div class="pn-log-bar">
      <strong title="${esc(log.file||'primenet.log')}">${esc(log.file||'primenet.log')}</strong>
      <small>${log.file?t('pnlog.readonly'):log.readAt?t('tools.read_at')+' '+timeOf(log.readAt):''}</small>
      <div class="pn-log-actions">
      ${log.file?button('pn:log:reset',live?t('pnlog.return'):t('tools.clear_view'),'back',live?t('pnlog.return'):t('tools.clear_view')):''}
      ${button('pn:log:open',t('pnlog.open'),'open',t('pnlog.open'))}
      <input type="file" hidden id="pnLogFile" accept=".log,.txt,.1">
      </div>
    </div>
    <div class="pn-log-filter">
      ${Object.keys(pnLogLevels).filter(k=>k!=='INFO'||log.counts.INFO||log.filter==='INFO')
        .map(k=>button('pn:log:'+k,t(pnLogLevels[k]),'',t(pnLogLevels[k])+' <b>'+integer(log.counts[k])+'</b>','',k===log.filter)).join('')}
      <div class="spacer"></div>${search('pnLogSearch',log.query,t('pnlog.search'))}
    </div>
    ${log.error?'<p class="tool-warn" role="alert">'+t('pnlog.read_error')+'</p>':''}
    <div class="pn-log-data" role="table" aria-label="primenet.log" data-key="pn-log-data">
      ${matches.length?`<div class="pn-log-head" role="row">${columns.map(c=>'<span role="columnheader">'+c+'</span>').join('')}</div>
        ${matches.slice(offset,offset+pnLogPageSize).map(pnLogRow).join('')}`:
        log.error?'':'<p class="tool-hint">'+hint+'</p>'}
    </div>
    <div class="pn-log-foot">
      <span>${t('archive.matches_label')} <b>${integer(matches.length)}</b></span>
      ${log.truncated?'<span>'+t('pnlog.truncated')+' '+(log.file?'4 MiB':'256 KiB')+'</span>':''}
      ${skipped?'<span>'+t('pnlog.skipped')+' '+integer(skipped)+'</span>':''}
      <div class="spacer"></div>
      ${pages>1?`${button('pn:log:prev',t('archive.previous_page'),'back','','',null,!log.page)}
      <b>${log.page+1} / ${pages}</b>${button('pn:log:next',t('archive.next_page'),'next','','',null,log.page===pages-1)}`:''}
    </div>
    <p class="tool-hint">${t('pnlog.hidden')}${log.file?' '+t('pnlog.stamp'):''}</p>
  </div>`;
}
function pnLogAction(key){
  const log=pnLogState();
  if(key==='open'){id('pnLogFile').click();return}
  if(key==='reset')pnState.log=null;
  else if(key==='prev'||key==='next')log.page+=key==='next'?1:-1;
  else if(Object.hasOwn(pnLogLevels,key)){log.filter=key;log.page=0;log.matches=null}
  draw();
  const grid=document.querySelector('.pn-log-data');
  if(grid)grid.scrollTop=0;
}
document.addEventListener('change',e=>{
  if(e.target.id!=='pnLogFile')return;
  const file=e.target.files[0];
  e.target.value='';
  pnLogImport(file);
});
document.addEventListener('input',e=>{
  if(e.target.id!=='pnLogSearch')return;
  const log=pnLogState();
  log.query=e.target.value;pnLogAction(log.filter);
});
