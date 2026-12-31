// A small report stays sortable in memory. Larger files retain a sparse byte
// index, not their contents. A record can span blocks (including quoted CSV).
const reportChunk=512*1024, kitPageSize=60;
const reportLevels={INFO:'pnlog.info',WARN:'kit.warning',ERROR:'pnlog.error',OK:'pnlog.success',HIT:'notice.factor_found',RAW:'tools.report_raw'};
const reportLevelName=key=>t(reportLevels[key]);
const reportStamp=/^(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d)/;
const reportWorker=value=>{
  const m=/^(?:Worker\s*#?|W)?\s*(\d{1,4})$/i.exec(value??'');
  return m&&+m[1]?'W'+pad(+m[1]):'—';
};
function reportTask(text){
  if(/\b(?:pm1_stage2_\w+|P-1 Stage2)\b/i.test(text))return 'P-1 S2';
  if(/\b(?:P-?1|Pminus1|Pfactor|PM1)\b/i.test(text))return 'P-1';
  if(/\bPRP(?:DC|-3|-CF)?\b/i.test(text))return 'PRP';
  if(/\b(?:ECM)?Stage[- ]?2(?:PART)?\b/i.test(text))return 'ECM S2';
  if(/\b(?:ECM2|(?:ECM)?Stage[- ]?1)\b/i.test(text))return 'ECM S1';
  return /\bECM\b/i.test(text)?'ECM':'—';
}
function logEvent(line,raw,context){
  const header=/^\s*(?:\[Worker\s*#?\s*(\d+)\]\s*)?\[(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d)\]\s*/i.exec(raw);
  if(!header)return [line,'—','—','—','RAW','—',raw,raw];
  const worker=reportWorker(header[1]),msg=raw.slice(header[0].length);
  const start=/^START\s*:/i.test(msg);
  if(start||/^ECM-ELF\b|^=+\s*ECM queue/i.test(msg))context.delete(worker);
  const prior=context.get(worker);
  let task=reportTask(msg);
  if(task==='—'||task==='ECM'&&prior?.task.startsWith('ECM'))task=prior?.task||task;
  const assignment=/\b(?:ECM(?:2|STAGE[12](?:PART)?)?|PRP(?:DC)?|Pminus1|Pfactor)\s*=\s*(?:[^,]*,)?1,2,(\d+),-1(?:,|$)/i.exec(msg);
  const exponent=assignment?.[1]||/\bM(\d+)\b/i.exec(msg)?.[1];
  const target=exponent?'M'+exponent:prior?.target||'—';
  if(worker!=='—'&&+worker.slice(1)<=64&&(start||/^ECM-ELF\b/i.test(msg)))context.set(worker,{task,target});
  if(/^(?:STOP|DONE|END)\s*:|^=+\s*queue done/i.test(msg))context.delete(worker);
  const level=/^pm1_stage2_complete:.*\bresult=factor=\d+/i.test(msg)?'HIT':
    /^pm1_stage2_complete:/i.test(msg)?'OK':
    /^P-1 Stage2 .*worktodo retained/i.test(msg)?'ERROR':
    /^pm1_stage2_stopped:/i.test(msg)?'WARN':
    /^\[?WARN(?:ING)?\b/i.test(msg)?'WARN':
    /\b(?:ERROR|FATAL|FAILED|FAILURE|EXCEPTION|ABORTED)\b/i.test(msg)?'ERROR':
    /\bWARN(?:ING)?\b/i.test(msg)?'WARN':
    /(?:\bFACTOR FOUND|\bFOUND FACTOR|^FACTOR:|\bfound in Step 1)/i.test(msg)&&!/\bno factor/i.test(msg)?'HIT':
    /^(?:DONE|SUCCESS)\b|^=+\s*queue done/i.test(msg)?'OK':'INFO';
  return [line,header[2].replace('T',' '),worker,task,level,target,msg,raw];
}
function resultEvent(line,raw){
  let obj;
  try{
    obj=JSON.parse(raw,(_,v,ctx)=>typeof v==='number'&&!Number.isSafeInteger(v)&&ctx?.source?ctx.source:v);
  }catch{}
  const scalar=v=>typeof v==='string'||typeof v==='number'?String(v):'';
  if(!obj||typeof obj!=='object'||Array.isArray(obj)||!(obj.worktype||obj['stage1-engine']||obj['stage2-engine']))
    return [line,'—','—','—','RAW','—',raw,raw];
  const s1=obj['stage1-engine'],s2=obj['stage2-engine'],engine=s2||s1;
  const stamp=reportStamp.exec(scalar(obj.timestamp));
  const worker=reportWorker(scalar(obj.worker)||scalar(obj.worker_id)||scalar(engine?.worker));
  const status=scalar(obj.status).toUpperCase();
  const stage=s2?2:s1?1:Number(scalar(obj.stage));
  const kind=reportTask(scalar(obj.worktype));
  const task=kind==='P-1'?(stage===2||obj['stage2-fft-length']||obj['poly2-size']?'P-1 S2':kind):
    (kind==='ECM'||engine)&&(stage===1||stage===2)?'ECM S'+stage:kind;
  const power=scalar(obj.exponent);
  const target=power?'M'+power:scalar(obj.N)||(obj.k!=null&&obj.b!=null&&obj.n!=null&&obj.c!=null?
    scalar(obj.k)+'×'+scalar(obj.b)+'^'+scalar(obj.n)+(Number(scalar(obj.c))>=0?'+':'')+scalar(obj.c):'—');
  const level=status==='F'?'HIT':['NF','P','C'].includes(status)?'OK':/^(ERROR|FAIL|FAILED)$/.test(status)?'ERROR':'INFO';
  const fields=[status||'—'];
  for(const [label,value] of [['B1',obj.b1],['B2',obj.b2],['curves',obj.curves],['curve',s1?.curve],['record',s2?.record],
    ['engine',s1?.target??s2?.name],['σ',obj.sigma??obj.Edwards?.sigma??obj['GMP-ECM-param3']?.sigma],['res64',obj.res64]])
    if(scalar(value))fields.push(label+'='+scalar(value));
  if(task==='P-1 S2'){
    if(scalar(obj.d))fields.push('D='+scalar(obj.d));
    if(scalar(obj['poly1-size'])&&scalar(obj['poly2-size']))fields.push('Poly='+scalar(obj['poly1-size'])+'×'+scalar(obj['poly2-size']));
    if(scalar(obj['stage2-fft-length']))fields.push('FFT='+scalar(obj['stage2-fft-length']));
  }
  if(Array.isArray(obj.factors))fields.push(obj.factors.map(scalar).join(' × '));
  return [line,stamp?stamp[1]+' '+stamp[2]:'—',worker,task,level,target,fields.join('  ·  '),raw];
}
function eventRows(a,rows,context,collect){
  if(!a.structured)return rows;
  return rows.map(([line,raw])=>{
    const cells=a.structured==='log'?logEvent(line,raw,context):resultEvent(line,raw);
    if(collect){
      for(const i of [2,3,4])a.facets[i].add(cells[i]);
      if(cells[4]==='RAW')a.unparsed++;
    }
    return cells;
  });
}
function reportSeparator(name,first){
  if(/\.(log|jsonl)$/i.test(name))return '';
  if(/\.csv$/i.test(name))return ',';
  if(/\.tsv$/i.test(name))return '\t';
  if(/^\s*\{/.test(first))return ''; // Pasted JSONL should retain commas in each object.
  return first.includes('\t')?'\t':first.includes(',')?',':'';
}
function reportReader(a,sample){
  if(a.format!=='auto')return ['log','jsonl'].includes(a.format)?a.format:'';
  if(a.preset)return a.preset.kind==='text'?'':a.preset.kind==='log'?'log':'jsonl';
  if(/\.(csv|tsv)$/i.test(a.name))return '';
  if(/^ecm\.log$/i.test(a.name)||/^(?:\s*\[Worker\s*#?\d+\]\s*)?\[\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d\]/im.test(sample))return 'log';
  if(/^results(?:_\d+)?\.json\.txt$/i.test(a.name)||/"(?:worktype|stage[12]-engine)"\s*:/.test(sample)&&
    (/\.jsonl$/i.test(a.name)||/^\s*\{/.test(sample)))return 'jsonl';
  return '';
}
function reportBlock(text,sep,line,final){
  if(text.includes('\0'))throw Error(t('tools.invalid_utf8'));
  const rows=[];
  let cut=0;
  if(!sep){
    const pattern=/\r\n?|\n/g;
    let match;
    while((match=pattern.exec(text))){
      if(!final&&match[0]==='\r'&&pattern.lastIndex===text.length)break;
      if(match.index>cut)rows.push([String(line),text.slice(cut,match.index)]);
      cut=pattern.lastIndex;line++;
    }
    if(final&&cut<text.length){rows.push([String(line),text.slice(cut)]);cut=text.length}
    return {rows,cut,line};
  }
  let row=[],quoted=false,start=0,field='';
  for(let i=0;i<text.length+(final?1:0);i++){
    const c=text[i];
    if(quoted){
      if(c===undefined)throw Error(t('tools.unclosed_quote'));
      if(c!=='"')continue;
      field+=text.slice(start,i);
      if(text[i+1]==='"'){field+='"';i++}
      else quoted=false;
      start=i+1;
    }else if(c==='"'&&i===start&&!field){quoted=true;start=i+1}
    else if(c===sep||c==='\n'||c==='\r'||c===undefined){
      if(!final&&c==='\r'&&i+1===text.length)break;
      row.push(field+text.slice(start,i));field='';
      if(row.length>96)throw Error(t('tools.maximum_96_columns'));
      if(c!==sep){
        if(c==='\r'&&text[i+1]==='\n')i++;
        if(row.length>1||row[0])rows.push(row);
        row=[];cut=Math.min(i+1,text.length);line++;
      }
      start=i+1;
    }
  }
  return {rows,cut,line};
}

function reportDecode(decoder,bytes,stream=false){
  try{return decoder.decode(bytes,{stream})}
  catch{throw Error(t('tools.invalid_utf8'))}
}
function reportProgress(a,ratio){
  if(a.owner)return;
  const p=Math.floor(100*ratio);
  if(p===a.percent||p<100&&performance.now()-a.updated<125)return;
  a.updated=performance.now();a.percent=p;
  if(ui.zone==='tools'&&kit.tab==='reports')draw();
}
const reportVisible=()=>ui.zone==='tools'&&kit.tab==='reports';
const reportLive=(a,ticket)=>(a.owner||a)===kit.reports&&ticket===kit.reports.ticket;
const reportTotal=a=>a.source?.total??a.rows.length;
const reportCount=a=>a.source?.count??kitRows(a).length;
function reportMatch(a,cells,q){
  if(a.structured){
    const f=a.filters;
    if(f[2]&&cells[2]!==f[2]||f[3]&&cells[3]!==f[3]||f[4]&&cells[4]!==f[4])return false;
    if(f.from||f.to){
      const time=cells[1].replace(' ','T');
      if(time==='—'||f.from&&time<f.from||f.to&&time>(f.to.length===16?f.to+':00':f.to))return false;
    }
  }
  return !q||cells.some((v,i)=>v.toLowerCase().includes(q)||kitCell(a,i,v).toLowerCase().includes(q));
}

async function indexReport(a,ticket,append=false){
  const {file}=a,{blocks}=a.source;
  const decoder=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}),encoder=new TextEncoder();
  const resume=append?a.resume:null;
  let start=resume?.start??0,tail='',line=resume?.line??1,sep=resume?'':undefined,header=!resume;
  let small=file.size<=4*1024*1024&&a.source.total<=50000&&!(append&&a.owner.source);
  if(!small)a.rows=[];
  const widths=new Map();
  const context=new Map(resume?.context);
  const query=a.query.trim().toLowerCase();
  const live=!!a.preset&&!['csv','tsv'].includes(a.format);
  if(!resume&&live&&!file.size){
    a.structured=reportReader(a,'');sep=a.source.sep='';
    a.headers=reportLineHeaders(a);
  }
  for(let at=start;at<file.size;at+=reportChunk){
    const bytes=await file.slice(at,at+reportChunk).arrayBuffer();
    if(!reportLive(a,ticket))return;
    const final=at+reportChunk>=file.size;
    let text=tail+reportDecode(decoder,bytes,!final||live);
    if(at===0){
      if(text.startsWith('\uFEFF')){text=text.slice(1);start=3}
      a.structured=reportReader(a,text.slice(0,8192));
      sep=a.source.sep=a.structured||live?'':a.format==='auto'?reportSeparator(a.name,text.split(/\r\n?|\n/,1)[0]):
        a.format==='csv'?',':a.format==='tsv'?'\t':'';
      if(!sep){a.headers=reportLineHeaders(a);header=false}
    }
    // A writer may split a line (even CR/LF) across polls. Only advance the
    // parsing cursor past complete records. The byte cursor advances separately.
    const chunk=reportBlock(text,sep,line,final&&!live);
    tail=text.slice(chunk.cut);
    // A single malformed record should not accumulate the entire input.
    if(tail.length>16*1024*1024)throw Error(t('tools.record_too_long'));
    if(!chunk.cut)continue;
    const end=final&&!tail?file.size:start+encoder.encode(text.slice(0,chunk.cut)).length;
    const skip=header&&chunk.rows.length>0;
    if(skip){a.headers=chunk.rows.shift();header=false}
    const count=chunk.rows.length;
    if(count){
      const block={start,end,line,skip,count,hits:0,context:a.structured==='log'?new Map(context):null};
      blocks.push(block);
      a.source.total+=count;
      if(small&&a.source.total>50000){small=false;a.rows=[]}
      for(const cells of eventRows(a,chunk.rows,context,true)){
        if(reportMatch(a,cells,query))block.hits++;
        const n=cells.length;
        widths.set(n,(widths.get(n)||0)+1);
        while(a.headers.length<n)a.headers.push('#'+(a.headers.length+1));
        if(small)a.rows.push({cells});
      }
      a.source.count+=block.hits;
    }
    line=chunk.line;start=end;
    reportProgress(a,end/file.size);
  }
  if(live){
    a.resume={start,line,context,index:a.source};
    // A single JSON result can be complete without a final newline.
    if(tail&&a.structured==='jsonl'&&tail.trimEnd().endsWith('}')){
      const cells=resultEvent(String(line),tail.trimEnd());
      if(cells[4]!=='RAW'){
        const hits=Number(reportMatch(a,cells,query));
        blocks.push({start,end:file.size,line,count:1,hits,partial:true});
        a.source.total++;a.source.count+=hits;
        if(small)a.rows.push({cells});
        for(const i of [2,3,4])a.facets[i].add(cells[i]);
      }
    }
  }
  const width=a.headers.length;
  a.summary=[[t('tools.report_reader'),a.structured==='log'?'ECM-ELF LOG':a.structured?'JSONL':sep===','?'CSV':sep==='\t'?'TSV':t('tools.report_plain')],
    [t('tools.file_size'),formatFileBytes(file.size)]];
  if(a.structured)a.summary.push([t('tools.report_raw'),integer(a.unparsed)]);
  if(sep)a.summary.push([t('tools.columns'),width],[t('tools.uneven_rows'),integer(a.source.total-(widths.get(width)||0))]);
  if(small){
    if(sep)for(const row of a.rows)row.warn=row.cells.length!==width;
    if(append&&a.sort<0&&a.owner.matches){
      const previous=a.owner,partial=previous.resume.index.blocks.at(-1)?.partial;
      const keep=previous.rows.length-Number(!!partial);
      a.matches=previous.matches.slice();
      if(partial&&a.matches.at(-1)===previous.rows.at(-1))a.matches.pop();
      for(let i=keep;i<a.rows.length;i++)if(reportMatch(a,a.rows[i].cells,query))a.matches.push(a.rows[i]);
    }
    delete a.source;
  }else{
    if(append&&!a.owner.source){
      // Promotion to the sparse index is the only time old in-memory rows
      // need their current filters applied to the block counts.
      const old=a.owner;
      let pos=0;
      for(let i=0;i<old.resume.index.blocks.length;i++){
        const b=old.resume.index.blocks[i];
        if(b.partial)break;
        let hits=0;
        for(const end=pos+b.count;pos<end;pos++)if(reportMatch(a,old.rows[pos].cells,query))hits++;
        blocks[i]={...b,hits};a.source.count+=hits-b.hits;
      }
      a.sort=-1;a.desc=false;
    }
    const last=Math.max(0,Math.ceil(a.source.count/kitPageSize)-1);
    const page=a.follow?(a.desc?0:last):Math.min(a.page,last);
    const old=append&&a.owner;
    if(old?.source&&page===old.page&&!old.source.blocks.at(-1)?.partial&&
        (old.source.count===a.source.count||!a.desc&&old.rows.length===kitPageSize)){
      a.rows=old.rows;
    }else await reportPage(a,ticket,page);
  }
}
function reportLineHeaders(a){
  return a.structured?['#',t(a.structured==='log'?'tools.report_local_time':'tools.report_utc_time'),t('common.worker'),
    t('tools.report_type'),t('tools.report_level'),t('tools.report_target'),t('tools.report_event'),t('tools.report_text')]:['#',t('tools.report_text')];
}
function formatFileBytes(n){
  return n<1024?n+' B':n<1048576?fmt(n/1024,1)+' KiB':fmt(n/1048576,2)+' MiB';
}
async function reportReadBlock(a,block,ticket){
  const bytes=await a.file.slice(block.start,block.end).arrayBuffer();
  if(!reportLive(a,ticket))return [];
  const text=reportDecode(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}),bytes);
  const rows=reportBlock(text,a.source.sep,block.line,true).rows;
  if(block.skip)rows.shift();
  if(rows.length!==block.count)throw Error(t('tools.reopen_file'));
  return eventRows(a,rows,new Map(block.context),false);
}
async function reportPage(a,ticket,page){
  const {blocks,count}=a.source,q=a.query.trim().toLowerCase();
  const start=page*kitPageSize,end=Math.min(count,start+kitPageSize);
  const first=a.desc?count-end:start,last=a.desc?count-start:end;
  let matched=0;
  const rows=[];
  for(const block of blocks){
    if(matched>=last)break;
    if(matched+block.hits<=first){matched+=block.hits;continue}
    const data=await reportReadBlock(a,block,ticket);
    if(!reportLive(a,ticket))return;
    for(const cells of data){
      if(!reportMatch(a,cells,q))continue;
      if(matched++>=first)rows.push({cells,warn:cells.length!==a.headers.length});
      if(matched>=last)break;
    }
  }
  a.rows=a.desc?rows.reverse():rows;
  a.page=page;
}
async function searchReport(a,ticket){
  const {file}=a,{blocks}=a.source,q=a.query.trim().toLowerCase();
  let hits=0;
  for(const block of blocks){
    if(!q&&!Object.values(a.filters).some(Boolean))block.hits=block.count;
    else{
      const rows=await reportReadBlock(a,block,ticket);
      if(!reportLive(a,ticket))return;
      block.hits=rows.reduce((n,cells)=>n+Number(reportMatch(a,cells,q)),0);
    }
    hits+=block.hits;
    reportProgress(a,block.end/file.size);
  }
  a.source.count=hits;
  await reportPage(a,ticket,a.follow&&!a.desc?Math.max(0,Math.ceil(hits/kitPageSize)-1):0);
}
const tsvLine=cols=>cols.map(v=>String(v).replace(/[\t\r\n]+/g,' ')).join('\t');
async function exportReport(a,ticket){
  const {file}=a,{blocks}=a.source,parts=[tsvLine(a.headers)],q=a.query.trim().toLowerCase();
  for(const block of a.desc?blocks.slice().reverse():blocks){
    if(!block.hits)continue;
    const data=await reportReadBlock(a,block,ticket);
    if(!reportLive(a,ticket))return;
    const rows=(a.desc?data.reverse():data).filter(cells=>reportMatch(a,cells,q));
    parts.push(new Blob(['\n',rows.map(tsvLine).join('\n')]));
    reportProgress(a,a.desc?1-block.start/file.size:block.end/file.size);
  }
  downloadText('ecm-reports.txt',new Blob(parts));
}
async function reportJob(a,phase,run,page){
  const ticket=++a.ticket;
  a.phase=phase;a.job=run;a.percent=0;a.updated=performance.now();a.error='';
  if(reportVisible())draw();
  try{
    if(run===searchReport){
      await new Promise(resolve=>setTimeout(resolve,180));
      if(!reportLive(a,ticket))return;
    }
    await run(a,ticket,page);
  }catch(e){
    if(reportLive(a,ticket)){
      a.error=e.name==='NotReadableError'?t('tools.reopen_file'):e.message;
      if(run===indexReport){a.rows=[];a.headers=[];delete a.source}
    }
  }finally{
    if(reportLive(a,ticket)){
      a.phase='';a.job=null;a.indexing=false;
      if(reportVisible()){
        draw();
        if(a.follow&&run===searchReport)reportPosition(a,0,0);
      }
    }
  }
}
function reportSources(a){
  if(!flowReady()||!hasHostTools())return '';
  if(!canUseTools())return `<div class="report-sources">${button('login',t('tools.authorize'),'lock',t('nav.authorize'))}${t('tools.report_auth')}</div>`;
  const disabled=!!a.phase||!workers().length;
  const roles=[['submit1','S1 · '+t('tools.report_submission')],['submit2','S2 · '+t('tools.report_submission')],
    ['stage1','S1 · '+t('tools.report_curves')],['stage2','S2 · '+t('tools.report_curves')]];
  return `<div class="report-sources">
    <strong>${icon('gear')}${t('tools.from_workflow')}</strong>
    <select id="reportWorker" aria-label="${t('tools.report_scope')}" title="${t('tools.report_scope')}" ${disabled?'disabled':''}>
      ${workers().map(w=>`<option value="${w.id}" ${(kit.reportScope??kit.scope)===w.id?'selected':''}>${workerNo(w)} · ${esc(deviceName(w))}</option>`).join('')}</select>
    ${button('kit:report:log','[shared] log_file','events',t('tools.report_load_log'),'',a.preset?.kind==='log',disabled)}
    <select id="reportKind" aria-label="${t('tools.report_result_kind')}" ${disabled?'disabled':''}>
      ${roles.map(([kind,label])=>`<option value="${kind}" ${kit.reportKind===kind?'selected':''}>${label}</option>`).join('')}</select>
    ${button('kit:report:result',t('tools.report_result_kind'),'archive',t('tools.report_load_result'),'',!!a.preset&&a.preset.kind!=='log',disabled)}
    ${a.preset?.worker?`<span title="${esc(a.name)}">W${pad(a.preset.worker)} · ${esc(a.name)}</span>`:''}
  </div>`;
}
const reportRates=[1,2,5,10,30,60];
let reportRate=read('reportRate',5);
if(!reportRates.includes(reportRate))reportRate=5;
let reportTimer,scheduledReport;
function reportCanPoll(a){
  return a.auto&&a.preset&&a.resume&&reportVisible()&&!pageHidden()&&!ui.paused&&
    !a.phase&&!a.refreshing&&!a.error&&(a.preset.handle||canUseTools()&&flowReady());
}
function syncReportPolling(){
  const a=kit.reports;
  if(scheduledReport===a&&reportCanPoll(a))return;
  clearTimeout(reportTimer);scheduledReport=null;
  if(!reportCanPoll(a))return;
  scheduledReport=a;
  reportTimer=setTimeout(()=>{
    scheduledReport=null;
    if(reportCanPoll(a)&&!popup.open)refreshReport(a,true);
    else syncReportPolling();
  },reportRate*1000);
}
function reportControls(a){
  if(!a.preset||!a.resume)return '';
  return `<div class="report-watch">
    ${button('kit:refreshReport',t('tools.report_refresh'),'refresh',t('tools.report_refresh'),'',null,!!a.phase||!!a.refreshing)}
    ${button('kit:autoReport',t('tools.report_auto_refresh'),'clock',t('tools.report_auto_refresh'),'',!!a.auto)}
    <select id="reportRate" aria-label="${t('tools.report_interval')}">${reportRates.map(n=>
      `<option value="${n}" ${n===reportRate?'selected':''}>${n} s</option>`).join('')}</select>
    ${button('kit:followReport',t('tools.report_follow'),'down',t('tools.report_follow'),'',!!a.follow,!!a.phase)}
    <span>${a.checked||''}</span>
    ${a.refreshError?`<span role="alert">${esc(a.refreshError)}</span>`:''}
  </div>`;
}
function reportClock(){return new Date().toTimeString().slice(0,8)}
async function linkReport(){
  try{
    const owner=kit;
    const [handle]=await window.showOpenFilePicker({multiple:false,types:[{description:t('tools.reports'),
      accept:{'text/plain':['.log','.jsonl','.txt']}}]});
    if(handle&&kit===owner&&reportVisible()){
      const kind=/\.log$/i.test(handle.name)?'log':/\.jsonl$|\.json\.txt$/i.test(handle.name)?'jsonl':'text';
      return loadReportPreset({handle,kind});
    }
  }catch(e){if(e.name!=='AbortError')toast(e.message)}
}
async function fetchLocalReport(a,ticket,preset,prior){
  const current=await preset.handle.getFile(),size=current.size;
  let offset=prior?.file.size||0;
  if(prior&&size===offset&&current.lastModified===preset.modified)return null;
  if(prior&&size>offset){
    const begin=Math.max(0,offset-128);
    const tail=async file=>new Uint8Array(await file.slice(begin,offset).arrayBuffer());
    const old=await tail(prior.file),now=await tail(current);
    if(old.some((v,i)=>v!==now[i]))prior=null;
  }else prior=null;
  if(!prior)offset=0;
  const parts=prior?[prior.file]:[];
  // A File may become unreadable when its writer appends. Keep immutable
  // bytes for paging and export, and acquire a fresh File on the next poll.
  for(let pos=offset;pos<size;pos+=reportChunk){
    const bytes=await current.slice(pos,pos+reportChunk).arrayBuffer();
    if(!reportLive(a,ticket))return;
    parts.push(new Blob([bytes]));
    if(!a.refreshing)reportProgress(a,Math.min(pos+reportChunk,size)/size);
  }
  return {file:new Blob(parts),name:current.name,preset:{...preset,modified:current.lastModified},append:!!prior};
}
async function fetchReport(a,ticket,preset,prior=null){
  if(preset.handle)return fetchLocalReport(a,ticket,preset,prior);
  const {kind,worker}=preset,parts=[];
  let offset=prior?.file.size||0,size,name=prior?.name,token=prior?.preset.token;
  do{
    const part=await toolCall('report-file','POST',{kind,worker,offset,size,...token});
    if(!reportLive(a,ticket))return;
    if(part.error==='changed'&&prior)return fetchReport(a,ticket,preset);
    if(part.error){
      const keys={unset:'tools.report_unset',missing:'tools.report_missing',changed:'tools.reopen_file',encoding:'tools.invalid_utf8'};
      throw Error(t(keys[part.error]||'tools.reopen_file')+(part.name?' · '+part.name:''));
    }
    const next=Number(part.next),end=Number(part.size);
    if(size===undefined){size=end;name=part.name}
    if(!Number.isSafeInteger(size)||!Number.isSafeInteger(next)||next>size||next<offset||next===offset&&next<size||
       part.name!==name||end!==size||typeof part.text!=='string')throw Error(t('tools.reopen_file'));
    token={identity:part.identity,marker:part.marker};
    if(next===size)token.modified=part.modified;
    if(part.text)parts.push(new Blob([part.text]));
    offset=next;
    if(!a.refreshing)reportProgress(a,size?offset/size:1);
  }while(offset<size);
  if(prior&&size===prior.file.size)return null;
  const file=new Blob(prior?[prior.file,...parts]:parts);
  if(file.size!==size)throw Error(t('tools.reopen_file'));
  return {file,name,preset:{kind,worker,token},append:!!prior};
}
async function readConfiguredReport(key){
  if(!canUseTools()||!flowReady()||kit.reports.phase)return;
  const kind=key==='log'?'log':id('reportKind').value,worker=Number(id('reportWorker').value);
  const a=kit.reports;
  if(a.resume&&a.preset.kind===kind&&a.preset.worker===worker)return refreshReport(a);
  return loadReportPreset({kind,worker});
}
function loadReportPreset(preset){
  const a=kit.reports=Object.assign(kitTable(),{indexing:true,ticket:0});
  return reportJob(a,t('tools.from_workflow'),async(a,ticket)=>{
    const result=await fetchReport(a,ticket,preset);
    if(result&&reportLive(a,ticket))return openReport(result.file,result.name,'auto',result.preset);
  });
}
function reportDraft(a,result){
  // Build the new index offscreen. A failed read or a concurrent search
  // must leave the visible page and its existing index intact.
  const {file,name,preset,append}=result;
  const source=append?{...a.resume.index,blocks:a.resume.index.blocks.slice()}:{blocks:[],total:0,count:0};
  const rows=append&&!a.source?a.rows.slice():[];
  if(append&&source.blocks.at(-1)?.partial){
    const last=source.blocks.pop();
    source.total--;source.count-=last.hits;rows.pop();
  }
  return {...a,owner:a,file,name,preset,source,rows,matches:null,headers:a.headers.slice(),
    unparsed:append?a.unparsed:0,facets:Object.fromEntries([2,3,4].map(i=>[i,new Set(append?a.facets[i]:[])]))};
}
function reportPosition(a,top,left){
  const grid=document.querySelector('.kit-view .kit-grid');
  if(!grid)return;
  grid.scrollLeft=left;
  grid.scrollTop=a.follow?(a.desc?0:grid.scrollHeight):top;
}
async function refreshReport(a,automatic=false){
  if(!a.resume||a.phase||a.refreshing)return;
  const ticket=++a.ticket;
  const current=()=>reportLive(a,ticket)&&reportVisible()&&(!automatic||a.auto&&!pageHidden()&&!ui.paused);
  a.refreshing=true;
  let moved=false;
  try{
    const result=await fetchReport(a,ticket,a.preset,a);
    if(!current())return;
    if(result){
      const next=reportDraft(a,result);
      await indexReport(next,ticket,result.append);
      if(!current())return;
      delete next.owner;
      Object.assign(a,next,{auto:a.auto});
      if(!a.source&&a.follow)a.page=Math.max(0,Math.ceil(reportCount(a)/kitPageSize)-1);
      moved=true;
    }
    a.refreshError='';a.checked=reportClock();
  }catch(e){
    if(current())a.refreshError=e.message;
  }finally{
    a.refreshing=false;
    if(kit.reports===a&&reportVisible()){
      const grid=document.querySelector('.kit-view .kit-grid'),top=grid?.scrollTop||0,left=grid?.scrollLeft||0;
      draw();
      if(moved)reportPosition(a,top,left);
    }
  }
}
function reportFilters(a){
  const f=a.filters;
  const pick=i=>`<label>${a.headers[i]}<select data-report-filter="${i}">
    <option value="">${t('all')}</option>${[...new Set([...a.facets[i],f[i]])].filter(Boolean).sort().map(v=>
      `<option value="${esc(v)}" ${f[i]===v?'selected':''}>${esc(i===4?reportLevelName(v):v==='—'?t('stage2.source.unknown'):v)}</option>`).join('')}</select></label>`;
  const date=(key,label)=>`<label>${label}<input type="datetime-local" step="1" data-report-filter="${key}" value="${esc(f[key]||'')}"></label>`;
  return `<div class="report-filters">${pick(2)}${pick(3)}${pick(4)}
    ${date('from',t('tools.report_from'))}${date('to',t('tools.report_to'))}
    ${button('kit:resetFilters',t('archive.clear_filters'),'close',t('archive.clear_filters'))}
    ${f.from&&f.to&&f.from>f.to?`<span role="alert">${t('tools.report_range')}</span>`:''}</div>`;
}
function filterReport(a){
  ++a.ticket;a.matches=null;a.page=0;
  if(a.source)return reportJob(a,t('tools.searching'),searchReport);
  if(a.follow)return followReport(a);
  draw();
}
async function followReport(a){
  ++a.ticket;
  if(!a.source){a.sort=-1;a.desc=false;a.matches=null}
  const dest=a.desc?0:Math.max(0,Math.ceil(reportCount(a)/kitPageSize)-1);
  if(a.source&&dest!==a.page)await reportJob(a,t('tools.reading_page'),reportPage,dest);
  else{a.page=dest;draw()}
  if(kit.reports===a&&a.follow&&reportVisible())reportPosition(a,0,0);
}
function reportFormat(a){
  const choices=[['auto',t('tools.report_auto')],['log','ECM-ELF LOG'],['jsonl','ECM-ELF JSONL'],['text',t('tools.report_plain')],['csv','CSV'],['tsv','TSV']];
  return `<label class="report-format">${t('tools.report_format')}<select id="reportFormat"${a.phase?' disabled':''}>${
    choices.map(([key,label])=>`<option value="${key}"${a.format===key?' selected':''}>${label}</option>`).join('')
  }</select></label>`;
}
function reportLanding(){
  const rows=[
    ['.log',t('tools.report_lines')],
    ['.jsonl · .json.txt',t('tools.report_json_lines')],
    ['.csv · .tsv',t('tools.report_table')],
    ['.txt',t('tools.report_guess')]
  ];
  return `<div class="kit-landing report-landing"><section class="report-guide">
    <header><small>05　/　${kitPage()[3]}</small><h2>${t('tools.reports')}</h2>
      <p>${t('tools.drop_file_hint')}</p></header>
    <div class="report-actions">${button('kit:open',t('tools.open_file'),'open',t('tools.open'),'ink-button')}
      ${button('kit:paste',t('tools.paste_text'),'copy',t('tools.paste'))}</div>
    <dl>${rows.map(([ext,desc])=>`<div><dt>${ext}</dt><dd>${desc}</dd></div>`).join('')}</dl>
  </section></div>`;
}
function cancelReport(a){
  if(a.indexing){kit.reports=kitTable();draw();return}
  ++a.ticket;
  if(a.job===searchReport){
    // A partially scanned index cannot be used for page navigation.
    a.query='';a.filters={};
    return reportJob(a,t('tools.reading_page'),searchReport);
  }
  a.phase='';a.job=null;
  draw();
}
function openReport(file,name,format=kit.reports.format||'auto',preset=null){
  const a=kit.reports=Object.assign(kitTable(),{name,origin:preset?.worker?'host':'file',file,format,preset,indexing:true,ticket:0,
    filters:{},facets:{2:new Set(),3:new Set(),4:new Set()},unparsed:0,source:{blocks:[],count:0,total:0}});
  id('sheet').scrollTop=0;
  return reportJob(a,t('tools.indexing'),indexReport);
}
function jumpReport(a,page){
  if(!Number.isSafeInteger(page)||a.phase)return;
  ++a.ticket;a.follow=false;
  const dest=clamp(page,0,Math.max(0,Math.ceil(reportCount(a)/kitPageSize)-1));
  if(a.source)return reportJob(a,t('tools.reading_page'),reportPage,dest);
  a.page=dest;draw();
}
function reportPager(a,pages){
  const before=a.page===0,after=a.page+1>=pages;
  return `<div class="page-controls report-pager">
    <small>${integer(a.page*kitPageSize+1)} – ${integer(Math.min((a.page+1)*kitPageSize,reportCount(a)))} / ${integer(reportCount(a))}</small>
    ${button('kit:first',t('tools.first_page'),'firstPage','','',null,before)}
    ${button('kit:prev',t('archive.previous'),'prev','','',null,before)}
    <input type="number" id="reportJump" aria-label="${t('tools.page_number')}" min="1" max="${pages}" value="${a.page+1}"><b>/ ${integer(pages)}</b>
    ${button('kit:next',t('archive.next'),'next','','',null,after)}
    ${button('kit:last',t('tools.last_page'),'lastPage','','',null,after)}</div>`;
}
