// A small report stays sortable in memory. Larger files retain a sparse byte
// index, not their contents. A record can span blocks (including quoted CSV).
const reportChunk=512*1024, kitPageSize=60;
function reportSeparator(name,first){
  if(/\.(log|jsonl)$/i.test(name))return '';
  if(/\.csv$/i.test(name))return ',';
  if(/\.tsv$/i.test(name))return '\t';
  return first.includes('\t')?'\t':first.includes(',')?',':'';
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
  const p=Math.floor(100*ratio);
  if(p===a.percent||p<100&&performance.now()-a.updated<125)return;
  a.updated=performance.now();a.percent=p;
  if(ui.zone==='tools'&&kit.tab==='reports')draw();
}
const reportVisible=()=>ui.zone==='tools'&&kit.tab==='reports';
const reportLive=(a,ticket)=>a===kit.reports&&ticket===a.ticket;
const reportTotal=a=>a.source?.total??a.rows.length;
const reportCount=a=>a.source?.count??kitRows(a).length;
const reportMatch=(a,cells,q)=>!q||cells.some((v,i)=>v.toLowerCase().includes(q)||kitCell(a,i,v).toLowerCase().includes(q));

async function indexReport(a,ticket){
  const {file}=a,{blocks}=a.source;
  const decoder=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}),encoder=new TextEncoder();
  let start=0,tail='',line=1,sep,header=true,small=file.size<=4*1024*1024;
  const widths=new Map();
  for(let at=0;at<file.size;at+=reportChunk){
    const bytes=await file.slice(at,at+reportChunk).arrayBuffer();
    if(!reportLive(a,ticket))return;
    const final=at+reportChunk>=file.size;
    let text=tail+reportDecode(decoder,bytes,!final);
    if(at===0){
      if(text.startsWith('\uFEFF')){text=text.slice(1);start=3}
      sep=a.source.sep=a.format==='auto'?reportSeparator(a.name,text.split(/\r\n?|\n/,1)[0]):
        a.format==='csv'?',':a.format==='tsv'?'\t':'';
      if(!sep){a.headers=['#',t('tools.report_text')];header=false}
    }
    const chunk=reportBlock(text,sep,line,final);
    tail=text.slice(chunk.cut);
    // A single malformed record should not accumulate the entire input.
    if(tail.length>16*1024*1024)throw Error(t('tools.record_too_long'));
    if(!chunk.cut)continue;
    const end=final?file.size:start+encoder.encode(text.slice(0,chunk.cut)).length;
    const skip=header&&chunk.rows.length>0;
    if(skip){a.headers=chunk.rows.shift();header=false}
    const count=chunk.rows.length;
    if(count){
      blocks.push({start,end,line,skip,count,hits:count});
      a.source.total+=count;a.source.count+=count;
      if(small&&a.source.total>50000){small=false;a.rows=[]}
      for(const cells of chunk.rows){
        const n=cells.length;
        widths.set(n,(widths.get(n)||0)+1);
        while(a.headers.length<n)a.headers.push('#'+(a.headers.length+1));
        if(small)a.rows.push({cells});
      }
    }
    line=chunk.line;start=end;
    reportProgress(a,end/file.size);
  }
  const width=a.headers.length;
  a.summary=[[t('tools.file_size'),formatFileBytes(file.size)],[t('tools.columns'),width],
    [t('tools.uneven_rows'),integer(a.source.total-(widths.get(width)||0))]];
  if(small){
    for(const row of a.rows)row.warn=row.cells.length!==width;
    delete a.source;
  }else await reportPage(a,ticket,0);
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
  return rows;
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
    if(!q)block.hits=block.count;
    else{
      const rows=await reportReadBlock(a,block,ticket);
      if(!reportLive(a,ticket))return;
      block.hits=rows.reduce((n,cells)=>n+Number(reportMatch(a,cells,q)),0);
    }
    hits+=block.hits;
    reportProgress(a,block.end/file.size);
  }
  a.source.count=hits;
  await reportPage(a,ticket,0);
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
      if(reportVisible())draw();
    }
  }
}
function reportFormat(a){
  if(!a.file)return '';
  const choices=[['auto',t('tools.report_auto')],['text',t('tools.report_plain')],['csv','CSV'],['tsv','TSV']];
  return `<label class="report-format">${t('tools.report_format')}<select id="reportFormat"${a.phase?' disabled':''}>${
    choices.map(([key,label])=>`<option value="${key}"${a.format===key?' selected':''}>${label}</option>`).join('')
  }</select></label>`;
}
function cancelReport(a){
  if(a.indexing){kit.reports=kitTable();draw();return}
  ++a.ticket;
  if(a.job===searchReport){
    // A partially scanned index cannot be used for page navigation.
    a.query='';
    return reportJob(a,t('tools.reading_page'),searchReport);
  }
  a.phase='';a.job=null;
  draw();
}
function openReport(file,name,format='auto'){
  const a=kit.reports=Object.assign(kitTable(),{name,origin:'file',file,format,indexing:true,ticket:0,source:{blocks:[],count:0,total:0}});
  id('sheet').scrollTop=0;
  return reportJob(a,t('tools.indexing'),indexReport);
}
function jumpReport(a,page){
  if(!Number.isSafeInteger(page)||a.phase)return;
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
