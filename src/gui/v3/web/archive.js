// Archive entries are projections of ResultStore rows. Keep every number as
// text so wide integers can be copied without rounding.
const archiveState={};
function resetArchive(){
  document.getElementById('resultHistory')?.close();
  Object.assign(archiveState,{generation:(archiveState.generation||0)+1,view:'rows',source:'workflow',sources:[],filterSource:0,revision:null,rows:[],total:0,hits:0,waiting:false,files:0,invalid:0,pending:0,errors:0,open:false,target:'',factorQuery:'',compact:true,onlyTarget:'',returnList:null,
    auth:false,query:'',filter:'all',page:0,sort:'id',desc:true,next:0,busy:false,error:'',selected:new Set()});
}
function reviewArchive(){
  const examples=[['M23','47'],['M29','233'],['M37','223'],['M41','13367'],['M11','23,89'],['M83','57912614113275649087721']];
  const rows=list(28,i=>{
    const factor=i%5===1,f=examples[Math.floor(i/5)%examples.length];
    return {id:i,target:factor?f[0]:['M18131','M70111','M30211','M76631'][i%4],
      stage:i%3?2:1,status:factor?'F':'NF',curves:String(32*(i%4+1)),B1:'44000000',
      B2:i%3?'1300000000':'44000000',model:i%3?'Montgomery param3':'Edwards',
      timestamp:'2026-12-12 '+pad(2+Math.floor(i/5))+':'+pad(i*7%60)+':15',source:1,line:i+1,factors:factor?f[1]:''};
  });
  return {rows,total:rows.length,files:1,invalid:0,pending:0,errors:0};
}
function useArchive(source,data){
  resetArchive();
  archiveState.source=source;
  id('sheet').scrollTop=0;
  if(data)acceptArchive(data);
  else fetchArchive(true);
  draw();
}
function acceptArchive(data){
  const a=archiveState;
  if(!Array.isArray(data.rows))throw Error(t('error.invalid_archive'));
  if(a.revision!==data.revision||a.rows.some((r,i)=>{
    const next=data.rows[i];
    return !next||['id','source','target','line','factors'].some(k=>r[k]!==next[k]);
  })){
    a.selected.clear();
    if(ui.dialog==='row')closePopup();
  }
  a.waiting=false;a.hits=data.hits??data.rows.filter(r=>r.status==='F').length;
  a.sources=data.sources||[];a.revision=data.revision;
  if(a.filterSource>a.sources.length)a.filterSource=0;
  for(const k of ['rows','total','files','invalid','pending','errors'])a[k]=data[k];
  a.error='';a.auth=false;
}
async function fetchArchive(force=false){
  const a=archiveState,epoch=ui.profile,generation=a.generation;
  const current=()=>epoch===ui.profile&&generation===a.generation;
  if(a.busy||ui.zone!=='archive'||!force&&Date.now()<a.next)return;
  a.busy=true;a.next=Date.now()+3000;
  try{
    const response=ui.preview?null:onDesktop()?await localRequest('/api/archive','GET',{source:a.source}):await request('/api/archive');
    if(!current())return;
    if(response?.status===401){
      a.auth=true;a.rows=[];a.total=0;a.hits=0;a.files=0;ui.authorized=false;
      a.selected.clear();a.returnList=null;a.open=false;a.sources=[];a.filterSource=0;a.target=a.onlyTarget=a.query=a.factorQuery='';
      if(ui.dialog==='row')closePopup();
      id('resultHistory')?.close();
      return;
    }
    if(response&&!response.ok)throw Error(t('archive.archive_unavailable'));
    const data=ui.preview?reviewArchive():await response.json();
    if(!current()||data.epoch&&data.epoch!==epoch)return;
    if(data.waiting){a.waiting=true;a.auth=false;a.next=0;return}
    acceptArchive(data);
  }catch(e){if(current())a.error=e.message}
  finally{if(current()){a.busy=false;if(ui.zone==='archive')draw()}}
}
function archiveCounters(){
  const a=archiveState;
  return summaryItem(t('worker.records'),integer(a.total),'on')+
    summaryItem(t('archive.hits'),integer(a.hits),'care')+
    summaryItem(t('archive.sources'),a.files);
}
function archiveActions(){
  const temp=archiveState.source==='imports';
  const controls=onDesktop()?`<div class="utilities">
    ${button('archive:source:workflow',t('archive.workflow'),'queue',t('archive.current'),'',!temp)}
    ${button('archive:source:imports',t('archive.temporary_imports'),'open',t('archive.imports'),'',temp)}
    ${temp?button('archive:clear',t('archive.clear_imports'),'close','', '',null,!archiveState.files):''}
    ${button('archive:import',t('archive.import_results'),'open',t('archive.import_results'),'ink-button')}</div>`:'';
  const history=ui.preview||canUseTools()?button('archive:history',t('archive.search_all_valid_records'),'search',t('archive.full_history')):'';
  return controls+history+button('archive:refresh',t('archive.refresh'),'refresh',t('archive.refresh'));
}
function archiveTabs(){
  const tabs=[['rows',t('nav.result_table'),'overview'],['factors',t('nav.factor_atlas'),'star']];
  return `<div class="tabs">${tabs.map(([k,label,glyph],i)=>button('archive:view:'+k,label,glyph,
    `<small>03.${i+1}</small>${label}`,'view-tab',archiveState.view===k)).join('')}</div>
    <div class="spacer"></div>${archiveActions()}`;
}
function archiveSelection(){
  const a=archiveState,desktop=onDesktop(),disabled=!a.selected.size||a.waiting||!!a.error;
  const count=integer(a.selected.size),badge=`<b class="archive-count">${count}</b>`;
  const copy=t('archive.copy_selected'),exportLabel=t('archive.export_selected_records');
  return `<div class="archive-selection">
    ${button('archive:copy',copy+' · '+count,'copy',t('archive.copy_table')+(desktop?'':badge),'',null,disabled)}
    ${desktop?button('archive:original',t('copy_original_json_checksum'),'copy',t('archive.copy_json'),'',null,disabled)+
      button('archive:export',exportLabel+' · '+count,'download',exportLabel+badge,'',null,disabled):''}
    ${button('archive:deselect',t('archive.deselect_all'),'close','','',null,!a.selected.size)}</div>`;
}
function archiveTools(){
  const a=archiveState;
  if(a.auth)return `<span class="workspace-note">${icon('lock')} ${t('archive.access_required')}</span>`;
  const sources=a.sources.length?`<select id="archiveSource" aria-label="${t('source')}" title="${esc(a.sources[a.filterSource-1]?.path||'')}">
    <option value="0">${t('archive.all_sources')}</option>
    ${a.sources.map((s,i)=>`<option value="${i+1}" title="${esc(s.path+' '+s.error)}" ${a.filterSource===i+1?'selected':''}>${s.error||!s.exists?'! ':''}#${i+1} · ${esc(s.path.split(/[\\/]/).at(-1))}</option>`).join('')}</select>`:'';
  const notices=[];
  if(a.invalid)notices.push(t('archive.invalid')+a.invalid);
  if(a.pending)notices.push(t('archive.pending')+a.pending);
  if(a.errors)notices.push(t('archive.unreadable')+a.errors);
  if(a.total>a.rows.length)notices.push(t('archive.last_2_000_rows_and_older_hits'));
  if(a.view==='factors'&&a.hits>2000)notices.push(t('archive.showing_latest_2_000_hits'));
  const digits=button('archive:digits',t('archive.toggle_full_and_compact_numbers'),'style',a.compact?t('archive.short'):t('archive.full'),'archive-digits',a.compact);
  const note=sources+(notices.length?`<small class="archive-alert">${notices.join(' · ')}</small>`:'');
  if(a.view==='factors')return `${button('archive:book',a.open?t('archive.close_book'):t('archive.open_book'),a.open?'back':'open',
    a.open?t('archive.close_book'):t('archive.open_book'))}${a.open?search('factorQuery',a.factorQuery,t('archive.find_target_or_factor')):''}${note}<div class="spacer"></div>${a.open?digits:''}`;
  const opts=[['all',t('archive.all')],['F',t('archive.found')],['NF',t('archive.no_factor')],['PRP','PRP'],['1',t('common.stage1')],['2',t('common.stage2')]];
  return `${search('archiveQuery',a.query,t('archive.target_factor_model'))}
     <select id="archiveFilter" aria-label="${t('archive.filter')}">${opts.map(([v,label])=>`<option value="${v}" ${v===a.filter?'selected':''}>${label}</option>`).join('')}</select>
     ${note}${a.onlyTarget?button('archive:release',t('archive.clear_target'),'close',esc(a.onlyTarget),'chip',true):''}<div class="spacer"></div>${digits}${archiveSelection()}`;
}
const archiveColumns=[['status',()=>t('status')],['target',()=>t('pn.target')],['stage',()=>t('stage')],
  ['B1',()=>'B1'],['B2',()=>'B2'],['curves',()=>t('common.curves')],['model',()=>t('model')],
  ['timestamp',()=>t('time')],['factors',()=>t('factors')]];
function archiveBound(value){
  return archiveState.compact?show(boundText(value)):integer(value);
}
function archiveValue(r,key){
  const value=r[key];
  if(key==='B1'||key==='B2')return archiveBound(value);
  if(key==='curves')return integer(value);
  if(key==='stage')return [1,2].includes(Number(value))?'S'+value:dash;
  if(key==='factors'&&value)return String(value).split(',').map(f=>esc(archiveState.compact?identifierText(f):f)).join(' · ');
  if(key==='model'&&archiveState.compact)return show(String(value||'').replace(/^Montgomery param(\d+)$/,'Mont · p$1'));
  return show(value);
}
function archiveMatch(r,q){
  if(!q)return true;
  return archiveColumns.some(([key])=>String(r[key]??'').toLowerCase().includes(q))||
    [r.B1,r.B2].some(v=>boundText(v).toLowerCase()===q)||
    (/^\d{1,3}(,\d{3})+$/.test(q)&&[r.B1,r.B2,r.curves].some(v=>String(v)===q.replaceAll(',','')));
}
function factorIndex(){
  const a=archiveState,q=a.factorQuery.trim().toLowerCase(),groups=new Map();
  for(const r of a.rows){
    if(r.status!=='F'||!r.factors||(a.filterSource&&a.filterSource!==r.source))continue;
    if(q&&!String(r.target).toLowerCase().includes(q)&&!r.factors.includes(q))continue;
    if(!groups.has(r.target))groups.set(r.target,[]);
    groups.get(r.target).push(r);
  }
  const compare=new Intl.Collator('en',{numeric:true});
  return [...groups].sort((x,y)=>compare.compare(x[0],y[0]));
}
function visibleResults(){
  const a=archiveState;
  const query=a.query.trim().toLowerCase();
  const rows=a.rows.filter(r=>(!a.filterSource||a.filterSource===r.source)&&(!a.onlyTarget||r.target===a.onlyTarget)&&(a.filter==='all'||a.filter===r.status||a.filter===String(r.stage)||
    a.filter==='PRP'&&['P','C'].includes(r.status))&&archiveMatch(r,query));
  const cmp=new Intl.Collator(undefined,{numeric:true});
  return rows.sort((x,y)=>(a.desc?-1:1)*(cmp.compare(x[a.sort],y[a.sort])||x.id-y.id));
}
function archiveBody(){
  const a=archiveState;
  if(a.auth)return empty(t('archive.archive_locked'),button('login',t('archive.authorize'),'lock',t('archive.authorize'),'ink-button'));
  if(a.error)return empty(esc(a.error),button('archive:refresh',t('connection.retry'),'refresh',t('connection.retry')));
  if(a.waiting)return empty(t('archive.reading_archive'));
  if(a.view==='factors')return factorBook();
  if(!a.rows.length)return empty(a.busy?t('archive.reading_archive'):t('archive.no_results_yet'),
    t('archive.empty_files'));
  const rows=visibleResults(),pages=Math.max(1,Math.ceil(rows.length/80));
  a.page=clamp(a.page,0,pages-1);
  const visible=rows.slice(a.page*80,(a.page+1)*80);
  if(!visible.length)return empty(t('archive.no_results_match'),a.onlyTarget?button('archive:release',t('archive.back_to_atlas'),'back',t('archive.back_to_atlas')):button('archive:reset',t('archive.clear_filters'),'refresh',t('archive.clear_filters')));
  const checked=visible.every(r=>a.selected.has(r.id));
  return `<div class="archive-table ${a.compact?'brief':'exact'}" data-key="archive-table"><div class="archive-line archive-head">
    ${button('archive:all',t('archive.select_page'),checked?'check':'grid','','',checked)}
    ${archiveColumns.map(([k,name])=>button('archive:sort:'+k,name(),'',name()+(a.sort===k?(a.desc?' ↓':' ↑'):''))).join('')}</div>
    ${visible.map(r=>`<div class="archive-line ${r.status==='F'?'found':''} ${a.selected.has(r.id)?'selected':''}" data-key="record-${r.id}">
      ${button('archive:select:'+r.id,t('select'),a.selected.has(r.id)?'check':'','','record-check',a.selected.has(r.id))}
      <button class="record-data" data-action="archive:row:${r.id}">${archiveColumns.map(([k])=>`<span title="${esc(r[k])}" class="col-${k}">${archiveValue(r,k)}</span>`).join('')}</button></div>`).join('')}
    </div><div class="page-controls"><span>${t('archive.matched')}${integer(rows.length)}</span><span>${t('archive.targets')}　${integer(new Set(rows.map(r=>r.target)).size)}</span><span>${t('worker.hits')}　${integer(rows.filter(r=>r.status==='F').length)}</span><div class="spacer"></div>
    ${button('archive:prev',t('archive.previous'),'prev','','',null,!a.page)}
    <b>${a.page+1} / ${pages}</b>${button('archive:next',t('archive.next'),'next','','',null,a.page+1>=pages)}</div>`;
}

let atlasArt;
const tabObserver=new ResizeObserver(entries=>{
  for(const {target} of entries){
    if(target.isConnected)revealAtlasTab(target);
    else tabObserver.unobserve(target);
  }
});
function mountAtlas(){
  const shelf=$('.atlas-shelf');
  if(!shelf)return;
  atlasArt??=createAtlasArt();
  // Fixed art stays outside the snapshot diff, preserving its animation clocks.
  for(const key of ['sky','quill','cover']){
    const layer=shelf.querySelector('[data-art="'+key+'"]');
    if(!layer.firstChild)layer.innerHTML=atlasArt[key];
  }
  const stamp=shelf.querySelector('.atlas-seal');
  if(archiveState.open&&stamp&&!stamp.firstChild)stamp.innerHTML=atlasArt.seal(Number(stamp.dataset.variant));
  if(archiveState.open)tabObserver.observe(shelf.querySelector('.book-tabs'));
}
function atlasRecord(r){
  const a=archiveState;
  const numbers=r.factors.split(',');
  const label=t('archive.view_record');
  return `<article class="factor-card s${r.stage===1?1:2}" data-key="hit-${r.id}">
    <div class="atlas-caption"><b>S${integer(r.stage)}</b><span>${esc(r.timestamp)}</span>
      <div class="spacer"></div>${button('archive:factor:'+r.id,t('archive.copy_exact_factors'),'copy',t('copy_preview'),'copy-factor')}</div>
    <button class="book-entry" data-action="archive:row:${r.id}" title="${label}">
      ${numbers.map(f=>`<span class="atlas-number"><small>${t('archive.factor')} · ${integer(f.length)} ${t('archive.digits')}</small>
        <strong title="${esc(f)}">${esc(a.compact?identifierText(f,42):f)}</strong></span>`).join('')}
      <span class="atlas-meta"><span>${archiveValue(r,'model')}</span><span>${t('common.curves')} <b>${integer(r.curves)}</b></span>
        <span>B1 <b title="${esc(r.B1)}">${archiveBound(r.B1)}</b></span><span>B2 <b title="${esc(r.B2)}">${archiveBound(r.B2)}</b></span></span>
      <span class="atlas-origin">${t('source')} #${integer(r.source)}　/　${t('archive.line')} ${integer(r.line)}<b>${label} ${icon('open')}</b></span>
    </button></article>`;
}
function factorBook(){
  const a=archiveState,groups=factorIndex();
  const index=Math.max(0,groups.findIndex(([name])=>name===a.target));
  const [target,records]=groups[index]||['',[]];
  a.target=target;
  const total=groups.reduce((sum,[,rows])=>sum+rows.length,0);
  const unique=new Set(records.flatMap(r=>r.factors.split(',')));
  const s1=records.filter(r=>r.stage===1).length;
  const variant=Array.from(target).reduce((v,ch)=>(v+ch.charCodeAt(0))%8,0);
  const current=groups.length?pad(index+1):'00';
  const number=/^M(\d{1,12})$/.exec(target);
  const caption=t('nav.factor_atlas');
  const open=t('archive.open_factor_atlas');
  const close=t('archive.close_book');
  const page=!a.open?'':records.length?`<header><h3 title="${esc(target)}">${esc(target)}</h3>
      ${number?`<i>2<sup>${number[1]}</sup> − 1</i>`:''}</header>
    <div class="atlas-summary">${t('archive.matches')} · ${integer(records.length)}<div class="spacer"></div>
      ${button('archive:related',t('archive.all_results_for_this_target'),'overview',t('archive.results'))}</div>
    <div class="entries" data-key="entries-${esc(target)}">${[...records].sort((x,y)=>y.id-x.id).map(atlasRecord).join('')}</div>`:
    `<div class="atlas-blank">${icon('star')}<b>${a.factorQuery?t('archive.no_matching_records'):t('archive.no_factors_recorded')}</b>
      ${a.factorQuery?button('archive:findAll',t('archive.clear_search'),'refresh',t('archive.clear_search')):t('archive.records_are_grouped_by_target')}</div>`;
  return `<div class="atlas-shelf${a.open?' open':''}" data-key="factor-atlas">
    <div data-static data-art="sky" aria-hidden="true"></div>
    <div class="atlas-volume">
      <span data-static data-art="quill" aria-hidden="true"></span>
      <div class="book-open" ${a.open?'':'inert data-static'}>
        <section class="folio">
          <div class="atlas-imprint">ECM–ELF　/　FACTOR SERIES <b>№ ${current}</b></div>
          <div class="atlas-seal" data-key="seal-${variant}" data-static data-variant="${variant}" aria-hidden="true"></div>
          <div class="atlas-lettering" >${t('book.factor')}<br>${t('book.atlas')}<span>.</span></div>
          <div class="folio-stats"><span>${t('archive.distinct')}<b>${integer(unique.size)}</b></span>
            <span>${t('common.stage1')}<b>${integer(s1)}</b></span><span>${t('common.stage2')}<b>${integer(records.length-s1)}</b></span></div>
        </section>
        <section class="atlas-recto">
          <div class="atlas-imprint">${caption}　/　ARCHIVE <b>${current}　/　${pad(groups.length)}</b></div>
          ${page}
          <div class="atlas-pages">
            ${button('archive:turn:prev',t('archive.previous_page'),'back',t('archive.previous'),'',null,index===0)}
            ${icon('star')}
            ${button('archive:turn:next',t('archive.next_page'),'next',t('archive.next'),'',null,index+1>=groups.length)}
          </div>
        </section>
        <div class="book-tabs" role="group" aria-label="${t('archive.target_index')}">
          ${a.open?groups.map(([key,rows],i)=>button('archive:target:'+i,key,'',`<small>${pad(i+1)}</small><span>${esc(key)}</span><b>${integer(rows.length)}</b>`,'',key===target)).join(''):''}</div>
        <div class="atlas-leaf" aria-hidden="true">${icon('star')}</div>
      </div>
      <button class="book-cover" data-action="archive:book" aria-label="${open}" ${a.open?'inert':''}>
        <span class="atlas-jacket"><small>ECM–ELF　 ✦　 ${t('caption.factor_series')}</small>
          <span data-static data-art="cover" aria-hidden="true"></span>
          <b >${t('book.name')}</b><span>${caption}　/　${pad(groups.length)} ${t('archive.targets_label')} · ${integer(total)} ${t('archive.hits_label')}</span>
        </span><span class="atlas-lining">${icon('star')}</span>
      </button>
    </div>
    ${button('archive:book',a.open?close:open,'star',a.open?close:t('archive.open_volume'),'atlas-toggle')}
  </div>`;
}

function revealAtlasTab(tabs){
  const tab=tabs.querySelector('[aria-pressed=true]');
  if(tab){
    // The tab strip scrolls independently of the work area.
    if(tab.offsetTop<tabs.scrollTop)tabs.scrollTop=tab.offsetTop;
    else if(tab.offsetTop+tab.offsetHeight>tabs.scrollTop+tabs.clientHeight)tabs.scrollTop=tab.offsetTop+tab.offsetHeight-tabs.clientHeight;
    if(tab.offsetLeft<tabs.scrollLeft)tabs.scrollLeft=tab.offsetLeft;
    else if(tab.offsetLeft+tab.offsetWidth>tabs.scrollLeft+tabs.clientWidth)tabs.scrollLeft=tab.offsetLeft+tab.offsetWidth-tabs.clientWidth;
  }
}
function turnAtlas(direction){
  const shelf=$('.atlas-shelf.open');
  if(!shelf)return;
  revealAtlasTab(shelf.querySelector('.book-tabs'));
  if(!direction||motionMode()==='duty'||root.dataset.silent==='true'||stillFrame())return;
  const leaf=shelf.querySelector('.atlas-leaf');
  const angles=direction>0?[0,-94,-180]:[-180,-86,0];
  leaf.getAnimations().forEach(animation=>animation.cancel());
  leaf.animate(angles.map((angle,i)=>({transform:'rotateY('+angle+'deg)',opacity:[.92,1,0][i]})),
    {duration:430,easing:'cubic-bezier(.24,.64,.29,1)'});
}
function relatedResults(target){
  const a=archiveState;
  a.returnList={view:a.view,query:a.query,filter:a.filter,page:a.page,top:id('sheet').scrollTop,
    entries:id('sheet').querySelector('.entries')?.scrollTop,tabs:id('sheet').querySelector('.book-tabs')?.scrollTop,left:id('sheet').querySelector('.book-tabs')?.scrollLeft};
  Object.assign(a,{onlyTarget:target,view:'rows',query:'',filter:'all',page:0});
  id('sheet').scrollTop=0;
}
function releaseResults(){
  const a=archiveState,v=a.returnList;
  a.onlyTarget='';a.returnList=null;
  if(v)Object.assign(a,{view:v.view,query:v.query,filter:v.filter,page:v.page});
  draw();
  id('sheet').scrollTop=v?.top||0;
  for(const [key,cls] of [['entries','.entries'],['tabs','.book-tabs']]){
    const el=id('sheet').querySelector(cls);
    if(el&&v?.[key]!=null)el.scrollTop=v[key];
    if(el&&key==='tabs')el.scrollLeft=v?.left||0;
  }
}
async function archiveAction(value,extra){
  const a=archiveState;
  const record=a.rows.find(r=>r.id===Number(extra));
  if(value==='history'){openHistory(a.onlyTarget||(a.view==='factors'&&a.open?a.target:''),true);return}
  if(value==='lookup'){openHistory(extra);return}
  if(value==='import'){if(onDesktop())fileDialog('import');return}
  if(value==='source'){if(extra!==a.source)useArchive(extra);return}
  if(value==='clear'){
    if(extra!=='yes'){
      confirmWork(t('archive.clear_imports'),t('archive.confirm_remove_sources'),'archive:clear:yes');return;
    }
    await localCall('clear-imports','POST');closePopup();useArchive('workflow');return;
  }
  if(value==='original'||value==='export'){
    if(!onDesktop()||a.waiting||a.error)return;
    if(extra!=null&&!record)return;
    const ids=record?[record.id]:[...a.selected].sort((x,y)=>x-y);
    if(!ids.length)return;
    const raw=await localCall('original','POST',{revision:a.revision,source:a.source,ids});
    if(value==='original')await copyLines(raw);
    else downloadText('ecm-results.jsonl',raw);
    return;
  }
  if(value==='view'){
    if(a.onlyTarget&&extra!==a.view){releaseResults();if(a.view===extra)return}
    a.view=extra;id('sheet').scrollTop=0;
  }
  if(value==='digits')a.compact=!a.compact;
  if(value==='deselect')a.selected.clear();
  if(value==='reset')Object.assign(a,{query:'',filter:'all',page:0,onlyTarget:'',returnList:null,filterSource:0,selected:new Set()});
  if(value==='book'){
    a.open=!a.open;draw();
    if(a.open)turnAtlas(0);
    const focus=$(a.open?'.book-tabs [aria-pressed=true]':'.book-cover')||$('.atlas-toggle');
    focus?.focus({preventScroll:true});
    return;
  }
  if(value==='findAll')a.factorQuery='';
  if(value==='refresh'){await fetchArchive(true);return}
  if(value==='target'||value==='turn'){
    const groups=factorIndex(),previous=groups.findIndex(([name])=>name===a.target);
    const index=value==='target'?Number(extra):previous+(extra==='next'?1:-1);
    if(!a.open||!groups[index]||index===previous)return;
    a.target=groups[index][0];draw();turnAtlas(index-previous);
    return;
  }
  if(value==='related'&&a.target)relatedResults(a.target);
  if(value==='release'){releaseResults();return}
  if(value==='factor'&&record?.factors){await copyLines(record.factors);return}
  if(value==='sort'){id('sheet').scrollTop=0;a.desc=a.sort===extra?!a.desc:false;a.sort=extra;a.page=0}
  if(value==='next'||value==='prev'){a.page+=value==='next'?1:-1;id('sheet').scrollTop=0}
  if(value==='select'&&record){if(a.selected.has(record.id))a.selected.delete(record.id);else a.selected.add(record.id)}
  if(value==='all'){
    const rows=visibleResults().slice(a.page*80,(a.page+1)*80);
    const remove=rows.every(r=>a.selected.has(r.id));
    rows.forEach(r=>remove?a.selected.delete(r.id):a.selected.add(r.id));
  }
  if(value==='one'){
    const [key,slot]=extra.split('-').map(Number);
    const text=a.rows.find(r=>r.id===key)?.factors?.split(',')[slot];
    if(text)await copyLines(text);
    return;
  }
  if(value==='order'&&record){await openArchiveInGroupOrder(record.id);return}
  if(value==='row'&&record){
    modal('row',esc(record.target),`<section class="record-info">${archiveColumns.slice(0,-1).map(([k,name])=>pair(name(),['B1','B2','curves'].includes(k)?integer(record[k]):show(record[k]))).join('')}
      ${record.factors?`<div class="exact-factors"><small>${t('factors')} · ${record.factors.split(',').length}</small>
        ${record.factors.split(',').map((f,i)=>`<div><code>${esc(f)}</code>${button('archive:one:'+record.id+'-'+i,t('archive.copy_exact_number'),'copy',f.length+t('probability.result_digits'))}</div>`).join('')}</div>`:''}
      <small>${t('source')} #${record.source}　/　${t('archive.line')} ${record.line}　${esc(a.sources[record.source-1]?.path||'')}</small>
      <div class="record-actions">${canUseTools()&&record.status==='F'?button('archive:order:'+record.id,t('archive.analyze_factor_group_order'),'grid',t('archive.group_order')):''}
      ${onDesktop()?button('archive:original:'+record.id,t('copy_original_json_checksum'),'copy',t('archive.copy_json'))+
        button('archive:export:'+record.id,t('archive.export_record'),'download',t('archive.export_record')):''}
      ${button('archive:copy:'+record.id,t('archive.copy_row'),'copy',t('archive.copy_row'),'ink-button')}</div></section>`);
    return;
  }
  if(value==='copy'){
    const rows=record?[record]:a.rows.filter(r=>a.selected.has(r.id));
    const body=rows.map(r=>archiveColumns.map(([k])=>r[k]).join('\t')).join('\n');
    await copyLines(body);
  }
  draw();
}
document.addEventListener('input',e=>{
  if(e.target.id==='factorQuery'){archiveState.factorQuery=e.target.value;draw();turnAtlas(0)}
  if(e.target.id==='archiveQuery'){archiveState.query=e.target.value;archiveState.page=0;id('sheet').scrollTop=0;draw()}
});
document.addEventListener('change',e=>{
  if(e.target.id==='archiveSource'){id('sheet').scrollTop=0;archiveState.filterSource=Number(e.target.value);archiveState.page=0;archiveState.selected.clear();draw()}
  if(e.target.id==='archiveFilter'){id('sheet').scrollTop=0;archiveState.filter=e.target.value;archiveState.page=0;draw()}
});

// History is a separate dialog so closing it restores a queue record or log
// at the same scroll position. Only an unambiguous M identifier is linked.
function historyLink(text){
  if(!ui.preview&&!canUseTools())return '';
  const ids=new Set(String(text??'').match(/\bM[1-9]\d{0,19}\b/g));
  if(ids.size!==1)return '';
  const [target]=ids;
  return button('archive:lookup:'+target,t('archive.all_records_for_this_target')+' · '+target,'overview',t('archive.history'),'history-link');
}
function openHistory(target='',fromArchive=false){
  const a=archiveState,source=fromArchive?a.source:'workflow',epoch=ui.profile;
  const panel=document.createElement('dialog');
  panel.id='resultHistory';
  panel.setAttribute('aria-labelledby','historyTitle');
  document.body.append(panel);
  const inBook=fromArchive&&a.view==='factors';
  const select=(name,label,options)=>`<select name="${name}" aria-label="${label}">${options.map(([k,v])=>`<option value="${k}">${esc(v)}</option>`).join('')}</select>`;
  panel.innerHTML=`<div class="popup-top"><h2 id="historyTitle">${t('archive.full_history')}　/　${source==='workflow'?t('archive.current'):t('archive.imports')}</h2>
    ${button('dismiss',t('window.close'),'close')}</div>
    <form class="history-fields">
      <input name="target" aria-label="${t('archive.exact_target')}" placeholder="${t('archive.exact_target_m18131')}" maxlength="256">
      <input name="factor" aria-label="${t('archive.factor_digits')}" placeholder="${t('archive.factor_digits')}" maxlength="4096" inputmode="numeric" pattern="[0-9]*">
      ${select('status',t('status'),[['',t('archive.any_status')],['F',t('archive.found_label')],['NF',t('archive.no_factor')],['P','P'],['C','C']])}
      ${select('stage',t('stage'),[[0,t('archive.any_stage')],[1,t('common.stage1')],[2,t('common.stage2')]])}
      ${select('file',t('source'),[[0,t('archive.any_source')]])}
      <button type="submit" class="ink-button">${icon('search')}${t('search')}</button>
      ${button('clear',t('archive.clear_filters_label'),'refresh',t('archive.reset'))}
    </form><div class="history-scroll"></div><div class="page-controls" aria-live="polite"></div>`;
  const form=panel.querySelector('form'),list=panel.querySelector('.history-scroll'),footer=panel.querySelector('.page-controls');
  const field=name=>form.elements.namedItem(name);
  field('target').value=target;
  field('status').value=inBook?'F':'';
  let filters,page=0,serial=0,revision,rows=[],file=fromArchive?a.filterSource:0;
  function display(data){
    const changed=revision!=null&&revision!==data.revision;
    revision=data.revision;rows=data.rows;
    const files=field('file');
    if(files.options.length!==data.files+1){
      files.length=1;
      for(let i=1;i<=data.files;i++){
        const path=fromArchive?a.sources[i-1]?.path:'';
        files.add(new Option('#'+i+(path?' · '+path.split(/[\\/]/).pop():''),String(i)));
      }
      files.value=String(file<=data.files?file:0);
    }
    const pages=Math.max(1,Math.ceil(data.total/80));
    footer.innerHTML=`<span>${t('archive.matches_label')} <b>${integer(data.total)}</b>　${t('worker.hits')} <b>${integer(data.hits)}</b></span>
      ${changed?`<small>${t('archive.source_updated_first_page')}</small>`:''}<div class="spacer"></div>
      ${button('prev',t('archive.previous'),'prev','','',null,!page)}
      <input aria-label="${t('archive.page')}" type="number" min="1" max="${pages}" value="${page+1}"> / ${integer(pages)}
      ${button('next',t('archive.next'),'next','','',null,page+1>=pages)}`;
    list.innerHTML=rows.length?`<table><thead><tr>${[t('pn.target'),t('status'),'B1 / B2',t('common.curves'),t('factors'),t('time'),t('archive.file_line')].map(s=>`<th>${s}</th>`).join('')}</tr></thead><tbody>
      ${rows.map((r,i)=>`<tr class="${r.status==='F'?'found':''}">
        <td><b>${show(r.target)}</b><small>${archiveValue(r,'model')}</small></td>
        <td>${show(r.status)} · ${archiveValue(r,'stage')}</td>
        <td title="${esc(r.B1)} / ${esc(r.B2)}">${archiveBound(r.B1)} / ${archiveBound(r.B2)}</td>
        <td>${integer(r.curves)}</td><td>${r.factors?`<details><summary>${archiveValue(r,'factors')}</summary>${r.factors.split(',').map((f,n)=>`<div><code>${esc(f)}</code>${button('copy:'+i+':'+n,t('archive.copy_exact_number'),'copy')}</div>`).join('')}</details>`:dash}</td>
        <td>${show(r.timestamp)}</td><td>#${integer(r.source)} / ${integer(r.line)}</td></tr>`).join('')}</tbody></table>`:
      empty(t('archive.no_matches'),t('archive.check_the_target_or_clear_filters'));
    list.scrollTop=0;
    footer.querySelector('input').onchange=e=>{if(e.target.value&&e.target.checkValidity())load(+e.target.value-1)};
  }
  async function load(n){
    const token=++serial;
    const current=()=>panel.open&&token===serial&&epoch===ui.profile;
    footer.textContent=t('archive.searching');
    try{
      let data;
      if(ui.preview){
        const all=reviewArchive().rows.reverse().filter(r=>(!filters.target||filters.target===r.target)&&
          (!filters.status||r.status===filters.status)&&(!+filters.stage||+filters.stage===r.stage)&&
          (!+filters.file||+filters.file===r.source)&&r.factors.includes(filters.factor));
        data={rows:all.slice(n*80,n*80+80),total:all.length,hits:all.filter(r=>r.status==='F').length,files:1};
      }else data=await toolCall('history','POST',{source,...filters,page:n});
      if(!current())return;
      if(n&&revision!==data.revision)return load(0);
      page=n;display(data);
    }catch(err){
      if(current()){list.replaceChildren();footer.textContent=err.message}
    }
  }
  function searchHistory(){
    filters=Object.fromEntries(new FormData(form));
    filters.target=filters.target.trim().replace(/^m(?=\d+$)/,'M');
    filters.file=String(file);
    revision=undefined;load(0);
  }
  field('file').onchange=e=>{file=+e.target.value};
  form.onsubmit=e=>{e.preventDefault();searchHistory()};
  panel.onkeydown=e=>e.stopPropagation();
  panel.onclose=()=>panel.remove();
  panel.onclick=e=>{
    e.stopPropagation();
    const [key,i,n]=e.target.closest('[data-action]')?.dataset.action.split(':')||[];
    if(key==='dismiss'||e.target===panel)panel.close();
    if(key==='clear'){form.reset();file=0;searchHistory()}
    if(key==='prev'||key==='next')load(page+(key==='prev'?-1:1));
    if(key==='copy')copyLines(rows[i].factors.split(',')[n]);
  };
  panel.showModal();searchHistory();
}
