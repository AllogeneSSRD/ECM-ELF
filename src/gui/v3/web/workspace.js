// Workflows use stable option names internally. Field spelling, help, ranges
// and defaults come from the same config schema used by the TOML parser.
const fieldID=f=>f.table+'.'+f.key;
const editor={group:'general',scope:0,query:'',focus:'',scopes:new Map(),changes:new Map(),
  pending:new Set(),saving:false,error:'',version:null};
const desktopOnly=()=>!onDesktop()&&!ui.preview;
const flowReady=()=>ui.preview||ui.snapshot.workflow===true;
const keyFor=(f,n=editor.scope)=>n+':'+fieldID(f);
const generalKeys=['shared.workflow_worker_count','gui.exe','gui.stage2_exe','gui.priority','gui.graceful_stop_ms',
  'gui.stage2_timing_source','gui.stage2_timing_profile'];
function fieldName(f){return editor.scope?f.local:f.name}
const fieldTitle=f=>languageText('field.'+fieldID(f)+(fieldName(f)===f.key?'':'.'+fieldName(f)));
const fieldDoc=f=>languageText('doc.'+fieldID(f));
function flowGroups(){
  return [
    editor.scope?['worker',t('workflow.worker'),'stack']:['general',t('workflow.general'),'style'],
    ['shared',t('shared'),'grid'],['stage1',t('common.stage1'),'overview'],['stage2',t('common.stage2'),'bars'],
    ...editor.scope?[]:[['schedule',t('workflow.schedule'),'clock'],['web',t('workflow.web_access'),'browser']]
  ];
}
function fieldGroup(f){
  if(f.table==='gui'){
    if(f.key.startsWith('web_'))return 'web';
    if(f.key==='pause_schedule')return 'schedule';
    return 'general';
  }
  if(f.table==='workers.1')return 'worker';
  return generalKeys.includes(fieldID(f))?'general':f.table;
}
function visibleFields(){
  const query=editor.query.trim().toLowerCase();
  return workflowFields.filter(f=>{
    if(editor.scope?(f.globalOnly||f.table==='gui'):f.table==='workers.1')return false;
    if(editor.changedOnly&&!editor.changes.has(keyFor(f)))return false;
    if(query)return [fieldName(f),fieldTitle(f),f.key,fieldDoc(f),...fieldTranslations(f)].join(' ').toLowerCase().includes(query);
    return editor.changedOnly||fieldGroup(f)===editor.group;
  }).sort((a,b)=>generalKeys.indexOf(fieldID(a))-generalKeys.indexOf(fieldID(b)));
}
function resetWorkspace(){
  Object.assign(editor,{changedOnly:false,group:'general',scope:0,focus:'',query:'',error:'',version:null,saving:false});
  editor.changes.clear();editor.scopes.clear();editor.pending.clear();
  resetArchive();resetKit();resetBoard();
}
async function loadScope(n){
  if(editor.pending.has(n)||editor.scopes.has(n))return;
  const profile=ui.profile;
  editor.pending.add(n);
  try{
    let values={};
    if(onDesktop()&&flowReady()){
      const data=await localCall('settings','GET',{worker:n});
      if(profile!==ui.profile||data.epoch!==profile)return;
      editor.version=data.version;
      values=data.values;
    }else if(ui.preview){
      if(n){const w=workers().find(w=>w.id===n);values={'workers.1.name':w?.name||'','workers.1.hardware':w?.target||'auto'}}
      else values={'shared.workflow_worker_count':String(workers().length),'gui.web_bind':'127.0.0.1'};
    }
    editor.scopes.set(n,values);
  }catch(e){if(profile===ui.profile)editor.error=e.message}
  finally{if(profile===ui.profile){editor.pending.delete(n);if(ui.zone==='workflow')draw()}}
}
function baseValue(f,n=editor.scope){
  const id=fieldID(f);
  const value=editor.scopes.get(n)?.[id]??(n?editor.changes.get(keyFor(f,0))?.value??editor.scopes.get(0)?.[id]:null)??f.value;
  if(f.kind==='bool'||f.kind==='bool|string'&&value!=='auto')return /^(?:1|true|on|yes)$/i.test(String(value))?'true':'false';
  return String(value??'');
}
const valueOfField=f=>editor.changes.get(keyFor(f))?.value??baseValue(f);
const busyFlow=()=>!!ui.snapshot.busy;
const editable=f=>!desktopOnly()&&flowReady()&&editor.scopes.has(editor.scope)&&!editor.saving&&(!busyFlow()||f.key==='pause_schedule');
function setField(f,v){
  if(!editable(f))return;
  const key=keyFor(f);
  if(v===baseValue(f))editor.changes.delete(key);
  else editor.changes.set(key,{worker:editor.scope,id:fieldID(f),value:v});
  editor.error='';
  editor.focus=fieldID(f);
}
function workflowName(){
  const path=ui.snapshot.local?.path||'';
  return button('work:edit',path||t('workflow.choose_workflow'),'queue',
    `<span>${esc(path.split(/[\\/]/).at(-1)||t('workflow.choose_workflow'))}</span>`,'file-badge',ui.zone==='workflow');
}
function welcomePage(){
  const choose=t('workflow.choose_workflow');
  return `<div class="welcome" data-key="welcome"><div class="welcome-icon">${mark}</div>
    <small>ECM-ELF　 /　 ${t('caption.workflow')}</small>
    <h2>${t('workflow.open_a_workflow')}</h2>
    <p>${t('workflow.choose_file_hint')}</p>
    ${ui.snapshot.local?.load_error?`<p class="work-error">${esc(ui.snapshot.local.load_error)}</p>`:''}
    <div class="welcome-actions">${button('work:new',t('workflow.new_workflow'),'queue',t('workflow.new'))}
    ${button('work:open',choose,'open',choose,'ink-button')}</div>
    <small>${t('workflow.autostart_hint')}</small></div>`;
}
function workspaceBanner(){
  const config=ui.zone==='workflow';
  const file=ui.snapshot.local?.path||'';
  const items=config?
    summaryItem(t('workflow.scope'),editor.scope?'W'+pad(editor.scope):t('workflow.global'),'on')+
    summaryItem(t('common.worker'),workers().length)+summaryItem(t('workflow.pending'),editor.changes.size,editor.changes.size?'care':''):
    archiveCounters();
  return `<div class="sheet-title"><b>${config?'04':'03'}</b><div><small>// ${config?t('caption.workflow'):t('caption.archive')}</small>
     <h1>${config?t('nav.workflow'):t('nav.archive')}</h1></div></div>
    <div class="counters">${items}</div>
    <div data-key="art-${pref.theme}" class="visual">${pref.theme==='day'?hexArt:starArt}</div>
    <div class="file-block"><small>${ui.preview?t('caption.preview'):native?t('caption.local_workspace'):t('caption.browser')}</small>
    <strong title="${esc(file)}">${esc(file.split(/[\\/]/).at(-1)||(ui.preview?'ecm.toml':native?t('workflow.no_workflow'):t('workflow.remote')))}</strong></div>`;
}
function workspaceTabs(){
  if(ui.zone==='archive')return archiveTabs();
  const line=flowGroups().map(([key,label,glyph],i)=>button('edit:group:'+key,label,glyph,
    `<small>04.${i+1}</small>${label}`,'view-tab',editor.group===key&&!editor.query&&!editor.changedOnly)).join('');
  return `<div class="tabs">${line}</div><div class="spacer"></div>${workflowFiles()}`;
}
function workflowFiles(){
  const open=t('open_workflow'),reload=t('workflow.reload');
  return onDesktop()?`<div class="utilities file-actions">
      ${button('work:new',t('workflow.new_workflow'),'queue',`<span>${t('workflow.new')}</span>`,'',null,busyFlow()||editor.saving)}
      ${button('work:duplicate',t('workflow.save_workflow_as'),'copy',`<span>${t('workflow.save_as')}</span>`,'',null,!flowReady()||busyFlow()||editor.saving)}
      ${button('work:reload',reload,'refresh',`<span>${reload}</span>`,'',null,!flowReady()||busyFlow()||editor.saving)}
      ${button('work:open',open,'open',`<span>${open}</span>`,'',null,busyFlow()||editor.saving)}</div>`:'';
}
function canSave(){
  return editor.changes.size&&!editor.saving&&(!busyFlow()||[...editor.changes.values()].every(v=>v.id==='gui.pause_schedule'));
}
function workspaceTools(){
  const compact=workbenchLayout()!=='original';
  if(ui.zone==='archive'){
    const actions=compact?`${archiveActions()}<div class="inline-stats">${archiveCounters()}</div>`:'';
    return actions+archiveTools();
  }
  const save=ui.preview?t('workflow.apply_demo'):t('workflow.save_changes');
  const scope=`<select id="scope" aria-label="${t('workflow.scope_label')}">
     <option value="0">${t('workflow.global_settings')}</option>
     ${workers().map(w=>`<option value="${w.id}" ${w.id===editor.scope?'selected':''}>${workerNo(w)} · ${esc(w.name||deviceName(w))}</option>`).join('')}</select>`;
  const saveButton=button('edit:save',save,'check',save+(editor.changes.size?' · '+editor.changes.size:''),'ink-button',null,!canSave());
  const discard=button('edit:discard',t('workflow.discard_changes'),'restore',t('workflow.reset'),'',null,!editor.changes.size||editor.saving);
  const note=desktopOnly()?`<span class="workspace-note defaults-note">${t('workflow.defaults_only_edit_on_desktop')}</span>`:
    busyFlow()?`<span class="workspace-note busy-note">${t('workflow.busy_hint')}</span>`:'';
  const find=search('fieldSearch',editor.query,t('search_settings'));
  const modified=desktopOnly()?'':button('edit:modified',t('workflow.modified_settings_in_this_scope'),'edit',t('workflow.modified'),'',!!editor.changedOnly);
  const docs=button('reference',t('workflow.documentation'),'panel',t('workflow.docs'),'',pref.showReference);
  const space='<div class="spacer"></div>';
  if(compact)return (desktopOnly()?'':saveButton+discard+workflowFiles()+scope)+note+space+find+modified+docs;
  return (desktopOnly()?'':scope)+find+modified+space+note+(desktopOnly()?'':discard+saveButton)+docs;
}

function multipleOptions(f){
  const match=/^\[([\w.+-]+(?:\|[\w.+-]+)+)\],\.\.\.$/.exec(f.domain);
  return match?match[1].split('|'):[];
}
function optionsFor(f){
  if(f.kind==='bool|string')return ['auto','true','false'];
  if(f.key==='priority'&&f.table==='shared')return ['file_order','stage1_first','stage2_first'];
  if(f.kind==='string_array'||!(/^\[[\w.+-]+(?:\|[\w.+-]+)+\]$/.test(f.domain))||f.domain.includes('..'))return [];
  return f.domain.slice(1,-1).split('|').map(o=>o==='empty'?'':o);
}
const enumName=k=>({
  idle:t('message.idle'),below_normal:t('workflow.below_normal'),normal:t('normal'),
  above_normal:t('workflow.above_normal'),high:t('workflow.high'),auto:t('worker.auto'),
  cpu:'CPU',gpu:'GPU',npu:'NPU',cuda:'CUDA',opencl:'OpenCL',true:t('workflow.on'),false:t('workflow.off'),
  driver:t('workflow.driver'),backend:t('go.backend'),memory:t('worker.memory_commit'),environment:t('workflow.environment'),
  stage1:t('common.stage1'),stage2:t('common.stage2'),none:t('workflow.none'),'ecm-elf':'ECM-ELF',prime95:'Prime95',previous:t('worker.previous'),tune:t('workflow.profile'),
  file_order:t('workflow.file_order'),stage1_first:t('workflow.stage_1_first'),stage2_first:t('workflow.stage_2_first'),
  off:t('workflow.off'),'':t('workflow.unset')
})[k]||k;
function controlFor(f){
  const v=valueOfField(f),key=fieldID(f),label=fieldTitle(f);
  const disabled=editable(f)?'':' disabled';
  const attrs=`data-option="${key}" aria-label="${esc(label)}"${disabled}`;
  if(f.kind==='bool'){
    const checked=v==='true';
    return `<button type="button" role="switch" aria-checked="${checked}" class="switch" data-action="edit:toggle:${key}" ${attrs}>
      <i></i><span>${checked?t('workflow.on'):t('workflow.off')}</span></button>`;
  }
  if(f.key==='pause_schedule'){
    let lines;
    try{lines=JSON.parse(v).join('\n')}catch{lines=v}
    return `<textarea ${attrs} rows="7" spellcheck="false" placeholder="#1, Mon-Fri, 08:30-09:00">${esc(lines)}</textarea>`;
  }
  const multiple=multipleOptions(f);
  if(multiple.length){
    const active=v.split(',').map(s=>s.trim());
    return `<div class="seg field-seg multi" role="group" aria-label="${esc(label)}">${multiple.map((option,i)=>
      button('edit:multi:'+key+'/'+i,enumName(option),'',esc(enumName(option)),'',active.includes(option),!!disabled)).join('')}</div>`;
  }
  const values=optionsFor(f);
  if(values.length&&(!v||values.includes(v))&&values.length<=4&&values.every(s=>s.length<=12)){
    return `<div class="seg field-seg">${values.map((option,i)=>
      button('edit:choice:'+key+'/'+i,enumName(option),'',esc(enumName(option)),'',v===option,!!disabled)).join('')}</div>`;
  }
  if(values.length&&f.kind!=='string|string_array'){
    if(!values.includes(v))values.push(v);
    return `<select ${attrs}>${values.map(option=>`<option value="${esc(option)}" ${v===option?'selected':''}>${esc(enumName(option))}</option>`).join('')}</select>`;
  }
  const number=['int','u32','u64','i64','double','float'].includes(f.kind);
  const small=number&&f.kind!=='u64'&&Number.isFinite(f.lower)&&Number.isFinite(f.upper)&&f.upper-f.lower<=256&&Number.isInteger(f.lower)&&Number.isInteger(f.upper)&&f.kind==='int';
  const slider=small?`<input type="range" data-slider="${key}" min="${f.lower}" max="${f.upper}" value="${esc(v)}" aria-label="${esc(label)}"${disabled}>`:'';
  return `${slider}<input type="${number&&f.kind!=='u64'?'number':'text'}" ${attrs} value="${esc(v)}" spellcheck="false" autocomplete="off"
      ${number?`inputmode="decimal" step="${['float','double'].includes(f.kind)?'any':'1'}" ${f.lower!=null?'min="'+f.lower+'"':''} ${f.upper!=null?'max="'+f.upper+'"':''}`:''}
      placeholder="${esc(f.value||t('workflow.default'))}">`;
}
function fieldReadout(f,v){
  if(f.kind==='bool')return enumName(v);
  if(!/^\d+$/.test(v)||!['int','u32','u64','i64'].includes(f.kind))return v;
  if(/(^|_)b[12]$/.test(f.key))return boundText(v);
  if(/(^|_)(sigma|id|port|exponent|device|index)$/.test(f.key))return v;
  return v.replace(/\B(?=(\d{3})+(?!\d))/g,',');
}
function fieldDocPanel(f){
  if(!f)return '';
  const path=editor.scope?'worker.'+editor.scope:f.section;
  const inherited=editor.scope&&!editor.scopes.get(editor.scope)?.hasOwnProperty(fieldID(f))&&f.table!=='workers.1';
  const stored=Object.hasOwn(editor.scopes.get(editor.scope)||{},fieldID(f));
  const current=editor.changes.has(keyFor(f))?t('workflow.modified_label'):desktopOnly()?t('workflow.reference'):
    stored?t('workflow.in_file'):inherited?t('workflow.inherited'):t('workflow.default_label');
  const v=valueOfField(f),readout=fieldReadout(f,v);
  const doc=fieldDoc(f).replaceAll('GUI v2','GUI');
  const domain=f.kind==='bool'?t('workflow.on_off'):
    f.lower!=null&&f.upper!=null&&/^<x:[ZR],-?\d+\.\.-?\d+>$/.test(f.domain)?
      f.lower+' – '+f.upper:f.domain;
  return `<small class="ref-label">${icon('help')} ${t('caption.field_reference')}　 /　 ${esc(f.kind)}</small>
    <h2>${esc(fieldTitle(f))}</h2><code>[${esc(path)}] <b>${esc(fieldName(f))}</b></code>
    ${['bool','int','u32','u64','i64','double','float'].includes(f.kind)?`<div class="doc-value"><small>${t('workflow.current')}</small>
      <b title="${esc(v)}">${show(readout)}</b>${editor.changes.has(keyFor(f))?`<small>${t('workflow.original')}　${show(fieldReadout(f,baseValue(f)))}</small>`:''}</div>`:''}
    <p>${esc(doc)}</p>
    <dl><dt>${t('workflow.domain')}</dt><dd>${esc(domain)}</dd>
       <dt>${t('workflow.default_value')}</dt><dd>${f.value===''?t('workflow.empty'):esc(fieldReadout(f,String(f.value)))}</dd>
       <dt>${t('workflow.source')}</dt><dd>${current}</dd></dl>
    ${f.key==='pause_schedule'?`<div class="doc-note">${t('workflow.schedule_example')}<code>#1, Mon-Fri, 08:30-09:00</code></div>`:''}
    ${f.key.startsWith('web_')?`<div class="doc-note">${t('workflow.web_bind_hint')}</div>`:''}
    <small class="doc-foot">ECM.TOML ${editor.version?' / V'+editor.version:''}　 ·　 ${esc(fieldName(f))}</small>`;
}
function workspaceBody(){
  if(ui.zone==='archive')return archiveBody();
  if(!flowReady()&&onDesktop())return welcomePage();
  if(!editor.scopes.has(editor.scope)||!editor.scopes.has(0)){
    return editor.error?`<div role="alert" class="work-error">${esc(editor.error)}</div>`:
      empty(t('workflow.reading_settings'));
  }
  const fields=visibleFields();
  const focus=fields.find(f=>fieldID(f)===editor.focus)||fields[0];
  const tag=flowGroups().find(([k])=>k===editor.group)?.[1];
  const web=onDesktop()&&editor.group==='web'&&!editor.query;
  const block=`<div class="editor-head"><h3>${editor.changedOnly?t('workflow.modified_label'):editor.query?t('workflow.matches'):tag}<small> / ${fields.length}</small></h3>
    <span class="spacer"></span>
    ${web?button('service:show',t('workflow.access'),'browser',t('workflow.service_token'),'ink-button'):''}
    <small>${editor.scope?'[worker.'+editor.scope+']':t('workflow.global_label')}</small></div>`;
  const entries=fields.map(f=>{
    const key=fieldID(f);
    const modified=editor.changes.has(keyFor(f));
    const v=valueOfField(f),hint=fieldReadout(f,v);
    const changed=modified?button('edit:undo:'+key,t('workflow.revert_field'),'restore','','undo-field'):`<i></i>`;
    return `<div data-key="${keyFor(f)}" data-field="${key}" class="field-row ${f===focus?'current':''} ${modified?'modified':''} ${f.key==='pause_schedule'?'rules':''}">
      <button class="field-label" data-action="edit:focus:${key}"><strong>${esc(fieldTitle(f))}</strong>
      <small>${esc(fieldName(f))}</small></button><div class="field-control">${controlFor(f)}${hint!==v&&f.kind!=='bool'?`<output class="field-hint" title="${esc(v)}">${esc(hint)}</output>`:''}</div>${changed}</div>`;
  }).join('');
  return `<div class="editor" data-key="editor-${editor.scope}">
    <div class="reference" id="reference">${fieldDocPanel(focus)}</div>
    ${resizeHandle('referenceWidth')}
    <section class="controls">${block}
    ${editor.error?`<div class="work-error" role="alert">${esc(editor.error)}</div>`:''}
    ${web?serviceStrip():''}
    ${entries||empty(t('workflow.no_matching_settings'))}
    </section></div>`;
}
function chooseScope(scope){
  editor.scope=scope;
  editor.group=scope?'worker':'general';editor.changedOnly=false;editor.query='';editor.focus='';editor.error='';
  loadScope(scope);if(scope)loadScope(0);
  draw();id('sheet').scrollTop=0;
}
function fieldBy(id){return workflowFields.find(f=>fieldID(f)===id)}
function highlightField(key){
  if(editor.focus===key&&$('.editor .current')?.dataset.field===key)return;
  editor.focus=key;
  const f=fieldBy(key);
  if(!f||!id('reference'))return;
  $('.editor .current')?.classList.remove('current');
  $('.editor [data-field="'+key+'"]')?.classList.add('current');
  put('reference',fieldDocPanel(f));id('reference').scrollTop=0;
}
function showEditError(message){
  if(message.includes('changed externally')){
    message=t('workflow.external_change');
  }else{
    for(const [source,label] of [
      ['Invalid pause rule #',t('workflow.invalid_pause_rule')],
      ['Out of range',t('workflow.out_of_range')],
      ['Expected a finite number.',t('workflow.expected_a_finite_number')],
      ['Use a numeric IPv4 or IPv6 address.',t('workflow.invalid_ip')]
    ]){
      if(message.includes(source)){message=message.replace(source,()=>label);break}
    }
  }
  editor.error=message;
  draw();
  if(ui.zone==='workflow')$('.work-error')?.scrollIntoView({block:'nearest'});
  else toast(message);
}
async function saveEdits(){
  if(!canSave())return;
  const edits=Array.from(editor.changes.values());
  editor.saving=true;editor.error='';draw();
  try{
    if(ui.preview){
      for(const e of edits)editor.scopes.get(e.worker)[e.id]=e.value;
      editor.changes.clear();toast(t('workflow.demo_updated_no_file_written'));
      return;
    }
    const scope=editor.scope,group=editor.group,focus=editor.focus,query=editor.query;
    await localCall('save','POST',{edits});
    editor.changes.clear();editor.scopes.clear();
    // Native messages return in order. Always await the post-save snapshot,
    // including when a periodic read is already in flight.
    const onPage=ui.zone==='workflow';
    receive(await json('/api/workers'));
    editor.query=query;editor.group=group;editor.scope=scope<=workers().length?scope:0;
    if(!editor.scope&&editor.group==='worker')editor.group='general';
    editor.focus=focus;
    if(onPage)moveToZone('workflow');
    toast(t('workflow.workflow_saved'));
  }catch(e){showEditError(e.message)}
  finally{editor.saving=false;draw()}
}
function inputField(el){
  const f=fieldBy(el.dataset.slider||el.dataset.option);
  if(!f||!editable(f))return;
  let v=el.value;
  if(f.key==='pause_schedule')v=JSON.stringify(v.split(/\r?\n/).map(line=>line.trim()).filter(Boolean));
  setField(f,v);
  if(el.dataset.slider)el.parentElement.querySelector('[data-option]').value=v;
  else if(el.parentElement.querySelector('[data-slider]'))el.parentElement.querySelector('[data-slider]').value=v;
  draw();
}
document.addEventListener('focusin',e=>{
  const row=e.target.closest('[data-field]');
  if(row)highlightField(row.dataset.field);
});
document.addEventListener('input',e=>{
  const el=e.target;
  if(el.id==='fieldSearch'){editor.query=el.value;editor.focus='';draw();id('sheet').scrollTop=0}
  if(el.matches('input[data-option],textarea[data-option],[data-slider]'))inputField(el);
});
document.addEventListener('change',e=>{
  const el=e.target;
  if(el.id==='scope')chooseScope(Number(el.value));
  if(el.matches('select[data-option]'))inputField(el);
});
document.addEventListener('keydown',e=>{
  if(ui.zone!=='workflow'||!e.ctrlKey||e.key.toLowerCase()!=='s'||popup.open)return;
  e.preventDefault();saveEdits();
});

function modal(type,title,body){
  if(!popup.open)focusBefore=document.activeElement;
  clearCursor();ui.dialog=type;
  popup.dataset.page=type;popup.setAttribute('aria-label',title);
  put(popup,`<div class="popup-top"><h2>${title}</h2>${button('closePopup',t('window.close'),'close')}</div>${body}`);
  if(!popup.open)popup.showModal();
}
function confirmWork(title,description,action){
  modal('workConfirm',title,`<p>${description}</p><div class="confirm-actions">
    ${button('closePopup',t('pn.cancel'),'',t('pn.cancel'))}
    ${button(action,title,'check',title,'ink-button')}</div>`);
}
function serviceStrip(){
  const item=ui.snapshot.local||{};
  return `<div class="service-state"><i class="${item.url?'lit':''}"></i>
     <strong>${item.no_web?t('workflow.disabled_on_launch'):item.url?t('workflow.listening'):t('workflow.offline')}</strong>
     <span>${esc(item.url||item.web_error)}</span></div>`;
}
function openService(){
  if(!onDesktop())return;
  const item=ui.snapshot.local||{};
  const mode=item.url?t('workflow.stop_service'):t('workflow.start_service');
  const bind=editor.scopes.get(0)?.['gui.web_bind']||'0.0.0.0';
  const port=editor.scopes.get(0)?.['gui.web_port']||'32500';
  const note=t('workflow.web_access_hint');
  const body=`<div class="access">${serviceStrip()}<p>${note}</p>
    <div class="address"><strong>${t('workflow.bind_address')}</strong><code>${esc(bind)}　/　${esc(port)}</code>
    ${button('work:web',t('workflow.configure'),'style',t('workflow.configure'))}</div>
    ${item.url?`<div class="token-row"><input type="password" id="accessToken" readonly aria-label="${t('workflow.token')}" placeholder="••••••••••••••••">
       ${button('service:reveal',t('workflow.show_or_hide'),'lock')}
       ${button('service:copy',t('workflow.copy_token'),'copy',t('copy_preview'))}
       ${button('service:rotate',t('workflow.rotate_token'),'refresh')}</div>`:''}
    <div class="confirm-actions">
    ${button('service:'+(item.url?'off':'on'),mode,item.url?'stop':'play',mode,'',null,item.no_web||!flowReady())}
    ${button('browser',t('workflow.open_browser'),'browser',t('workflow.open_browser'),'ink-button',null,!item.url)}
    </div></div>`;
  modal('access',t('workflow.browser_access'),body);
  if(!editor.scopes.has(0)&&flowReady()&&!editor.pending.has(0))loadScope(0).then(()=>{
    if(ui.dialog==='access'&&editor.scopes.has(0))openService();
  });
}
function workspaceBack(){
  if(ui.zone==='archive'&&archiveState.onlyTarget){releaseResults();return}
  if(ui.zone==='archive'&&archiveState.view==='factors'&&archiveState.open){archiveAction('book');return}
  if(ui.zone==='workflow'&&(editor.query||editor.changedOnly)){editor.query='';editor.changedOnly=false;draw();return}
  moveToZone('workers');
}
async function workspaceAction(name,value,extra){
  try{
    if(name==='archive'){await archiveAction(value,extra);return}
    if(name==='console'){openConsole(Number(value),extra||'raw');return}
    if(name==='logs'){await logAction(value,extra);return}
    if(name==='closeMode'){
      ui.snapshot.local=await localCall('close','POST',{mode:value});
      if(ui.dialog==='settings')openPopup('settings');return;
    }
    if(name==='service'){
      if(value==='show'){openService();return}
      if(value==='rotate'){
        confirmWork(t('workflow.rotate_token'),t('workflow.reset_sessions_warning'),'service:reset');return;
      }
      if(value==='copy'||value==='reveal'){
        const item=id('accessToken');
        if(value==='reveal'&&item.type==='text'){item.value='';item.type='password';return}
        const token=await localCall('token');
        if(value==='copy'){await navigator.clipboard.writeText(token);toast(t('workflow.token_copied'))}
        else if(ui.dialog==='access'){item.type='text';item.value=token}
        return;
      }
      const state=await localCall(value==='reset'?'token/reset':'web/'+value,'POST');
      ui.snapshot.local=state;if(ui.dialog==='access'||ui.dialog==='workConfirm')openService();draw();schedule(0);return;
    }
    if(name==='work'){
      if(value==='worker'){closePopup();moveToZone('workflow');chooseScope(Number(extra));return}
      if(value==='edit'||value==='web'){
        closePopup();moveToZone('workflow');
        if(value==='web'){chooseScope(0);editor.group='web';draw()}
        return;
      }
      if(editor.changes.size&&!extra&&value!=='duplicate'){
        confirmWork(t('workflow.discard_pending_changes'),t('workflow.discard_draft_warning'),'work:'+value+':yes');return;
      }
      closePopup();
      if(value==='new'||value==='duplicate'){fileDialog(value);return}
      const state=await localCall(value,'POST');
      if(state){receive(await json('/api/workers'));draw();toast(t('workflow.workflow_loaded'))}
      return;
    }
    if(name==='edit'){
      if(value==='save'){await saveEdits();return}
      if(value==='modified'){editor.changedOnly=!editor.changedOnly;editor.focus='';id('sheet').scrollTop=0}
      if(value==='group'){editor.changedOnly=false;editor.query='';editor.group=extra;editor.focus='';id('sheet').scrollTop=0}
      if(value==='discard'){
        if(!extra){confirmWork(t('workflow.discard_changes_label'),t('workflow.discard_all_unsaved_edits'),'edit:discard:yes');return}
        closePopup();editor.changes.clear();editor.error='';
        id('sheet').replaceChildren();markupCache.delete(id('sheet'));
      }
      if(value==='focus')highlightField(extra);
      if(value==='undo'){
        const f=fieldBy(extra);editor.changes.delete(keyFor(f));editor.error='';
        const row=$('[data-field="'+extra+'"]');if(row)row.remove();
        markupCache.delete(id('sheet'));
      }
      if(value==='toggle'){const f=fieldBy(extra);setField(f,valueOfField(f)==='true'?'false':'true')}
      if(value==='choice'){const [k,i]=extra.split('/'),f=fieldBy(k);setField(f,optionsFor(f)[Number(i)])}
      if(value==='multi'){
        const [k,i]=extra.split('/'),f=fieldBy(k),options=multipleOptions(f);
        const active=new Set(valueOfField(f).split(',').map(v=>v.trim()).filter(Boolean));
        const current=options[Number(i)];
        if(active.has(current))active.delete(current);else active.add(current);
        setField(f,[...active].join(','));
      }
      draw();
    }
  }catch(e){
    if(popup.open){
      const warning=popup.querySelector('.work-error')||document.createElement('p');
      warning.className='work-error';warning.textContent=e.message;popup.append(warning);
    }else showEditError(e.message);
  }
}
