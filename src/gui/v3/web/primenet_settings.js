// PrimeNet owns its settings transaction. The workflow editor contributes
// schema help, layout and the splitter, but never handles the login ID.
const pnSections=[
  ['identity','pnset.identity','globe',[
    ['transport','pnset.transport'],['user','field.shared.user'],
    ['user_id','pnset.login'],['computer','field.shared.computer']]],
  ['sync','pnset.sync','network',[
    ['communication_mode','primenet.communication_policy'],['keep_running','primenet.keep_running_after_exit'],
    ['checkin_hours','primenet.checkin_hours'],['prp_checkin_minutes','primenet.prp_checkin_min'],
    ['computer_update_hours','primenet.computer_update_hours']]],
  ['jobs','pnset.jobs','queue',[
    ['auto_fetch','primenet.auto_fetch'],['work_preference','pn.work_preference'],
    ['assignment_guard','pn.assignment_guard'],['max_assignments','primenet.max_assignments'],
    ['work_cache_hours','primenet.work_cache_hours'],['stage2_backlog_guard','primenet.stage_2_backlog_guard'],
    ['stage2_backlog_hours','primenet.stage_2_backlog_hours'],['min_exponent','primenet.min_exponent'],
    ['max_exponent','max_exponent']]],
  ['bounds','pnset.bounds','style',[
    ['ecm_bounds_multiplier','primenet.ecm_bounds_multiplier'],['ecm_b1_map','primenet.ecm_b1_map'],
    ['ecm_b1_levels','pn.ecm_b1_levels'],['ecm_b1_min_ratio','primenet.b1_min_ratio'],
    ['ecm_b1_max_ratio','primenet.b1_max_ratio'],['ecm_b1_fallback','primenet.b1_fallback'],
    ['ecm_min_curves','primenet.ecm_min_curves'],['ecm_max_curves','primenet.ecm_max_curves']]],
  ['upload','pnset.upload','inbox',[
    ['auto_upload','primenet.auto_submit'],['upload_types','primenet.upload_types'],
    ['auto_upload_proofs','primenet.auto_upload_proofs'],['proof_chunk_mib','primenet.proof_chunk_mib']]]
];
const pnDefinitions=new Map([...primeNetFields,...workflowFields.filter(f=>
  f.table==='shared'&&['user','computer'].includes(f.key))].map(f=>[f.key,f]));
const pnResultTypes=['F','NF','PRP','S1-NF'];
const pnDefaultTypes=JSON.parse(pnDefinitions.get('upload_types').value);
const pnPrincipal=['user','user_id','computer','transport'];
const pnPolicy={keep_running:'keep',auto_upload:'upload',auto_upload_proofs:'proofs'};

function pnInitialValues(s){
  const values={user:s.user||'',computer:s.computer||'',transport:s.live?'https':'simulation',
    communication_mode:s.manual?'manual':'auto',
    upload_types:JSON.stringify(pnResultTypes.filter((name,i)=>s.types?.[i]??pnDefaultTypes.includes(name)))};
  for(const [key,f] of pnDefinitions){
    if(key==='user_id'||Object.hasOwn(values,key))continue;
    const raw=(pnPolicy[key]?s[pnPolicy[key]]:s.options?.[key])??f.value;
    values[key]=f.kind==='bool'?/^(true|1)$/i.test(String(raw)):String(raw);
  }
  return values;
}
function pnSettingsDraft(){
  const {settings:s={},enabled}=pnState.data;
  const initial=pnInitialValues(s),revision=JSON.stringify([enabled,s.has_user_id,initial]);
  let d=pnState.draft;
  if(!d||d.revision!==revision&&!d.dirty.size){
    d=pnState.draft={initial,revision,values:{...initial},enabled,hasId:!!s.has_user_id,
      dirty:new Set(),focus:d?.focus||'transport',group:d?.group||'identity',top:d?.top||0,error:'',ack:false};
  }
  d.conflict=d.revision!==revision;
  // A credential is only held by the mounted password input. Re-entering
  // the page keeps ordinary edits but requires explicit HTTPS consent again.
  if(!id('pnConfigForm')){
    if(d.dirty.delete('user_id'))d.idCleared=true;
    d.ack=false;
  }
  return d;
}
function pnSettingsTools(){
  const d=pnSettingsDraft(),n=d.dirty.size;
  const busy=pnState.busy||pnState.data.command_busy;
  const save=d.enabled?t('primenet.save_settings'):t('primenet.save_enable');
  return `<div class="seg pnset-nav">${pnSections.map(([key,title])=>
    button('pnset:group:'+key,t(title),'',t(title),'',key===d.group)).join('')}</div>
    <div class="pnset-actions">
      ${button('reference',t('workflow.documentation'),'panel',t('workflow.docs'),'',pref.showReference)}
      ${button('pnset:reset',t('workflow.discard_changes'),'restore',t('workflow.reset'),'',null,!n||pnState.busy)}
      ${button('pnset:save',save+' · Ctrl+S','check',save+(n?' · '+n:''),'ink-button',null,
        busy||d.conflict||d.enabled&&!n)}
    </div>`;
}
function pnChoices(key){
  switch(key){
    case 'transport':return [['simulation',t('pnset.simulation')],['https','HTTPS']];
    case 'communication_mode':return [['auto',t('pn.automatic')],['manual',t('pn.manual_only')]];
    case 'work_preference':return pnPrefs();
    case 'assignment_guard':case 'stage2_backlog_guard':
      return [['off',t('workflow.off')],['normal',t('pnset.normal')],['strict',t('pnset.strict')]];
    case 'ecm_b1_map':return [['builtin',t('pnset.builtin')],['custom',t('pnset.custom')],['off',t('workflow.off')]];
    case 'ecm_b1_fallback':return [['builtin',t('pnset.builtin')],['keep',t('pnset.keep')]];
    case 'upload_types':return pnResultTypes.map(v=>[v,v]);
  }
}
function pnSettingControl(d,f,label,locked){
  const key=f.key,v=d.values[key],choices=pnChoices(key);
  const attrs=`aria-label="${label}"${locked?' disabled':''}`;
  if(choices){
    const multi=key==='upload_types',active=multi?JSON.parse(v):[v];
    return `<div role="group" aria-label="${label}" class="seg field-seg${multi?' multi':''}">${choices.map(([value,title])=>
      button('pnset:choose:'+key+'/'+value,title,'',title,'',active.includes(value),locked)).join('')}</div>`;
  }
  if(f.kind==='bool')return `<button type="button" role="switch" aria-checked="${v}" class="switch"
    data-action="pnset:toggle:${key}" ${attrs}><i></i><span>${enumName(String(v))}</span></button>`;
  const common=`data-pn-opt="${key}" spellcheck="false" autocomplete="off" ${attrs}`;
  if(key==='user_id')return `<input type="password" id="pnUserId" ${common}
    placeholder="${d.hasId?t('primenet.keep_existing'):t('pnset.optional')}">`;
  const value=esc(v);
  if(f.lower!=null&&f.upper!=null){
    const decimal=f.kind==='double',limits=`min="${f.lower}" max="${f.upper}"`;
    const slider=f.kind==='int'&&f.upper-f.lower<=256?
      `<input type="range" data-pn-range="${key}" value="${value}" ${attrs} ${limits}>`:'';
    return `${slider}<input type="number" required ${common} value="${value}" ${limits}
      inputmode="${decimal?'decimal':'numeric'}" step="${decimal?'0.001':'1'}" placeholder="${esc(f.value)}">`;
  }
  const name={user:'pnUser',computer:'pnComputer'}[key];
  return `<input type="text" ${common} value="${value}" required ${name?'id="'+name+'"':''}>`;
}
function pnSettingRow(d,[key,title]){
  const modified=d.dirty.has(key),locked=d.enabled&&pnPrincipal.includes(key);
  const tail=modified?button('pnset:undo:'+key,t('workflow.revert_field'),'restore','','undo-field',null,pnState.busy):
    locked?`<span class="field-locked" title="${t('pnset.locked')}">${icon('lock')}</span>`:'<i></i>';
  return `<div data-key="pn-${key}" data-pn-field="${key}" class="field-row ${key===d.focus?'current':''} ${modified?'modified':''}">
    <button type="button" class="field-label" data-action="pnset:focus:${key}"><strong>${t(title)}</strong>
    <small>${key}</small></button>
    <div class="field-control">${pnSettingControl(d,pnDefinitions.get(key),t(title),locked||pnState.busy)}</div>${tail}</div>`;
}
function pnSettingsHelp(d){
  const key=d.focus,f=pnDefinitions.get(key);
  const [,title]=pnSections.flatMap(s=>s[3]).find(row=>row[0]===key);
  const format=value=>{
    if(f.kind==='bool')return enumName(String(value));
    if(key==='upload_types')return esc(JSON.parse(value).join(' · ')||t('workflow.off'));
    return pnChoices(key)?.find(pair=>pair[0]===value)?.[1]||esc(fieldReadout(f,value))||t('workflow.empty');
  };
  const limits=f.lower!=null?`${f.lower} – ${f.upper}`:f.kind==='bool'?t('workflow.on_off'):esc(f.domain);
  const locked=d.enabled&&pnPrincipal.includes(key);
  return `<small class="ref-label">${icon('help')} ${t('caption.field_reference')}　 /　 ${esc(f.kind)}</small>
    <h2>${t(title)}</h2><code>[${f.table}] <b>${key}</b></code>
    ${locked?`<div class="doc-note lock-note">${t('pnset.locked')}</div>`:''}
    ${key==='user_id'?'':`<div class="doc-value"><small>${t('workflow.current')}</small>
      <b>${format(d.values[key])}</b>${d.dirty.has(key)?`<small>${t('workflow.original')}　${format(d.initial[key])}</small>`:''}</div>`}
    <p>${esc(fieldDoc(f))}</p>
    <dl><dt>${t('workflow.domain')}</dt><dd>${limits}</dd>
      <dt>${t('workflow.default_value')}</dt><dd>${format(f.value)}</dd></dl>`;
}
function pnSettingsBody(){
  const d=pnSettingsDraft(),v=d.values;
  const warning=d.conflict?t('pnset.stale'):esc(d.error||pnState.error||pnState.data.error)||
    (d.idCleared?t('pnset.cleared'):'');
  const sections=pnSections.map(([key,title,glyph,fields])=>{
    const disable=d.enabled&&key==='identity'?button('pn:disable',t('primenet.disable_primenet'),'stop',
      t('primenet.disable_primenet'),'pnset-disable',null,pnState.busy||pnState.data.command_busy):'';
    return `<section class="flow-section" data-pn-group="${key}">
      <div class="editor-head">${icon(glyph)}<h3>${t(title)} <small>${fields.length}</small></h3>
      <span class="spacer"></span>${disable||`<small>${t('workflow.global_label')}</small>`}</div>
      ${fields.map(row=>pnSettingRow(d,row)).join('')}</section>`;
  }).join('');
  return `<form id="pnConfigForm" autocomplete="off" data-key="pn-settings">
    <div class="work-error" role="alert" ${warning?'':'hidden'}>${warning}</div>
    <div id="pnLiveNotice" ${v.transport==='https'?'':'hidden'}>
      <span>${t('primenet.live_warning')}</span>
      <button id="pnAck" type="button" role="switch" class="switch" aria-checked="${d.ack}"
        data-action="pnset:ack" ${pnState.busy?'disabled':''}><i></i><span>${t('primenet.confirm_live')}</span></button>
    </div>
    <div class="editor">
      <div class="reference" id="pnReference">${pnSettingsHelp(d)}</div>${resizeHandle('referenceWidth')}
      <section class="controls" id="pnControls" aria-label="PrimeNet" tabindex="0">${sections}</section>
    </div></form>`;
}
function pnSettingsFocus(key){
  const d=pnState.draft;
  if(d.focus===key)return;
  d.focus=key;
  const form=id('pnConfigForm');
  form.querySelector('.field-row.current')?.classList.remove('current');
  form.querySelector('[data-pn-field="'+key+'"]').classList.add('current');
  put('pnReference',pnSettingsHelp(d));
  id('pnReference').scrollTop=0;
}
function pnSettingsInput(e){
  const el=e.target,key=el.dataset.pnOpt||el.dataset.pnRange;
  if(!key||el.disabled)return;
  pnChangeSetting(key,el.value);
}
function pnSettingsFocusIn(e){
  const row=e.target.closest('[data-pn-field]');
  if(row)pnSettingsFocus(row.dataset.pnField);
}
function pnBindSettings(){
  const form=id('pnConfigForm');
  if(!form)return;
  const d=pnState.draft,panel=id('pnControls');
  if(!panel.onscroll){
    panel.scrollTop=d.top||0;
    form.oninput=pnSettingsInput;
    form.onsubmit=e=>{e.preventDefault();pnSettingsAction('save')};
    form.addEventListener('focusin',pnSettingsFocusIn);
    panel.onscroll=()=>{
      if(!form.isConnected)return;
      const current=pnState.draft;
      current.top=panel.scrollTop;
      const section=Array.from(panel.children).findLast(s=>s.offsetTop<=panel.scrollTop+2);
      if(!section||current.group===section.dataset.pnGroup)return;
      current.group=section.dataset.pnGroup;
      if(!section.contains(document.activeElement))pnSettingsFocus(section.querySelector('[data-pn-field]').dataset.pnField);
      put('tools',pageToolbar());
    };
  }
  // The VDOM updates attributes, not the live value of dirty native inputs.
  for(const el of form.querySelectorAll('input')){
    if(el.id==='pnUserId'||document.activeElement===el)continue;
    const value=d.values[el.dataset.pnOpt||el.dataset.pnRange];
    if(el.value!==value)el.value=value;
  }
}
function pnChangeSetting(key,value){
  const d=pnState.draft;
  if(pnState.busy||d.enabled&&pnPrincipal.includes(key))return;
  if(key!=='user_id')d.values[key]=value;
  else d.idCleared=false;
  if(key==='user_id'?!!value:value!==d.initial[key])d.dirty.add(key);
  else d.dirty.delete(key);
  updateDraftState();
  if(key==='transport')d.ack=false;
  d.focus=key;d.error='';draw();
}

function pnSaveBody(d){
  const v=d.values,options={...pnState.data.settings?.options};
  for(const [key,value] of Object.entries(v)){
    if(!pnPrincipal.includes(key)&&!pnPolicy[key]&&key!=='communication_mode'&&key!=='upload_types')
      options[key]=String(value).trim();
  }
  const types=JSON.parse(v.upload_types);
  return {enable:true,acknowledged:v.transport!=='https'||d.ack,
    settings:{user:v.user.trim(),computer:v.computer.trim(),user_id:d.enabled?'':id('pnUserId').value.trim(),
      live:v.transport==='https',manual:v.communication_mode==='manual',keep:v.keep_running,
      upload:v.auto_upload,proofs:v.auto_upload_proofs,types:pnResultTypes.map(k=>types.includes(k)),options}};
}
function pnValidateSettings(form,d){
  const v=d.values;
  const invalid=(key,message)=>{
    const el=form.querySelector('[data-pn-opt="'+key+'"]');
    el.focus();el.setCustomValidity(message);el.reportValidity();el.setCustomValidity('');
    return false;
  };
  if(!form.reportValidity())return false;
  if(!d.enabled){
    for(const key of ['user','computer'])if(!v[key].trim())return invalid(key,t('pnset.required'));
  }
  if(+v.max_exponent&&+v.min_exponent>=+v.max_exponent)return invalid('max_exponent',t('pnset.exponents'));
  if(+v.ecm_max_curves&&+v.ecm_min_curves>+v.ecm_max_curves)return invalid('ecm_max_curves',t('pnset.curves'));
  if(v.ecm_b1_map==='custom'&&/^\[\s*\]$/.test(v.ecm_b1_levels.trim()))return invalid('ecm_b1_levels',t('pnset.levels'));
  if(v.transport==='https'&&!d.ack){
    d.error=t('primenet.confirm_live');draw();id('pnAck').focus();return false;
  }
  return true;
}
function pnResetDraft(form,d){
  form.querySelector('#pnUserId').value='';
  // Re-read the committed values while keeping the same section and focus.
  d.dirty.clear();
  d.revision=null;
}
async function pnSettingsAction(action,extra){
  const form=id('pnConfigForm'),d=pnState.draft;
  if(!form||!d||!pnWorkflowView())return;
  if(action==='group'){
    const section=form.querySelector('[data-pn-group="'+extra+'"]');
    d.group=extra;id('pnControls').scrollTop=section.offsetTop;
    pnSettingsFocus(section.querySelector('[data-pn-field]').dataset.pnField);
    put('tools',pageToolbar());return;
  }
  if(action==='focus'){pnSettingsFocus(extra);return}
  if(pnState.busy)return;
  if(action==='reset'){pnResetDraft(form,d);draw();return}
  if(action==='undo'){
    if(extra==='user_id')id('pnUserId').value='';
    pnChangeSetting(extra,d.initial[extra]);return;
  }
  if(action==='ack'){d.ack=!d.ack;d.error='';draw();return}
  if(action==='toggle'){pnChangeSetting(extra,!d.values[extra]);return}
  if(action==='choose'){
    const [key,value]=extra.split('/');
    if(key==='upload_types'){
      const active=JSON.parse(d.values[key]);
      pnChangeSetting(key,JSON.stringify(pnResultTypes.filter(type=>type===value?!active.includes(type):active.includes(type))));
    }else pnChangeSetting(key,value);
    return;
  }
  if(action!=='save'||pnState.data.command_busy||d.conflict||d.enabled&&!d.dirty.size||!pnValidateSettings(form,d))return;
  try{
    const pending=submitPrimeNet('primenet/save',pnSaveBody(d));
    draw();
    if(!await pending||d!==pnState.draft)return;
    pnResetDraft(form,d);
    toast(t('primenet.primenet_settings_saved'));
  }catch(e){
    if(d===pnState.draft)d.error=e.message;
  }finally{if(ui.zone==='primenet')draw()}
}
document.addEventListener('keydown',e=>{
  if(!e.ctrlKey||e.key.toLowerCase()!=='s'||popup.open||!id('pnConfigForm'))return;
  e.preventDefault();
  if(!e.repeat)pnSettingsAction('save');
});
