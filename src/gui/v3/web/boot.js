// Local presentation preferences do not change the workflow or authorization.
const popup=id('popup');
let focusBefore=null,resize=null;
function setting(label,html){return `<div class="setting"><strong>${label}</strong>${html}</div>`}
// Settings share #popup with confirmation forms. Only this page moves.
// Keep dock positions relative to the available width, and the title at the
// same height when controls wrap or the panel is collapsed.
const savedPanel=read('settingsPosition',{});
let panelX=finite(savedPanel.x)?clamp(savedPanel.x,0,1):1;
let panelY=finite(savedPanel.y)?savedPanel.y:null;
let outerPress=null,settingsFolded=false;
const settingsOpen=()=>popup.open&&popup.dataset.page==='settings';
function positionSettings(left,top){
  if(!settingsOpen())return;
  const gap=8,dx=Math.max(0,innerWidth-popup.offsetWidth-2*gap);
  const bottom=Math.max(gap,innerHeight-popup.offsetHeight-gap);
  if(finite(left)&&dx)panelX=clamp((left-gap)/dx,0,1);
  if(finite(top))panelY=clamp(top,gap,bottom);
  const y=panelY??(bottom+gap)/2;
  popup.style.setProperty('--settings-left',Math.round(gap+panelX*dx)+'px');
  popup.style.setProperty('--settings-top',Math.round(clamp(y,gap,bottom))+'px');
}
function rememberPanel(){save('settingsPosition',{x:panelX,y:panelY})}
function alignSettings(x){
  panelX=x;panelY=null;
  positionSettings();rememberPanel();
}
function settingsHeader(title){
  const hint=t('settings.drag_title');
  const fold=settingsFolded?t('settings.expand_settings'):t('settings.collapse_to_preview');
  return `<h2 tabindex="-1" autofocus title="${hint}">${title}</h2>
    <div class="panel-positions">
      ${button('alignSettings:left',t('settings.align_left'),'left')}
      ${button('alignSettings:center',t('settings.centre'),'center')}
      ${button('alignSettings:right',t('settings.align_right'),'right')}
    </div>
    ${button('foldSettings',fold,settingsFolded?'down':'up')}`;
}
function outsidePanel(e){
  const r=popup.getBoundingClientRect();
  return e.clientX<r.left||e.clientX>=r.right||e.clientY<r.top||e.clientY>=r.bottom;
}
popup.addEventListener('pointerdown',e=>{
  if(!settingsOpen()||!e.isPrimary||e.button!==0)return;
  outerPress=null;
  if(e.target===popup&&outsidePanel(e)){
    outerPress={x:e.clientX,y:e.clientY};
    return;
  }
});
popup.addEventListener('pointercancel',()=>{outerPress=null});
function draggablePanel(panel,enabled,move,center,remember){
  let drag=null;
  const handle=e=>enabled()&&!e.target.closest('button')&&e.target.closest('.popup-top');
  panel.addEventListener('pointerdown',e=>{
    const bar=handle(e);
    if(!bar||!e.isPrimary||e.button!==0)return;
    const r=panel.getBoundingClientRect();
    drag={id:e.pointerId,dx:e.clientX-r.left,dy:e.clientY-r.top};
    bar.setPointerCapture(e.pointerId);
    panel.classList.add('moving');
  });
  panel.addEventListener('pointermove',e=>{
    if(drag?.id===e.pointerId)move(e.clientX-drag.dx,e.clientY-drag.dy);
  });
  function end(e){
    if(!drag||(e&&drag.id!==e.pointerId))return;
    drag=null;panel.classList.remove('moving');remember?.();
  }
  for(const type of ['pointerup','lostpointercapture','pointercancel'])panel.addEventListener(type,end);
  panel.addEventListener('dblclick',e=>{if(handle(e))center()});
  return end;
}
const endSettingsDrag=draggablePanel(popup,settingsOpen,positionSettings,()=>alignSettings(.5),rememberPanel);
new ResizeObserver(()=>positionSettings()).observe(popup);
function layoutSettings(){
  const option=(key,label,items)=>setting(label,group(key,items,pref[key]));
  return `<h3>${t('appearance.layout_heading')}</h3>
    ${option('workbench',t('settings.workspace_layout'),[['original',t('settings.original')],['A',t('settings.a_compact')],['B',t('settings.b_workbench')],['C',t('settings.c_duty')]])}
    ${option('workerStyle',t('settings.worker_rows'),[['classic',t('settings.original')],['badge',t('settings.a_labels')],['track',t('settings.b_track')],['console',t('settings.c_console')]])}
    <h3>${t('appearance.typography')}</h3>
    ${option('titleFont',t('settings.headings'),[['auto',t('worker.auto')],['saira','Saira'],['system',t('settings.system')]])}
    ${option('infoFont',t('settings.data_font'),[['system',t('settings.system')],['consolas','Consolas'],['cascadia','Cascadia Mono']])}
    ${option('density',t('settings.density'),[['tight',t('settings.fine')],['compact',t('settings.compact')],['standard',t('settings.standard')]])}
    <h3>${t('appearance.layout_navigation')}</h3>
    ${option('navStyle',t('settings.navigation_style'),[['auto',t('worker.auto')],['icons',t('tools.icons')],['labels',t('settings.icons_and_text')],['hidden',t('settings.hide')]])}
    ${option('nav',t('settings.navigation'),[['left',t('settings.left'),'left'],['right',t('settings.right'),'right']])}
    ${setting(t('bar.side'),button('navReset',t('bar.reset'),'restore',t('bar.reset')))}
    ${option('rail',t('nav.sensors'),[['auto',t('worker.auto')],['wide',t('archive.full')],['mini',t('settings.mini')],['hidden',t('settings.hide')]])}
    ${option('railWorker',t('settings.rail_worker'),[['auto',t('worker.auto')],['show',t('settings.show')],['hide',t('settings.hide')]])}
    ${setting(t('menu.inspector'),group('layout',[['compact',t('settings.compact_label'),'right'],['float',t('settings.float'),'float'],['cover',t('settings.cover'),'panel'],['pinned',t('settings.pin'),'pin']],pref.pin?'pinned':pref.layout))}`;
}
function refreshSettings(){
  return `<h3 id="refreshTitle">${t('device.refresh_policy')}</h3>
    ${['foreground','background'].map((key,i)=>setting(i?t('device.background'):t('device.foreground'),
      group(key,choices[key].map(v=>[v,v?v+' s':t('device.refresh_off')]),pref[key]))).join('')}
    <p class="look-hint">${t('device.background_hint')}</p>`;
}
function generalSettings(){
  return `<h3>${t('appearance.language_heading')}</h3>
    ${setting(t('menu.language'),languageControls())}
    ${refreshSettings()}
    <h3>${t('notice.receive_notifications')}</h3>
    ${Object.entries(noticeTypes()).map(([kind,label])=>setting(label,settingSwitch('notify:'+kind,label,pref[kind]))).join('')}
    <h3>${t('appearance.workspace')}</h3>
    <p class="look-hint">${t('settings.title_bar_help')}</p>
    ${setting(t('appearance.display'),'<span><kbd>Ctrl</kbd> + <kbd>,</kbd></span>')}
    ${onDesktop()?setting(t('settings.close_window'),group('closeMode',[
      ['busy',t('settings.tray_when_busy')],['tray',t('settings.always_tray')],['exit',t('settings.stop_and_exit')]],ui.snapshot.local?.close)):''}`;
}
function settingSwitch(action,label,on,disabled=false){
  return `<button type="button" role="switch" aria-checked="${on}" aria-label="${label}" data-action="${action}" class="pref-switch" ${disabled?'disabled':''}><span></span></button>`;
}
let settingsSection='look';
const settingsTabs=()=>[
  ['look',t('appearance.display'),'appearance'],
  ['layout',t('appearance.workspace'),'sliders'],
  ['general',t('appearance.general'),'globe']
];
function settingsNavigate(section){
  if(!settingsTabs().some(([key])=>key===section))return;
  openPopup('settings',section);
  id('pref-'+section).focus({preventScroll:true});
}
function settingsKeys(e){
  if(e.ctrlKey&&!e.altKey&&!e.metaKey&&e.key===','&&!e.isComposing&&
     (settingsOpen()||(!popup.open&&!inputs.includes(e.target.tagName)))){
    e.preventDefault();
    if(!e.repeat)settingsOpen()?closePopup():openPopup('settings');
    return;
  }
  if(!settingsOpen()||!e.target.closest('.settings-tabs'))return;
  const tabs=settingsTabs(),i=tabs.findIndex(([key])=>key===settingsSection);
  const dest={ArrowLeft:(i+tabs.length-1)%tabs.length,ArrowRight:(i+1)%tabs.length,Home:0,End:tabs.length-1}[e.key];
  if(Number.isInteger(dest)){e.preventDefault();settingsNavigate(tabs[dest][0])}
}
function settings(){
  const look=settingsSection==='look',layout=settingsSection==='layout';
  const tabs=settingsTabs().map(([key,name,glyph])=>{
    const active=settingsSection===key;
    return `<button role="tab" type="button" data-action="settingsTab:${key}" id="pref-${key}" aria-controls="pref-body" aria-selected="${active}" tabindex="${active?0:-1}">${icon(glyph)}${name}</button>`;
  }).join('');
  return `<div class="settings"${settingsFolded?' hidden':''}>
    <div class="settings-tabs" role="tablist" aria-label="${t('nav.settings')}">${tabs}</div>
    <div id="pref-body" role="tabpanel" tabindex="0" aria-labelledby="pref-${settingsSection}" data-key="pref-body-${settingsSection}">
    ${look?appearanceSettings():layout?layoutSettings():generalSettings()}</div>
    <div class="settings-end">
     ${look?button('resetAppearance',t('appearance.reset_help'),'refresh',t('appearance.reset')):
        layout?button('resetLayout',t('menu.reset_layout'),'refresh',t('menu.reset_layout')):''}
     ${!layout&&!look&&ui.preview?button('demoHit',t('settings.simulate_a_hit'),'star',t('settings.demo_hit'),'',null,!selected()||ui.paused):''}
     <div class="spacer"></div><small>${t('appearance.apply_note')}</small>
     ${button('closePopup',t('settings_done'),'check',t('settings_done'),'ink-button')}
    </div></div>`;
}
function help(){
  const keys=[
    [['Esc'],t('settings.back_help')],
    [['Alt','F / V / R / C / S / L / H'],t('bar.tip')],
    [['F1'],t('worker.guide')],
    [['Ctrl','B'],t('bar.toggle')],
    ...(native?[[['Ctrl','Shift','P'],t('bar.popout')],[['F11'],t('nav.toggle_full_screen')]]:[]),
    ...(onDesktop()?[[['Ctrl','N'],t('bar.new')],[['Ctrl','O'],t('bar.open')],[['Ctrl','Shift','S'],t('workflow.save_as')]]:[]),
    [['Ctrl',','],t('appearance.shortcuts')],
    [['/'],t('settings.search_help')],
    [['↑','↓'],t('settings.worker_navigation_help')],
    [['←','↑','↓','→'],t('settings.divider_help')],
    [['←','→'],t('settings.atlas_help')],
    [['Ctrl','S'],t('settings.save_help')]
  ];
  const mouse=[
    ...(native?[[t('window.actions'),t('bar.dragTip')]]:[]),
    [t('bar.view'),t('bar.floatTip')],
    [t('bar.side'),t('bar.railTip')],
    [t('nav.settings'),t('settings.title_bar_help')],
    [t('appearance.display'),t('appearance.shortcut_help')],
    [t('settings.id_device'),t('settings.expand_help')],
    [t('settings.task_progress'),t('settings.inspector_help')],
    [t('settings.state_badge'),t('settings.badge_help')],
    [t('settings.workspace_layout'),t('settings.layout_help')],
    [t('settings.field_reference'),t('settings.docs_help')],
    [t('settings.counters'),t('settings.summary_help')],
    [t('settings.charts'),t('settings.chart_help')],
    [t('settings.dividers'),t('settings.resize_help')]
  ];
  const legend=[
    ['running',t('settings.running_help')],
    ['stopped',t('settings.stopped_help')],
    ['paused',t('settings.pause_help')],
    ['empty',t('settings.no_queued_tasks')],
    ['starting',t('settings.starting_awaiting_first_progress')],
    ['stopping',t('settings.stopping_help')],
    ['restarting',t('settings.waiting_for_automatic_restart')],
    ['error',t('settings.retry_help')],
    ['unknown',t('settings.stale_data_or_unconfirmed_state')]
  ];
  const section=(title,rows)=>`<section><h3>${title}</h3>${rows.map(([a,b])=>`<div class="guide"><b>${a}</b><span>${b}</span></div>`).join('')}</section>`;
  return `<div class="guide-body"><div>
    ${section(t('settings.keyboard_shortcuts'),keys.map(([names,label])=>[names.map(k=>'<kbd>'+k+'</kbd>').join(names[0]==='Ctrl'?' + ':' '),label]))}
    ${section(t('settings.mouse_controls'),mouse)}</div>
    <div>${section(t('settings.worker_states'),legend.map(([code,desc])=>[lifeBadge(code),desc]))}
    ${section(t('settings.display_symbols'),[
      ['<span class="stage s1">S1</span> <span class="stage s2">S2</span>',t('settings.stage_help')],
      [t('worker.last_label'),t('settings.last_reading_help')],
      [icon('fault'),t('settings.warning_help')],
      [dash,t('settings.no_reading_available')]
    ])}</div></div>`;
}
function closePopup(){
  if(!popup.open)return;
  endSettingsDrag();
  outerPress=null;
  nextAction=null;ui.dialog='';
  if(id('token'))id('token').value='';
  popup.close();
  put(popup,'');
  focusBefore?.focus({preventScroll:true});focusBefore=null;
}
function openPopup(type,section){
  closeBar();
  closeWorkerMenu();
  if(!popup.open)focusBefore=document.activeElement;
  if(type==='settings'&&!settingsOpen()){settingsSection='look';settingsFolded=false;refreshLanguages(false)}
  if(type==='settings'&&section)settingsSection=section;
  clearCursor();ui.dialog=type;
  const title={about:t('bar.about'),settings:t('nav.settings'),help:t('worker.guide'),
    login:t('settings.authorize_control'),inbox:t('nav.inbox'),confirmStop:t('settings.stop_all_workers')}[type];
  const close=button('closePopup',t('window.close'),'close');
  let body='';
  if(type==='settings')body=settings();
  if(type==='help')body=help();
  if(type==='about')body=aboutPanel();
  if(type==='inbox')body='<div id="inboxContent"></div>';
  if(type==='login')body=`<form id="login"><label>${t('settings.access_token')}
    <input required id="token" type="password" maxlength="128" autocomplete="off" autofocus></label>
    <p role="alert" id="authError"></p>
    <div class="confirm-actions">${button('closePopup',t('pn.cancel'),'',t('pn.cancel'))}
    <button id="authorize" class="ink-button" type="submit">${t('settings.authorize')}</button></div></form>`;
  if(type==='confirmStop')body=`<p>${t('settings.confirm_stop_all')}</p>
    <div class="confirm-actions">${button('closePopup',t('pn.cancel'),'',t('pn.cancel'))}
      ${button('stopAll',title,'stop',title,'ink-button')}</div>`;
  popup.dataset.page=type;
  popup.setAttribute('aria-label',title);
  put(popup,`<div class="popup-top">${type==="settings"?settingsHeader(title):`<h2>${title}</h2>`}${close}</div>${body}`);
  if(type==='inbox')fillInbox();
  if(type==='login')id('login').onsubmit=login;
  if(!popup.open)popup.showModal();
  if(type==='settings'){
    for(const control of popup.querySelectorAll('[data-appearance-range]'))
      control.style.setProperty('--rail-fill',rangeFill(control.dataset.appearanceRange));
    positionSettings();
  }
  if(type==='login')id('token').focus();
}
function choosePref(k,v){
  if(k==='layout'){
    pref.pin=v==='pinned';
    if(pref.rail!=='auto'&&(pref.pin||v==='float'||v==='compact'))pref.rail='wide';
  }
  if(k==='rail'){
    if(v==='hidden'&&pref.rail!=='hidden')pref.railBeforeHide=pref.rail;
    if(v==='hidden'||v==='mini')pref.pin=false;
  }
  if(k==='samples'||k==='window')v=Number(v);
  if(choices[k]?.includes(v))pref[k]=v;
  if(!remember())toast(t('appearance.disabled_storage'));
  applyColors();
  if(ui.dialog==='settings')openPopup('settings');
}
function moveToZone(zone,device='all'){
  if(ui.zone==='workers'&&zone!=='workers')ui.savedWorker={drawer:ui.drawer,logMax:ui.logMax,top:id('sheet').scrollTop};
  if(zone==='tools'&&ui.zone!=='tools'){
    kit.from={zone:ui.zone,device:ui.device,clocks:ui.clocks,top:id('sheet').scrollTop};
    kit.expanded=true;
  }
  if(ui.zone==='tools'&&zone!=='tools')kit.from=null;
  ui.clocks=false;
  ui.zone=zone;ui.device=device;ui.logical=null;
  ui.drawer=zone==='workers'&&!!ui.savedWorker?.drawer&&!!selected()&&ui.view!=='detail';
  ui.logMax=zone==='workers'&&!!ui.savedWorker?.logMax;
  draw();
  id('sheet').scrollTop=zone==='workers'?ui.savedWorker?.top||0:0;
  if(zone==='workers')ui.savedWorker=null;
  if(zone==='primenet')loadPrimeNetState();else schedulePnPoll();
  if(zone==='tools')enterKit();
  if(zone==='archive')fetchArchive(true);
  if(zone==='workflow'){loadScope(0);if(editor.scope)loadScope(editor.scope)}
}
function setView(view){
  if(view==='detail'&&!selected())return;
  if(view==='detail'&&ui.view!=='detail'){
    ui.returnTo={view:ui.view,drawer:ui.drawer,logMax:ui.logMax,top:id('sheet').scrollTop};
  }else if(view!=='detail')ui.returnTo=null;
  ui.drawer=false;ui.view=view;ui.logMax=false;
  draw();
  id('sheet').scrollTop=0;
}
function openWorker(wid,mode){
  if(!workers().some(w=>w.id===wid)){toast(t('settings.this_worker_is_no_longer_listed'));return}
  if(ui.zone!=='workers')moveToZone('workers');
  const same=ui.selection===wid;
  ui.selection=wid;
  if(mode==='detail'||mode==='event'&&ui.view==='detail'){setView('detail');return}
  if(mode==='expandOne'){
    if(ui.expanded.has(wid))ui.expanded.delete(wid);else ui.expanded.add(wid);
  }else if(ui.view!=='detail'&&mode!=='locate'&&mode!=='pick'){
    ui.drawer=!((mode==='inspect'||mode==='select')&&same&&ui.drawer);
    if(mode!=='event')ui.logMax=false;
  }
  if(mode==='locate'&&ui.view==='tasks'){ui.view='overview';ui.logMax=false}
  if(mode==='locate'&&!filtered().some(w=>w.id===wid))clearWorkerFilter();
  draw();
  if(!same&&$('.drawer-scroll'))$('.drawer-scroll').scrollTop=0;
  if(mode==='locate'||mode==='pick'||mode==='event'&&!ui.logMax){
    const item=ui.view==='overview'?$('.worker-block.selected'):ui.view==='matrix'?$('.chart-cell.selected'):null;
    if(item)item.scrollIntoView({block:'nearest'});
  }
}
function back(){
  if(popup.open){closePopup();return}
  if(cursor?.locked){clearCursor();return}
  if(ui.zone==='devices'){
    if(ui.clocks){kitAction('devices');return}
    if(ui.logical){ui.logical=null;draw()}
    else if(ui.device!=='all'){ui.device='all';draw()}
    else if(!ui.monitor)moveToZone('workers');
    return;
  }
  if(ui.zone==='tools'){
    if(floatingTools()&&kit.expanded){kit.expanded=false;draw();return}
    leaveKit();return;
  }
  if(ui.zone==='primenet'){
    if(pnState.subtab!=='overview')pnSwitch('overview');
    else if(kit.net.origin==='file'&&canUseTools())kitAction('clear');
    else moveToZone('workers');
    return;
  }
  if(ui.zone==='archive'||ui.zone==='workflow'){workspaceBack();return}
  if(ui.drawer){ui.drawer=false;draw();return}
  if(ui.logMax){ui.logMax=false;draw();return}
  if(showFocus()){ui.watchBoard=false;draw();return}
  if(ui.view==='detail'&&ui.returnTo){
    const previous=ui.returnTo;
    ui.view=previous.view;ui.drawer=previous.drawer;ui.logMax=previous.logMax;ui.returnTo=null;
    draw();id('sheet').scrollTop=previous.top;
  }else if(ui.view!=='overview')setView('overview');
  else if(workerFiltered()){clearWorkerFilter();draw()}
}
function navigateWorker(step){
  const items=filtered();
  if(!items.length)return;
  const index=items.findIndex(w=>w.id===ui.selection);
  openWorker(items[index<0?0:(index+step+items.length)%items.length].id,'pick');
}
function focusFiltered(){
  const items=filtered();
  if(items.length&&!items.some(w=>w.id===ui.selection))ui.selection=items[0].id;
  if(!items.length)ui.drawer=false;
  id('sheet').scrollTop=0;
}
function dispatch(action,trigger){
  const [name,value,extra]=action.split(':');
  if(name==='workerMenu'){toggleWorkerMenu(value,trigger);return}
  if(name==='closeWorkerMenu'){closeWorkerMenu(true);draw();return}
  if(name!=='stageFilter'&&name!=='stateFilter')closeWorkerMenu();
  switch(name){
    case 'bar':barAction(value,extra);return;
    case 'caption':native?.postMessage('window:'+value);return;
    case 'locale':languageAction(value);return;
    case 'login':case 'inbox':case 'settings':case 'help':case 'confirmStop':openPopup(name);return;
    case 'closePopup':closePopup();return;
    case 'alignSettings':alignSettings(value==='left'?0:value==='right'?1:.5);return;
    case 'foldSettings':
      if(panelY===null)panelY=popup.getBoundingClientRect().top;
      settingsFolded=!settingsFolded;openPopup('settings');return;
    case 'logout':logout();return;
    case 'kit':kitAction(value,extra).catch(e=>toast(e.message));return;
    case 'gen':genAction(value,extra).catch(e=>toast(e.message));return;
    case 'prob':probAction(value,extra).catch(e=>toast(e.message));return;
    case 'order':orderAction(value,extra).catch(e=>toast(e.message));return;
    case 'pnset':pnSettingsAction(value,extra).catch(e=>toast(e.message));return;
    case 'pn':pnAction(value,extra).catch(e=>toast(e.message));return;
    case 'batch':batchDialog();return;
    case 'control':send(value,extra);return;
    case 'stopAll':closePopup();send('stop','all');return;
    case 'browser':if(!onDesktop()||ui.snapshot.local?.url)native?.postMessage('browser');else openService();return;
    case 'work':case 'closeMode':case 'service':case 'logs':case 'console':case 'archive':case 'edit':workspaceAction(name,value,extra);return;
    case 'fullscreen':(document.fullscreenElement?document.exitFullscreen():root.requestFullscreen()).catch(()=>toast(t('settings.full_screen_unavailable')));return;
    case 'settingsTab':settingsNavigate(value);return;
    case 'appearance':case 'material':case 'ornament':
      if(name!=='ornament')transitionAppearance(pref.theme);
      choosePref(name,value);break;
    case 'paper':
      if(choices.theme.includes(value)&&choices[value+'Paper'].includes(extra)){
        transitionAppearance(value);pref.followSystem=false;pref.appearance='classic';
        pref[value+'Paper']=extra;choosePref('theme',value);
      }
      break;
    case 'reference':pref.showReference=!pref.showReference;remember();break;
    case 'navToggle':{
      const style=navigationStyle();
      choosePref('navStyle',bottomNavigation.matches&&style!=='hidden'?'hidden':style==='icons'?'labels':'icons');break;
    }
    case 'navReset':resetNavigationOrder();put('primary',navigation());return;
    case 'navStyle':case 'workbench':case 'titleFont':case 'infoFont':case 'workerStyle':case 'railWorker':choosePref(name,value);break;
    case 'theme':{
      pref.followSystem=value==='system';
      const theme=pref.followSystem?systemTheme():value||(pref.theme==='day'?'stellar':'day');
      transitionAppearance(theme);choosePref('theme',theme);break;
    }
    case 'motion':choosePref(motionKey(),value);break;
    case 'density':case 'nav':case 'layout':case 'samples':case 'window':choosePref(name,value);break;
    case 'zone':
      if(value!==ui.zone||ui.clocks)moveToZone(value);
      else if(value==='tools'){kit.expanded=!kit.expanded;draw()}
      return;
    case 'board':boardAction(value);return;
    case 'view':setView(value);return;
    case 'device':moveToZone('devices',ui.zone==='devices'&&!ui.clocks&&ui.device===value?'all':value);return;
    case 'logical':
      if(ui.device!=='cpu')moveToZone('devices','cpu');
      ui.logical=ui.logical===value?null:value;break;
    case 'back':back();return;
    case 'resetFilter':clearWorkerFilter();focusFiltered();break;
    case 'stageFilter':case 'stateFilter':
      if(name==='stageFilter')ui.stageFilter=ui.stageFilter===Number(value)?0:Number(value);
      else ui.filter=ui.filter===value?'all':value;
      if(!['overview','matrix'].includes(ui.view)){ui.view='overview';ui.returnTo=null;ui.drawer=false}
      ui.logMax=false;focusFiltered();break;
    case 'expandState':
      for(const w of filtered())ui.expanded[matchesLife(w,value)?'add':'delete'](w.id);
      break;
    case 'life':showLife(Number(value));return;
    case 'fleet':
      if(ui.view!=='overview'&&ui.view!=='matrix'){ui.view='overview';ui.returnTo=null;ui.drawer=false}
      ui.logMax=false;ui.query='';ui.stageFilter=0;ui.filter=ui.filter===value?'all':value;
      focusFiltered();id('sheet').scrollTop=0;break;
    case 'filter':
      ui.stageFilter=value==='s1'?1:value==='s2'?2:0;
      ui.filter=ui.stageFilter?'all':value;focusFiltered();break;
    case 'sort':ui.reverse=ui.sort===value?!ui.reverse:false;ui.sort=value;break;
    case 'expandOne':case 'select':case 'inspect':case 'detail':case 'locate':case 'event':openWorker(Number(value),name);return;
    case 'toggleLanes':{
      const wid=Number(value);
      if(!ui.expandedLanes.has(wid))ui.expandedLanes.add(wid);
      else ui.expandedLanes.delete(wid);
      break;
    }
    case 'expand':case 'fold':
      for(const w of filtered()){
        if(name==='expand'){
          ui.expanded.add(w.id);
          if(parallelCount(w)>1)ui.expandedLanes.add(w.id);
        }else{
          ui.expanded.delete(w.id);ui.expandedLanes.delete(w.id);
        }
      }
      break;
    case 'watchBoard':
      ui.watchBoard=value!=='close'&&!ui.watchBoard;
      draw();
      if(showFocus())$('.watch-board')?.scrollIntoView({block:'nearest'});
      return;
    case 'dismiss':ui.drawer=false;break;
    case 'move':navigateWorker(Number(value));return;
    case 'pin':pref.pin=!pref.pin;if(pref.pin&&pref.rail!=='auto')pref.rail='wide';remember();break;
    case 'rail':
      if(innerWidth<880&&!value){moveToZone('devices');return}
      if(!value&&ui.drawer&&pref.layout==='cover'&&!pref.pin){choosePref('layout','compact');valueRail('wide')}
      else valueRail(value||(pref.rail==='hidden'?pref.railBeforeHide:'hidden'));
      break;
    case 'railSize':
      if(ui.drawer&&effectiveRail()==='mini'&&innerWidth<1280){choosePref('layout','float');valueRail('wide')}
      else if(ui.drawer&&effectiveRail()==='mini'){pref.pin=true;valueRail('wide')}
      else{const wide=effectiveRail()==='wide';if(ui.drawer)pref.pin=false;valueRail(wide?'mini':'wide')}
      break;
    case 'journal':
      if(ui.view==='detail')ui.logMax=!ui.logMax;
      else{pref.dock=!(ui.logMax||pref.dock);ui.logMax=false;remember()}
      break;
    case 'logHold':toggleLogHold();return;
    case 'logScope':ui.logScope=!!Number(value);break;
    case 'logMax':ui.logMax=!ui.logMax;break;
    case 'autoscale':
      if(ui.zone==='devices')pref.autoSensors=!pref.autoSensors;
      else pref.autoscale=!pref.autoscale;
      remember();break;
    case 'notice':{
      const item=ui.mail.find(n=>n.key===Number(value));
      if(item){
        item.read=true;saveMail();
        if(workers().some(w=>w.id===item.wid)){
          closePopup();openWorker(item.wid,'detail');
        }else{
          fillInbox(item.wid);
        }
      }
      break;
    }
    case 'readAll':ui.mail.forEach(n=>n.read=true);saveMail();fillInbox();break;
    case 'notify':
      if(!Object.hasOwn(noticeTypes(),value))return;
      pref[value]=!pref[value];remember();
      if(settingsOpen())openPopup('settings');else fillInbox();
      break;
    case 'demoHit':closePopup();send('hit',String(ui.selection));return;
    case 'refresh':requestSensors();schedule(0);return;
    case 'refreshPolicy':
      settingsNavigate('general');
      id('refreshTitle').scrollIntoView({block:'start'});return;
    case 'foreground':case 'background':
      choosePref(name,Number(value));updateSensorPolicy();break;
    case 'pause':ui.paused=!ui.paused;clearTimeout(pollTimer);if(!ui.paused)schedule(0);break;
    case 'resetColor':restoreColors();saveAppearance(true);applyColors();openPopup('settings');break;
    case 'resetAppearance':resetAppearance();break;
    case 'resetLayout':
      resetNavigationOrder();
      ui.watchBoard=false;
      for(const k of ['workbench','statusBar','navStyle','referenceWidth','showReference','workerStyle','titleFont','infoFont','nav','rail','railWorker','railBeforeHide','pin','layout','railWidth','detailWidth','density','dock','dockHeight'])pref[k]=defaults[k];
      remember();openPopup('settings');break;
  }
  draw();
}
function valueRail(value){choosePref('rail',value)}
document.addEventListener('click',e=>{
  if(ui.zone==='tools'&&floatingTools()&&kit.expanded&&e.target.closest('#columns main')&&!popup.open){
    kit.expanded=false;draw();
    if(!e.target.closest('[data-action]'))return;
  }
  const plot=e.target.closest('[data-chart]');
  if(plot){if(cursor?.locked)clearCursor();else trackCursor(plot,e,true);return}
  if(cursor)clearCursor();
  if(e.target===popup){
    // Do not dismiss on release after dragging out of a control or selecting text.
    const tapped=!settingsOpen()||(outerPress&&Math.hypot(e.clientX-outerPress.x,e.clientY-outerPress.y)<8);
    outerPress=null;
    if(tapped&&outsidePanel(e))closePopup();
    return;
  }
  const el=e.target.closest('[data-action]');
  if(!el||e.target.closest('button:disabled')||getSelection()?.type==='Range'&&!e.target.closest('button'))return;
  dispatch(el.dataset.action,el);
});
document.addEventListener('input',e=>{
  const el=e.target;
  if(el.id==='query'||el.id==='logQuery'){ui[el.id]=el.value;if(el.id==='query')focusFiltered();draw()}
  // Form properties change before DOM attributes. A direct reset must still patch them.
  if(el.dataset.appearanceRange||el.dataset.ink)markupCache.delete(popup);
  if(el.dataset.ink){editPalette(el);save('colors',palette)}
  const key=el.dataset.appearanceRange;
  if(key&&Object.hasOwn(ranges,key)){
    pref[key]=el.valueAsNumber;
    const text=el.value+el.dataset.unit;
    el.style.setProperty('--rail-fill',rangeFill(key));
    el.setAttribute('aria-valuetext',text);
    el.nextElementSibling.value=text;
    applyLighting();
  }
});
document.addEventListener('change',e=>{
  const el=e.target;
  if(el.dataset.appearanceRange||el.dataset.ink)saveAppearance(!!el.dataset.ink);
  else if(el.id==='lifeFilter')dispatch('filter:'+el.value);
  else if(el.id==='workerPick')openWorker(Number(el.value),'pick');
  else if(el.id==='count'&&review){setReview(Number(el.value));draw();schedule()}
  else if(el.id==='logKind'){ui.logFilter=el.value;draw()}
});
function dismissWorkerPanel(e){
  if(!workerPanel||workerMenu.contains(e.target)||e.target.closest('[data-action^="workerMenu:"]'))return;
  closeWorkerMenu();draw();
}
document.addEventListener('pointerdown',dismissWorkerPanel,true);
document.addEventListener('focusin',dismissWorkerPanel);
popup.addEventListener('cancel',e=>{e.preventDefault();closePopup()});
document.addEventListener('keydown',e=>{
  settingsKeys(e);
  if(e.defaultPrevented)return;
  if(popup.open&&e.key==='Escape'){e.preventDefault();closePopup();return}
  if(popup.open||e.altKey||e.ctrlKey||e.metaKey)return;
  if(workerPanel&&(e.key==='Escape'||e.key==='Enter'&&e.target.id==='query'&&!e.isComposing)){
    e.preventDefault();closeWorkerMenu(true);draw();return;
  }
  if(e.key==='Escape'){e.preventDefault();back();return}
  if(e.target.id==='reportJump'&&e.key==='Enter'){e.preventDefault();e.target.blur();return}
  if(inputs.includes(e.target.tagName))return;
  if(ui.zone==='archive'&&archiveState.view==='factors'&&archiveState.open&&
      ['ArrowLeft','ArrowRight'].includes(e.key)&&!document.querySelector('#resultHistory[open]')){
    e.preventDefault();archiveAction('turn',e.key==='ArrowRight'?'next':'prev');return;
  }
  const key=e.target.dataset.resize;
  if(key&&e.key.startsWith('Arrow')){
    e.preventDefault();
    const step=(['ArrowUp','ArrowLeft'].includes(e.key)?12:-12)*(key==='referenceWidth'?-1:1);
    if(key==='railWidth'&&pref.rail==='auto')pref.rail='wide';
    pref[key]=clamp(pref[key]+step,...ranges[key]);remember();draw();return;
  }
  if(e.key==='/'){
    const trigger=$('[data-action="workerMenu:search"]');
    if(trigger?.offsetWidth){e.preventDefault();toggleWorkerMenu('search',trigger);return}
    const searchBox=$('#views input[type=search],#tools input[type=search]')||(ui.zone==='primenet'&&$('#sheet input[type=search]'));
    if(searchBox?.offsetWidth){e.preventDefault();searchBox.focus()}
  }
  if((ui.drawer||ui.view==='detail')&&ui.zone==='workers'&&['ArrowUp','ArrowDown'].includes(e.key)){
    e.preventDefault();navigateWorker(e.key==='ArrowUp'?-1:1);
  }
});
document.addEventListener('pointerdown',e=>{
  const key=e.target.dataset.resize;
  if(!key||e.button!==0)return;
  e.preventDefault();clearCursor();
  const axis=key==='dockHeight'?'clientY':'clientX';
  resize={key,axis,start:e[axis],size:pref[key],id:e.pointerId};
  e.target.setPointerCapture(e.pointerId);root.classList.add('sizing');
});
document.addEventListener('pointermove',e=>{
  if(resize?.id!==e.pointerId)return;
  const {key,axis,start,size}=resize;
  const delta=key==='referenceWidth'?e[axis]-start:start-e[axis];
  if(key==='railWidth'&&pref.rail==='auto'&&delta)pref.rail='wide';
  pref[key]=clamp(Math.round(size+delta),...ranges[key]);
  if(key==='referenceWidth')root.style.setProperty('--reference-width',pref[key]+'px');
  else geometry();
});
function endResize(e){
  if(resize?.id!==e.pointerId)return;
  resize=null;root.classList.remove('sizing');remember();draw();
}
document.addEventListener('pointerup',endResize);
document.addEventListener('pointercancel',endResize);
if(native){
  root.dataset.frame='loading';
  const title=e=>e.isTrusted&&root.dataset.frame!=='full'&&
    (root.dataset.drag==='false'||root.hasAttribute('data-pointer-glow'))&&
    e.target.closest('#command .brand,#command .menu-drag')&&!popup.open;
  let titleDown=null;
  const releaseTitle=()=>{titleDown=null};
  document.addEventListener('pointerdown',e=>{
    titleDown=e.button===0&&title(e)?{id:e.pointerId,x:e.clientX,y:e.clientY}:null;
  });
  document.addEventListener('pointermove',e=>{
    if(!titleDown||titleDown.id!==e.pointerId||!e.isTrusted)return;
    if(!(e.buttons&1)){releaseTitle();return}
    if(Math.hypot(e.clientX-titleDown.x,e.clientY-titleDown.y)<4)return;
    releaseTitle();
    native.postMessage('window:move');
  },{passive:true});
  document.addEventListener('pointerup',releaseTitle);
  document.addEventListener('pointercancel',releaseTitle);
  window.addEventListener('blur',releaseTitle);
  document.addEventListener('dblclick',e=>{
    if(e.button===0&&title(e))native.postMessage('window:maximize');
  });
}
document.addEventListener('fullscreenchange',drawCommand);
let resizeFrame=0;
window.addEventListener('resize',()=>{
  closeWorkerMenu();cancelAnimationFrame(resizeFrame);
  resizeFrame=requestAnimationFrame(()=>{clearCursor();draw();positionSettings()});
});
function visibilityChanged(){
  syncReportPolling();
  clearTimeout(pollTimer);requestSensors();schedulePnPoll();clearCursor();root.dataset.silent=String(pageHidden()||ui.paused);
  if(ui.ready&&!pageHidden()&&!ui.preview&&performance.now()-ui.revisedAt>4500){
    ui.stale=true;
    draw();
  }
  if(!pageHidden()&&!ui.paused)schedule(0);
}
if(!native)document.addEventListener('visibilitychange',visibilityChanged);
applyColors();
refreshLanguages(false).finally(()=>poll());
