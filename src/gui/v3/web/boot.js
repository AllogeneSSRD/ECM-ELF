// Local presentation preferences do not change the workflow or authorization.
const popup=id('popup');
let focusBefore=null,resize=null;
const colorSettings=read('colors',{});
const palette={};
for(const theme of choices.theme){
  const stored=colorSettings[theme];
  if(Array.isArray(stored)&&stored.length===3&&stored.every(c=>typeof c==='string'&&/^#[\da-f]{6}$/i.test(c)))palette[theme]=stored;
}
const themeColors={day:['#37d6f6','#0486a9','#ef752f'],stellar:['#f6b0dc','#7ecbff','#f2a6d7']};
function applyColors(){
  const chosen=palette[pref.theme];
  ['--signal','--first','--second'].forEach((k,i)=>{
    const value=chosen?.[i];
    if(/^#[\da-f]{6}$/i.test(value))root.style.setProperty(k,value);
    else root.style.removeProperty(k);
  });
  // A custom accent can be much darker than either default palette.
  if(!chosen){root.style.removeProperty('--on-signal');root.style.removeProperty('--lamp');return}
  const [r,g,b]=chosen[0].slice(1).match(/../g).map(pair=>{
    const c=parseInt(pair,16)/255;
    return c<=.04045?c/12.92:((c+.055)/1.055)**2.4;
  });
  const light=.2126*r+.7152*g+.0722*b;
  root.style.setProperty('--on-signal',light>.179?'#000':'#fff');
  root.style.setProperty('--lamp',light>.31?chosen[0]:'color-mix(in srgb,var(--signal) 35%,white)');
}
function setting(label,html){return `<div class="setting"><strong>${label}</strong>${html}</div>`}
const surfaces=()=>[
  ['day','default','#fcfdfe',t('paper.day.default')],['day','mist','#e6edef',t('paper.day.mist')],['day','sand','#f9f4e9',t('paper.day.sand')],
  ['stellar','default','#121c33',t('paper.stellar.default')],['stellar','gray','#2b2b2b',t('paper.stellar.gray')],
  ['stellar','pine','#152c2c',t('paper.stellar.pine')],['stellar','ink','#14161a',t('paper.stellar.ink')]
];
// Settings share #popup with confirmation forms. Only this page moves.
// Keep dock positions relative to the available width, and the title at the
// same height when controls wrap or the panel is collapsed.
const savedPanel=read('settingsPosition',{});
let panelX=finite(savedPanel.x)?clamp(savedPanel.x,0,1):1;
let panelY=finite(savedPanel.y)?savedPanel.y:null;
let panelDrag=null,outerPress=null,settingsFolded=false;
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
  const bar=e.target.closest('.popup-top');
  if(!bar||e.target.closest('button'))return;
  const r=popup.getBoundingClientRect();
  panelDrag={id:e.pointerId,dx:e.clientX-r.left,dy:e.clientY-r.top};
  bar.setPointerCapture(e.pointerId);
  popup.classList.add('moving');
});
popup.addEventListener('pointermove',e=>{
  if(panelDrag?.id===e.pointerId)positionSettings(e.clientX-panelDrag.dx,e.clientY-panelDrag.dy);
});
function endPanelDrag(e){
  if(panelDrag?.id!==e.pointerId)return;
  panelDrag=null;popup.classList.remove('moving');rememberPanel();
}
popup.addEventListener('pointerup',endPanelDrag);
popup.addEventListener('lostpointercapture',endPanelDrag);
popup.addEventListener('pointercancel',e=>{outerPress=null;endPanelDrag(e)});
popup.addEventListener('dblclick',e=>{
  if(settingsOpen()&&e.target.closest('.popup-top')&&!e.target.closest('button'))alignSettings(.5);
});
new ResizeObserver(()=>positionSettings()).observe(popup);
function settings(){
  const theme=t('settings_theme');
  const option=(key,label,items)=>setting(label,group(key,items,pref[key]));
  const colors=['--signal','--first','--second'].map((key,i)=>{
    const current=palette[pref.theme]?.[i]||themeColors[pref.theme][i];
    const value=/^#[\da-f]{6}$/i.test(current)?current:themeColors[pref.theme][i];
    return `<label><input type="color" data-ink="${i}" value="${value}">${[theme,t('common.stage1'),t('common.stage2')][i]}</label>`;
  }).join('');
  return `<div class="settings"${settingsFolded?" hidden":""}>
    ${setting(t('menu.language'),languageControls())}
    ${option('theme',theme,[['day',t('light'),'sun'],['stellar',t('nav.stellar_dark'),'star']])}
    ${setting(t('settings.surface'),`<div class="papers">${surfaces().map(([theme,key,color,label])=>
      button('paper:'+theme+':'+key,label,'',`<svg width="13" height="13" aria-hidden="true"><rect width="13" height="13" fill="${color}"/></svg>${label}`,'',pref.theme===theme&&pref[theme+'Paper']===key)).join('')}</div>`)}
    ${option('workbench',t('settings.workspace_layout'),[['original',t('settings.original')],['A',t('settings.a_compact')],['B',t('settings.b_workbench')],['C',t('settings.c_duty')]])}
    ${option('workerStyle',t('settings.worker_rows'),[['classic',t('settings.original')],['badge',t('settings.a_labels')],['track',t('settings.b_track')],['console',t('settings.c_console')]])}
    ${setting(t('settings.colors'),`<div class="colors">${colors}${button('resetColor',t('settings.restore_colors'),'refresh')}</div>`)}
    ${option('motion',t('settings.motion'),[['duty',t('worker.duty')],['immersive',t('worker.immersive')]])}
    ${option('titleFont',t('settings.headings'),[['saira','Saira'],['system',t('settings.system')]])}
    ${option('infoFont',t('settings.data_font'),[['system',t('settings.system')],['consolas','Consolas'],['cascadia','Cascadia Mono']])}
    ${option('density',t('settings.density'),[['tight',t('settings.fine')],['compact',t('settings.compact')],['standard',t('settings.standard')]])}
    ${option('navStyle',t('settings.navigation_style'),[['auto',t('worker.auto')],['icons',t('tools.icons')],['labels',t('settings.icons_and_text')]])}
    ${option('nav',t('settings.navigation'),[['left',t('settings.left'),'left'],['top',t('settings.top'),'top'],['right',t('settings.right'),'right']])}
    ${option('rail',t('nav.sensors'),[['wide',t('archive.full')],['mini',t('settings.mini')],['hidden',t('settings.hide')]])}
    ${setting(t('menu.inspector'),group('layout',[['compact',t('settings.compact_label'),'right'],['float',t('settings.float'),'float'],['cover',t('settings.cover'),'panel'],['pinned',t('settings.pin'),'pin']],pref.pin?'pinned':pref.layout))}
    ${onDesktop()?setting(t('settings.close_window'),group('closeMode',[
      ['busy',t('settings.tray_when_busy')],['tray',t('settings.always_tray')],['exit',t('settings.stop_and_exit')]],ui.snapshot.local?.close)):''}
    <div class="settings-end">
     ${button('resetLayout',t('menu.reset_layout'),'refresh',t('menu.reset_layout'))}
     <div class="spacer"></div>
     ${ui.preview?button('demoHit',t('settings.simulate_a_hit'),'star',t('settings.demo_hit'),'',null,!selected()||ui.paused):''}
     ${onDesktop()?button('work:edit',t('nav.workflow'),'stack',t('nav.workflow')):''}
     ${button('closePopup',t('settings_done'),'check',t('settings_done'),'ink-button')}
    </div></div>`;
}
function help(){
  const keys=[
    [['Esc'],t('settings.back_help')],
    [['/'],t('settings.search_help')],
    [['↑','↓'],t('settings.worker_navigation_help')],
    [['←','↑','↓','→'],t('settings.divider_help')],
    [['←','→'],t('settings.atlas_help')],
    [['Ctrl','S'],t('settings.save_help')]
  ];
  const mouse=[
    [t('worker.layout_and_display'),t('settings.title_bar_help')],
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
  if(panelDrag){rememberPanel();panelDrag=null;popup.classList.remove('moving')}
  outerPress=null;
  nextAction=null;ui.dialog='';
  if(id('token'))id('token').value='';
  popup.close();
  put(popup,'');
  focusBefore?.focus({preventScroll:true});focusBefore=null;
}
function openPopup(type){
  closeWorkerMenu();
  if(!popup.open)focusBefore=document.activeElement;
  if(type==='settings'&&!settingsOpen()){settingsFolded=false;refreshLanguages(false)}
  clearCursor();ui.dialog=type;
  const title={settings:t('worker.layout_and_display'),help:t('worker.guide'),
    login:t('settings.authorize_control'),inbox:t('nav.inbox'),confirmStop:t('settings.stop_all_workers')}[type];
  const close=button('closePopup',t('window.close'),'close');
  let body='';
  if(type==='settings')body=settings();
  if(type==='help')body=help();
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
  if(type==='settings')positionSettings();
  if(type==='login')id('token').focus();
}
function choosePref(k,v){
  if(k==='layout'){
    pref.pin=v==='pinned';
    if(pref.pin||v==='float'||v==='compact')pref.rail='wide';
  }
  if(k==='rail'&&v!=='wide')pref.pin=false;
  if(k==='samples'||k==='window')v=Number(v);
  if(choices[k]?.includes(v))pref[k]=v;
  remember();applyColors();
  if(ui.dialog==='settings')openPopup('settings');
}
function moveToZone(zone,device='all'){
  if(ui.zone==='workers'&&zone!=='workers')ui.savedWorker={drawer:ui.drawer,logMax:ui.logMax,top:id('sheet').scrollTop};
  if(ui.zone==='tools'&&zone!=='tools')kit.from=null;
  ui.zone=zone;ui.device=device;ui.logical=null;
  ui.drawer=zone==='workers'&&!!ui.savedWorker?.drawer&&!!selected()&&ui.view!=='detail';
  ui.logMax=zone==='workers'&&!!ui.savedWorker?.logMax;
  draw();
  id('sheet').scrollTop=zone==='workers'?ui.savedWorker?.top||0:0;
  if(zone==='workers')ui.savedWorker=null;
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
    if(ui.logical){ui.logical=null;draw()}
    else if(ui.device!=='all'){ui.device='all';draw()}
    else if(!ui.monitor)moveToZone('workers');
    return;
  }
  if(ui.zone==='tools'){leaveKit();return}
  if(ui.zone==='archive'||ui.zone==='workflow'){workspaceBack();return}
  if(ui.drawer){ui.drawer=false;draw();return}
  if(ui.logMax){ui.logMax=false;draw();return}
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
    case 'pn':pnAction(value,extra).catch(e=>toast(e.message));return;
    case 'batch':batchDialog();return;
    case 'control':send(value,extra);return;
    case 'stopAll':closePopup();send('stop','all');return;
    case 'browser':if(!onDesktop()||ui.snapshot.local?.url)native?.postMessage('browser');else openService();return;
    case 'work':case 'closeMode':case 'service':case 'logs':case 'console':case 'archive':case 'edit':workspaceAction(name,value,extra);return;
    case 'fullscreen':(document.fullscreenElement?document.exitFullscreen():root.requestFullscreen()).catch(()=>toast(t('settings.full_screen_unavailable')));return;
    case 'paper':
      if(choices.theme.includes(value)&&choices[value+'Paper'].includes(extra)){
        pref[value+'Paper']=extra;choosePref('theme',value);
      }
      break;
    case 'reference':pref.showReference=!pref.showReference;remember();break;
    case 'navStyle':case 'workbench':case 'titleFont':case 'infoFont':case 'workerStyle':choosePref(name,value);break;
    case 'theme':choosePref('theme',value||(pref.theme==='day'?'stellar':'day'));break;
    case 'motion':case 'density':case 'nav':case 'layout':case 'samples':case 'window':choosePref(name,value);break;
    case 'zone':if(value!==ui.zone)moveToZone(value);return;
    case 'board':boardAction(value);return;
    case 'view':setView(value);return;
    case 'device':moveToZone('devices',ui.zone==='devices'&&ui.device===value?'all':value);return;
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
      const opening=extra==='row'&&!ui.expanded.has(wid);
      if(opening)ui.expanded.add(wid);
      if(opening||!ui.expandedLanes.has(wid))ui.expandedLanes.add(wid);
      else ui.expandedLanes.delete(wid);
      break;
    }
    case 'expand':case 'fold':
      for(const w of filtered()){
        if(name==='expand'){
          ui.expanded.add(w.id);
          if(laneCount(w)>1)ui.expandedLanes.add(w.id);
        }else{
          ui.expanded.delete(w.id);ui.expandedLanes.delete(w.id);
        }
      }
      break;
    case 'dismiss':ui.drawer=false;break;
    case 'move':navigateWorker(Number(value));return;
    case 'pin':pref.pin=!pref.pin;if(pref.pin)pref.rail='wide';remember();break;
    case 'rail':
      if(innerWidth<880&&!value){moveToZone('devices');return}
      if(!value&&ui.drawer&&pref.layout==='cover'&&!pref.pin){choosePref('layout','compact');valueRail('wide')}
      else valueRail(value||(pref.rail==='hidden'?'wide':'hidden'));
      break;
    case 'railSize':
      if(ui.drawer&&effectiveRail()==='mini'&&innerWidth<1280){choosePref('layout','float')}
      else if(ui.drawer&&effectiveRail()==='mini'){pref.pin=true;valueRail('wide')}
      else{if(ui.drawer)pref.pin=false;valueRail(pref.rail==='wide'?'mini':'wide')}
      break;
    case 'journal':
      if(ui.view==='detail')ui.logMax=!ui.logMax;
      else{pref.dock=!pref.dock;ui.logMax=false;remember()}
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
    case 'notify':pref[value]=!pref[value];remember();fillInbox();break;
    case 'demoHit':closePopup();send('hit',String(ui.selection));return;
    case 'refresh':schedule(0);return;
    case 'pause':ui.paused=!ui.paused;clearTimeout(pollTimer);if(!ui.paused)schedule(0);break;
    case 'resetColor':pref[pref.theme+'Paper']='default';delete palette[pref.theme];save('colors',palette);applyColors();openPopup('settings');break;
    case 'resetLayout':
      for(const k of ['workbench','navStyle','referenceWidth','showReference','workerStyle','titleFont','infoFont','nav','rail','pin','layout','railWidth','detailWidth','density','dock','dockHeight'])pref[k]=defaults[k];
      remember();openPopup('settings');break;
  }
  draw();
}
function valueRail(value){choosePref('rail',value)}
document.addEventListener('click',e=>{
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
  if(el.dataset.ink){
    const colors=palette[pref.theme]||[...themeColors[pref.theme]];
    colors[Number(el.dataset.ink)]=el.value;
    palette[pref.theme]=colors;applyColors();save('colors',palette);
  }
});
document.addEventListener('change',e=>{
  const el=e.target;
  if(el.id==='pagePicker'&&el.value)dispatch(el.value);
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
  if(popup.open&&e.key==='Escape'){e.preventDefault();closePopup();return}
  if(popup.open||e.altKey||e.ctrlKey||e.metaKey)return;
  if(workerPanel&&(e.key==='Escape'||e.key==='Enter'&&e.target.id==='query'&&!e.isComposing)){
    e.preventDefault();closeWorkerMenu(true);draw();return;
  }
  if(e.key==='Escape'){e.preventDefault();back();return}
  if(inputs.includes(e.target.tagName))return;
  if(ui.zone==='archive'&&archiveState.view==='factors'&&archiveState.open&&
      ['ArrowLeft','ArrowRight'].includes(e.key)&&!document.querySelector('#resultHistory[open]')){
    e.preventDefault();archiveAction('turn',e.key==='ArrowRight'?'next':'prev');return;
  }
  const key=e.target.dataset.resize;
  if(key&&e.key.startsWith('Arrow')){
    e.preventDefault();
    const step=(['ArrowUp','ArrowLeft'].includes(e.key)?12:-12)*(key==='referenceWidth'?-1:1);
    pref[key]=clamp(pref[key]+step,...ranges[key]);remember();draw();return;
  }
  if(e.key==='/'){
    const trigger=$('[data-action="workerMenu:search"]');
    if(trigger?.offsetWidth){e.preventDefault();toggleWorkerMenu('search',trigger);return}
    const searchBox=$('#tools input[type=search]');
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
document.addEventListener('fullscreenchange',drawCommand);
let resizeFrame=0;
window.addEventListener('resize',()=>{
  closeWorkerMenu();cancelAnimationFrame(resizeFrame);
  resizeFrame=requestAnimationFrame(()=>{clearCursor();draw();positionSettings()});
});
document.addEventListener('visibilitychange',()=>{
  clearTimeout(pollTimer);clearCursor();root.dataset.silent=String(document.hidden||ui.paused);
  if(ui.ready&&!document.hidden&&!ui.preview&&performance.now()-ui.revisedAt>4500){
    ui.stale=true;
    draw();
  }
  if(!document.hidden&&!ui.paused)schedule(0);
});
applyColors();
refreshLanguages(false).finally(()=>poll());
