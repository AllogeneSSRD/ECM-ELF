// Application chrome stays independent of the active page. Only view identifiers
// travel in a pop-out URL. Drafts, authentication and commands never do.
const barKeys={file:'F',view:'V',run:'R',connect:'C',settings:'S',language:'L',help:'H'};
const appMenus=id('appMenus');
const popoutZones=['workers','devices','archive','workflow','primenet','tools'];
function readPopout(){
  if(!location.hash.startsWith('#popout=')||location.hash.length>2056)return null;
  try{
    const data=JSON.parse(decodeURIComponent(location.hash.slice(8)));
    return popoutZones.includes(data?.zone)?data:null;
  }catch{return null}
}
const popout=readPopout();
function viewSpec(dest){
  const current=dest==='current',zone=current?ui.zone:['detail','events','matrix'].includes(dest)?'workers':dest;
  const spec={zone};
  if(zone==='workers'){
    spec.view=current?ui.logMax?'events':ui.drawer?'detail':ui.view:dest==='workers'?'overview':dest;
    spec.worker=ui.selection;
  }else if(current){
    if(zone==='devices'){spec.device=ui.device;spec.clocks=ui.clocks}
    if(zone==='archive'){spec.view=archiveState.view;spec.source=archiveState.source}
    if(zone==='workflow'){spec.worker=editor.scope;spec.group=editor.group}
    if(zone==='primenet')spec.view=pnState.subtab;
    if(zone==='tools')spec.view=kit.tab;
  }
  if(ui.preview)spec.count=ui.count;
  return spec;
}
function openView(dest){
  const spec=viewSpec(dest);
  if(!popoutZones.includes(spec.zone)||ui.monitor&&spec.zone!=='devices')return;
  const token=encodeURIComponent(JSON.stringify(spec));
  if(native){native.postMessage('window:popout:'+token);return}
  const url=new URL(location.href);
  url.hash='popout='+token;
  const child=window.open(url,'_blank','popup=yes,width=1160,height=780,resizable=yes,scrollbars=yes');
  if(child)child.opener=null;
  else toast(t('bar.blocked'));
}
function restoreView(spec=popout){
  if(!spec)return;
  const {zone,view,worker,device,group}=spec;
  if(ui.monitor&&zone!=='devices'||zone==='archive'&&!ui.preview&&!ui.snapshot.archive)return;
  if(zone==='workers'){
    if(workers().some(w=>w.id===worker))ui.selection=worker;
    if(['matrix','tasks','detail'].includes(view)&&!(view==='detail'&&!selected()))ui.view=view;
    ui.logMax=view==='events';
  }else{
    if(zone==='tools'&&kitNames().some(([key])=>key===view))kit.tab=view;
    if(zone==='archive'){
      if(view==='factors')archiveState.view=view;
      if(onDesktop()&&spec.source==='imports')archiveState.source='imports';
    }
    if(zone==='workflow'&&workers().some(w=>w.id===worker))editor.scope=worker;
    moveToZone(zone,zone==='devices'&&typeof device==='string'&&/^(cpu|ram|(?:gpu|npu)\d{1,4})$/.test(device)?device:'all');
    if(zone==='devices'&&spec.clocks===true&&!ui.monitor)dispatch('kit:gpu');
    if(zone==='workflow'&&flowGroups().some(([key])=>key===group))jumpToGroup(group);
    if(zone==='primenet'){restoringNet=view;restoreNetTab()}
  }
}
let restoringNet='';
function restoreNetTab(){
  if(!restoringNet||ui.zone!=='primenet'||!pnTabs().some(([key])=>key==='pn:sub:'+restoringNet))return;
  pnSwitch(restoringNet);
}

const barPins=['theme','settings','fullscreen','browser'];
function readPins(){
  const pins=read('barPins',['theme']);
  return Array.isArray(pins)?barPins.filter(k=>pins.includes(k)):['theme'];
}
let pinnedTools=readPins(),menuRoot='',menuHovered=false,barReturn=null,menuDelay=0,windowTopmost=false;
let lastDirty=false,lastCaption='',dragFrame=0,dragTargets=[];
function updateDraftState(){
  if(!native)return;
  const dirty=!!(editor.changes.size||pnState?.draft?.dirty?.size);
  if(lastDirty===dirty)return;
  lastDirty=dirty;
  native.postMessage(dirty?'window:dirty':'window:clean');
}
function queueCaption(){
  if(!native||dragFrame)return;
  dragFrame=requestAnimationFrame(()=>{
    dragFrame=0;
    const boxes=(menuRoot||document.querySelector("dialog[open]:modal")?[]:dragTargets).map(el=>el.getBoundingClientRect()).filter(b=>b.width&&b.height);
    const rects=boxes.map(b=>[b.left,b.top,b.right,b.bottom].map(x=>Math.round(x*devicePixelRatio)).join(',')).join(';');
    if(rects!==lastCaption){native.postMessage('window:drag:'+rects);lastCaption=rects}
  });
}
const captionObserver=native?new ResizeObserver(queueCaption):null;
if(native)new MutationObserver(queueCaption).observe(document.body,{subtree:true,attributes:true,attributeFilter:['open']});
function syncCaption(){
  if(!native)return;
  const targets=Array.from(document.querySelectorAll('#command .brand,#command .menu-drag'));
  if(targets.length!==dragTargets.length||targets.some((el,i)=>el!==dragTargets[i])){
    captionObserver.disconnect();
    dragTargets=targets;
    for(const el of targets)captionObserver.observe(el);
  }
  queueCaption();
  updateDraftState();
}
function aboutPanel(){
  const host=native?'WebView2':t('nav.browser');
  const mode=ui.preview?t('nav.demo'):ui.monitor?t('nav.local_sensors_read_only'):'';
  const link=(key,label,cls='')=>`<a class="${cls}" href="${projectLinks[key]}" target="_blank" rel="noopener noreferrer">${label}${icon('open')}</a>`;
  return `<div class="about-app">
    <header>${mark}<div><strong>ECM-ELF</strong><span>GUI v3</span></div>
      ${button('bar:copy',t('about.copy'),'copy','v'+programVersion,'about-version')}</header>
    <p>${t('about.summary')}</p>
    <dl>
      <div><dt>${t('about.runtime')}</dt><dd>${host}${mode?' · '+mode:''}</dd></div>
      <div><dt>${t('about.license')}</dt><dd>${link('license','GNU GPL v3')}</dd></div>
      <div><dt>GitHub</dt><dd>${link('repo',projectLinks.repo.split('/').slice(-2).join('/'),'about-repo')}</dd></div>
    </dl>
    <footer>${link('manual',t('about.manual'))}${link('releases',t('about.releases'))}${link('issues',t('about.issues'))}</footer>
  </div>`;
}
function canOpenBrowser(){
  return native&&!ui.snapshot.local?.no_web&&(ui.browserAvailable||!!ui.snapshot.local?.url);
}
function quickItems(){
  return [
    ['theme',t('worker.toggle_theme'),pref.theme==='day'?'moon':'sun','theme-quick'],
    ['settings',t('nav.settings'),'appearance','appearance-link'],
    ['fullscreen',t('nav.toggle_full_screen'),document.fullscreenElement?'restore':'full','fullscreen'],
    ...(canOpenBrowser()?[['browser',t('nav.open_in_browser'),'browser','external']]:[])
  ];
}
function zoneLabel(){
  return ({workers:ui.logMax?t('notice.events'):ui.view==='detail'?t('nav.worker_details'):t('worker.title'),
    devices:t('device.performance'),primenet:'PrimeNet',tools:t('nav.tools'),workflow:t('nav.workflow'),archive:t('nav.archive')})[ui.zone];
}
function drawMenuBar(){
  const count=unread();
  const categories=Object.keys(barKeys).filter(k=>!ui.monitor||!['file','run'].includes(k));
  const tab=(key,content)=>`<button type="button" role="menuitem" data-menu="${key}" aria-expanded="${menuRoot===key}" aria-haspopup="menu"
    aria-label="${t('bar.'+key)}" ${barKeys[key]?`aria-keyshortcuts="Alt+${barKeys[key]}"`:''}>${content}</button>`;
  const quick=quickItems().filter(([action])=>pinnedTools.includes(action)).map(([action,label,glyph,cls])=>
    button(action,label,glyph,'',cls)).join('');
  const title=popout?zoneLabel():'';
  const reviewTools=ui.preview?`<div class="review-tools">
    <select id="count" aria-label="${t('nav.review_size')}">${[1,16,32,64].map(n=>`<option value="${n}" ${n===ui.count?'selected':''}>${n}</option>`).join('')}</select>
    ${button('pause',ui.paused?t('nav.resume'):t('nav.pause_demo'),ui.paused?'play':'pause','','',ui.paused)}</div>`:'';
  put('command',`<div class="brand">${mark}<span>ECM-ELF</span></div>
    <div class="app-tabs" role="menubar" aria-label="${t('bar.main')}">
      ${tab('main',icon('queue'))}${categories.map(k=>tab(k,t('bar.'+k))).join('')}
    </div>
    <div class="menu-drag spacer">${title?`<span class="view-title">${title}</span>`:commandAccent(workbenchLayout())}</div>
    ${reviewTools}<div class="top-tools" title="${t('bar.actionsHelp')}">
      ${popout&&native?button('bar:top',t('bar.top'),'pin','','window-pin',windowTopmost):''}
      ${quick}${button('inbox',t('nav.inbox'),count?'letter':'inbox',count?`<b>${count}</b>`:'','inbox-button')}
    </div>${captionButtons()}`);
  const art=id('commandArt');
  if(art&&!art.firstElementChild)art.innerHTML=commandRibbon();
  if(title){
    const caption=$('#command .view-title').textContent+' · ECM-ELF';
    if(document.title!==caption)document.title=caption;
  }
  syncCaption();
}
function menuItems(key){
  const row=(action,label,glyph='',hint='',disabled=false,checked=null)=>({action,label,glyph,hint,disabled,checked});
  const sub=(next,label,glyph='')=>({next,label,glyph});
  const desktop=onDesktop(),w=selected(),busy=busyFlow()||editor.saving||!!exitPanel;
  const local=desktop&&!ui.snapshot.local?.no_web;
  const watch=ui.snapshot.task_watch?'off':'on';
  const session=ui.authorized?'logout':'login';
  switch(key){
    case 'main':return Object.keys(barKeys).filter(k=>!ui.monitor||!['file','run'].includes(k)).map(k=>sub(k,t('bar.'+k)));
    case 'file':{
      const pn=id('pnConfigForm')&&$('[data-action="pnset:save"]');
      return [
        ...(desktop?[
          row('work:new',t('bar.new'),'queue','Ctrl+N',busy),
          row('work:open',t('bar.open'),'open','Ctrl+O',busy),
          ...(ui.snapshot.local?.recent?.length?[sub('recent',t('bar.recent'),'clock')]:[]),
          row('work:reload',t('workflow.reload'),'refresh','',busy||!flowReady()),null]:[]),
        row('work:edit',(desktop||ui.preview?t('bar.edit'):t('settings.field_reference'))+' · TOML','gear'),
        ...(pn?[row('pnset:save','PrimeNet · '+esc(pn.textContent.trim()),'check','Ctrl+S',pn.disabled)]:
          desktop||ui.preview?[row('edit:save',t('workflow.save_changes'),'check','Ctrl+S',!canSave())]:
          [row('',t('bar.browserNote'),'lock','',true)]),
        ...(desktop?[row('work:duplicate',t('bar.saveAs')+'…','copy','Ctrl+Shift+S',busy||!flowReady())]:[]),
        ...(popout?[null,row('bar:close',t('bar.close'),'close')]:
          desktop?[null,row('caption:quit',t('bar.exit'),'exit','',!!exitPanel)]:[])
      ];
    }
    case 'recent':return (ui.snapshot.local?.recent||[]).map((path,index)=>
      row('work:recent'+index,esc(path),'','',busy||path===ui.snapshot.local.path,path===ui.snapshot.local.path));
    case 'view':return [
      row('bar:pop:current',t('bar.popout'),'float',native?'Ctrl+Shift+P':''),
      ...(!ui.monitor?[sub('pop',t('bar.choose'),'open')]:[]),
      ...(native&&popout?[row('bar:top',t('bar.top'),'pin','',false,windowTopmost)]:[]),
      ...(native&&popout?[row('caption:main',t('bar.home'),'back')]:[]),null,
      ...(!ui.monitor?[row('navToggle',navigationToggleLabel(),pref.nav,'Ctrl+B')]:[]),
      ...(ui.zone==='workers'?[
        row('rail',t('nav.sensors'),'panel','',innerWidth<880||ui.drawer&&innerWidth<1050,effectiveRail()!=='hidden'),
        ...(ui.view==='overview'?[row('watchBoard',t('worker.bottom_panel'),'detail','',ui.logMax||!w||workerFiltered(),ui.watchBoard)]:[]),
        row('journal',t('notice.events'),'events','',false,ui.logMax||ui.view!=='detail'&&pref.dock)]:[]),
      row('bar:status',t('bar.bottom'),'overview','',false,pref.statusBar),null,
      ...(native?[sub('zoom',t('bar.zoom'),'search')]:[]),
      row('fullscreen',t('nav.toggle_full_screen'),'full',native?'F11':'',false,!!document.fullscreenElement)
    ];
    case 'pop':return [
      row('bar:pop:workers',t('nav.overview'),'stack'),
      row('bar:pop:detail',t('nav.worker_details')+(w?' · '+workerNo(w):''),'detail','',!w),
      row('bar:pop:matrix',t('nav.timing_matrix'),'grid'),
      row('bar:pop:events',t('notice.events'),'events'),
      row('bar:pop:devices',t('device.performance'),'monitor'),null,
      row('bar:pop:archive',t('nav.archive'),'archive','',!ui.preview&&!ui.snapshot.archive),
      row('bar:pop:workflow',t('nav.workflow'),'gear'),
      row('bar:pop:primenet','PrimeNet','globe'),row('bar:pop:tools',t('nav.tools'),'toolkit')
    ];
    case 'zoom':return [row('caption:zoomIn',t('bar.in'),'','Ctrl++'),row('caption:zoomOut',t('bar.out'),'','Ctrl+−'),row('caption:zoomReset',t('bar.resetZoom'),'','Ctrl+0')];
    case 'run':return [
      row('control:start:all',t('action.start_all'),'play','',!canSend('start','all')),
      row('confirmStop',t('nav.safe_stop_all'),'stop','',!canSend('stop','all')),
      row('control:watch:'+watch,t('worker.task_watch'),'queue','',!canSend('watch',watch),watch==='off'),
      ...(ui.zone==='workers'&&w?[null,w.can_stop?
        row('control:stop:'+w.id,t('action.stop')+' · '+workerNo(w),'stop','',!canSend('stop',String(w.id))):
        row('control:start:'+w.id,t('worker.start')+' · '+workerNo(w),'play','',!canSend('start',String(w.id)))]:[]),
      ...(desktop?[null,row('bar:batch',t('bar.batch'),'grid','',!filtered().length||!!exitPanel||!available()||!ui.snapshot.control)]:[])
    ];
    case 'connect':return [
      ...(canOpenBrowser()?[row('browser',t('nav.open_in_browser'),'browser')]:[]),
      ...(local?[row('service:show',t('workflow.web_access')+'…','globe')]:[]),
      ...(!native&&!ui.preview&&!ui.monitor?[row(session,t(ui.authorized?'nav.sign_out':'nav.authorize'),ui.authorized?'exit':'lock','',ui.busy)]:[]),
      row('refresh',t('nav.refresh_snapshot'),'refresh')
    ];
    case 'settings':return [
      row('settings',t('nav.settings')+'…','appearance','Ctrl+,'),
      sub('pins',t('bar.actions'),'style'),
      ...(desktop&&ui.zone==='workers'&&w?[null,row('work:worker:'+w.id,t('worker.configure_worker')+' · '+workerNo(w),'gear')]:[])
    ];
    case 'pins':return quickItems().map(([v,label,glyph])=>row('bar:pin:'+v,label,glyph,'',false,pinnedTools.includes(v)));
    case 'language':return [
      ...Array.from(new Map([...sharedLanguages,...imports]),([id,pack])=>({...row('bar:lang',esc(pack.name),'','',false,languageChoice===id),language:id})),
      null,row('bar:languages',t('bar.languages')+'…','gear')
    ];
    case 'help':return [row('help',t('worker.guide'),'help','F1'),null,row('bar:about',t('bar.about'),'stack')];
  }
  return [];
}
// Each level is a sibling so a scrolling parent cannot clip its flyout.
// On small screens a back row replaces the parent without losing its place.
const barStack=[];
const topButtons=()=>Array.from(document.querySelectorAll('#command [data-menu]')).filter(el=>el.offsetWidth);
const activeLevel=()=>barStack.at(-1);
function closeLevels(depth){
  clearTimeout(menuDelay);
  while(barStack.length>depth){
    const {box,anchor}=barStack.pop();
    box.remove();anchor?.setAttribute('aria-expanded','false');
  }
  if(depth)activeLevel().box.hidden=false;
}
function closeBar(focus=false){
  if(!menuRoot)return;
  closeLevels(0);
  menuRoot='';appMenus.hidden=true;queueCaption();
  if(focus&&barReturn?.isConnected)barReturn.focus({preventScroll:true});
  barReturn=null;
}
function focusEntry(level,n=0){
  const buttons=Array.from(level.box.querySelectorAll('button:not(:disabled)'));
  buttons[(n+buttons.length)%buttons.length]?.focus({preventScroll:false});
}
function popLevel(){
  if(barStack.length<2){closeBar(true);return}
  const {anchor}=activeLevel();closeLevels(barStack.length-1);anchor.focus();
}
function openLevel(key,anchor,depth=0,keyboard=false){
  clearTimeout(menuDelay);
  if(barStack[depth]?.key===key&&barStack[depth].anchor===anchor){
    if(keyboard)focusEntry(barStack[depth]);
    return;
  }
  closeLevels(depth);
  const ref=anchor.getBoundingClientRect(),parent=activeLevel();
  const box=document.createElement('div'),entries=menuItems(key);
  box.className='app-menu';
  box.setAttribute('role','menu');
  box.setAttribute('aria-label',anchor.getAttribute('aria-label')||anchor.textContent.trim());
  box.dataset.level=key;
  const narrow=depth&&innerWidth<560||depth>=2&&innerWidth<800;
  box.innerHTML=(narrow?`<button type="button" role="menuitem" data-menu-back tabindex="-1">${icon('prev')}<span>${t('worker.back')}</span></button><hr>`:'')+
    entries.map((e,i)=>e?`<button type="button" tabindex="-1" data-entry="${i}" ${e.disabled?'disabled':''}
      ${e.next?`data-submenu="${e.next}" aria-haspopup="menu" aria-expanded="false"`:`data-action="${e.action}"`}
      ${e.checked!=null?`role="menuitemcheckbox" aria-checked="${e.checked}"`:'role="menuitem"'}>
      ${e.checked!=null?(e.checked?icon('check'):'<i></i>'):e.glyph?icon(e.glyph):'<i></i>'}
      <span>${e.label}</span>${e.next?icon('next'):e.hint?`<kbd>${e.hint}</kbd>`:''}</button>`:'<hr>').join('');
  appMenus.append(box);appMenus.hidden=false;
  const item={box,entries,anchor,key};barStack.push(item);
  if(anchor.hasAttribute('aria-expanded'))anchor.setAttribute('aria-expanded','true');
  let x=ref.left,y=ref.bottom+2;
  if(depth){
    const p=parent.box.getBoundingClientRect();
    if(narrow){x=p.left;y=p.top;parent.box.hidden=true}
    else{x=p.right+box.offsetWidth<innerWidth-4?p.right-2:p.left-box.offsetWidth+2;y=ref.top-5}
  }
  box.style.left=clamp(x,4,Math.max(4,innerWidth-box.offsetWidth-4))+'px';
  box.style.top=clamp(y,4,Math.max(4,innerHeight-box.offsetHeight-4))+'px';
  box.addEventListener('pointerover',e=>{
    if(e.pointerType!=='mouse')return;
    clearTimeout(menuDelay);
    const btn=e.target.closest('[data-entry]');
    if(!btn||btn===barStack[depth+1]?.anchor||innerWidth<560||depth>=1&&innerWidth<800)return;
    const entry=entries[btn.dataset.entry];
    menuDelay=setTimeout(()=>{
      if(item!==barStack[depth])return;
      if(entry.next)openLevel(entry.next,btn,depth+1);
      else closeLevels(depth+1);
    },155);
  });
  box.addEventListener('scroll',()=>closeLevels(depth+1));
  box.addEventListener('click',e=>{
    e.stopPropagation();
    if(e.target.closest('[data-menu-back]')){popLevel();return}
    const btn=e.target.closest('[data-entry]');
    if(!btn||btn.disabled)return;
    const entry=entries[btn.dataset.entry];
    if(entry.next){openLevel(entry.next,btn,depth+1,e.detail===0);return}
    closeBar(true);
    if(entry.language)displayLanguage(entry.language);
    else dispatch(entry.action);
  });
  if(keyboard)focusEntry(item,narrow&&entries.some(e=>e&&!e.disabled)?1:0);
}
function openBar(key,keyboard=false,trigger=null){
  if(!ui.ready||popup.open||id('resultHistory')?.open)return;
  const anchors=topButtons();
  const anchor=trigger||anchors.find(el=>el.dataset.menu===key)||anchors[0];
  if(!anchor)return;
  closeWorkerMenu();
  if(!menuRoot)barReturn=document.activeElement;
  menuRoot=key;menuHovered=false;queueCaption();
  openLevel(key,anchor,0,keyboard);
}
function barAction(action,value){
  switch(action){
    case 'top':native?.postMessage(windowTopmost?'window:normal':'window:ontop');return;
    case 'pop':openView(value);return;
    case 'close':if(native)native.postMessage('window:close');else window.close();return;
    case 'status':pref.statusBar=!pref.statusBar;remember();draw();return;
    case 'batch':if(ui.zone!=='workers')moveToZone('workers');dispatch('batch');return;
    case 'languages':settingsNavigate('general');id('languageChoice')?.focus();return;
    case 'copy':copyLines('ECM-ELF v'+programVersion+' · GUI v3 · '+(native?'WebView2':'Browser')+'\n'+projectLinks.repo);return;
    case 'about':openPopup('about');return;
    case 'pin':
      if(!barPins.includes(value))return;
      pinnedTools=pinnedTools.includes(value)?pinnedTools.filter(k=>k!==value):[...pinnedTools,value];
      save('barPins',pinnedTools);drawCommand();return;
  }
}
id('command').addEventListener('click',event=>{
  const btn=event.target.closest('[data-menu]');
  if(!btn)return;
  const key=btn.dataset.menu;
  if(menuRoot===key&&!menuHovered)closeBar();else openBar(key,event.detail===0);
});
id('command').addEventListener('pointerover',event=>{
  const btn=event.target.closest('[data-menu]');
  if(menuRoot&&btn&&btn.dataset.menu!==menuRoot&&event.pointerType==='mouse'){
    openBar(btn.dataset.menu);menuHovered=true;
  }
});
id('command').addEventListener('contextmenu',event=>{
  event.preventDefault();openBar('pins',false,$('#command .top-tools'));
});
document.addEventListener('pointerdown',event=>{
  if(menuRoot&&!event.target.closest('#appMenus,#command [data-menu]'))closeBar();
},true);
window.addEventListener('blur',()=>closeBar());
window.addEventListener('resize',()=>closeBar());
window.addEventListener('keydown',e=>{
  if(!ui.ready||e.isComposing||e.metaKey||popup.open||id('resultHistory')?.open)return;
  const key=e.key;
  function consume(){e.preventDefault();e.stopImmediatePropagation()}
  if(e.altKey&&!e.ctrlKey&&!e.shiftKey){
    const name=Object.keys(barKeys).find(k=>barKeys[k]===key.toUpperCase());
    if(name&&(!ui.monitor||!['file','run'].includes(name))){consume();openBar(name,true);return}
  }
  if(menuRoot){
    const current=activeLevel();
    const list=Array.from(current.box.querySelectorAll('button:not(:disabled)'));
    const index=list.indexOf(document.activeElement);
    if(key==='Tab'){closeBar();return}
    if(key==='Escape'){consume();popLevel();return}
    if(key==='ArrowLeft'&&barStack.length>1){consume();popLevel();return}
    if(key==='ArrowRight'&&list[index]?.hasAttribute('aria-haspopup')){
      consume();list[index].click();return;
    }
    if(key==='ArrowRight'||key==='ArrowLeft'){
      consume();
      const tabs=topButtons(),i=tabs.indexOf(barStack[0].anchor);
      openBar(tabs[(i+(key==='ArrowLeft'?-1:1)+tabs.length)%tabs.length].dataset.menu,true);
      return;
    }
    if(['ArrowUp','ArrowDown','Home','End'].includes(key)){
      consume();focusEntry(current,key==='Home'?0:key==='End'?-1:index<0?0:index+(key==='ArrowDown'?1:-1));return;
    }
    if(key==='Enter'||key===' '){consume();if(index>=0)list[index].click();else focusEntry(current);return}
    if(!e.ctrlKey){e.stopImmediatePropagation();return}
    closeBar();
  }
  if(e.altKey)return;
  if(e.target.closest('[data-menu]')&&['ArrowDown','ArrowUp'].includes(key)){
    consume();openBar(e.target.dataset.menu,true);return;
  }
  let action='';
  if(!e.ctrlKey&&key==='F1')action='help';
  if(!e.ctrlKey&&native&&key==='F11')action='fullscreen';
  if(!ui.monitor&&e.ctrlKey&&!e.shiftKey&&key.toLowerCase()==='b'&&!e.target.closest('input,select,textarea,[contenteditable]'))action='navToggle';
  if(native&&e.ctrlKey){
    const zoom={'-':'zoomOut','+':'zoomIn','=':'zoomIn','0':'zoomReset'}[key];
    if(zoom)action='caption:'+zoom;
    if(e.shiftKey&&key.toLowerCase()==='p')action='bar:pop:current';
    if(onDesktop()){
      const fileKey='Ctrl+'+(e.shiftKey?'Shift+':'')+key.toUpperCase();
      const entry=menuItems('file').find(item=>item?.hint===fileKey);
      if(entry){consume();if(!e.repeat&&!entry.disabled)dispatch(entry.action);return}
    }
  }
  if(action){consume();if(!e.repeat)dispatch(action)}
},true);
// Share presentation preferences, never the inspected page, scroll position
// or editing transaction. No write-back here: other windows must not echo.
window.addEventListener('storage',e=>{
  if(!ui.ready||!e.key?.startsWith('ecm.v3.'))return;
  switch(e.key.slice(7)){
    case 'configSaved':
      // Live edits can retain the host epoch. Reload the other view's cached
      // fields without copying any TOML values or credentials between windows.
      if(!onDesktop()||editor.changes.size||editor.saving)return;
      editor.scopes.clear();
      if(ui.zone==='workflow'){
        loadScope(0);
        if(editor.scope)loadScope(editor.scope);
      }
      return;
    case 'settings':
      restorePreferences(read('settings',{}));
      applyColors();updateSensorPolicy();break;
    case 'colors':
      restorePalette(read('colors',{}));applyColors();break;
    case 'languageImports':loadImports();break;
    case 'languageFile':activateLanguage(read('languageFile',pref.lang));break;
    case 'barPins':pinnedTools=readPins();break;
    default:return;
  }
  draw();
  if(settingsOpen())openPopup('settings');
});
