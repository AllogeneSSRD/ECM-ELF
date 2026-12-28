// Page identities stay stable across localization, refreshes and reordering.
const navigationPages={
  workers:['stack',()=>t('worker.title')],devices:['monitor',()=>t('device.performance')],
  archive:['archive',()=>t('nav.archive')],workflow:['gear',()=>t('nav.workflow')],
  tools:['toolkit',()=>t('nav.tools')],primenet:['globe',()=>'PrimeNet']
};
const navigationKeys=Object.keys(navigationPages);
const bottomNavigation=matchMedia('(max-width:879px)');
function navigationStyle(){
  return pref.navStyle==='auto'?(['B','C'].includes(pref.workbench)?'icons':'labels'):pref.navStyle;
}
function normalizedNavigationOrder(saved){
  const valid=Array.isArray(saved)?saved.filter(key=>navigationKeys.includes(key)):[];
  return [...new Set([...valid,...navigationKeys])];
}
let navigationOrder=normalizedNavigationOrder(read('navigationOrder',[]));
window.addEventListener('storage',event=>{
  if(event.key!=='ecm.v3.navigationOrder'&&event.key!==null)return;
  navigationOrder=normalizedNavigationOrder(read('navigationOrder',[]));
  if(ui.ready)put('primary',navigation());
});
function saveNavigationOrder(order){
  navigationOrder=order;
  if(!save('navigationOrder',order))toast(t('appearance.disabled_storage'));
}
function resetNavigationOrder(){saveNavigationOrder([...navigationKeys])}
function moveNavigationPage(key,index){
  if(index<0||index>=navigationOrder.length||navigationOrder[index]===key)return;
  const next=navigationOrder.filter(item=>item!==key);
  next.splice(index,0,key);
  saveNavigationOrder(next);
  put('primary',navigation());
  id('primary').querySelector(`[data-zone="${key}"]`).focus();
}
function navigationExpanded(){
  return bottomNavigation.matches?navigationStyle()!=='hidden':navigationStyle()==='labels';
}
function navigationToggleLabel(){return navigationExpanded()?t('navRail.collapse'):t('navRail.expand')}
function navigation(){
  const expanded=navigationExpanded();
  const toggle=navigationToggleLabel();
  const hint=bottomNavigation.matches?t('navRail.hold_bottom'):t('navRail.hold');
  const keys=bottomNavigation.matches?'Alt+Shift+ArrowLeft Alt+Shift+ArrowRight':'Alt+Shift+ArrowUp Alt+Shift+ArrowDown';
  const notices={
    workers:workers().some(w=>lifecycle(w)==='error')?t('nav.worker_error'):'',
    devices:ui.noSensors?t('nav.telemetry_unavailable'):'',
    archive:ui.mail.some(n=>n.kind==='hit'&&!n.read)?t('nav.new_hit'):'',
    workflow:editor.changes.size?t('nav.unsaved_changes'):'',
    tools:kit.busy||orderState?.busy||orderState?.state?.busy?t('nav.busy'):'',
    primenet:pnState.busy||ui.zone==='primenet'&&pnWorkflowView()&&pnState.data?.command_busy?t('nav.busy'):''
  };
  return `<button class="nav-toggle" data-action="navToggle" aria-expanded="${expanded}" aria-label="${toggle}" title="${toggle} · Ctrl+B">
    ${icon(pref.nav)}<span>${toggle}</span></button>${navigationOrder.map(k=>{
    const [glyph,label]=navigationPages[k],title=label();
    const disabled=ui.monitor&&k!=='devices'||k==='archive'&&!ui.preview&&!ui.snapshot.archive;
    const note=disabled?t('nav.reserved'):notices[k],desc=note?title+' · '+note:title;
    return `<button data-key="nav-${k}" data-action="zone:${k}" data-zone="${k}" title="${desc}${disabled?'':' · '+hint}"
       aria-label="${desc}" ${disabled?'disabled':`aria-keyshortcuts="${keys}"`} ${!disabled&&note?'data-notice="true"':''} ${k===ui.zone?'aria-current="page"':''}>
       ${icon(glyph)}<span>${title}</span></button>`;
  }).join('')}<div class="spacer"></div><div class="nav-art">${navDrawing}</div>`;
}

const navigationBar=id('primary');
navigationBar.addEventListener('keydown',e=>{
  const key=e.target.dataset.zone;
  if(!key||!e.altKey||!e.shiftKey||e.ctrlKey||e.metaKey)return;
  const [prev,next]=bottomNavigation.matches?['ArrowLeft','ArrowRight']:['ArrowUp','ArrowDown'];
  if(e.key!==prev&&e.key!==next)return;
  e.preventDefault();
  moveNavigationPage(key,navigationOrder.indexOf(key)+(e.key===next?1:-1));
});

// Capture only after a hold. Short clicks keep normal button activation; dragging
// outside the rail cancels unless the pointer reaches the opposite docking edge.
navigationBar.addEventListener('pointerdown',e=>{
  const item=e.target.closest('button[data-zone]:enabled');
  if(!item||!e.isPrimary||e.button!==0||root.hasAttribute('data-nav-drag'))return;
  const key=item.dataset.zone,horizontal=bottomNavigation.matches;
  const listeners=new AbortController(),options={capture:true,signal:listeners.signal};
  let ghost,marker,edge,destination;
  const hold=setTimeout(()=>{
    if(!item.isConnected||!item.offsetWidth||item.disabled)return end();
    navigationBar.setPointerCapture(e.pointerId);
    root.dataset.navDrag=key;
    item.style.opacity='.4';
    ghost=document.createElement('div');
    ghost.className='nav-drag-ghost';
    ghost.innerHTML=item.innerHTML;
    marker=document.createElement('div');
    marker.className='nav-drag-marker';
    document.body.append(ghost,marker);
    if(!horizontal){
      edge=document.createElement('div');
      edge.className='nav-drop-edge';
      edge.dataset.side=pref.nav==='left'?'right':'left';
      edge.innerHTML=icon(edge.dataset.side);
      document.body.append(edge);
    }
    move(e);
  },350);
  function move(pointer){
    if(pointer.pointerId!==e.pointerId)return;
    const {clientX:x,clientY:y}=pointer;
    if(!ghost){
      if(Math.hypot(x-e.clientX,y-e.clientY)>7)end(true);
      return;
    }
    const rect=navigationBar.getBoundingClientRect();
    ghost.style.left=Math.min(x+12,innerWidth-ghost.offsetWidth-6)+'px';
    ghost.style.top=Math.min(y+12,innerHeight-ghost.offsetHeight-6)+'px';
    destination=null;
    marker.hidden=true;
    if(edge){
      edge.style.top=rect.top+'px';
      edge.style.height=rect.height+'px';
      const target=edge.getBoundingClientRect();
      const over=x>=target.left&&x<=target.right&&y>=target.top&&y<=target.bottom;
      edge.classList.toggle('over',over);
      if(over){destination=edge.dataset.side;return}
    }
    if(x<rect.left||x>rect.right||y<rect.top||y>rect.bottom)return;
    const boxes=Array.from(navigationBar.querySelectorAll('[data-zone]'),node=>node.getBoundingClientRect());
    const from=navigationOrder.indexOf(key);
    // Target the nearest slot. Releasing over the next button's center should
    // move by one place regardless of the device's pixel rounding.
    const distance=b=>Math.abs(horizontal?x-b.left-b.width/2:y-b.top-b.height/2);
    destination=boxes.reduce((best,b,i)=>distance(b)<distance(boxes[best])?i:best,from);
    if(destination===from)return;
    const after=destination>from,anchor=boxes[destination];
    marker.style.left=(horizontal?(after?anchor.right:anchor.left)-1:anchor.left)+'px';
    marker.style.top=(horizontal?anchor.top:(after?anchor.bottom:anchor.top)-1)+'px';
    marker.style.width=(horizontal?2:anchor.width)+'px';
    marker.style.height=(horizontal?anchor.height:2)+'px';
    marker.hidden=false;
  }
  function end(blockClick=false){
    listeners.abort();
    clearTimeout(hold);
    if(ghost){
      delete root.dataset.navDrag;
      item.style.removeProperty('opacity');
      ghost.remove();marker.remove();edge?.remove();
      if(navigationBar.hasPointerCapture(e.pointerId))navigationBar.releasePointerCapture(e.pointerId);
    }
    if(blockClick||ghost){
      // Ignore only the click synthesized for this press. A new press or a
      // keyboard activation must remain immediately usable after cancellation.
      const block=new AbortController(),once={capture:true,once:true,signal:block.signal};
      window.addEventListener('pointerdown',()=>block.abort(),once);
      window.addEventListener('click',click=>{
        block.abort();
        if(click.detail){click.preventDefault();click.stopImmediatePropagation()}
      },once);
    }
  }
  window.addEventListener('pointermove',move,options);
  window.addEventListener('pointerup',pointer=>{
    if(pointer.pointerId!==e.pointerId)return;
    if(ghost)move(pointer);
    end();
    if(typeof destination==='number')moveNavigationPage(key,destination);
    else if(destination)dispatch('nav:'+destination);
  },options);
  window.addEventListener('pointercancel',p=>{if(p.pointerId===e.pointerId)end()},options);
  navigationBar.addEventListener('lostpointercapture',p=>{
    if(p.target===navigationBar&&p.pointerId===e.pointerId)end();
  },options);
  navigationBar.addEventListener('contextmenu',event=>event.preventDefault(),options);
  window.addEventListener('blur',()=>end(true),{signal:listeners.signal});
  window.addEventListener('resize',()=>end(true),options);
  window.addEventListener('keydown',event=>{
    if(event.key==='Escape'){event.preventDefault();event.stopImmediatePropagation();end(true)}
  },options);
});
