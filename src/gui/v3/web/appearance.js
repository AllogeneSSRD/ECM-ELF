// Presentation is local to a client. The legacy palette keeps its original keys.
const systemDark=matchMedia('(prefers-color-scheme: dark)');
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
const themeColors={
  day:['#37d6f6','#0486a9','#ef752f'],stellar:['#f6b0dc','#7ecbff','#f2a6d7'],
  native_day:['#225ac7','#2563c6','#8852b8'],native_stellar:['#98baff','#89b5ff','#c8a0f3'],
  prism_day:['#5b53b4','#087caa','#ba418d'],prism_stellar:['#c3b5ff','#83d2ff','#f8a9d8']
};
const palette={};
function restorePalette(storedColors){
  for(const key of Object.keys(themeColors)){
    const colors=storedColors?.[key];
    if(Array.isArray(colors)&&colors.length===3&&colors.every(c=>typeof c==='string'&&/^#[\da-f]{6}$/i.test(c)))palette[key]=colors;
    else delete palette[key];
  }
}
restorePalette(read('colors',null));
const paletteKey=()=>pref.appearance==='classic'?pref.theme:pref.appearance+'_'+pref.theme;
const motionKey=()=>pref.appearance==='classic'?'motion':pref.appearance+'Motion';
const motionMode=()=>['immersive','rich'].includes(pref[motionKey()])?'immersive':'duty';
const stillFrame=()=>reducedMotion.matches||pref[motionKey()]==='off';
const systemTheme=()=>systemDark.matches?'stellar':'day';
const appearanceName=()=>pref.appearance==='native'?t('appearance.native'):
  pref.appearance==='prism'?t('appearance.prism'):t('appearance.classic');
const appearanceMode=()=>pref.theme==='day'?t('light'):t('appearance.dark');
if(pref.followSystem)pref.theme=systemTheme();

let recolorFrame=0;
function applyColors(){
  // Avoid a frame of dark type on the old dark background (or vice versa).
  if(root.dataset.appearance&&(root.dataset.appearance!==pref.appearance||root.dataset.theme!==pref.theme)){
    root.setAttribute('data-recolor','');
    cancelAnimationFrame(recolorFrame);
    recolorFrame=requestAnimationFrame(()=>{
      recolorFrame=requestAnimationFrame(()=>root.removeAttribute('data-recolor'));
    });
  }
  if(stillFrame())id('appearanceVeil').getAnimations().forEach(a=>a.cancel());
  const key=paletteKey(),chosen=palette[key];
  const colors=chosen||themeColors[key];
  const style=root.style;
  ['--signal','--first','--second'].forEach((name,i)=>{
    if(!chosen&&pref.appearance==='classic')style.removeProperty(name);
    else style.setProperty(name,colors[i]);
  });
  // Preserve the current user's accent, but choose readable text over it.
  if(!chosen&&pref.appearance==='classic'){
    style.removeProperty('--on-signal');style.removeProperty('--lamp');
  }else{
    const [r,g,b]=colors[0].slice(1).match(/../g).map(pair=>{
      const c=parseInt(pair,16)/255;
      return c<=.04045?c/12.92:((c+.055)/1.055)**2.4;
    });
    const light=.2126*r+.7152*g+.0722*b;
    style.setProperty('--on-signal',light>.179?'#000':'#fff');
    const paleBar=pref.appearance==='native'&&pref.theme==='day';
    style.setProperty('--lamp',paleBar?
      (light<.25?colors[0]:'color-mix(in srgb,var(--signal) 50%,#10131a)'):
      (light>.31?colors[0]:'color-mix(in srgb,var(--signal) 35%,white)'));
  }
  root.dataset.appearance=pref.appearance;
  root.dataset.theme=pref.theme;
  root.dataset.paper=pref.appearance==='classic'?pref[pref.theme+'Paper']:'default';
  root.dataset.motion=motionMode();
  root.dataset.effects=stillFrame()?'off':pref[motionKey()];
  root.dataset.material=pref.material;
  root.dataset.ornament=pref.ornament;
  applyLighting();
}
function saveAppearance(colorsChanged=false){
  const ok=!colorsChanged||save('colors',palette);
  if(!remember()||!ok)toast(t('appearance.disabled_storage'));
}
function restoreColors(){
  if(pref.appearance==='classic')pref[pref.theme+'Paper']='default';
  delete palette[paletteKey()];
}
function editPalette(input){
  const key=paletteKey();
  palette[key]??=[...themeColors[key]];
  palette[key][Number(input.dataset.ink)]=input.value;
  applyColors();
}
function resetAppearance(){
  restoreColors();
  pref[motionKey()]=defaults[motionKey()];
  if(pref.appearance==='prism'){
    for(const key of ['material','lighting','glowIntensity','glowRadius','ornament'])pref[key]=defaults[key];
  }
  saveAppearance(true);applyColors();openPopup('settings');
}

const surfaces=()=>[
  ['day','default','#fcfdfe',t('paper.day.default')],['day','mist','#e6edef',t('paper.day.mist')],['day','sand','#f9f4e9',t('paper.day.sand')],
  ['stellar','default','#121c33',t('paper.stellar.default')],['stellar','gray','#2b2b2b',t('paper.stellar.gray')],
  ['stellar','pine','#152c2c',t('paper.stellar.pine')],['stellar','ink','#14161a',t('paper.stellar.ink')]
];
function motionChoices(compact=false){
  const classic=pref.appearance==='classic';
  const items=[['off',t('appearance.none')],['duty',classic?t('worker.duty'):t('appearance.feedback')],
    ['immersive',classic?t('worker.immersive'):t('appearance.standard')],['rich',t('appearance.rich')]];
  return group('motion',compact?items.slice(1,3):items,pref[motionKey()]);
}
function appearanceCard(key,label,note){
  const active=key===pref.appearance;
  const preview=`<span class="look-sample" aria-hidden="true">
    <i></i><i></i><i></i><i></i>${key==='prism'?`<svg viewBox="-44 -35 88 70" fill="none">
    <ellipse rx="39" ry="11" stroke="#fff" opacity=".62" transform="rotate(-24)"/>
    <path d="M-4-30L13-9L14 3L4 30L-18 1L-14-15Z" fill="#bfdeff"/>
    <path d="M-4-30L-6-4L14 3L4 30L-18 1L-14-15Z" fill="#8a91ea"/>
    <path d="M-4-30L-6-4L-18 1ZM-6-4L14 3L4 30Z" fill="#e7c4ff"/>
    <path d="M-6-17Q-5-5 4-4Q-5-3-6 9Q-7-3-16-4Q-7-5-6-17" fill="white"/>
    <path d="M-36 16Q-20 24 34-12" stroke="#ffebf3"/></svg>`:''}</span>`;
  return button('appearance:'+key,label,'',`${preview}<span class="look-caption"><b>${label}</b>
    <small>${note}</small></span><span class="look-tick">${active?icon('check'):''}</span>`,'look-card '+key,active);
}
function applyLighting(){
  root.style.setProperty('--light-power',String(pref.lighting/100));
  pointerGlow.style.setProperty('--glow-radius',pref.glowRadius+'px');
  pointerGlow.style.opacity=String(pref.glowIntensity/100);
  syncReflection();
}
function rangeFill(key){
  const [min,max]=ranges[key];
  return (pref[key]-min)*100/(max-min)+'%';
}
function appearanceSlider(key,id,label,unit){
  const [min,max]=ranges[key],value=pref[key],text=value+unit;
  return setting(label,`<label class="intensity">
    <input type="range" min="${min}" max="${max}" step="1" id="${id}" value="${value}"
      data-appearance-range="${key}" data-unit="${unit}" aria-label="${label}" aria-valuetext="${text}">
    <output for="${id}">${text}</output></label>`);
}
function appearanceSettings(){
  const classic=pref.appearance==='classic',prism=pref.appearance==='prism';
  const inks=palette[paletteKey()]||themeColors[paletteKey()];
  const colors=[t('appearance.color_label'),t('common.stage1'),t('common.stage2')].map((label,i)=>
    `<label><input type="color" data-ink="${i}" value="${inks[i]}" aria-label="${label}">${label}</label>`).join('');
  const swatches=surfaces().map(([theme,key,color,label])=>{
    const active=classic&&pref.theme===theme&&pref[theme+'Paper']===key;
    return button('paper:'+theme+':'+key,label,'',
      `<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><rect width="22" height="22" rx="6" fill="${color}"/>${active?`<path d="m5 11 4 4 8-8" fill="none" stroke="${theme==='day'?'#131a23':'#fff'}" stroke-width="2"/>`:''}</svg>`,'swatch',active);
  }).join('');
  return `<div class="appearance-cards">
    ${appearanceCard('native',t('appearance.native'),t('appearance.description_native'))}
    ${appearanceCard('prism',t('appearance.prism'),t('appearance.description_prism'))}</div>
    <div class="compatibility">
    ${button('appearance:classic',t('appearance.classic_help'),'restore',t('appearance.classic'),'legacy-look',classic)}
    <div class="legacy-papers" role="group" aria-label="${t('appearance.old_background')}">${swatches}</div></div>
    <div class="appearance-mode">${group('theme',[['day',t('light'),'sun'],['stellar',t('appearance.dark'),'moon'],
      ['system',t('appearance.auto'),'monitor']],pref.followSystem?'system':pref.theme)}</div>
    ${pref.followSystem?`<p class="look-hint" data-key="system-note" title="${t('appearance.system_help')}">${t('appearance.system_current')} · ${appearanceMode()}　${t('appearance.system_help')}</p>`:''}
    <section data-key="surface-${pref.appearance}" class="look-group">
    ${prism?`${setting(t('appearance.material'),group('material',[['solid',t('appearance.solid')],['frost',t('appearance.frost')],['glass',t('appearance.glass')]],pref.material))}
      ${appearanceSlider('lighting','appearanceLight',t('appearance.lighting'),'%')}
      ${appearanceSlider('glowIntensity','glowIntensity',t('appearance.glow_intensity'),'%')}
      ${appearanceSlider('glowRadius','glowRadius',t('appearance.glow_radius'),' px')}
      ${setting(t('appearance.ornament'),group('ornament',[['none',t('appearance.none')],['crystal',t('appearance.crystal'),'star'],['orbit',t('appearance.orbit'),'globe']],pref.ornament))}`:
      `<p class="look-hint">${classic?t('appearance.classic_help'):t('appearance.motion_native')}</p>`}
    </section>
    <section class="look-group" data-key="effects">
      ${setting(t('appearance.motion'),motionChoices())}
      ${reducedMotion.matches?`<p class="look-hint">${t('appearance.reduced')}</p>`:''}
      ${setting(t('settings.colors'),`<div class="colors">${colors}${button('resetColor',t('settings.restore_colors'),'refresh')}</div>`)}
    </section>`;
}

// Animate a thin, click-through veil only on deliberate changes. No snapshots
// of the live graphs or per-frame blur adjustments are needed.
function transitionAppearance(nextTheme){
  const veil=id('appearanceVeil');
  veil.getAnimations().forEach(a=>a.cancel());
  if(!ui.ready||pageHidden()||stillFrame()||pref.appearance==='native')return;
  const cross=root.dataset.theme!==nextTheme;
  veil.style.background=getComputedStyle(root).getPropertyValue('--panel');
  veil.animate([{opacity:0},{opacity:cross ? .32 : .14,offset:.23},{opacity:0}],
    {duration:cross?245:175,easing:'ease-out'});
}
function refreshAppearance(){
  applyColors();
  draw();
  if(settingsOpen())openPopup('settings');
}
systemDark.addEventListener('change',()=>{
  if(!pref.followSystem)return;
  pref.theme=systemTheme();refreshAppearance();
});
reducedMotion.addEventListener('change',refreshAppearance);

// Translate one non-interactive circle per frame, independently of panel geometry.
const pointerGlow=document.getElementById('pointerGlow');
let reflectionEvent=null,reflectionFrame=0,reflectionOn=false;
function clearReflection(){
  if(reflectionFrame)cancelAnimationFrame(reflectionFrame);
  reflectionFrame=0;reflectionEvent=null;
  pointerGlow.hidden=true;
  if(pointerGlow.hasAttribute('popover'))pointerGlow.removeAttribute('popover');
}
function illuminate(){
  reflectionFrame=0;
  const e=reflectionEvent;
  // Include the space below short or filtered lists, even when no rows exist.
  const hit=document.elementFromPoint(e.clientX,e.clientY);
  const target=(ui.zone==='workers'&&hit?.closest('#workspace'))||
    hit?.closest('#popup[open],#workerMenu,.sensor,.device-panel,.tool-card,.reference,.focus-instrument,#command,#views,#tools,.subbar');
  if(!target?.isConnected){clearReflection();return}
  const dialog=target.closest('dialog[open]');
  if(dialog){
    // A modal's backdrop also receives events with the dialog as target.
    const box=dialog.getBoundingClientRect();
    if(e.clientX<box.left||e.clientY<box.top||e.clientX>=box.right||e.clientY>=box.bottom){clearReflection();return}
  }
  pointerGlow.style.transform=`translate3d(${e.clientX}px,${e.clientY}px,0)`;
  pointerGlow.hidden=false;
  // Only modal windows need the browser's top layer.
  if(dialog&&pointerGlow.showPopover){
    if(!pointerGlow.matches(':popover-open')){
      pointerGlow.popover='manual';
      pointerGlow.showPopover();
    }
  }else if(pointerGlow.hasAttribute('popover'))pointerGlow.removeAttribute('popover');
}
function moveReflection(e){
  if(e.pointerType==='touch'||(e.buttons&&!e.target.matches('[data-appearance-range]'))){clearReflection();return}
  reflectionEvent={clientX:e.clientX,clientY:e.clientY};
  refreshReflection();
}
function refreshReflection(){
  if(reflectionEvent&&!reflectionFrame)reflectionFrame=requestAnimationFrame(illuminate);
}
function closeReflection(e){
  if(e.target.id==='popup'&&pointerGlow.hasAttribute('popover'))clearReflection();
}
function syncReflection(){
  const active=pref.appearance==='prism'&&pref.glowIntensity>0&&!stillFrame();
  if(reflectionOn===active)return;
  reflectionOn=active;
  root.toggleAttribute('data-pointer-glow',active);
  if(!active)clearReflection();
  const method=active?'addEventListener':'removeEventListener';
  document[method]('pointermove',moveReflection,{passive:true});
  document[method]('pointerleave',clearReflection);
  document[method]('scroll',refreshReflection,true);
  document[method]('pointerdown',clearReflection,true);
  document[method]('close',closeReflection,true);
  window[method]('blur',clearReflection);
}

// Render only once per mounted surface. Keep the marks out of the polling diff.
function commandRibbon(){
  let seed=1234;
  const rand=()=>((seed=seed*16807%2147483647)/2147483647);
  const stars=Array.from({length:59},(_,i)=>{
    const x=rand()*540+30,y=rand()*36+2;
    return i%11===3?`<path transform="translate(${x} ${y}) scale(${rand()*.68+.45})" d="M0 -8Q.8 -.6 6 0Q.8 .6 0 8Q-.8 .6 -6 0Q-.8 -.6 0 -8" fill="#ffeddc"/>`:`<circle cx="${x}" cy="${y}" r="${.3+rand()*.65}" opacity="${rand()*.72+.2}" fill="#d4e4ff"/>`
  }).join('');
  return `<svg class="prismRibbon" viewBox="0 0 600 40" aria-hidden="true">
  <defs>
  <linearGradient id="prismTint"><stop stop-color="#7bbfff" stop-opacity="0"/><stop offset=".3" stop-color="#83cfff"/><stop offset=".51" stop-color="#f3d8e6"/><stop offset=".72" stop-color="#ecabf1"/><stop offset="1" stop-color="#fd95ce" stop-opacity="0"/></linearGradient>
  <radialGradient id="prismStarlight"><stop stop-color="#ffe6ff"/><stop offset=".18" stop-color="#ffc7e8" stop-opacity=".62"/><stop offset="1" stop-color="#a6a5fb" stop-opacity="0"/></radialGradient>
  </defs>
  <g class="prismGems" fill="none" stroke="url(#prismTint)" stroke-width=".7" opacity=".8">
  <path d="M0 26h159l12-12h103l12 12h39l12-12h70l12 12h172M4 29h157l12-12h99l12 12h42l12-12h66l12 12h170"/>
  <path stroke-dasharray="2 5" d="M5 21 H590"/><path d="M282 20l18 -16 18 16-18 16Z" fill="url(#prismTint)" fill-opacity=".3"/>
  <path d="M221 19l6-6 6 6-6 6ZM365 19l6-6 6 6-6 6Z" fill="#cda6ef77"/></g>
  <g class="prismRings" stroke="url(#prismTint)" fill="none">${Array.from({length:8},(_,i)=>`<path opacity="${.7-i*.07}" stroke-width="${i===1?1.4:.6}" d="M-7 ${35-i*5} Q130 ${51-i*6} 300 20 T610 ${8+i*5}"/>`).join('')}</g>
  <g class="prismDust">${stars}</g>
  <ellipse cx="300" cy="20" rx="84" ry="22" fill="url(#prismStarlight)" opacity=".63"/>
  <path d="M300 1Q301 18 314 20Q301 21 300 39Q299 21 286 20Q299 18 300 1" fill="#fff6d9"/>
  </svg>`
}

function instrumentArt(key){
  const tag=k=>'url(#'+key+k+')';
  let seed=78;
  const rand=()=>((seed=seed*16807%2147483647)/2147483647);
  const stars=Array.from({length:109},(_,i)=>{
    const x=rand()*410-205,y=rand()*194-97;
    return i%14===1?`<use href="#${key}star" transform="translate(${x} ${y}) scale(${.25+rand()*.42})"/>`:
      `<circle cx="${x}" cy="${y}" r="${.2+rand()*.7}" opacity="${rand()*.68+.2}"/>`
  }).join('');
  const crystal=Array.from({length:10},(_,i)=>{
    const x=(i%2?1:-1)*(64+rand()*85),y=rand()*130-65;
    return `<use href="#${key}shard" transform="translate(${x} ${y}) rotate(${rand()*90-40}) scale(${rand()*.36+.14})" opacity="${.35+rand()*.55}"/>`
  }).join('');
  return `<svg class="prismArt" viewBox="-200 -92 400 184" fill="none" aria-hidden="true">
  <defs>
    <linearGradient id="${key}ice" x2=".8" y2="1"><stop stop-color="#f1ffff"/><stop offset=".31" stop-color="#94d6ff"/><stop offset=".58" stop-color="#7264da"/><stop offset=".81" stop-color="#eaa4ef"/><stop offset="1" stop-color="#fff7d3"/></linearGradient>
    <linearGradient id="${key}line"><stop stop-color="#65c8ff"/><stop offset=".34" stop-color="#a3deff"/><stop offset=".6" stop-color="#fff2d6"/><stop offset=".86" stop-color="#ffabd6"/><stop offset="1" stop-color="#e982ff"/></linearGradient>
    <radialGradient id="${key}planet" cx=".27" cy=".15" r=".88"><stop stop-color="#fef4ff"/><stop offset=".23" stop-color="#e4abeb"/><stop offset=".53" stop-color="#9883e4"/><stop offset=".76" stop-color="#4c50b5"/><stop offset=".98" stop-color="#222951"/><stop offset="1" stop-color="#70cfff"/></radialGradient>
    <path id="${key}star" d="M0 -13 Q1 -1 8 0 Q1 1 0 13 Q-1 1 -8 0 Q-1 -1 0 -13" fill="#fff9e6"/>
    <path id="${key}shard" d="M-16 0 L0 -41 11 4 -3 23Z" fill="${tag('ice')}" stroke="#bdecff"/>
    <clipPath id="${key}globe"><circle r="54"/></clipPath>
    <clipPath id="${key}back"><path d="M-180 -92H180V0H-180Z"/></clipPath>
    <clipPath id="${key}front"><path d="M-180 0H180V92H-180Z"/></clipPath>
    <g id="${key}track">
      <ellipse rx="134" ry="34" stroke="#cbdcff" stroke-opacity=".36" stroke-width=".9"/>
      <ellipse rx="143" ry="38" stroke="#dcb8ff" stroke-opacity=".45" stroke-width=".65" stroke-dasharray="17 4 1 5"/>
      <path class="prismRoute" stroke="${tag('line')}" stroke-linecap="round"/>
      <use class="prismTip" href="#${key}star"/>
    </g>
  </defs>
  <g fill="#d1e1ff" class="prismDust">${stars}</g>
  <g stroke="${tag('line')}" opacity=".58" stroke-width=".7"><path d="M-202 39H-130L-98 7H-66M67 24h47l34-34h61"/><path d="M-195 44h68l31-31h13M109 33l40-40h42" stroke-dasharray="11 3 1 3"/><circle r="86" opacity=".34" stroke-dasharray="2 6"/></g>
  <g transform="rotate(-16)"><use href="#${key}track" clip-path="${tag('back')}" stroke-width="1.65" opacity=".83"/></g>
  <g class="prismCrystal"><g class="prismDebris">${crystal}</g>
  <g class="prismFloat" stroke="#d5edff" stroke-width=".72" stroke-linejoin="round">
    <path fill="${tag('ice')}" d="M-2 -76L-13 -11 -48 4 -36 -29Z M4 -74L42 -21 46 4 -7 -11Z M-48 10 L-12 -4 7 75Z M-6 -5 L47 10 14 73Z"/>
    <path fill="#dadbff" opacity=".7" d="M-2 -76L-13 -11 -32 -16Z M4 -74 L-7 -11 16 -25Z M-12 -4 L7 75 -28 16Z"/>
    <path fill="#3e3d94" opacity=".61" d="M-48 4L-32 -16 -13 -11Z M16 -25L42 -21 46 4Z M-6 -5 L47 10 18 25Z M7 75 L-28 16 -48 10Z"/>
    <path fill="#fff1fc" opacity=".52" d="M47 10 L14 73 18 25Z M-12 -4L-28 16 -45 11Z"/>
    <use href="#${key}star" transform="translate(-9 -9) scale(1.55)"/>
  </g></g>
  <g class="prismPlanet"><circle r="54" fill="${tag('planet')}" stroke="#cbd9ff"/>
  <g clip-path="${tag('globe')}"><g class="prismBands" transform="rotate(15)">
  <path d="M-84 -29Q-22 -7 8 -17T71 -15V-10Q25 -12 6 -8T-87 -14Z" fill="#fff0ff" opacity=".52"/>
  <path d="M-90 -9C-41 -1 -15 9 19 2S64 4 75 8M-68 -38Q4 -18 77 -30M-66 10Q-32 22 70 11M-66 19Q-10 31 64 23" stroke="#ead3ff" stroke-width="2" opacity=".4"/>
  <path d="M-81 23Q-12 34 81 20V56H-81Z" fill="#2a2864" opacity=".37"/></g></g>
  <use href="#${key}star" transform="translate(-31 -44)"/></g>
  <g transform="rotate(-16)"><use href="#${key}track" clip-path="${tag('front')}" stroke-width="2.6"/></g>
  <use href="#${key}star" transform="translate(87 -49) scale(.73)"/><use href="#${key}star" transform="translate(-103 50) scale(.58)"/>
  </svg>`
}
function hasMotif(){
  return pref.appearance==='prism'&&pref.ornament!=='none';
}
function commandAccent(layout){
  const hit=ui.zone==='workers'&&layout!=='original'?hitBadge():'';
  if(hit||layout==='original'||!hasMotif())return hit;
  return '<span id="commandArt" data-key="ribbon" data-static aria-hidden="true"></span>';
}
function focusInstrument(){
  const w=selected(),motif=hasMotif(),auto=pref.railWorker==='auto';
  if(!w||pref.railWorker==='hide'||(auto&&(!motif||ui.drawer||ui.view==='detail')))return '';
  return button('inspect:'+w.id,t('appearance.focus_detail')+' · '+workerNo(w),'',
    `<span class="instrument-label">
     <small>${t('appearance.focus')} · ${workerNo(w)}</small>
     <strong>${esc(taskName(w))}</strong>
     <span>${esc(lifeLabel(w))}${activeReading(w)&&finite(w.fraction)?`　<b>${pc(w.fraction)}</b>`:''}</span>
     </span>${motif?'<span id="instrumentArt" data-static aria-hidden="true"></span>':''}${icon('open')}`,
    'focus-instrument s'+stage(w)+(auto?' auto-card':'')+(motif?'':' plain-card'));
}
function syncInstrument(){
  const slot=id('instrumentArt'),w=selected();
  if(!hasMotif()||!slot||!w)return;
  if(!slot.firstElementChild)slot.innerHTML=instrumentArt('focus');
  const valid=activeReading(w)&&finite(w.fraction),v=valid?clamp(w.fraction,0,1):0;
  if(slot.dataset.progress===String(v))return;
  slot.dataset.progress=String(v);
  const a=2*Math.PI*v,x=134*Math.sin(a),y=-34*Math.cos(a);
  const arc=!v?'':v===1?'M0 -34 A134 34 0 1 1 0 34 A134 34 0 1 1 0 -34':`M0 -34 A134 34 0 ${v>.5?1:0} 1 ${x} ${y}`;
  slot.querySelector('.prismRoute').setAttribute('d',arc);
  slot.querySelector('.prismTip').setAttribute('transform',`translate(${x} ${y}) scale(${v ? .8 : 0})`);
}
