const $=s=>document.querySelector(s);
const paths={
  gear:'M10 2H14L14.6 4.5L16.1 5.2L18.4 3.9L21.1 6.7L19.8 9L20.5 10.5L23 11V14L20.4 14.6L19.7 16L21 18.3L18.2 21L16 19.7L14.4 20.4L14 22H10L9.5 20L8 19.4L5.8 20.7L3 18L4.3 15.8L3.6 14.3L1.5 13.7V10.3L3.7 9.6L4.4 8.1L3.1 5.9L5.9 3.2L8.1 4.6L9.5 4Z M15.7 12A3.7 3.7 0 1 0 8.3 12A3.7 3.7 0 1 0 15.7 12Z',
  sort:'M7 4V20M3 8L7 4L11 8M17 4V20M13 16L17 20L21 16',
  firstPage:'M6 5V19M18 5L11 12L18 19',lastPage:'M18 5V19M6 5L13 12L6 19',
  minimize:'M4 12H20',maximize:'M4 4H20V20H4Z',unmaximize:'M4 8H16V20H4ZM8 8V4H20V16H16',
  moon:'M21 14A9.3 9.3 0 0 1 10 3A9.3 9.3 0 1 0 21 14Z',
  appearance:'M12 3A9 9 0 1 0 12 21H14A2 2 0 0 0 16 19A2 2 0 0 0 15 17Q13 14 17 14H19Q22 14 21 10A9 9 0 0 0 12 3Z M7 12h.5M9 8h.5M13 7h.5M17 10h.5',
  sliders:'M4 4H20V20H4ZM4 9H20M10 9V20',
  globe:'M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M3 12H21M12 3C7 7 7 17 12 21C17 17 17 7 12 3Z',
  dots:'M4 12h1m6 0h1m6 0h1',funnel:'M3 4H21L14 12V19L10 21V12Z',
  toolkit:'M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM17.5 13V22M13 17.5H22',
  overview:'M3 4H21V20H3ZM3 9H21M3 14H21M9 9V20',detail:'M3 3H16V7M3 3V21H12M6 8H11M6 12H9M19 17L22 21M20 14A4.5 4.5 0 1 1 11 14A4.5 4.5 0 1 1 20 14',
  trends:'M3 3V21H21M5 15L10 9L14 13L21 5M16 5H21V10',
  events:'M4 4H20V20H4ZM8 9L11 12L8 15M13 15H17',
  center:'M2 4H22V20H2ZM8 4V20M16 4V20',
  left:'M2 4H22V20H2ZM8 4V20M5 8V16',right:'M2 4H22V20H2ZM16 4V20M19 8V16',
  top:'M2 4H22V20H2ZM2 10H22M7 7H17',
  down:'M6 9L12 15L18 9',up:'M6 15L12 9L18 15',next:'M9 6L15 12L9 18',
  expand:'M5 3H19M7 10L12 5L17 10M7 14L12 19L17 14M5 21H19',
  fold:'M5 12H19M7 4L12 9L17 4M7 20L12 15L17 20',
  open:'M5 19L19 5M6 5H19V18',back:'M19 12H4M11 5L4 12L11 19',
  gpu:'M5 5H19V19H5ZM9 9H15V15H9ZM9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22',
  help:'M12 21A9 9 0 1 0 12 3A9 9 0 1 0 12 21M9 9Q9 6 12 6.5Q16 7 14 10L12 12V13M12 16V17',
  full:'M3 9V3H9M15 3H21V9M21 15V21H15M9 21H3V15',
  search:'M17 10A7 7 0 1 1 3 10A7 7 0 1 1 17 10M15 15L21 21',
  close:'M5 5L19 19M19 5L5 19',style:'M3 6H21M3 12H21M3 18H21M8 3V9M16 9V15M10 15V21',
  axis:'M6 3V21M18 3V21M3 8H9M15 15H21',bars:'M4 20V14M9 20V4M14 20V10M19 20V6',
  liveDot:'M12 6a6 6 0 1 0 0 12a6 6 0 1 0 0-12',booting:'M21 12a9 9 0 1 1-9-9',hollow:'M12 3L21 12L12 21L3 12Z',
  fault:'M12 2L22 21H2ZM12 9V14M12 17V18',uncertain:'M7 8a5 5 0 1 1 7 5q-2 1-2 3M12 20V21',
  check:'M4 12L9 17L20 6', clock:'M12 21A9 9 0 1 1 12 3A9 9 0 1 1 12 21M12 6V12L16 15'
};
Object.assign(paths,{
  pin:'M8 3H16L15 10L19 14H5L9 10ZM12 14V22',
  inbox:'M2 13L6 4H18L22 13V20H2ZM2 13H8L10 16H14L16 13H22',
  letter:'M2 11L12 3L22 11V21H2ZM2 11L12 17L22 11M8 10H16',
  star:'M12 2L15 9L22 12L15 15L12 22L9 15L2 12L9 9Z',
  archive:'M3 4H21V9H3ZM5 9V20H19V9M9 13H15',
  queue:'M4 4H20V9H4ZM4 13H16V17H4ZM4 21H11',
  alarm:'M12 3L22 20H2ZM12 9V13M12 16V17',
  copy:'M9 8H20V21H9ZM5 16H4V3H15V4',
  restore:'M3 8H8V3M16 3V8H21M3 16H8V21M16 21V16H21',
  stack:'M2 6L12 2L22 6L12 10ZM2 12L12 16L22 12M2 17L12 21L22 17',
  play:'M6 4L19 12L6 20Z',message:'M3 4H21V17H10L5 21V17H3Z'
});
const icon=k=>`<svg viewBox="0 0 24 24" class="icon" aria-hidden="true">${k==='panel'?'<rect x="3" y="3" width="18" height="18" rx="2.6"/><path d="M15 3V21"/>':`<path d="${paths[k]}"/>`}</svg>`;
const mark=`<svg class="mark" viewBox="0 0 40 38" aria-hidden="true"><path fill="currentColor" d="M2 11L20 1L38 11L20 21ZM2 16L20 26L38 16V22L20 32L2 22ZM2 27L20 37V31L2 21Z"/><path fill="var(--signal)" d="M20 31L38 21V27L20 37Z"/><path d="M12 11L20 6.5L28 11L20 15.5Z" fill="var(--chrome)"/></svg>`;

Object.assign(paths,{
  stop:'M5 5H19V19H5Z',pause:'M7 4V20M17 4V20',sun:'M17 12A5 5 0 1 1 7 12A5 5 0 1 1 17 12M12 1V4M12 20V23M1 12H4M20 12H23M4 4L6 6M18 18L20 20M20 4L18 6M6 18L4 20',
  network:'M4 16V20M9 12V20M14 8V20M19 4V20',grid:'M3 3H10V10H3ZM14 3H21V10H14ZM3 14H10V21H3ZM14 14H21V21H14Z',
  memory:'M2 6H22V17H2ZM6 10V13M10 10V13M14 10V13M18 10V13M5 17V20M9 17V20M15 17V20M19 17V20',
  monitor:'M2 4H22V17H2ZM7 21H17M12 17V21M5 11H8L10 7L13 14L15 10H19',
  lock:'M5 10H19V21H5ZM8 10V7A4 4 0 0 1 16 7V10M12 14V17',
  exit:'M13 4H4V20H13M9 12H21L16 7M21 12L16 17',refresh:'M21 4V10H15M3 20V14H9M20 9A8 8 0 0 0 5 7M4 15A8 8 0 0 0 19 17',
  float:'M20 7V3H3V17H7M9 9H22V21H9Z',prev:'M15 6L9 12L15 18',
  browser:'M3 4H21V20H3ZM3 9H21M6 6.5H7M9 6.5H10',wide:'M3 4H21V20H3ZM9 4V20M15 4V20',
  arrow:'M4 12H20M14 6L20 12L14 18',download:'M5 18V21H19V18M12 3V16M7 11L12 16L17 11'
});
const id=k=>document.getElementById(k);
const root=document.documentElement;
const native=location.origin==='https://ecm-elf.invalid'?window.chrome?.webview:null;
const onDesktop=()=>!!native&&!ui.preview&&!ui.monitor;
const list=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const pad=n=>String(n).padStart(2,'0');
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const finite=Number.isFinite;
const dash='—';
const esc=v=>String(v??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
const present=v=>v!==null&&v!==undefined&&v!==''&&v!=='--';
const show=v=>present(v)?esc(v):dash;
const integer=v=>/^\d+$/.test(String(v))?String(v).replace(/\B(?=(\d{3})+(?!\d))/g,','):show(v);
const fmt=(v,d=1)=>finite(v)?v.toFixed(d).replace(/\.0+$/,''):dash;
const pc=v=>finite(v)?fmt(v*100)+'%':dash;
const timeOf=ms=>{const d=new Date(ms);return [d.getHours(),d.getMinutes(),d.getSeconds()].map(pad).join(':')};
const duration=s=>finite(s)&&s>=0?[s/3600,s/60%60,s%60].map(v=>pad(Math.floor(v))).join(':'):dash;
// Decimal result bounds are not binary FFT lengths. Keep all digits significant.
function boundText(value){
  const digits=String(value??'');
  if(!/^[1-9]\d*$/.test(digits))return digits;
  for(const [places,unit] of [[12,'T'],[9,'G'],[6,'M'],[3,'K']]){
    if(digits.length<=places)continue;
    const fraction=digits.slice(-places).replace(/0+$/,'');
    if(fraction.length<=3)return digits.slice(0,-places)+(fraction?'.'+fraction:'')+unit;
    break;
  }
  return digits.replace(/\B(?=(\d{3})+(?!\d))/g,',');
}
// Only labelled fields in display copies. Positional worktodo data stays literal.
function taskSummary(text){
  const line=String(text);
  const m=/^\s*(ECM2|Pminus1)\s*=\s*(?:(N\/A|[0-9a-f]{32}),)?1,2,([1-9]\d*),-1,(\d+),(\d+)(?:,(\d+))?\s*$/i.exec(line);
  if(m){
    const [,kind,aid,n,b1,b2,count]=m,ecm=kind.toUpperCase()==='ECM2';
    if(ecm&&!count)return line;
    const extra=count?'  ·  '+(ecm?t('common.curves'):'TF')+' '+count:'';
    return kind+'  ·  M'+n+'  ·  B1 '+boundText(b1)+'  ·  B2 '+boundText(b2)+extra+(aid?'  ·  '+aid:'');
  }
  return line.replace(/\b(B[12]\s*(?:[=:]\s*|\s+))([1-9]\d*)(?=$|[\s|;)]|,(?!\d))/gi,
    (_,label,value)=>label+boundText(value));
}
function identifierText(value,limit=21){
  const text=String(value??'');
  if(text.length<=limit||!/^\d+$/.test(text))return text;
  return text.slice(0,8)+'…'+text.slice(-6)+' · '+text.length+t('probability.result_digits');
}
const shorten=(s,n)=>String(s??'').slice(0,n);
const read=(key,fallback)=>{try{return JSON.parse(localStorage.getItem('ecm.v3.'+key))??fallback}catch{return fallback}};
function save(key,value){
  try{localStorage.setItem('ecm.v3.'+key,JSON.stringify(value));return true}catch{return false}
}
// Light/dark is independent of the visual treatment. "day" and "stellar"
// remain the palette identifiers used by older profiles.
const defaults={statusBar:true,appearance:'native',followSystem:false,material:'glass',lighting:65,glowIntensity:65,glowRadius:200,ornament:'crystal',
  nativeMotion:'duty',prismMotion:'immersive',navStyle:'auto',referenceWidth:420,showReference:true,workbench:'B',titleFont:'auto',infoFont:'system',workerStyle:'track',dayPaper:'default',stellarPaper:'default',theme:'day',lang:navigator.language.startsWith('zh')?'zh':'en',nav:'left',density:'compact',
  motion:'immersive',rail:'auto',railWorker:'auto',railBeforeHide:'auto',layout:'compact',pin:false,railWidth:352,detailWidth:444,
  dock:true,dockHeight:clamp(Math.round(innerHeight*.18),146,260),window:60,samples:90,autoscale:true,autoSensors:false,foreground:1,background:5,
  hit:true,error:true,empty:true,clock:true};
const ranges={lighting:[0,100],glowIntensity:[0,100],glowRadius:[60,400],referenceWidth:[255,660],railWidth:[283,600],detailWidth:[328,740],dockHeight:[115,540]};
const motionLevels=['off','duty','immersive','rich'];
const choices={appearance:['native','prism','classic'],material:['solid','frost','glass'],ornament:['none','crystal','orbit'],
  nativeMotion:motionLevels,prismMotion:motionLevels,navStyle:['auto','icons','labels','hidden'],workbench:['original','A','B','C'],titleFont:['auto','saira','system'],infoFont:['system','consolas','cascadia'],workerStyle:['classic','badge','track','console'],dayPaper:['default','mist','sand'],stellarPaper:['default','gray','pine','ink'],theme:['day','stellar'],lang:['zh','en'],nav:['left','right'],
  density:['tight','compact','standard'],motion:motionLevels,rail:['auto','hidden','mini','wide'],railWorker:['auto','show','hide'],railBeforeHide:['auto','wide','mini'],
  layout:['compact','float','cover'],window:[30,60,180],foreground:[1,2,5],background:[0,1,2,5,10,30],samples:[30,90,180]};
const pref={...defaults};
const saved=read('settings',null)??{};
if(!Object.hasOwn(saved,'appearance')&&choices.theme.includes(saved.theme))pref.appearance='classic';
function restorePreferences(saved){
  for(const [k,v] of Object.entries(defaults)){
    const x=k==='workbench'?saved.workbench??saved.workerHeader:saved[k];
    if(choices[k]?.includes(x)||typeof v==='boolean'&&typeof x==='boolean')pref[k]=x;
    if(ranges[k]&&finite(x))pref[k]=clamp(x,...ranges[k]);
  }
}
restorePreferences(saved);
// Older profiles used the material light level as the pointer glow strength.
if(!finite(saved.glowIntensity)&&typeof saved.reflection==='boolean')
  pref.glowIntensity=saved.reflection?pref.lighting:0;
const t=key=>translated(key);
const remember=()=>save('settings',pref);
const ui={
  zone:'workers',view:'overview',selection:null,expanded:new Set(),expandedLanes:new Set(),drawer:false,watchBoard:false,returnTo:null,
  filter:'all',stageFilter:0,query:'',sort:'id',reverse:false,device:'all',clocks:false,logical:null,logFilter:'all',logScope:false,logMax:false,logQuery:'',logFrozen:null,
  dialog:'',offline:false,stale:false,busy:false,profile:'',authorized:false,preview:false,monitor:false,
  snapshot:{workers:[],control:false},devices:[],history:new Map(),events:[],mail:[],lastSeen:null,
  noSensors:false,paused:false,windowHidden:false,ready:false,streaming:false,sensing:false
};
const workers=()=>ui.snapshot.workers;
const selected=()=>workers().find(w=>w.id===ui.selection);
const deviceBy=key=>ui.devices.find(d=>d.id===key);
const stage=w=>w.stage==='stage2'?2:1;
const running=w=>w.state_mark==='active';
const needsCare=w=>w.state_mark==='error'||w.state_mark==='pending'||w.state_code==='empty'||w.duplicate_device||w.old_driver;
// Desktop visibility comes from the Win32 host. A hidden WebView may
// still report the document as visible, especially when dev tools attach.
const pageHidden=()=>native?ui.windowHidden:document.hidden;
const available=()=>!ui.offline&&!ui.stale&&!ui.busy&&!ui.paused&&!pageHidden()&&
  (ui.preview||performance.now()-ui.revisedAt<=4500);
const workerNo=w=>'W'+pad(w.id);
const inputs=['INPUT','TEXTAREA','SELECT'];
const attrs=(on,disabled=false)=>`${on===null?'':' aria-pressed="'+Boolean(on)+'"'}${disabled?' disabled':''}`;
const button=(action,label,glyph='',text='',cls='',on=null,disabled=false)=>`<button type="button" class="${cls}" data-action="${esc(action)}" title="${esc(label)}" aria-label="${esc(label)}"${attrs(on,disabled)}>${glyph?icon(glyph):''}${text}</button>`;
const pair=(key,value,cls='',hint='')=>`<div class="pair ${cls}"${hint?' title="'+esc(hint)+'"':''}><span>${key}</span><b>${value}</b></div>`;
const chip=(k,s,on)=>button(k,s,'',s,'chip',on);
const group=(key,items,value)=>`<div class="seg">${items.map(([v,label,ico])=>button(key+':'+v,label,ico,label,'',v===value)).join('')}</div>`;
function progress(fraction,phases=[]){
  const n=finite(fraction)?clamp(fraction,0,1):null;
  let separators='',end=0;
  for(const section of phases){
    if(section.weight<=0)continue;
    end+=section.weight;
    if(end<.9999){
      const x=(100*end).toFixed(2)+'%';
      separators+=`<line x1="${x}" x2="${x}" y2="100%"/>`;
    }
  }
  return `<span class="meter${n==null?' waiting':''}"><svg height="100%" width="100%" aria-hidden="true"><rect transform="scale(${(n??0).toFixed(4)} 1)" width="100%" height="100%"/>${separators}</svg></span>`;
}
function search(key,value,placeholder){
  return `<label class="search">${icon('search')}<input type="search" id="${key}" autocomplete="off" maxlength="${key==='factorQuery'||key==='archiveQuery'?4096:90}" aria-label="${esc(placeholder)}" placeholder="${esc(placeholder)}" value="${esc(value)}"></label>`;
}
function empty(title,sub=''){
  return `<div class="empty">${icon('stack')}<strong>${title}</strong>${sub}</div>`;
}
function resizeHandle(which){
  const vertical=which!=='dockHeight';
  return `<div data-resize="${which}" tabindex="0" role="separator" aria-orientation="${vertical?'vertical':'horizontal'}" aria-label="${t('common.drag_or_use_arrow_keys')}" aria-valuemin="${ranges[which][0]}" aria-valuemax="${ranges[which][1]}" aria-valuenow="${pref[which]}"></div>`;
}
// Reconcile only changed attributes/text. Polling must preserve pointer capture,
// focused controls, scroll anchors, SVG animation clocks and open selections.
const markupCache=new WeakMap();
const template=document.createElement('template');
function syncNode(a,b){
  if(a.nodeType===3){if(a.data!==b.data)a.data=b.data;return}
  for(let i=a.attributes.length-1;i>=0;i--){
    const k=a.attributes[i].name;
    if(k==='open'&&a.tagName==='DETAILS')continue;
    if(!b.hasAttribute(k)&&k!=='style')a.removeAttribute(k);
  }
  for(const {name,value} of b.attributes)if(a.getAttribute(name)!==value)a.setAttribute(name,value);
  if(document.activeElement!==a&&a.tagName==='INPUT'&&
     (a.type==='search'||a.dataset.option||a.dataset.pnInput||a.dataset.slider||a.dataset.ink||a.dataset.appearanceRange||a.id==='reportJump'||a.dataset.reportFilter||a.dataset.bound)&&a.value!==b.value)a.value=b.value;
  if(a.tagName==='TEXTAREA'&&(a.dataset.option||a.dataset.pnInput||a.id==='genInput')&&document.activeElement!==a&&a.value!==b.value)a.value=b.value;
  if(!b.hasAttribute('data-static'))patchChildren(a,b);
  if(a.tagName==='SELECT'&&a.value!==b.value)a.value=b.value;
  if(a.id==='kitClockAuto'&&a.checked!==b.checked)a.checked=b.checked;
}
function patchChildren(parent,next){
  let a=parent.firstChild;
  for(const b of next.childNodes){
    const key=b.nodeType===1?b.getAttribute('data-key'):null;
    if(key&&a?.getAttribute?.('data-key')!==key){
      let match=a;
      while(match&&match.getAttribute?.('data-key')!==key)match=match.nextSibling;
      if(match)parent.insertBefore(match,a);
      else parent.insertBefore(b.cloneNode(true),a);
      if(match)syncNode(match,b);
      continue;
    }
    if(!a){parent.append(b.cloneNode(true));continue}
    const after=a.nextSibling;
    if(a.nodeName!==b.nodeName||a.nodeType===1&&a.getAttribute('data-key')!==key)a.replaceWith(b.cloneNode(true));
    else syncNode(a,b);
    a=after;
  }
  while(a){const after=a.nextSibling;a.remove();a=after}
}
function put(node,html){
  if(typeof node==='string')node=id(node);
  if(markupCache.get(node)===html)return;
  template.innerHTML=html;
  patchChildren(node,template.content);
  markupCache.set(node,html);
}
function setVisible(node,visible){
  if(typeof node==='string')node=id(node);
  if(node.hidden===visible)node.hidden=!visible;
}
function toast(text){
  id('toast').textContent=text;
  setVisible('toast',true);
  clearTimeout(toast.timer);
  toast.timer=setTimeout(()=>setVisible('toast',false),3300);
}
