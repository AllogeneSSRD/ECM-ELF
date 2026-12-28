// The host serves the editable language directory to both clients.
// Offline file previews have a separate XML snapshot, never a host fallback.
const knownIDs=new Set(languageIDs);
const defaultsByFile=new Map([['english.xml','en'],['chinesesimplified.xml','zh']]);
const hostKey=file=>defaultsByFile.get(file.toLowerCase())||'host:'+file;
let activeLanguage=null,languageChoice=read('languageFile','')||pref.lang,languageNotice='';
let imports=new Map(),sharedLanguages=new Map(),languageScan=0;
if(typeof languageChoice!=='string')languageChoice=pref.lang;
if(languageChoice.startsWith('host:'))languageChoice=hostKey(languageChoice.slice(5));

function languageText(key){
  return activeLanguage?.values.get(key)||sharedLanguages.get('en')?.values.get(key)||key;
}
function translated(key){
  // Used in HTML text and double-quoted attributes. XML is never markup.
  return languageText(key).replace(/&(?=#|[a-z]+\d*;)/gi,'&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
}
function fieldTranslations(f){
  return ['zh','en'].map(key=>sharedLanguages.get(key)?.values.get('doc.'+fieldID(f))||'');
}
function parseLanguage(file,xml){
  if(typeof file!=='string'||!file||!/\.xml$/i.test(file)||typeof xml!=='string'||
    xml.length>1048576||new TextEncoder().encode(xml).length>1048576||/<!DOCTYPE|<!ENTITY/i.test(xml))throw Error();
  const doc=new DOMParser().parseFromString(xml,'application/xml');
  const root=doc.documentElement,lang=root.firstElementChild;
  if(doc.querySelector('parsererror')||root.tagName!=='EcmGui'||root.childElementCount!==1||lang.tagName!=='Native-Langue')throw Error();
  const name=lang.getAttribute('name')?.trim(),code=lang.getAttribute('code')||'';
  if(!name||name.length>80||code&&!/^[a-z]{2,3}(-[a-z0-9]{1,8})*$/i.test(code))throw Error();
  const seen=new Set(),values=new Map();
  for(const item of lang.querySelectorAll('Panel > Item')){
    const original=item.getAttribute('id'),value=item.getAttribute('name');
    // Pre-migration files used a trailing digest. Export only canonical IDs.
    const old=/^ui\.[a-z0-9_]*\.([a-f0-9]{12})$/.exec(original);
    // A canonical field ID may end in a lower-case alias of its key.
    const key=knownIDs.has(original)?original:old&&legacyIDs[old[1]]||original?.replace(/^(field\..+\.([a-z0-9_]+))\.\2$/i,'$1');
    if(!key||seen.has(key)||item.childElementCount||value===null)throw Error();
    seen.add(key);
    if(!value.trim())continue;
    if(!knownIDs.has(key))continue;
    if(key.startsWith('native.')&&(value.length>512||/[\r\n\t]/.test(value)))throw Error();
    if(key==='notice.count_new_notifications'&&value.split('{count}').length!==2)throw Error();
    values.set(key,value);
  }
  if(!values.size)throw Error();
  const base=(code?/^zh\b/i.test(code):/chinese/i.test(name+' '+file))?'zh':'en';
  return {file,name,code,base,values};
}
function loadImports(){
  imports.clear();
  const files=read('languageImports',[]);
  if(Array.isArray(files))for(const entry of files){
    try{imports.set('local:'+entry.file,{...parseLanguage(entry.file,entry.xml),xml:entry.xml})}
    catch{languageNotice=t('language.some_stored_languages_are_invalid')}
  }
}
loadImports();
function activateLanguage(key){
  if(!imports.has(key)&&!sharedLanguages.has(key))key=sharedLanguages.has('en')?'en':sharedLanguages.has('zh')?'zh':key;
  activeLanguage=imports.get(key)||sharedLanguages.get(key)||null;
  languageChoice=key;
  if(activeLanguage)pref.lang=activeLanguage.base;
  root.lang=activeLanguage?.code||(pref.lang==='zh'?'zh-CN':'en');
  id('primary').setAttribute('aria-label',languageText('nav.workspace'));
  if(!ui.ready)put('startup','<strong>ECM-ELF</strong> GUI v3　 /　 '+t('startup.connecting'));
  if(native){
    const strings=Object.fromEntries(languageIDs.filter(k=>k.startsWith('native.')).map(k=>[k,languageText(k)]));
    localRequest('/local/language','POST',{strings}).catch(()=>{});
  }
}
function languageControls(){
  const selected=activeLanguage?languageChoice:pref.lang;
  const option=(key,label)=>`<option value="${esc(key)}"${key===selected?' selected':''}>${esc(label)}</option>`;
  let pick='';
  for(const [source,list] of [[t('language.shared'),sharedLanguages],[t('language.local'),imports]]){
    if(!list.size)continue;
    pick+=`<optgroup label="${source}">`;
    for(const [key,{name,file}] of [...list].sort(([a],[b])=>a.localeCompare(b))){
      const stem=file.slice(0,-4);
      pick+=option(key,choices.lang.includes(key)||name.toLowerCase()===stem.toLowerCase()?name:name+' · '+stem);
    }
    pick+='</optgroup>';
  }
  const refresh=t('language.reload_shared_languages');
  const remove=t('language.remove_this_import');
  return `<div class="language-tools">
    <select id="languageChoice" aria-label="${t('menu.language')}">${pick}</select>
    ${button('locale:import',t('language.import_or_update_a_local_xml_file'),'',t('language.import_xml'))}
    ${button('locale:export',t('language.export_current_language_template'),'',t('language.export_template'))}
    ${location.protocol==='file:'?'':button('locale:reload',refresh,'refresh')}
    ${imports.has(selected)?button('locale:remove',remove,'close'):''}
    <small role="status">${languageNotice||(activeLanguage?
      esc(activeLanguage.file)+' · '+activeLanguage.values.size+' / '+languageIDs.length+' '+t('language.translations'):
      location.protocol==='file:'?'':t('language.shared_folder')+' · localization/v3/*.xml')}</small>
  </div>`;
}
function displayLanguage(key,message=''){
  activateLanguage(key);
  remember();
  if(!save('languageFile',languageChoice))message=t('language.cannot_save_language_preference');
  languageNotice=message;
  draw();
  if(settingsOpen())openPopup('settings');
}
function offlineLanguages(){
  if(window.offlineLanguages)return Promise.resolve(window.offlineLanguages);
  return new Promise((resolve,reject)=>{
    const script=document.createElement('script');
    script.src='offline-languages.js';
    script.onload=()=>resolve(window.offlineLanguages);
    script.onerror=reject;
    document.head.append(script);
  });
}
async function refreshLanguages(manual){
  const scan=++languageScan;
  let entries;
  try{
    if(location.protocol==='file:')entries=await offlineLanguages();
    else{
      const response=await fetch('/languages.json',{cache:'no-store',mode:'same-origin',signal:AbortSignal.timeout(5000)});
      if(!response.ok)throw Error();
      entries=await response.json();
    }
    if(!Array.isArray(entries))throw Error();
  }catch{
    if(scan===languageScan){
      if(!activeLanguage)activateLanguage(languageChoice);
      languageNotice=t('language.cannot_read_shared_languages');
      if(settingsOpen())openPopup('settings');
    }
    return;
  }
  if(scan!==languageScan)return;
  const next=new Map(),failed=[];
  for(const entry of entries){
    if(!entry?.file){failed.push(t('language.file_limit_exceeded'));continue}
    const key=hostKey(entry.file);
    try{
      const pack=parseLanguage(entry.file,entry.xml);
      if(choices.lang.includes(key))pack.base=key;
      next.set(key,pack);
    }catch{
      // An editor can leave a partial file during save. Keep the last good version.
      if(sharedLanguages.has(key))next.set(key,sharedLanguages.get(key));
      failed.push(entry.file);
    }
  }
  sharedLanguages=next;
  const before=languageChoice;
  activateLanguage(before);
  const missing=['en','zh'].filter(k=>!next.has(k)).map(k=>k==='en'?'english.xml':'chineseSimplified.xml');
  if(before!==languageChoice&&before.startsWith('host:'))missing.push(before.slice(5));
  languageNotice=failed.length?t('language.skipped')+' · '+esc(failed.join(', ')):
    missing.length?t('language.missing')+' · '+esc(missing.join(', ')):
    manual?t('language.shared_languages_refreshed')+' · '+next.size:'';
  draw();
  if(settingsOpen())openPopup('settings');
}
function updateImports(key,pack){
  const next=new Map(imports);
  if(pack)next.set(key,pack);else next.delete(key);
  if(!save('languageImports',Array.from(next.values(),({file,xml})=>({file,xml})))){
    languageNotice=t('language.storage_error');
    if(settingsOpen())openPopup('settings');
    return;
  }
  imports=next;
  displayLanguage(pack?key:pref.lang);
}
async function importLanguage(file){
  try{
    if(file.size>1048576)throw Error();
    const xml=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    const pack=parseLanguage(file.name,xml);
    updateImports('local:'+file.name,{...pack,xml});
  }catch{
    languageNotice=t('language.invalid_xml')+' · '+esc(file.name);
    if(!settingsOpen())toast(t('language.invalid_xml'));
    if(settingsOpen())openPopup('settings');
  }
}
function exportLanguage(){
  const doc=document.implementation.createDocument(null,'EcmGui');
  const lang=doc.documentElement.appendChild(doc.createElement('Native-Langue'));
  lang.setAttribute('name',activeLanguage?.name||pref.lang);
  lang.setAttribute('code',activeLanguage?.code||pref.lang);
  lang.setAttribute('filename','custom.xml');
  lang.setAttribute('version','1');
  const panel=lang.appendChild(doc.createElement('Panel'));
  panel.setAttribute('id','ui');
  for(const key of languageIDs){
    const item=doc.createElement('Item');
    item.setAttribute('id',key);
    item.setAttribute('name',languageText(key));
    panel.append('\n      ',item);
  }
  panel.append('\n    ');
  downloadText('custom.xml','<?xml version="1.0" encoding="utf-8"?>\n'+new XMLSerializer().serializeToString(doc));
}
function languageAction(value){
  if(value==='import')id('languageFile').click();
  if(value==='export')exportLanguage();
  if(value==='reload')refreshLanguages(true);
  if(value==='remove'&&imports.has(languageChoice))updateImports(languageChoice,null);
}
document.addEventListener('change',event=>{
  const el=event.target;
  if(el.id==='languageChoice')displayLanguage(el.value);
  if(el.id==='languageFile'&&el.files.length){
    const file=el.files[0];el.value='';importLanguage(file);
  }
});
