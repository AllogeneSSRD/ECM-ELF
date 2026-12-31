// node browser.cjs <v3-exe> <evidence-root> [--service <v2-test-build> | --workflow <v2-test-build> | --desktop | --languages | --monitor [seconds] | --soak <seconds> | --desktop-soak <seconds> | --offline <web-dir>]
// Uses an ephemeral loopback port and a fresh profile. Only --service and --workflow exercise
// native worker control, with the explicitly named fake executable and a unique config.
'use strict';
// node browser.cjs --clock-inbox runs offline without WebView2, Playwright or a GPU.
if(process.argv[2]==='--clock-inbox'){
  const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
  const load=name=>fs.readFileSync(path.join(__dirname,'../../../src/gui/v3/web',name),'utf8');
  const tools=load('toolkit.js');
  const ui={profile:'test',ready:true,logQuery:'',logFilter:'alerts'};
  let stored={};
  const target={addEventListener(){}};
  const ctx={window:target,id:()=>target,ui,pref:{clock:true},t:key=>key,timeOf:String,toast(){},
    kit:{},esc:String,icon:()=>'',finite:Number.isFinite,
    read:()=>stored,save:(_,v)=>{stored=structuredClone(v);return true}};
  require('node:vm').runInNewContext(tools.slice(tools.indexOf('const clockReasonLabel'),tools.indexOf('function clockPage'))+
    load('messages.js'),ctx);
  const policy={auto_enabled:true,auto_low:210,auto_high:2400,last_reason:'manual',last_applied_ms:1700000000000};
  assert.match(ctx.clockStatus(policy),/auto_active.*210–2400 MHz[\s\S]*clock_last_apply.*manual_apply.*1700000000000/);
  assert.doesNotMatch(ctx.clockStatus(policy),/clock-deviation/);
  const above={...policy,deviation_mhz:120,deviation_ms:3599};
  assert.match(ctx.clockStatus(above),/\+120 MHz · 3\.5 \/ 5 s/);
  assert.match(ctx.clockStatus({...above,deviation_mhz:-15,deviation_ms:4999}),/-15 MHz · 4\.9 \/ 5 s/);
  assert.match(ctx.clockStatus({...above,deviation_ms:5500,deviation_fired:true}),/5\.5 s · tools.clock_triggered/);
  assert.doesNotMatch(ctx.clockStatus({...above,auto_enabled:false}),/clock-deviation/);
  ctx.kit.clockError='offline';
  assert.doesNotMatch(ctx.clockStatus(above),/clock-deviation/);
  ctx.kit.clockError='';
  assert.doesNotMatch(ctx.clockStatus({}),/<time/);
  const denied={id:'a',index:0,action:'startup',low:2600,high:2610,error:4,hint:'gpu.clock_permission',
    detail:'nvmlDeviceSetGpuLockedClocks: Insufficient Permissions'};
  const reset={id:'b',index:1,action:'reset',error:3,hint:'gpu.clock_unsupported',detail:'Not Supported'};
  const snapshot={clock_failures:[denied,reset],elevated:false};
  ctx.resetMessages();
  ctx.receiveClockFailures(snapshot);
  ctx.receiveClockFailures(snapshot);
  assert.equal(ctx.journalRows().length,2);
  assert.equal(ui.mail.length,2);
  assert.equal(ui.mail[0].wid,null);
  assert.match(ui.mail[0].text,/GPU 1.*reset.*NVML 3.*Not Supported/);
  assert.match(ui.mail[1].text,/GPU 0.*2600–2610 MHz.*clock_permission.*NVML 4.*nvmlDeviceSetGpuLockedClocks: Insufficient Permissions/);
  assert.match(ctx.clockFailureText(denied,true),/clock_denied_admin/);
  // Card low/high fields describe the last accepted range, not the failed request.
  assert.doesNotMatch(ctx.clockFailureText({...denied,id:undefined},true),/2600/);
  ctx.resetMessages();
  ctx.receiveClockFailures(snapshot);
  assert.equal(ui.mail.length,2);
  assert.equal(ui.events.length,0);
  ctx.pref.clock=false;
  ctx.receiveClockFailures({clock_failures:[reset,{...denied,id:'c'}]});
  assert.equal(ui.mail.length,2);
  assert.equal(ui.events.length,1);
  console.log('GPU clock inbox tests passed');

  // Older snapshots and local previews have no replay stream.
  Object.assign(ctx,{workers:()=>ui.rows,running:w=>w.state_code==='running',
    stateName:w=>w.state_code,workerNo:w=>'W'+w.id,pad:String});
  ctx.pref.empty=true;
  ui.stale=false;
  const loadProfile=profile=>{ui.profile=profile;ui.rows=null;ctx.resetMessages()};
  const worker=(id,state='empty',done=0,progress_lines=0,hits=0)=>
    ({id,state_code:state,state_mark:'idle',done,progress_lines,hits,details:{}});
  const probe=(rows,watch=true,alerts)=>{
    ctx.observe({workers:rows,task_watch:watch,alerts},!ui.rows,false);
    ui.rows=rows;
  };
  const emptyCount=id=>ui.mail.filter(n=>n.wid===id&&n.kind==='empty').length;
  loadProfile('watch-probe');
  probe([worker(1),worker(2)]);
  assert.equal(emptyCount(1),1);
  assert.equal(emptyCount(2),1);
  ui.mail.forEach(n=>n.read=true);ctx.saveMail();
  for(let n=0;n<3;n++){
    for(const state of ['starting','running','empty'])probe([worker(1,state,0,n+1),worker(2)]);
  }
  assert.equal(ui.mail.length,2,'empty watch probes must not add notifications');
  assert(ui.mail.every(n=>n.read));
  loadProfile('watch-probe');
  probe([worker(1,'starting'),worker(2)]);probe([worker(1),worker(2)]);
  assert.equal(ui.mail.length,2,'reloading during a watch probe');
  probe([worker(1,'empty',1),worker(2)]);
  assert.equal(emptyCount(1),2,'job finished between samples');
  assert.equal(emptyCount(2),1,'other Worker still idle');
  probe([worker(1),{...worker(2,'empty',0,1),sample_age_ms:0}]);
  assert.equal(emptyCount(1),2,'counter reset is not work');
  assert.equal(emptyCount(2),2,'new progress rearms just that Worker');
  probe([worker(1,'empty',0,0,1),worker(2)]);
  assert.equal(emptyCount(1),3,'hit after restart');
  probe([worker(1),worker(2)]);
  assert.equal(emptyCount(1),3,'resetting hits does not rearm the queue');
  assert.equal(emptyCount(2),2,'resetting progress does not rearm the queue');
  probe([worker(1,'starting')],false);probe([worker(1)],false);
  assert.equal(emptyCount(1),4,'manual restart can report an empty queue');
  loadProfile('watch-other');
  probe([worker(1)]);
  assert.equal(ui.mail.length,1,'new workflow starts with a separate inbox');
  assert.equal(emptyCount(1),1);
  loadProfile('watch-replay');
  const events=[1,2].map(id=>({id,time_ms:1234,kind:'empty',worker:1,count:1}));
  for(let n=0;n<3;n++)probe([worker(1)],true,events);
  assert.equal(emptyCount(1),2,'two retained events after suspension, each delivered once');
  console.log('Worker queue inbox tests passed');
  process.exit(0);
}
const {chromium}=require('playwright');
const {spawn}=require('node:child_process');
const {randomBytes}=require('node:crypto');
const {once}=require('node:events');
const fs=require('node:fs');
const net=require('node:net');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const [exe,directory,mode='',argument]=process.argv.slice(2);
assert(exe&&directory&&['','--service','--workflow','--desktop','--soak','--desktop-soak','--monitor','--offline','--languages'].includes(mode),'See usage at the top of browser.cjs');
if(mode==='--soak'||mode==='--desktop-soak'){
  assert(process.argv.length===6&&/^\d{1,5}$/.test(argument)&&Number(argument)>=30&&Number(argument)<=86400,
    'Expected a soak duration in seconds (30 to 86400)');
}
const app=path.resolve(exe);
fs.mkdirSync(directory,{recursive:true});
const root=fs.mkdtempSync(path.join(path.resolve(directory),(mode.slice(2)||'browser')+'-'));
console.log('Evidence',root);
const file=name=>path.join(root,name);
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const spawnLocal=(exe,args,extra={})=>spawn(exe,[...args,'--profile',file('Profile')],{windowsHide:true,cwd:root,stdio:'ignore',
  env:{...process.env,WEBVIEW2_USER_DATA_FOLDER:file('WebView2'),...extra}});
async function stop(child){
  if(child&&child.exitCode===null&&child.signalCode===null){
    const exit=once(child,'exit');
    child.kill();
    await exit;
  }
}
async function until(fn,label,ms=11000){
  const end=Date.now()+ms;
  while(Date.now()<end){
    const result=await fn();
    if(result)return result;
    await wait(115);
  }
  throw Error('Timed out waiting for '+label);
}
async function reserve(){
  const listener=net.createServer().listen(0,'127.0.0.1');
  await once(listener,'listening');
  const port=String(listener.address().port);
  await new Promise(resolve=>listener.close(resolve));
  return port;
}
const errors=[];
function watchPage(page){
  page.on('pageerror',e=>errors.push(e.stack));
  page.on('crash',()=>errors.push('Renderer crashed'));
  page.on('console',m=>{if(/Content Security Policy|violates the following/i.test(m.text()))errors.push(m.text().slice(0,200))});
}
async function openPage(browser,url,setup,options={}){
  const page=await browser.newPage({viewport:{width:1920,height:1080},locale:'zh-CN',...options});
  page.setDefaultTimeout(7000);
  watchPage(page);
  if(setup)await setup(page);
  await page.goto(url);
  await page.locator('#desktop').waitFor({state:'visible'});
  return page;
}
const button=(p,k)=>p.locator('[data-action="'+k+'"]:visible').first();
const click=async(p,k)=>{
  if(k==='settings'&&!await button(p,k).isVisible()){
    const main=p.locator('[data-menu="main"]');
    if(await main.isVisible()){await main.click();await p.locator('[data-submenu="settings"]').click()}
    else await p.locator('[data-menu="settings"]').click();
  }
  if(k==='help')await p.locator('[data-menu="help"]').click();
  await button(p,k).click();
};
async function shot(p,name){
  await p.evaluate(()=>document.fonts.ready.then(()=>true));
  await p.waitForTimeout(320);
  await p.screenshot({path:file(name+'.png')});
}
async function smoke(){
  const host=spawnLocal(app,['--smoke','--no-web'],{WEBVIEW2_USER_DATA_FOLDER:file('Smoke')});
  const [code]=await once(host,'exit');
  assert.equal(code,0,'WebView2 could not load its embedded front end');
}
// Exercise the actual v3 notification path. Changing the temporary queue wakes the
// watcher immediately, without waiting for the periodic five-minute rescan.
async function checkWatchInbox(browser){
  const port=await reserve(),url='http://127.0.0.1:'+port+'/';
  const fake=path.join(path.resolve(argument),'ecm_gui_v2_fake_worker.exe').replaceAll('\\','/');
  const marker=file('watch-claim').replaceAll('\\','/');
  const token=randomBytes(16).toString('hex');
  const queue=file('watch-queue.txt');
  fs.writeFileSync(queue,'[Worker #1]\n');
  fs.writeFileSync(file('watch.toml'),`config_version=4
[shared]
worktodo_file='watch-queue.txt'
[gui]
stage2_exe='${fake}'
web_autostart=true
web_bind='127.0.0.1'
web_port=${port}
web_token='${token}'
[worker.1]
autostart=false
extra_args='--scenario v2-watch-stage2-log --marker "${marker}"'
`);
  const child=spawnLocal(app,['--config',file('watch.toml'),'--no-sensors']);
  const status=async()=>fetch(url+'api/workers',{signal:AbortSignal.timeout(1500)}).then(r=>r.json()).catch(()=>null);
  const trace=[];
  try{
    await until(async()=>(await status())?.workers?.length===1,'isolated watcher',16000);
    const p=await openPage(browser,url);
    await click(p,'control:watch:on');
    await p.locator('#token').fill(token);
    await p.locator('#authorize').click();
    await until(async()=>(await status())?.task_watch,'watch on');
    const contents='[Worker #1]\nECMSTAGE2=1,2,16879,-1,"ed_m16879.save",0,0,1\n';
    for(const [index,expected] of [1,1,1,2].entries()){
      const before=(await status()).workers[0].progress_lines;
      if(index===3)fs.writeFileSync(marker,'ready');
      fs.writeFileSync(queue,contents+'\n'.repeat(index));
      const snap=await until(async()=>{
        const s=await status(),w=s?.workers?.[0];
        return w?.state_code==='empty'&&w.progress_lines>before&&s;
      },'empty probe '+index,12000);
      const count=snap.alerts.filter(e=>e.kind==='empty').length;
      await click(p,'refresh');await click(p,'inbox');
      const rows=p.locator('.mail-item');
      await until(async()=>await rows.count()>=expected,'inbox '+index,4500);
      const rec={round:index+1,lines:snap.workers[0].progress_lines,completed:snap.workers[0].done,alerts:count,inbox:await rows.count(),unread:await p.locator('.mail-item:not(.seen)').count()};
      trace.push(rec);console.log(rec);
      assert.equal(rec.completed,index===3?1:0);
      assert.equal(count,expected);
      assert.equal(rec.inbox,expected);
      assert.equal(rec.unread,index===0||index===3?1:0);
      if(!index)await click(p,'readAll');
      if(index===3)await shot(p,'watch-inbox');
      await p.keyboard.press('Escape');
      if(index===1){await p.reload();await button(p,'control:watch:off').waitFor()}
    }
    await p.close();
    console.log('Watch + native alerts + browser inbox OK');
  }finally{
    fs.writeFileSync(file('watch-inbox.json'),JSON.stringify(trace,null,2));
    await stop(child);
  }
}
async function service(browser,port,url){
  const dir=path.resolve(argument);
  const fake=path.join(dir,'ecm_gui_v2_fake_worker.exe').replaceAll('\\','/');
  const host=app;
  assert(fs.existsSync(fake)&&fs.existsSync(host)&&!fake.includes("'"),'Build the service and the fake worker first');
  // Keep an older hit outside the most recent result window.
  const entry={exponent:29,worktype:'ECM',b1:1200,b2:1200,curves:1,timestamp:'2026-11-04 10:41:00',
    program:{name:'ECM-ELF',version:'fixture'},checksum:{version:1,checksum:'1234ABCD'}};
  fs.writeFileSync(file('remote-review.jsonl'),JSON.stringify({...entry,status:'F',stage:1,factors:['233']})+'\n'+
    (JSON.stringify({...entry,status:'NF',exponent:31})+'\n').repeat(2001));
  const token=randomBytes(16).toString('hex');
  const name='V3-'+randomBytes(5).toString('hex');
  const logHeader='[Worker #2] [2026-11-04 10:41:00] START: PRP=1,2,31,-1\n';
  fs.writeFileSync(file('review.log'),logHeader+' '.repeat(512*1024-1-logHeader.length)+'中\n'+
    '[Worker #2] [2026-11-04 10:41:01] WARNING: sample warning\n');
  fs.writeFileSync(file('internal-2.jsonl'),JSON.stringify({...entry,status:'NF','stage2-engine':{worker:2,record:7}})+'\n');
  fs.writeFileSync(file('ecm.toml'),`config_version=4
[shared]
worktodo_file='worktodo.txt'
log_file='review.log'
worker_count=2
[stage1]
target='cpu'
stage1_submission_file='remote-review.jsonl'
handoff_workers='1,2'
[gui]
stage1_exe='${fake}'
stage2_exe='${fake}'
web_autostart=true
web_bind='127.0.0.1'
web_port=${port}
web_token='${token}'
[worker.1]
name='${name}'
autostart=false
extra_args='--scenario v3-cpu-work'
[worker.2]
name='${name}-B'
autostart=false
stage2_results_file='internal-2.jsonl'
extra_args='--scenario v2-stage2-paired'
`);
  fs.writeFileSync(file('worktodo.txt'),'[Worker #1]\nECM2=1,2,18049,-1,44000000,0,128\n'+
    '[Worker #2]\nECMSTAGE2=1,2,137,-1,"fixture.save",0,0,5\n');
  const child=spawnLocal(host,['--config',file('ecm.toml'),'--no-sensors']);
  const read=async(index=0)=>{
    assert.equal(child.exitCode,null,'GUI service exited');
    const snapshot=await fetch(url+'api/workers',{signal:AbortSignal.timeout(1800)}).then(r=>r.json()).catch(()=>null);
    if(!snapshot?.workers?.length)return;
    assert.equal(snapshot.schema,3);
    assert.equal(snapshot.workers.length,2);
    assert.equal(snapshot.workers[0].name,name,'Not the isolated service');
    assert.equal(snapshot.workers[1].name,name+'-B','Not the paired fixture');
    assert(!JSON.stringify(snapshot).includes(token));
    return snapshot.workers[index];
  };
  try{
    const w=await until(read,'isolated fixture startup',25000);
    assert.equal(w.can_start,true);
    const p=await openPage(browser,url);
    await smoke();
    assert.equal((await fetch(url+'classic')).status,404);
    assert.equal((await fetch(url+'api/archive')).status,401);
    assert.equal((await fetch(url+'api/tools/queue-file?worker=1')).status,401);
    assert.match(await fetch(url+'gui.js').then(r=>r.text()),/\/api\/workers/);
    assert.match(await fetch(url+'gui.css').then(r=>r.text()),/@font-face/);
    assert.match((await fetch(url+'saira.ttf')).headers.get('content-type'),/font\/ttf/);
    assert.match(await fetch(url+'Saira-OFL.txt').then(r=>r.text()),/SIL OPEN FONT LICENSE/);
    const publicSnapshot=await fetch(url+'api/workers').then(r=>r.text());
    assert(!publicSnapshot.includes(token)&&!publicSnapshot.includes('ecm.toml')&&!publicSnapshot.includes('"local"'));
    await click(p,'control:start:1');
    await p.locator('#token').fill(token);
    await p.locator('#authorize').click();
    const row=await until(async()=>{const w=await read();return w?.details.threads&&w.details.cpu_work&&w},'structured CPU details');
    assert.equal(row.state_code,'running');
    await p.locator('[data-worker="1"] .state[data-life="running"]').waitFor();
    assert(await button(p,'control:stop:1').isEnabled());
    assert.equal(row.progress_known,true);
    assert.equal(row.details.B1,'44000000');
    assert.equal(row.details.B2,'0');
    assert.equal(row.details.ibdwt_isa,'AVX-512');
    assert.equal(row.details.naf,'12');
    assert.equal(row.details.completed,'27');
    assert.equal(row.details.total,'128');
    assert.deepEqual(row.details.receivers,[1,2]);
    assert.equal(row.details.handoff,'ecm_elf');
    assert(Number(row.details.working_set_bytes)>0);
    assert.deepEqual(row.batches[0].parts.map(b=>b.curves),['28–31','32–35']);
    assert.deepEqual(row.details.cpu_work,{equivalent_curves:32,active_curves:8,active_batches:2,active_eta_s:9.2,s_per_curve:2});
    assert.equal(row.fraction,.25);
    assert.equal(row.batches[0].fraction,.625);
    assert.deepEqual(row.batches[0].parts.map(b=>[b.fraction,b.eta_s]),[[.5,9.2],[.75,5]]);
    assert(Number.isInteger(row.sample_age_ms));
    assert(!JSON.stringify(row).includes('worktodo.txt'));
    fs.writeFileSync(file('worker.json'),JSON.stringify(row,null,2));
    await click(p,'inspect:1');
    await p.locator('#inspector').getByText('AVX-512',{exact:true}).waitFor();
    assert.deepEqual(await p.locator('#inspector .cpu-work .pair b').allInnerTexts(),['27','32','8 / 2','9.2 s','1800']);
    await p.locator('#inspector .lane-toggle[aria-expanded=false]').click();
    assert.equal(await p.locator('#inspector .cpu-batch:visible').count(),2);
    await p.locator('#rail [data-action="device:cpu"]').waitFor();
    assert.equal(await p.evaluate(secret=>JSON.stringify(localStorage).includes(secret),token),false);
    await shot(p,'service');
    await click(p,'control:stop:1');
    await until(async()=>{
      const stopped=await read();
      return stopped?.can_start===true&&stopped.can_stop===false&&stopped.state_code==='stopped';
    },'acknowledged stop');
    await p.locator('[data-worker="1"] .state[data-life="stopped"]').waitFor();
    assert(await button(p,'control:start:1').isEnabled());
    await click(p,'inspect:2');
    const toml=file('ecm.toml');
    fs.writeFileSync(toml,fs.readFileSync(toml,'utf8').replace('[worker.2]','[worker.2]\nqueue_order=["stage2"]'));
    const queue=file('worktodo.txt');
    fs.writeFileSync(queue,fs.readFileSync(queue,'utf8').replace('[Worker #2]','[Worker #2]\nECM2=placeholder'));
    await click(p,'control:start:2');
    const pair=await until(async()=>{
      const w=await read(1);
      const parts=w?.batches?.[0]?.parts;
      return parts?.length===2&&parts[0].details?.phase_eta_s===12&&w;
    },'paired worker slots');
    assert.equal(pair.stage,'stage2');
    assert.equal(pair.details.curve_workers,2);
    assert.equal((await fetch(url+'api/workers').then(r=>r.json())).external_revision,1);
    const curves=pair.batches[0].parts;
    assert.deepEqual(curves.map(b=>b.details.current),['2','3']);
    assert.deepEqual(curves.map(b=>b.details.sigma),['17','18']);
    assert.deepEqual(curves.map(b=>b.details.P),['24','40']);
    assert.deepEqual(curves.map(b=>b.details.D),['210','330']);
    assert.deepEqual(curves.map(b=>b.details.phase_key),['giant','baby']);
    assert(curves.every(b=>b.phases.length===11));
    assert.notEqual(curves[0].fraction,curves[1].fraction);
    assert(!JSON.stringify(pair).includes('fixture.save'));
    fs.writeFileSync(file('paired.json'),JSON.stringify(pair,null,2));
    await click(p,'refresh');
    await p.locator('#inspector .lane-toggle[aria-expanded=false]').click();
    await p.locator('#inspector .phase-list').nth(1).waitFor({state:'attached'});
    await until(async()=>{
      const stopped=await read(1);
      return stopped?.done===1&&stopped.can_stop===false;
    },'paired completion');
    await click(p,'view:tasks');
    await click(p,'board:queue');
    await p.locator('#boardScope').selectOption('1');
    await p.locator('.task-board tbody tr').first().waitFor();
    assert.match(await p.locator('.task-board').innerText(),/M18049/);
    await p.locator('#boardScope').selectOption('2');
    await p.locator('.task-board tbody tr').first().waitFor();
    assert(!/M18049|fixture.save/.test(await p.locator('.task-board').innerText()));
    await click(p,'board:history');
    await p.locator('#boardScope').selectOption('0');
    await p.locator('.task-board tbody tr').first().waitFor();
    await shot(p,'session-tasks');
    await click(p,'zone:workflow');
    assert(await p.locator('[data-option="shared.workflow_worker_count"]').isDisabled());
    assert.equal(await button(p,'edit:save').count(),0);
    assert.equal((await fetch(url+'local/settings')).status,404);
    await click(p,'zone:tools');
    await click(p,'gen:mode:inspect');
    const readQueue=p.waitForResponse(r=>r.url().endsWith('/api/tools/queue-file?worker=2'));
    await p.locator('#kitWorker').selectOption('2');
    assert((await readQueue).ok());
    await p.locator('.kit-source').filter({hasText:'W02 · worktodo.txt'}).waitFor();
    assert.match(await p.locator('.kt-queue tbody').innerText(),/W01/);
    await click(p,'kit:tab:reports');
    await p.locator('#reportWorker').selectOption('2');
    await click(p,'kit:report:log');
    await p.locator('.kt-events tr[data-level=WARN]').filter({hasText:'sample warning'}).waitFor();
    assert.match(await p.locator('.report-sources').innerText(),/W02 · review\.log/);
    assert.match(await p.locator('.kt-events tr[data-level=WARN]').innerText(),/PRP/);
    await checkConfiguredRefresh(p,file('review.log'));
    await p.locator('#reportWorker').selectOption('1');
    await click(p,'kit:report:result');
    await p.locator('.kt-events tr[data-level=HIT]').filter({hasText:'233'}).waitFor();
    await shot(p,'configured-results');
    await p.locator('#reportKind').selectOption('stage2');
    await click(p,'kit:report:result');
    await p.locator('.kit-alert').waitFor();
    await p.locator('#reportWorker').selectOption('2');
    await click(p,'kit:report:result');
    await p.locator('.kt-events tbody tr').filter({hasText:'record=7'}).waitFor();
    assert.match(await p.locator('.kt-events tbody').innerText(),/W02.*ECM S2/s);
    await click(p,'zone:archive');
    await p.locator('.record-data').first().waitFor();
    assert.equal(await p.locator('[data-action="archive:import"],[data-action^="archive:export"]').count(),0);
    await click(p,'archive:view:factors');
    await p.locator('.book-cover').click();
    await p.locator('.book-entry').first().waitFor();
    assert.match(await p.locator('.book-entry').first().innerText(),/233/);
    const archive=await p.evaluate(async()=>await fetch('/api/archive').then(r=>r.json()));
    await click(p,'archive:history');
    const hist=p.locator('#resultHistory');
    await hist.locator('tbody tr').first().waitFor();
    assert.equal(await hist.locator('[name=target]').inputValue(),'M29');
    await hist.locator('[data-action=clear]').click();
    await p.waitForFunction(()=>document.querySelectorAll('#resultHistory tbody tr').length===80);
    await hist.locator('.page-controls input').fill('26');
    await hist.locator('.page-controls input').press('Tab');
    await p.waitForFunction(()=>document.querySelectorAll('#resultHistory tbody tr').length===2);
    assert.match(await hist.locator('tbody').innerText(),/233/);
    assert(!((await hist.innerText()).includes('remote-review.jsonl')));
    await hist.locator('[name=target]').fill('m31');
    await hist.locator('[type=submit]').click();
    await p.waitForFunction(()=>document.querySelectorAll('#resultHistory tbody tr').length===80);
    assert.match(await hist.locator('.page-controls').innerText(),/2,001/);
    await shot(p,'server-history');
    const historyPost=payload=>p.evaluate(async patch=>{
      const epoch=await fetch('/api/archive').then(r=>r.json()).then(a=>a.epoch);
      return (await fetch('/api/tools/history',{method:'POST',headers:{'Content-Type':'application/json','X-ECM-Action':'1'},
        body:JSON.stringify({epoch,source:'workflow',target:'',stage:0,file:0,status:'',page:0,factor:'',...patch})})).status;
    },payload);
    assert.equal(await historyPost({source:'imports'}),400);
    assert.equal(await historyPost({stage:3}),400);
    assert.equal(await historyPost({factor:'12e3'}),400);
    assert.equal(await historyPost({epoch:'obsolete'}),409);
    fs.appendFileSync(file('remote-review.jsonl'),JSON.stringify({...entry,status:'NF',exponent:31})+'\n');
    await p.waitForFunction(()=>document.querySelector('#resultHistory')?.open);
    await until(async()=>{
      await hist.locator('[type=submit]').click();
      await hist.locator('.page-controls input').waitFor();
      return (await hist.locator('.page-controls').innerText()).includes('2,002');
    },'refreshed history index',12000);
    await p.keyboard.press('Escape');
    assert.equal(archive.total,2002);
    assert.equal(archive.hits,1);
    assert.equal(archive.rows.length,2001);
    assert(!JSON.stringify(archive).includes('remote-review.jsonl'));
    await click(p,'logout');
    await p.locator('#foot [data-action="login"]').waitFor();
    assert.equal(await p.locator('.book-entry').count(),0);
    await p.close();
    console.log('Native service + WebView2 + browser + fake worker OK');
  }finally{await stop(child)}
}
function desktopFixture(port){
  const fake=path.join(path.resolve(argument),'ecm_gui_v2_fake_worker.exe').replaceAll('\\','/');
  assert(fs.existsSync(fake)&&!fake.includes("'"));
  fs.writeFileSync(file('ecm.toml'),`config_version=4
# Preserve this comment.
[shared]
worker_count=2
worktodo_file='worktodo.txt'
[stage1]
target='cpu'
stage1_cpu_memory_mib=1024
stage1_gpu_memory_mib=8000
naf_memory_mb=7500
stage1_submission_file='review.jsonl'
[gui]
stage1_exe='${fake}'
stage2_exe='${fake}'
web_autostart=false
web_bind='127.0.0.1'
web_port=${port}
[worker.1]
name='Test A'
autostart=false
extra_args='--scenario v2-checkpoint-stop'
[worker.2]
name='Test B'
autostart=false
`);
  fs.writeFileSync(file('worktodo.txt'),'[Worker #1]\nECM2=1,2,18049,-1,44000000,0,128\n');
  const record={status:'F',exponent:29,worktype:'ECM',b1:1200,b2:1200,curves:1,timestamp:'2026-11-04 10:41:00',
    program:{name:'ECM-ELF',version:'fixture'},checksum:{version:1,checksum:'1234ABCD'},stage:1,factors:['233']};
  fs.writeFileSync(file('review.jsonl'),JSON.stringify(record)+'\n');
  fs.mkdirSync(file('ecm.toml.primenet-sim'));
  fs.writeFileSync(file('ecm.toml.primenet-sim/primenet.log'),
    '[2026-12-28T01:23:45Z] simulation WARN ga worker=1 code=40 | ignore-private-test-id\n'+
    '[2026-12-28T01:23:48Z] simulation OK ap worker=2 exponent=18049 | progress\n');
  fs.writeFileSync(file('ecm.toml.primenet-sim/status.json'),JSON.stringify({
    registered:1,communication_mode:'manual',summary:{time:'2026-12-01 08:45:30'},outbox:{ready:1},
    jobs:[{worker:2,phase:'queued',aid:'private-test-id',exponent:31}]}));
  return ['--config',file('ecm.toml'),'--no-sensors','--no-autostart'];
}
async function checkExitPanel(p){
  // Hidden WebView2 windows can throttle Playwright's actionability frames to
  // one per second. Keep the drag and final confirmation trusted, and use
  // DOM activation for navigation before the fake process finishes its stop.
  const act=key=>button(p,key).evaluate(el=>{el.focus();el.click()});
  await act('settings');await act('settingsTab:general');
  await act('closeMode:exit');
  await until(async()=>await button(p,'closeMode:exit').getAttribute('aria-pressed')==='true','exit mode');
  await p.keyboard.press('Escape');
  await act('caption:close');
  const dialog=p.locator('#exitProgress'),shade=p.locator('#exitShade');
  const opacity=()=>shade.evaluate(el=>Number(getComputedStyle(el).opacity));
  await dialog.waitFor();
  await until(async()=>await opacity()>.2,'exit shade fade in');
  const title=await p.locator('#exitHeading').boundingBox();
  await p.mouse.move(title.x+20,title.y+12);
  await p.mouse.down();await p.mouse.move(title.x+136,title.y+84);await p.mouse.up();
  assert((await p.locator('#exitHeading').boundingBox()).x>title.x+80);
  await act('zone:devices');
  await until(async()=>await opacity()===0,'background is interactive without shade');
  assert(await dialog.isVisible());
  await act('foldExit');
  assert(await p.locator('#exitContent').isHidden());
  assert.equal(await opacity(),0);
  await act('zone:workers');
  assert(await button(p,'control:start:all').isDisabled());
  await act('foldExit');
  await p.locator('.exit-workers>div').first().waitFor();
  await shot(p,'exit-movable');
  await button(p,'cancelExit').press('Enter');
  await dialog.waitFor({state:'detached'});
  await until(()=>button(p,'control:start:1').isEnabled({timeout:500}).catch(()=>false),'safe stop after cancelling exit',15000);
  assert(await button(p,'control:watch:on').isEnabled());
}
// Worker 1 is holding a checkpoint stop handle. Change Worker 2's route and
// launch arguments without reloading the profile or interrupting Worker 1.
async function checkExternalStarts(p,act){
  const config=file('ecm.toml'),queue=file('worktodo.txt');
  const original=fs.readFileSync(config,'utf8'),tasks=fs.readFileSync(queue,'utf8');
  const write=(order,scenario)=>fs.writeFileSync(config,original
    .replace('[shared]','[shared]\nqueue_order='+order)
    .replace('[worker.2]',`[worker.2]\nextra_args='--scenario ${scenario}'`));
  const state=(n,code)=>p.locator(`[data-worker="${n}"] .state[data-life="${code}"]`).waitFor();
  const inspect=async(n,mode,token)=>{
    await act('console:0:tasks');
    await p.locator('#outputWorker').selectOption(String(n));
    await act('logs:mode:'+mode);
    await p.waitForFunction(s=>document.getElementById('rawOutput')?.textContent.includes(s),token);
    const text=await p.locator('#rawOutput').innerText();
    await p.keyboard.press('Escape');
    return text;
  };
  const stop=async()=>{await act('control:stop:2');await state(2,'stopped')};
  fs.appendFileSync(queue,'\n[Worker #2]\nECM2=placeholder\nECMSTAGE2PART=placeholder\n');
  write('"bad_priority"','v2-exit-wait --stop-delay 10');
  await act('control:start:2');
  await p.waitForFunction(()=>document.querySelector('#toast')?.textContent.includes('queue_order'));
  assert.match(fs.readFileSync(config,'utf8'),/bad_priority/);
  await state(2,'stopped');
  await act('zone:workflow');
  await act('edit:scope:2');
  await p.locator('[data-option="workers.1.name"]').fill('Unsaved test name');
  await act('zone:workers');
  write('"stage2_first"','v2-exit-wait --stop-delay 10');
  await act('control:start:2');
  await p.waitForFunction(()=>/未保存|unsaved/i.test(document.querySelector('#toast')?.textContent));
  await state(2,'stopped');
  assert(!fs.readFileSync(config,'utf8').includes('Unsaved test name'));
  await act('zone:workflow');
  await act('edit:scope:2');
  assert.equal(await p.locator('[data-option="workers.1.name"]').inputValue(),'Unsaved test name');
  await act('edit:undo:workers.1.name');
  await act('edit:scope:0');
  await act('zone:workers');
  await act('control:start:2');
  await state(2,'running');
  assert.match(await inspect(2,'info','next task = ECMSTAGE2'),/priority = 2/);
  await inspect(2,'raw','START: ECMSTAGE2=');
  await stop();
  write('"file_order"','crash');
  await act('control:start:2');
  await state(2,'restarting');
  write('["stage2"]','v2-exit-wait --stop-delay 10');
  await state(2,'running');
  assert.match(await inspect(2,'info','next task = ECMSTAGE2'),/priority = \["stage2"\]/);
  const log=await inspect(2,'raw','START: ECMSTAGE2=');
  assert(log.lastIndexOf('START: ECMSTAGE2=')>log.lastIndexOf('FATAL:'));
  await stop();
  await state(1,'running');
  const active=await inspect(1,'raw','checkpoint stop');
  assert.equal((active.match(/queue_owner: acquired worker=1/g)||[]).length,1,'peer must keep its original process');
  assert.doesNotMatch(await inspect(1,'info','next task = ECMSTAGE1'),/priority = 2/);
  fs.writeFileSync(queue,tasks);
  // Leave the accepted TOML in place for the subsequent in-app save.
}
async function workflowPage(p,url,webview){
  // Use native keyboard activation for the hidden WebView. Waiting for
  // two compositor frames per mouse click can outlast the fixture's 30 s
  // watchdog and unintentionally exercise crash recovery instead of Save.
  const act=async k=>{
    if(['work:new','work:duplicate','work:reload','work:open'].includes(k))await p.locator('[data-menu="file"]').press('Enter');
    const target=button(p,k);
    await target.waitFor();
    await until(()=>target.isEnabled(),'enable '+k);
    await target.press('Enter');
  };
  const contents=()=>fs.readFileSync(file('ecm.toml'),'utf8');
  const available=()=>fetch(url+'api/workers',{signal:AbortSignal.timeout(1000)}).then(r=>r.ok).catch(()=>false);
  const persisted=()=>JSON.parse(fs.readFileSync(file('Profile/station.json'),'utf8'));
  await p.setViewportSize({width:1680,height:1020});
  try{
    assert.equal(await available(),false,'Desktop must run without a listener');
    await p.locator('[data-menu="connect"]').press('Enter');
    assert(await p.locator('#appMenus [data-action="service:show"]').isVisible());
    assert.equal(await p.locator('#appMenus [data-action="browser"]').count(),0);
    await p.keyboard.press('Escape');
    assert.equal(await p.locator('.worker-row').count(),2);
    assert.equal(path.resolve(persisted().last),file('ecm.toml'));
    assert(!contents().includes('naf_memory_mb'));
    assert(contents().includes('stage1_cpu_memory_mib=1024')&&contents().includes('stage1_gpu_memory_mib=8000'));
    assert.equal(persisted().close,'busy');
    await act('zone:tools');
    assert.equal(await button(p,'gen:mode:generate').getAttribute('aria-pressed'),'true');
    await p.locator('#genInput').waitFor();
    await act('gen:mode:inspect');
    await chooseKitFile(p,'.kit-landing','local.txt','[Worker #9]\nNote=local');
    await p.locator('.kt-queue tbody').filter({hasText:'W09'}).waitFor();
    await button(p,'kit:refresh').first().click();
    await p.locator('.kit-source').filter({hasText:'W01 · worktodo.txt'}).waitFor();
    await p.locator('.kt-queue tbody tr').first().waitFor();
    assert.match(await p.locator('.kt-queue tbody').innerText(),/W01/);
    await act('kit:tab:reports');await act('kit:report:result');
    await p.locator('.kt-events tr[data-level=HIT]').filter({hasText:'M29'}).waitFor();
    await act('kit:tab:queue');
    await act('gen:mode:generate');
    await p.locator('#genInput').fill('ECM2=1,2,18049,-1,110e6,0,64');
    await act('gen:preview');
    await p.locator('.gen-panel .tool-output').waitFor();
    assert.match(await p.locator('.gen-panel .tool-output').innerText(),/ECMSTAGE1=/);
    await act('gen:apply');
    await until(()=>fs.readFileSync(file('worktodo.txt'),'utf8').includes('110e6'),'worktodo appended');
    await act('gen:mode:inspect');
    await act('zone:primenet');
    assert.equal(await p.locator('html').getAttribute('data-view'),'primenet');
    assert(await p.locator('#toolNav').isHidden());
    await p.locator('.kt-net tbody tr').first().waitFor();
    assert.equal(await p.locator('.kt-net tbody [title="queued"]').count(),1);
    assert(!await p.locator('#sheet').innerHTML().then(text=>text.includes('private-test-id')));
    await act('pn:setup');
    await p.locator('#pnConfigForm').waitFor();
    assert.equal(await p.locator('#pnConfigForm select').count(),0);
    await act('pnset:choose:transport/https');
    await p.locator('#pnUserId').fill('private-test-id');
    await act('pn:sub:log');
    await p.locator('.pn-log-row[data-level="WARN"]').waitFor();
    assert.equal(await p.locator('.pn-log-row').count(),2);
    assert(!(await p.locator('#sheet').innerHTML()).includes('private-test-id'));
    await act('pn:log:OK');
    assert.equal(await p.locator('.pn-log-row').count(),1);
    await act('pn:sub:settings');
    assert.equal(await p.locator('#pnUserId').inputValue(),'');
    assert.equal(await button(p,'pnset:choose:transport/https').getAttribute('aria-pressed'),'true');
    await act('pnset:reset');
    await p.keyboard.press('Escape');
    await p.locator('.kt-net tbody tr').first().waitFor();
    await shot(p,'prime-local');
    await act('zone:tools');
    await p.locator('.kt-queue').waitFor();
    await act('kit:tab:prob');
    await p.locator('.prob-panel .plot').first().waitFor();
    assert.match(await p.locator('.prob-panel .kpi-row').innerText(),/%/);
    assert(await p.locator('.prob-panel .plot .graph').first().evaluate(el=>el.clientHeight>=185));
    assert(await p.locator('.prob-legend').count()>0);
    await shot(p,'probability-local');
    await act('kit:tab:order');
    await act('order:profile:0');
    await p.locator('#orderFactor').fill('13367');
    await p.locator('#orderSigma').fill('11');
    await act('order:start');
    await until(async()=>await p.locator('.order-math').first().innerText().then(t=>t.includes('=')).catch(()=>false),'group order factorization',20000);
    await shot(p,'group-order-local');
    assert.equal(await button(p,'kit:tab:gpu').count(),0);
    await act('kit:back');await act('zone:devices');await act('kit:gpu');
    assert.equal(await p.locator('html').getAttribute('data-view'),'devices');
    await p.locator('#sheet .empty').waitFor();
    assert.equal(await button(p,'kit:apply').count(),0);
    await act('kit:devices');await act('zone:workers');
    assert.equal(await button(p,'login').count(),0);
    await act('settings');await act('settingsTab:general');
    // Let the native write finish before opening station.json on Windows.
    await act('closeMode:tray');
    await p.locator('[data-action="closeMode:tray"][aria-pressed=true]').waitFor();
    await until(()=>persisted().close==='tray','save close policy');
    await act('closeMode:busy');
    await p.locator('[data-action="closeMode:busy"][aria-pressed=true]').waitFor();
    await until(()=>persisted().close==='busy','restore close policy');
    await p.keyboard.press('Escape');
    await p.locator('#popup').waitFor({state:'hidden'});
    await act('zone:workflow');
    const field=k=>p.locator('[data-option="'+k+'"]');
    await field('gui.priority').waitFor();
    assert.equal(await field('shared.workflow_worker_count').inputValue(),'2');
    await shot(p,'configuration');
    await act('edit:scope:1');
    await p.waitForFunction(()=>document.querySelector('[data-option="workers.1.name"]')?.value==='Test A');
    await field('workers.1.name').fill('独立 Worker 1');
    await act('edit:toggle:workers.1.autostart');
    assert.equal(await field('workers.1.autostart').getAttribute('aria-checked'),'true');
    await act('edit:choice:workers.1.hardware/0');
    await shot(p,'worker-config');
    await act('edit:save');
    await until(()=>contents().includes('独立 Worker 1'),'per-worker save');
    assert.match(contents(),/autostart\s*=\s*true/);
    assert.match(contents(),/hardware\s*=\s*"cpu"/);
    assert.match(contents(),/# Preserve this comment/);
    await button(p,'edit:group:worker').waitFor();
    await field('workers.1.name').waitFor();
    assert.equal(await field('workers.1.name').inputValue(),'独立 Worker 1');
    assert.equal(await field('workers.1.autostart').getAttribute('aria-checked'),'true');
    await act('edit:scope:0');
    await act('edit:group:stage2');
    const multiple=button(p,'edit:multi:stage2.stage2_tune_ignore/4');
    await multiple.waitFor();
    assert.equal(await multiple.getAttribute('aria-pressed'),'false');
    await multiple.click();
    assert.equal(await multiple.getAttribute('aria-pressed'),'true');
    await act('edit:undo:stage2.stage2_tune_ignore');
    await act('edit:group:schedule');
    await field('gui.pause_schedule').fill('#2, Mon, 09:00-09:30');
    await act('edit:save');
    await until(()=>contents().includes('09:00-09:30'),'schedule saved');
    await act('edit:group:web');
    await field('gui.web_port').fill('70000');
    await act('edit:save');
    await p.locator('.editor .work-error').waitFor();
    assert(!contents().includes('70000'));
    await act('edit:undo:gui.web_port');
    assert.equal(await field('gui.web_port').inputValue(),new URL(url).port);
    await act('service:show');
    await act('service:on');
    await until(available,'optional web service');
    await button(p,'service:off').waitFor();
    await shot(p,'service-controls');
    assert.equal((await fetch(url+'api/archive')).status,401);
    assert(!JSON.stringify(await fetch(url+'api/workers').then(r=>r.json())).includes('ecm.toml'));
    await act('service:off');
    await until(async()=>!await available(),'service disabled');
    await p.keyboard.press('Escape');
    await act('zone:archive');
    await p.locator('.record-data').first().waitFor();
    assert.match(await p.locator('.record-data').first().innerText(),/233/);
    await p.locator('[data-menu="file"]').press('Enter');
    assert.equal(await p.locator('#appMenus [data-action*="import"],#appMenus [data-action*="export"]').count(),0);
    assert.match(await p.locator('#appMenus [data-action="work:duplicate"]').innerText(),/TOML/);
    await p.keyboard.press('Escape');
    assert(await button(p,'archive:import').isVisible());
    assert(await button(p,'archive:export').isDisabled());
    await shot(p,'archive-table');
    const saveFile=async(action,name)=>{
      await act(action);
      await p.locator('#nativePath').fill(file(name));
      await p.locator('#fileCommit').click();
    };
    fs.copyFileSync(file('review.jsonl'),file('外部.jsonl'));
    await saveFile('archive:import','外部.jsonl');
    await p.waitForFunction(()=>document.querySelector('#archiveSource')?.textContent.includes('外部.jsonl'));
    await p.locator('#archiveSource').selectOption('1');
    await act('archive:history');
    await p.locator('#resultHistory tbody tr').first().waitFor();
    assert.match(await p.locator('#resultHistory tbody').innerText(),/233/);
    assert.equal(await p.locator('#resultHistory [name=file]').inputValue(),'1');
    assert.match(await p.locator('#resultHistory [name=file]').innerText(),/外部.jsonl/);
    await shot(p,'import-history');
    await p.keyboard.press('Escape');
    await act('archive:all');
    assert(await button(p,'archive:export').isEnabled());
    await p.evaluate(()=>Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{window.copied=text}}}));
    await act('archive:original');
    await p.waitForFunction(()=>!!window.copied);
    assert.equal(await p.evaluate(()=>window.copied),fs.readFileSync(file('外部.jsonl'),'utf8'));
    // Capture the actual export bytes without writing to the OS Downloads folder.
    await p.evaluate(()=>{
      const create=URL.createObjectURL,click=HTMLAnchorElement.prototype.click;
      window.exportsSeen=[];
      URL.createObjectURL=blob=>{window.resultBlob=blob;return create(blob)};
      HTMLAnchorElement.prototype.click=function(){
        if(this.download!=='ecm-results.jsonl')return click.call(this);
        window.resultBlob.text().then(text=>window.exportsSeen.push(text));
      };
      window.restoreDownloads=()=>{URL.createObjectURL=create;HTMLAnchorElement.prototype.click=click};
    });
    await act('archive:export');
    await p.waitForFunction(()=>window.exportsSeen.length===1);
    await act('archive:deselect');
    assert(await button(p,'archive:export').isDisabled());
    await p.locator('.record-data').first().press('Enter');
    await p.locator('.record-actions [data-action^="archive:export:"]').press('Enter');
    await p.waitForFunction(()=>window.exportsSeen.length===2);
    assert(await p.evaluate(()=>window.exportsSeen.every(text=>text===window.copied)));
    await p.evaluate(()=>window.restoreDownloads());
    await p.keyboard.press('Escape');
    await act('archive:source:workflow');
    await p.waitForFunction(()=>document.querySelector('#archiveSource')?.textContent.includes('review.jsonl'));
    await act('archive:source:imports');
    await p.locator('.record-data').first().waitFor();
    await act('archive:clear');await act('archive:clear:yes');
    await p.waitForFunction(()=>document.querySelector('#archiveSource')?.textContent.includes('review.jsonl'));
    assert(fs.existsSync(file('外部.jsonl')));

    await act('archive:view:factors');
    await p.locator('.book-cover').click();
    await p.locator('.book-entry').first().waitFor();
    await act('theme');
    await shot(p,'archive-book');
    await act('zone:workers');
    await act('batch');
    await p.locator('.batch-list input[value="1"]').check();
    await p.locator('#batchStart').click();
    await button(p,'control:stop:1').waitFor();
    await act('inspect:1');
    await act('console:1');
    await p.waitForFunction(()=>document.getElementById('rawOutput')?.textContent.includes('checkpoint stop'));
    await act('logs:hold');
    await p.locator('#outputSearch').fill('checkpoint');
    await act('logs:copy');
    await p.waitForFunction(()=>window.copied?.includes('checkpoint stop'));
    await act('logs:mode:events');
    await act('logs:mode:tasks');
    await act('logs:mode:info');
    await p.waitForFunction(()=>document.getElementById('rawOutput')?.textContent.includes('QUEUE '));
    await shot(p,'worker-inspection');
    await p.keyboard.press('Escape');
    await checkExternalStarts(p,act);
    await act('zone:workflow');
    await button(p,'edit:scope:0').waitFor();
    assert(await button(p,'edit:scope:0').isEnabled());
    await act('edit:group:general');
    assert(await field('shared.workflow_worker_count').isDisabled());
    assert(await field('shared.worktodo').isDisabled());
    assert(await field('gui.pause_schedule').isEnabled());
    assert(await p.locator('.busy-note').isVisible());
    await act('edit:choice:gui.priority/0');
    await act('edit:toggle:stage2.stage2_ntt_counts');
    await act('edit:scope:1');
    await field('workers.1.extra_args').fill('--scenario v2-exit-wait --stop-delay 14000');
    await act('edit:scope:0');
    await act('edit:save');
    await until(()=>/priority\s*=\s*"idle"/.test(contents()),'edit next startup priority during run');
    assert(contents().includes('v2-exit-wait')&&/ntt_length_counts\s*=\s*true/.test(contents()));
    await p.locator('[data-option="gui.priority"]').waitFor();
    assert.equal(await button(p,'edit:choice:gui.priority/0').getAttribute('aria-pressed'),'true');
    assert(await field('shared.workflow_worker_count').isDisabled());
    await act('zone:workers');
    await act('control:stop:1');
    await until(()=>button(p,'control:start:1').isEnabled({timeout:500}).catch(()=>false),'native stop');
    await act('control:start:1');
    await p.locator('[data-worker="1"] .state[data-life="running"]').waitFor();
    await checkExitPanel(p);
    await act('zone:workflow');
    await act('edit:group:general');
    await act('edit:choice:gui.priority/2');
    fs.appendFileSync(file('ecm.toml'),'\n# External change.\n');
    const before=contents();
    await act('edit:save');
    await p.locator('.editor .work-error').waitFor();
    assert.equal(contents(),before,'Conflicting changes must not overwrite the file');
    await act('work:reload');await act('work:reload:yes');
    await p.waitForFunction(()=>!document.querySelector('#popup[open]'));
    // The confirmation closes before the native reload changes the profile.
    // Wait for the new overview so it cannot dismiss the next file dialog.
    await p.locator('html[data-view="overview"] .worker-row').first().waitFor();
    await act('zone:workflow');
    await saveFile('work:new','blank.toml');
    await until(()=>path.resolve(persisted().last)===file('blank.toml'),'new workflow');
    await p.waitForFunction(()=>document.querySelector('[data-option="shared.workflow_worker_count"]')?.value==='1');
    const blank=fs.readFileSync(file('blank.toml'),'utf8');
    await field('shared.workflow_worker_count').fill('3');
    await saveFile('work:duplicate','blank.toml');
    await p.waitForFunction(()=>!!document.querySelector('#fileForm .work-error')?.textContent);
    await p.locator('#nativePath').fill(file('副本.toml'));
    await p.locator('#fileCommit').click();
    await until(()=>path.resolve(persisted().last)===file('副本.toml'),'duplicate workflow');
    assert.equal(fs.readFileSync(file('blank.toml'),'utf8'),blank);
    assert.match(fs.readFileSync(file('副本.toml'),'utf8'),/worker_count\s*=\s*3/);
    assert.equal(contents(),before);
    await act('zone:workers');
    await p.waitForFunction(()=>document.querySelectorAll('.worker-row').length===3);
    assert.deepEqual(persisted().recent.slice(0,3).map(s=>path.basename(s)),['副本.toml','blank.toml','ecm.toml']);
    await p.locator('[data-menu="file"]').press('Enter');
    await p.locator('[data-submenu="recent"]').press('Enter');
    assert(await button(p,'work:recent0').isDisabled());
    await act('work:recent1');
    await until(()=>path.resolve(persisted().last)===file('blank.toml'),'open recent configuration');
    assert.equal(fs.readFileSync(file('blank.toml'),'utf8'),blank);
    await p.waitForFunction(()=>document.querySelectorAll('.worker-row').length===1);
    await checkConfigWindows(webview,p);
    assert.deepEqual(errors,[]);
    console.log('Native workflow, settings, pause rules, web switch, archive, start/stop, log and conflict checks OK');
  }catch(e){
    console.log('State',await p.locator('body').innerText().then(t=>t.slice(-1400)).catch(()=>''),errors);
    await shot(p,'failure').catch(()=>{});
    throw e;
  }
}
// Connect exclusively to the temporary WebView2 profile started here. No flag
// is added to the installed desktop host or to a running browser.
async function openDesktopView(webview,main){
  const old=new Set(webview.contexts().flatMap(c=>c.pages()));
  await main.keyboard.press('Control+Shift+p');
  const child=await until(()=>webview.contexts().flatMap(c=>c.pages()).find(p=>
    !old.has(p)&&p.url().startsWith('https://ecm-elf.invalid/#popout=')),'native pop-out WebView',12000);
  watchPage(child);
  child.setDefaultTimeout(8000);
  await child.locator('#desktop').waitFor();
  return child;
}
async function checkConfigWindows(browser,main){
  const count='[data-option="shared.workflow_worker_count"]';
  await button(main,'zone:workflow').press('Enter');
  await main.locator(count).waitFor();
  const child=await openDesktopView(browser,main);
  await child.locator(count).fill('2');
  await main.locator('[data-menu="file"]').press('Enter');
  await button(main,'work:reload').press('Enter');
  await main.locator('.editor .work-error').waitFor();
  assert.match(await main.locator('.editor .work-error').innerText(),/其他窗口|another window/i);
  assert.equal(await child.locator(count).inputValue(),'2');
  await button(child,'edit:undo:shared.workflow_worker_count').press('Enter');
  await main.locator(count).fill('3');
  await main.keyboard.press('Control+s');
  await child.waitForFunction(sel=>document.querySelector(sel)?.value==='3',count);
  await button(child,'caption:close').evaluate(el=>el.click());
  await until(()=>child.isClosed(),'close configuration pop-out');
}
async function checkDesktopPopout(webview,main){
  const child=await openDesktopView(webview,main);
  assert.equal(await child.locator('html').getAttribute('data-view'),'devices');
  assert.equal(await child.locator('.device-panel').count(),5);
  const act=async(p,key)=>button(p,key).evaluate(el=>el.click());
  await act(child,'bar:top');
  await child.locator('.window-pin[aria-pressed=true]').waitFor();
  await act(child,'bar:top');
  await child.locator('.window-pin[aria-pressed=false]').waitFor();
  await act(child,'device:cpu');
  assert.equal(await child.locator('.device-panel').count(),1);
  assert.equal(await main.locator('.device-panel').count(),5);
  await act(main,'caption:minimize');
  await main.locator('html[data-silent=true]').waitFor({state:'attached'});
  await child.locator('html[data-silent=false]').waitFor({state:'attached'});
  await child.locator('[data-menu="view"]').evaluate(el=>el.click());
  await act(child,'caption:main');
  await main.locator('html[data-silent=false]').waitFor({state:'attached'});
  await act(child,'caption:close');
  await until(()=>child.isClosed(),'close independent window');
  assert.equal(await main.locator('.device-panel').count(),5);
}
async function desktop(port,url){
  // The test window is hidden. Exercise foreground rendering, like the
  // headless Edge instance, even on a host with every logical CPU busy.
  // These flags apply only to this disposable WebView2 user data folder.
  const browserArgs=['--remote-debugging-address=127.0.0.1','--remote-debugging-port=0',
    '--force-device-scale-factor=1','--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows','--disable-background-timer-throttling'];
  let binary=app;
  if(mode==='--languages'){
    // Test a private localization directory. Never write next to the caller's executable.
    binary=file(path.basename(app));
    fs.copyFileSync(app,binary);
    fs.mkdirSync(file('localization/v3'),{recursive:true});
    for(const name of ['english.xml','chineseSimplified.xml']){
      const rel='localization/v3/'+name;
      fs.copyFileSync(path.join(path.dirname(app),rel),file(rel));
    }
    for(const name of fs.readdirSync(path.dirname(app)).filter(s=>s.endsWith('.dll')))
      fs.copyFileSync(path.join(path.dirname(app),name),file(name));
  }
  const host=spawnLocal(binary,mode==='--workflow'?desktopFixture(port):['--preview',port],{
    WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS:browserArgs.join(' ')
  });
  let webview;
  try{
    const endpoint=await until(()=>{
      assert.equal(host.exitCode,null,'Desktop host exited');
      const portFile=file('WebView2/EBWebView/DevToolsActivePort');
      if(!fs.existsSync(portFile))return;
      const [n,suffix]=fs.readFileSync(portFile,'utf8').trim().split(/\r?\n/);
      if(/^\d{1,5}$/.test(n)&&/^\/devtools\/browser\/[a-f\d-]+$/i.test(suffix))return 'ws://127.0.0.1:'+n+suffix;
    },'isolated WebView2 preview',16000);
    webview=await chromium.connectOverCDP(endpoint,{timeout:8000});
    const p=await until(()=>webview.contexts().flatMap(c=>c.pages()).find(v=>v.url()==='https://ecm-elf.invalid/'),'desktop view');
    p.setDefaultTimeout(8500);
    watchPage(p);
    await p.locator('#desktop').waitFor();
    if(mode==='--workflow')return await workflowPage(p,url,webview);
    if(mode==='--languages')return await languagePacks(p,url);
    await p.setViewportSize({width:2560,height:1440});
    assert.equal(await p.locator('.worker-row').count(),16);
    await p.locator('[data-menu="connect"]').click();
    assert.equal(await button(p,'browser').isVisible(),true);
    await p.keyboard.press('Escape');
    assert.equal(await p.evaluate(()=>typeof window.chrome?.webview?.postMessage),'function');
    if(mode==='--desktop-soak'){
      await soak(p,url);
      return;
    }
    await p.locator('html[data-frame]:not([data-frame=loading])').waitFor();
    assert.equal(await p.locator('.caption-actions button').count(),3);
    assert.equal(await p.locator('#command .mode-badge,#command .file-badge').count(),0);
    assert.equal(await p.locator('#command .config-link,#command .page-links').count(),0);
    assert(await p.locator('[data-menu="file"]').isVisible());
    await shot(p,'webview-light');
    assert.equal(await p.locator('html').getAttribute('data-appearance'),'native');
    await click(p,'settings');await click(p,'appearance:prism');await click(p,'material:frost');
    await p.keyboard.press('Escape');await click(p,'theme');
    assert.equal(await p.locator('html').getAttribute('data-material'),'frost');
    assert.equal(await p.locator('html').getAttribute('data-appearance'),'prism');
    await click(p,'inspect:2');
    await click(p,'pin');
    await shot(p,'webview-stellar');
    await click(p,'detail:2');
    assert.equal(await p.locator('#sheet .phase-strip .current:visible').count(),2);
    await shot(p,'webview-details');
    await p.keyboard.press('Escape');
    await click(p,'zone:devices');
    assert.equal(await p.locator('.device-panel').count(),5);
    assert.equal(await p.locator('#tools .page-links b').count(),5);
    await click(p,'settings');await click(p,'settingsTab:layout');await click(p,'workbench:original');await p.keyboard.press('Escape');
    const layouts=await p.evaluate(()=>{
      const counters=[...document.querySelectorAll('#banner .counter')];
      const saved=counters.map(el=>el.querySelector('b').textContent);
      const measure=()=>counters.map(el=>[el.offsetLeft,el.offsetWidth]);
      const results=['1 %','100 %','—'].map(value=>{
        for(const el of counters.slice(0,2))el.querySelector('b').textContent=value;
        return measure();
      });
      counters.forEach((el,i)=>el.querySelector('b').textContent=saved[i]);
      return results;
    });
    assert.equal(layouts[0].length,4);
    assert.deepEqual(layouts[0],layouts[1]);
    assert.deepEqual(layouts[1],layouts[2]);
    await click(p,'settings');await click(p,'settingsTab:layout');await click(p,'workbench:B');await p.keyboard.press('Escape');
    await shot(p,'webview-devices');
    await checkDesktopPopout(webview,p);
    await p.keyboard.press('Escape');
    assert(await p.locator('#inspector').isVisible());
    await click(p,'zone:workers');
    await settingsPanel(p);
    await p.setViewportSize({width:1707,height:960});
    await click(p,'zone:archive');
    await click(p,'archive:view:factors');
    await p.locator('.book-cover').waitFor();
    await shot(p,'webview-atlas-cover');
    await p.locator('.book-cover').click();
    await p.locator('.book-cover').waitFor({state:'hidden'});
    await click(p,'archive:turn:next');
    assert.equal(await p.locator('.atlas-recto h3').innerText(),'M23');
    await p.locator('.atlas-leaf').evaluate(node=>Promise.all(node.getAnimations().map(a=>a.finished)));
    await shot(p,'webview-atlas-open');
    await p.keyboard.press('Escape');
    await p.locator('.atlas-shelf:not(.open)').waitFor();
    assert.deepEqual(errors,[]);
    // WebView2 can report a visible document even while its HWND is iconic.
    // Minimize only this disposable preview, after the last interactive check.
    await p.evaluate(()=>{
      window.chrome.webview.addEventListener('message',({data})=>{
        if(data.windowHidden)document.body.dataset.hostHidden='true';
      });
    });
    await button(p,'caption:minimize').evaluate(el=>el.click());
    await until(()=>p.evaluate(()=>document.body.dataset.hostHidden==='true'&&
      document.documentElement.dataset.silent==='true'),'minimized window stopped foreground work');
    assert.deepEqual(errors,[]);
    console.log('Embedded WebView2 preview, inspector, charts, settings, return and minimize OK');
  }finally{
    if(webview)await webview.close();
    await stop(host);
  }
}
async function languagePacks(desktopPage,url){
  const dir=file('localization/v3'),target=path.join(dir,'test.xml');
  fs.mkdirSync(dir,{recursive:true});
  const pack=value=>`<EcmGui><Native-Langue name="Français" code="fr"><Panel id="ui">
    <Item id="worker.title" name="${value}" /></Panel></Native-Langue></EcmGui>`;
  const select=(p,value)=>p.locator('#languageChoice').selectOption(value);
  const label=(p,text)=>p.waitForFunction(text=>document.querySelector('[data-action="zone:workers"] span')?.textContent.startsWith(text),text);
  const write=value=>fs.writeFileSync(target,pack(value));
  const files=[['zh','chineseSimplified.xml','中文外部'],['en','english.xml','External English']];
  const original=files.map(([,name])=>fs.readFileSync(path.join(dir,name),'utf8'));
  function overwrite(index,value){
    const xml=original[index].replace(/id="worker.title" name="[^"]+"/,'id="worker.title" name="'+value+'"');
    assert.notEqual(xml,original[index]);
    fs.writeFileSync(path.join(dir,files[index][1]),xml);
  }
  await click(desktopPage,'settings');await click(desktopPage,'settingsTab:general');
  for(const [i,[key,,caption]] of files.entries()){
    await select(desktopPage,key);
    overwrite(i,caption);
    await click(desktopPage,'locale:reload');
    await label(desktopPage,caption);
  }
  write('Test partagé');
  await click(desktopPage,'locale:reload');
  await select(desktopPage,'host:test.xml');
  await label(desktopPage,'Test partagé');
  const browser=await chromium.launch({channel:'msedge',headless:true});
  try{
    const p=await openPage(browser,url);
    await label(p,files[0][2]);
    await click(p,'settings');await click(p,'settingsTab:general');
    assert.equal(await p.locator('#languageChoice option').count(),3);
    for(const [i,[key,name,caption]] of files.entries()){
      await select(p,key);
      await label(p,caption);
      overwrite(i,caption+' II');
      await click(p,'locale:reload');
      await label(p,caption+' II');
      fs.writeFileSync(path.join(dir,name),original[i]);
      await click(p,'locale:reload');
      await label(p,key==='zh'?'Worker 管理':'Workers');
    }
    // Partial external packs must consult the current English XML on every reload.
    await select(p,'zh');
    fs.writeFileSync(path.join(dir,files[0][1]),original[0].replace(/id="worker\.title" name="[^"]+"/,'id="worker.title" name=""'));
    overwrite(1,'Fallback from XML');
    await click(p,'locale:reload');
    await label(p,'Fallback from XML');
    fs.writeFileSync(path.join(dir,files[1][1]),'<EcmGui>');
    await click(p,'locale:reload');
    await p.locator('.language-tools small').filter({hasText:'english.xml'}).waitFor();
    await label(p,'Fallback from XML');
    files.forEach(([,name],i)=>fs.writeFileSync(path.join(dir,name),original[i]));
    await click(p,'locale:reload');
    await label(p,'Worker 管理');
    await select(p,'host:test.xml');
    await label(p,'Test partagé');
    write('Révision');
    for(const page of [p,desktopPage]){
      await click(page,'locale:reload');
      await label(page,'Révision');
    }
    await p.reload();
    await label(p,'Révision');
    await click(p,'settings');await click(p,'settingsTab:general');
    fs.writeFileSync(target,'<EcmGui>');
    await click(p,'locale:reload');
    await p.locator('.language-tools small').filter({hasText:'Skipped · test.xml'}).waitFor();
    await label(p,'Révision');
    fs.renameSync(target,file('rejected.xml'));
    await click(p,'locale:reload');
    await label(p,'Workers');
    const upload=xml=>p.locator('#languageFile').setInputFiles({name:'local.xml',mimeType:'application/xml',buffer:Buffer.from(xml)});
    await upload(pack('Local &amp; &lt;b&gt;'));
    await label(p,'Local & <b>');
    assert.equal(await p.locator('[data-action="zone:workers"] span b').count(),0);
    await upload(pack('Nouveau').replace('</Panel>','<Item id="ui.performance.0dbd034f36f4" name="Performances XML"/></Panel>'));
    await p.waitForFunction(()=>document.querySelector('[data-action="zone:devices"] span')?.textContent.startsWith('Performances XML'));
    await label(p,'Nouveau');
    await upload(pack('Invalid').replace('</Panel>','<Item id="worker.title" name="duplicate"/></Panel>'));
    await p.locator('.language-tools small').filter({hasText:'Check XML format'}).waitFor();
    await label(p,'Nouveau');
    await p.reload();
    await label(p,'Nouveau');
    await click(p,'settings');await click(p,'settingsTab:general');
    const download=p.waitForEvent('download');
    await click(p,'locale:export');
    await (await download).saveAs(file('custom.xml'));
    const exported=fs.readFileSync(file('custom.xml'),'utf8');
    assert.match(exported,/id="device\.performance" name="Performances XML"/);
    assert.match(exported,/id="field\.shared\.log_file_max_KB\.log_file_max_kb" name="Log file max kb"/);
    assert.doesNotMatch(exported,/id="[^"]*\.[0-9a-f]{12}"/);
    await click(p,'locale:remove');
    await label(p,'Workers');
    await p.locator('#languageFile').setInputFiles(file('custom.xml'));
    await label(p,'Nouveau');
    await select(p,'zh');
    await label(p,'Worker 管理');
    await p.locator('#languageFile').setInputFiles(path.join(__dirname,'../../../src/gui/v2/localization/english.xml'));
    await label(p,'Workers');
    await p.locator('.language-tools small').filter({hasText:'english.xml'}).waitFor();
    await shot(p,'languages');
    assert.deepEqual(await fetch(url+'languages.json').then(r=>r.json()).then(rows=>rows.map(r=>r.file).sort()),['chineseSimplified.xml','english.xml']);
    assert.deepEqual(errors,[]);
    console.log('Language discovery, reload, fallback, import, persistence and export OK');
  }finally{await browser.close()}
}
async function run(){
  const port=await reserve();
  const url='http://127.0.0.1:'+port+'/';
  if(mode==='--languages'||mode==='--workflow'||mode==='--desktop'||mode==='--desktop-soak')return desktop(port,url);
  const browser=await chromium.launch({channel:'msedge',headless:true});
  let host;
  try{
    if(mode==='--service'){
      await service(browser,port,url);
      await checkWatchInbox(browser);
    }
    else if(mode==='--offline'){
      const assets=path.resolve(argument);
      await preview(browser,pathToFileURL(path.join(assets,'index.html')).href);
      // Route both static files and HTTP samples inside the page. Never start a Worker.
      await transport(browser,url,assets);
    }
    else{
      const local=mode==='--monitor';
      host=spawnLocal(app,[local?'--monitor':'--preview',port]);
      await until(async()=>{
        assert.equal(host.exitCode,null,'Host exited');
        const snap=await fetch(url+'api/workers').then(r=>r.json()).catch(()=>null);
        return snap?.[local?'monitor':'preview']===true;
      },'loopback host');
      if(local)await monitor(browser,url);
      else if(mode==='--soak'){
        const p=await openPage(browser,url,null,{viewport:{width:2560,height:1440}});
        await soak(p,url);
        await p.close();
      }
      else{
        await preview(browser,url);
        await transport(browser,url);
      }
    }
    assert.deepEqual(errors,[]);
  }finally{
    if(errors.length)console.error(errors.slice(0,4));
    await browser.close();
    await stop(host);
  }
}

async function settingsPanel(p){
  const dialog=p.locator('#popup'),bar=dialog.locator('.popup-top'),box=()=>dialog.boundingBox();
  const act=k=>click(p,k);
  const {width,height}=p.viewportSize();
  await act('settings');
  const first=await box();
  assert(Math.abs(first.x+first.width-width+8)<=1,'settings open on right');
  const x=first.x+58,y=first.y+20;
  await p.mouse.move(x,y);await p.mouse.down();
  await p.mouse.move(x-300,y-36,{steps:6});await p.mouse.up();
  const moved=await box();
  assert.equal(moved.x,first.x-300);
  assert.equal(moved.y,first.y-36);
  await act('paper:stellar:gray');
  assert.equal((await box()).x,moved.x,'theme change lost position');
  await act('foldSettings');
  assert((await box()).height<60);
  await act('foldSettings');
  assert.equal((await box()).y,moved.y);
  await p.mouse.move(moved.x+32,moved.y+64);await p.mouse.down();
  await p.mouse.move(15,15);await p.mouse.up();
  assert(await dialog.isVisible(),'release outside dismissed settings');
  const target=button(p,'zone:devices');
  const nav=await target.boundingBox();
  await p.mouse.click(nav.x+20,nav.y+20);
  await dialog.waitFor({state:'hidden'});
  assert(await p.locator('.worker-row').first().isVisible(),'outside click leaked to navigation');
  await act('settings');
  assert.equal((await box()).x,moved.x,'position lost reopening');
  await act('alignSettings:left');assert.equal((await box()).x,8);
  await bar.dblclick({position:{x:60,y:20}});
  const centered=await box();
  assert(Math.abs(centered.x*2+centered.width-width)<=1);
  await act('alignSettings:right');
  await p.setViewportSize({width:360,height:460});
  await p.waitForFunction(()=>{
    const r=document.querySelector('#popup').getBoundingClientRect();
    return r.x>=0&&r.right<=innerWidth&&r.y>=0&&r.bottom<=innerHeight;
  });
  await p.keyboard.press('Escape');
  await p.setViewportSize({width,height});
  await dialog.waitFor({state:'hidden'});
}

// The four headers share the same table and persisted row settings.
async function checkWorkerHeaders(p,setting){
  const act=k=>click(p,k),esc=()=>p.keyboard.press('Escape');
  const rows=()=>p.locator('.worker-row').count();
  const header=()=>p.locator('html').getAttribute('data-header');
  assert.equal(await header(),'B');
  await act('workerMenu:summary');
  await act('stateFilter:active');
  await act('stageFilter:2');
  await esc();
  assert.equal(await rows(),4);
  await act('resetFilter');
  await p.keyboard.press('/');
  await p.locator('#query').fill('52537');
  await esc();
  assert.equal(await rows(),1);
  await act('inspect:1');
  const expanded=await p.locator('.expanded').count();
  for(const type of ['C','A','original','B']){
    await setting('workbench:'+type);
    assert.equal(await header(),type==='original'?null:type);
    assert.equal(await rows(),1);
    assert.equal(await p.locator('.expanded').count(),expanded);
    assert(await p.locator('#inspector').isVisible());
    assert.equal(await p.locator('html').getAttribute('data-worker-style'),'track');
    const keys=await p.locator('.operations:visible').evaluate(el=>{
      if(el.getBoundingClientRect().left-el.parentElement.getBoundingClientRect().left>80)throw Error('Controls not on left');
      return [...el.children].map(b=>b.dataset.action);
    });
    assert.deepEqual(keys,['control:start:all','confirmStop','control:watch:off']);
  }
  await act('dismiss');await act('resetFilter');
  assert.equal(await rows(),16);
  await act('workerMenu:more');await act('fold');
  assert.equal(await p.locator('.expanded').count(),0);
  await act('expand');assert.equal(await p.locator('.expanded').count(),16);
  await act('confirmStop');await esc();
  assert(await button(p,'control:stop:1').isEnabled());
  await setting('workbench:C');
  await p.reload();await p.waitForSelector('.worker-row');
  assert.equal(await header(),'C');
  await setting('resetLayout');
  assert.equal(await header(),'B');
  await setting('workbench:original');
  await p.reload();await p.waitForSelector('.worker-row');
}
async function checkMenuBar(browser,url){
  const p=await openPage(browser,url,null,{viewport:{width:1707,height:960},deviceScaleFactor:1.5});
  const tabs=p.locator('[role=menubar] [data-menu]:visible');
  assert.deepEqual(await tabs.allTextContents(),['文件','视图','运行','连接','设置','语言','帮助']);
  const menu=async key=>{
    if(await p.locator('[data-menu="main"]').isVisible()){
      await p.locator('[data-menu="main"]').click();
      await p.locator('[data-submenu="'+key+'"]').click();
    }else await p.locator('[data-menu="'+key+'"]').click();
  };
  const expand=key=>p.locator('[data-submenu="'+key+'"]').click();
  const choose=action=>p.locator('#appMenus [data-action="'+action+'"]').click();
  const esc=()=>p.keyboard.press('Escape');
  assert.equal(await p.locator('#command [data-action^="zone:"],#command .page-links').count(),0);
  assert.equal(await p.locator('#command').evaluate(el=>el.offsetHeight),34);
  assert(await p.locator('.menu-drag').evaluate(el=>el.offsetWidth>400));
  await p.keyboard.press('Alt+f');
  await p.locator('[data-level="file"]').waitFor();
  assert.equal(await p.locator('#appMenus [data-action*="import"],#appMenus [data-action*="export"]').count(),0);
  await p.keyboard.press('ArrowRight');
  await p.locator('[data-level="view"]').waitFor();
  assert.equal(await p.locator('#appMenus [data-submenu]:not([data-submenu="pop"])').count(),0);
  await p.keyboard.press('ArrowDown');await p.keyboard.press('ArrowRight');
  await p.locator('[data-level="pop"]').waitFor();
  await esc();assert(await p.locator('[data-level="view"]').isVisible());
  await esc();assert(!await p.locator('#appMenus').isVisible());
  await menu('run');await p.locator('[data-menu="settings"]').hover();
  await p.locator('[data-menu="settings"]').click();
  assert(await p.locator('[data-level="settings"]').isVisible());
  assert.equal(await p.locator('#appMenus [data-action^="settingsTab:"],#appMenus [data-action="work:edit"]').count(),0);
  await expand('pins');
  await choose('bar:pin:settings');
  assert(await p.locator('#command .appearance-link').isVisible());
  await p.locator('#command .top-tools').click({button:'right'});
  await choose('bar:pin:settings');
  assert.equal(await p.locator('#command .appearance-link').count(),0);
  await menu('settings');await choose('settings');await click(p,'settingsTab:layout');
  assert.equal(await p.locator('#pref-layout').getAttribute('aria-selected'),'true');await esc();
  await menu('help');
  assert.deepEqual(await p.locator('#appMenus [data-action]').evaluateAll(rows=>rows.map(r=>r.dataset.action)),['help','bar:about']);
  await choose('bar:about');
  const about=p.locator('#popup[data-page="about"]');
  assert.match(await about.innerText(),/v\d+\.\d+\.\d+/);
  const repo='https://github.com/AllogeneSSRD/ECM-ELF';
  const links=await about.locator('a[target="_blank"][rel~="noopener"][rel~="noreferrer"]').evaluateAll(rows=>rows.map(r=>r.href));
  assert.deepEqual(links.sort(),['','/blob/main/LICENSE','/blob/main/docs/usage/GUI_V3.md','/issues','/releases'].map(s=>repo+s).sort());
  await p.evaluate(()=>Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{window.versionCopy=text}}}));
  await click(p,'bar:copy');
  assert.equal(await p.evaluate(()=>window.versionCopy),'ECM-ELF '+await about.locator('.about-version').innerText()+' · GUI v3 · Browser\n'+repo);
  await shot(p,'about');await esc();
  await menu('language');await choose('bar:languages');
  assert(await p.locator('#languageChoice').isVisible());await esc();
  await menu('language');await p.locator('#appMenus button').filter({hasText:'English'}).first().click();
  assert.equal(await tabs.first().textContent(),'File');
  await menu('language');await p.locator('#appMenus button').filter({hasText:'简体中文'}).first().click();
  await menu('view');await choose('bar:status');assert(!await p.locator('#foot').isVisible());
  await menu('view');await choose('bar:status');assert(await p.locator('#foot').isVisible());
  await click(p,'inspect:2');
  const spawn=async dest=>{
    await menu('view');
    if(dest!=='current')await expand('pop');
    if(dest==='devices')await shot(p,'menu-views');
    const pending=p.context().waitForEvent('page',{timeout:6000});
    await choose('bar:pop:'+dest);
    const child=await pending;
    watchPage(child);child.setDefaultTimeout(6000);
    await child.locator('#desktop').waitFor();
    assert.equal(await child.evaluate(()=>!!window.opener),false);
    return child;
  };
  const child=await spawn('current');
  assert.equal(await child.locator('html').getAttribute('data-view'),'detail');
  assert.equal(await child.locator('#workerPick:visible').inputValue(),'2');
  await child.close();
  const meters=await spawn('devices');
  await meters.locator('.device-panel').first().waitFor();
  await click(p,'theme');
  await meters.locator('html[data-theme="stellar"]').waitFor();
  assert(await p.locator('#inspector').isVisible());
  await click(meters,'device:cpu');
  assert.equal(await meters.locator('.device-panel').count(),1);
  await shot(meters,'popout-cpu');
  await meters.close();
  assert.equal(await p.locator('html').getAttribute('data-view'),'overview');
  await p.setViewportSize({width:390,height:720});
  await menu('view');await expand('pop');
  assert(await p.locator('[data-level="pop"]').evaluate(el=>el.getBoundingClientRect().right<=innerWidth&&el.getBoundingClientRect().bottom<=innerHeight));
  await esc();await choose('navToggle');
  assert(!await p.locator('#primary').isVisible());
  await menu('view');await choose('navToggle');
  assert(await p.locator('#primary').isVisible());
  await menu('settings');await choose('settings');await click(p,'settingsTab:layout');
  await click(p,'nav:right');await esc();
  assert.equal(await p.locator('html').getAttribute('data-nav'),'right');
  await menu('help');await choose('help');await esc();
  await menu('help');await choose('bar:about');
  assert(await about.evaluate(el=>el.scrollWidth<=el.clientWidth));
  await shot(p,'about-narrow');await esc();
  await p.close();
}
async function checkNavigationRail(page){
  const rail=page.locator('#primary');
  const order=()=>rail.locator('[data-zone]').evaluateAll(items=>items.map(el=>el.dataset.zone));
  const center=async key=>{
    const r=await rail.locator('[data-zone="'+key+'"]').boundingBox();
    return [r.x+r.width/2,r.y+r.height/2];
  };
  const hold=async key=>{
    await page.mouse.move(...await center(key));
    await page.mouse.down();
    await page.waitForSelector('html[data-nav-drag="'+key+'"]');
  };
  const dock=async side=>{
    await hold('tools');
    await page.mouse.move(side==='left'?10:page.viewportSize().width-10,180,{steps:5});
    await page.mouse.up();
    assert.equal(await page.locator('html').getAttribute('data-nav'),side);
    const r=await rail.boundingBox();
    assert.equal(r.x,side==='left'?0:page.viewportSize().width-r.width);
  };
  const initial=['workers','devices','archive','workflow','tools','primenet'];
  const moved=['workers','archive','workflow','devices','tools','primenet'];
  const reload=async()=>{await page.reload();await page.waitForSelector('.worker-row')};
  await page.waitForSelector('.worker-row');
  const side=await page.locator('html').getAttribute('data-nav');
  const opposite=side==='left'?'right':'left';
  assert.deepEqual(await order(),initial);
  await hold('devices');
  await page.mouse.move(...await center('workflow'));
  await page.keyboard.press('Escape');await page.mouse.up();
  assert.deepEqual(await order(),initial,'Escape must cancel a drag');
  await hold('devices');
  await page.mouse.move(...await center('workflow'),{steps:4});await page.mouse.up();
  assert.deepEqual(await order(),moved);
  await dock(opposite);
  assert.equal(await rail.locator('[aria-current]').getAttribute('data-zone'),'workers','drag activated a page');
  await reload();
  assert.deepEqual(await order(),moved,'navigation order lost on reload');
  assert.equal(await page.locator('html').getAttribute('data-nav'),opposite);
  await dock(side);
  await click(page,'settings');await click(page,'settingsTab:layout');
  await click(page,'navReset');await page.keyboard.press('Escape');
  assert.deepEqual(await order(),initial);
  await reload();
  assert.deepEqual(await order(),initial,'reset not persisted');
  assert.equal(await page.locator('html').getAttribute('data-nav'),side);
}
async function checkWorkbench(browser,url){
  // Opening an old profile must carry the existing header and data font into other pages.
  const p=await openPage(browser,url,p=>p.addInitScript(()=>{
    if(!localStorage.getItem('ecm.v3.settings'))localStorage.setItem('ecm.v3.settings',
      JSON.stringify({workerHeader:'B',infoFont:'consolas',nav:'right'}));
  }),{viewport:{width:1707,height:960},deviceScaleFactor:1.5,reducedMotion:'reduce'});
  const act=k=>click(p,k);
  const setting=async key=>{
    await act('settings');await act('settingsTab:layout');
    await p.locator('#popup [data-action="'+key+'"]').click();
    await p.keyboard.press('Escape');
  };
  const font=selector=>p.locator(selector).first().evaluate(el=>getComputedStyle(el).fontFamily);
  const check=async zone=>{
    await act('zone:'+zone);
    assert.equal(await p.locator('html').getAttribute('data-header'),'B');
    assert.equal(await p.locator('#primary').evaluate(el=>el.offsetWidth),48);
    assert(await p.locator('#sheet').evaluate(el=>el.getBoundingClientRect().top<=84),zone+' top');
    assert(await p.locator('#tools').isVisible());
    const nav=zone==='tools'?'#toolNav':'#tools .page-links';
    assert.equal(await p.locator(nav).isVisible(),true);
    assert.doesNotMatch(await font(nav+' button'),/Consolas/);
  };
  assert.equal(await p.locator('.caption-actions').count(),0);
  assert.equal(await p.locator('#command .file-badge,#command .mode-badge').count(),0);
  await p.locator('[data-menu="file"]').click();await click(p,'work:edit');
  assert.equal(await p.locator('html').getAttribute('data-view'),'workflow');
  await check('devices');
  assert.equal(await p.locator('#command select#pagePicker').count(),0);
  assert(await p.locator('#tools .back-workers + [data-action="kit:gpu"]').isVisible());
  assert.equal(await p.locator('.gpu-readings b').count(),4);
  await act('kit:gpu');
  assert.equal(await p.locator('.frequency-grid .metric-block').count(),4);
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('.device-panel').count(),5);
  for(const seconds of [30,180,60]){
    const command='window:'+seconds;
    await act(command);
    assert.equal(await button(p,command).getAttribute('aria-pressed'),'true');
    assert.match(await p.locator('.device-panel .x-labels').first().innerText(),new RegExp(seconds+'s'));
  }
  await act('refreshPolicy');
  assert.match(await p.locator('.language-tools small').innerText(),/(\d+) \/ \1\s/,'the built-in translation must cover every known ID');
  assert.equal(await button(p,'foreground:1').getAttribute('aria-pressed'),'true');
  assert.equal(await button(p,'background:5').getAttribute('aria-pressed'),'true');
  await act('foreground:2');await act('background:0');
  await p.keyboard.press('Escape');
  await act('refreshPolicy');
  assert.equal(await button(p,'foreground:2').getAttribute('aria-pressed'),'true');
  assert.equal(await button(p,'background:0').getAttribute('aria-pressed'),'true');
  await act('foreground:1');await act('background:5');await p.keyboard.press('Escape');
  assert.match(await font('.metric b'),/Consolas/);
  const meters=p.locator('#tools .page-links b');
  assert.equal(await meters.count(),5);
  assert(await meters.evaluateAll(nodes=>nodes.every(el=>{
    const width=el.offsetWidth,old=el.textContent;
    const ok=['9 %','100 %','—'].every(text=>{el.textContent=text;return el.offsetWidth===width});
    el.textContent=old;return ok;
  })),'device readings changed width');
  await act('device:cpu');assert.equal(await p.locator('.device-panel').count(),1);
  await act('device:all');
  await check('archive');
  assert.match(await font('.record-data'),/Consolas/);
  await p.keyboard.press('/');assert(await p.locator('#archiveQuery').evaluate(el=>el===document.activeElement));
  await p.locator('#archiveQuery').fill('M83');
  await setting('workbench:C');
  assert.equal(await p.locator('#archiveQuery').inputValue(),'M83');
  await setting('workbench:A');
  assert(await p.locator('#views .page-links').isVisible());
  await act('archive:view:factors');await p.locator('.book-cover').waitFor();
  await setting('workbench:B');
  await check('workflow');
  await p.locator('#reference').waitFor();
  const controls=p.locator('#flowControls');
  assert.deepEqual(await controls.locator('.flow-section').evaluateAll(rows=>rows.map(el=>el.dataset.group)),
    ['general','shared','stage1','stage2','schedule','web']);
  assert(await controls.locator('.editor-head').evaluateAll(heads=>heads.every(head=>{
    const glyph=head.querySelector(':scope > .icon'),style=getComputedStyle(head);
    return glyph&&glyph.getBoundingClientRect().left-head.getBoundingClientRect().left>=10&&
      style.backgroundColor!=='rgba(0, 0, 0, 0)'&&style.backgroundColor!==getComputedStyle(head.closest('.controls')).backgroundColor;
  })),'section icons inset from the edge and headings distinct from the form');
  assert.equal(await controls.locator('[data-field="gui.priority"] .field-seg button').count(),5);
  assert.equal(await controls.locator('[data-field="stage1.tpi"] .field-seg button').count(),6);
  assert.equal(await controls.locator('[data-field="stage2.stage2_cpu_backend"] .field-seg button').count(),5);
  assert.equal(await controls.locator('select[data-option="stage1.progress_color"]').count(),1);
  assert(await controls.locator('[role=switch]').count()>25);
  await act('edit:choice:gui.priority/2');
  assert.equal(await button(p,'edit:choice:gui.priority/2').getAttribute('aria-pressed'),'true');
  await act('edit:undo:gui.priority');
  const auto=button(p,'edit:auto:stage1.ntt_warp_tail'),toggle=button(p,'edit:toggle:stage1.ntt_warp_tail');
  assert.equal(await auto.getAttribute('aria-pressed'),'true');
  await toggle.click();assert.equal(await toggle.getAttribute('aria-checked'),'true');
  await toggle.click();assert.equal(await toggle.getAttribute('aria-checked'),'false');
  await auto.click();assert.equal(await auto.getAttribute('aria-pressed'),'true');
  assert.equal(await controls.locator('.modified').count(),0);
  await act('edit:group:stage2');
  assert(await controls.evaluate(el=>Math.abs(el.querySelector('[data-group="stage2"]').offsetTop-el.scrollTop)<2));
  await controls.hover();
  await p.mouse.wheel(0,30000);
  await until(async()=>await button(p,'edit:group:web').getAttribute('aria-pressed')==='true','scroll follows last workflow section');
  await p.locator('#fieldSearch').fill('window_width');
  assert.equal(await controls.locator('.field-row').count(),1);
  await act('edit:group:schedule');
  assert.equal(await p.locator('#fieldSearch').inputValue(),'');
  assert(await controls.locator('textarea[data-option="gui.pause_schedule"]').isVisible());
  for(const width of [1707,1344,1024,900,768,390]){
    await p.setViewportSize({width,height:780});
    assert(await controls.evaluate(el=>el.scrollWidth<=el.clientWidth+1&&
      [...el.querySelectorAll('.field-control,.field-seg,button.field-label,.field-seg button')].every(
        node=>node.scrollWidth<=node.clientWidth+2)),'workflow fields fit at '+width);
    const tabs=p.locator('.page-links [data-action^="edit:group:"]');
    assert.equal(await tabs.count(),6);
    assert(await tabs.evaluateAll(nodes=>nodes.every(el=>{
      const box=el.getBoundingClientRect();
      return box.width>0&&box.left>=0&&box.right<=innerWidth+1;
    })),'workflow buttons at '+width);
  }
  await p.setViewportSize({width:1707,height:960});
  await act('edit:group:general');
  const width=async()=>p.locator('#reference').evaluate(el=>el.offsetWidth);
  const old=await width();
  await p.locator('[data-resize=referenceWidth]').press('ArrowRight');
  assert.equal(await width(),old+12);
  await act('reference');assert(await p.locator('#reference').isHidden());
  await act('reference');assert.equal(await width(),old+12);
  await check('tools');
  assert.deepEqual(await p.locator('#toolNav .tool-entry').evaluateAll(els=>els.map(el=>el.dataset.action)),
    ['queue','prob','order','reports','ui'].map(name=>'kit:tab:'+name));
  assert.equal(await p.locator('#toolNav').getAttribute('data-expanded'),'true');
  await p.locator('.tool-location').click();
  assert.equal(await p.locator('#toolNav').getAttribute('data-expanded'),'false');
  await p.locator('.tool-location').click();
  await p.setViewportSize({width:390,height:844});
  await act('kit:tab:ui');assert(await p.locator('#toolNav').isHidden());
  await p.locator('#kitQuery').waitFor();
  await act('kit:toggle');await act('kit:tab:reports');
  await p.locator('#tools [data-action="kit:paste"]').waitFor();
  assert(await p.locator('#command').evaluate(el=>el.scrollWidth<=el.clientWidth+1));
  await p.close();
}
async function checkPanelFit(p){
  const rail=mode=>p.waitForFunction(v=>document.querySelector('#columns').dataset.rail===v,mode);
  const size=async(width,height,mode)=>{
    await p.setViewportSize({width,height});
    await rail(mode);
    await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  };
  // Check both sides of the iter/s and trend breakpoints with a full or narrow rail.
  for(const [width,height,mode] of [[1920,1080,'wide'],[1707,960,'wide'],[1536,864,'wide'],
    [1401,788,'wide'],[1400,788,'wide'],[1366,768,'wide'],[1351,760,'wide'],[1350,760,'wide'],
    [1280,720,'wide'],[1210,680,'wide'],[1080,608,'mini'],[1024,576,'mini'],[854,480,'hidden'],[720,540,'hidden']]){
    await size(width,height,mode);
    const failures=await p.evaluate(()=>{
      const issues=[];
      for(const el of document.querySelectorAll('#command,#views,.row-header>.sort,.row-header,.worker-row,.worker-row .engine strong,.worker-row .control,.worker-row .task-label b,.worker-row .row-meter,.worker-row .row-meter>span:first-child,.worker-row .row-meter>b,.worker-row .eta,.worker-row .iterations,.worker-row .speed')){
        if(el.offsetWidth&&el.scrollWidth>el.clientWidth+1)issues.push([el.id||el.className||el.parentElement.className,el.clientWidth,el.scrollWidth]);
      }
      const row=document.querySelector('.worker-row'),header=document.querySelector('.row-header');
      if(row.offsetHeight>48)issues.push('main row wrapped');
      if(getComputedStyle(row).gridTemplateColumns!==getComputedStyle(header).gridTemplateColumns)issues.push('header misaligned');
      if(innerWidth===1366&&(!row.querySelector('.iterations').offsetWidth||!row.querySelector('.row-meter>span').offsetWidth))
        issues.push('missing iteration rate or task count');
      return issues;
    });
    assert.deepEqual(failures,[],`Worker fit at ${width} × ${height}`);
  }
  await size(1024,640,'mini');
  await click(p,'rail');await rail('hidden');await click(p,'rail');await rail('mini');
  await click(p,'railSize');await rail('wide');
  await click(p,'railSize');await rail('mini');
  await size(1707,960,'mini');
  await click(p,'settings');await click(p,'settingsTab:layout');await click(p,'rail:auto');
  await p.keyboard.press('Escape');await rail('wide');
}
async function checkAppearance(browser,url){
  const p=await openPage(browser,url,null,{viewport:{width:1707,height:960},deviceScaleFactor:1.5,
    reducedMotion:'no-preference',colorScheme:'light'});
  const act=k=>click(p,k);
  const pref=()=>p.evaluate(()=>JSON.parse(localStorage.getItem('ecm.v3.settings')));
  const attr=key=>p.locator('html').getAttribute('data-'+key);
  const custom=async color=>{
    await p.locator('[data-ink="0"]').fill(color);
    assert.equal(await p.evaluate(()=>document.documentElement.style.getPropertyValue('--signal')),color);
  };
  const close=()=>p.keyboard.press('Escape');
  const state=()=>p.evaluate(()=>({
    focus:document.querySelector('.worker-block.selected')?.dataset.worker,
    ids:[...document.querySelectorAll('.worker-block')].map(el=>el.dataset.worker),
    open:[...document.querySelectorAll('.worker-block:has(.expanded)')].map(el=>el.dataset.worker),
    drawer:!document.querySelector('#inspector').hidden
  }));
  const choose=async(name,mode)=>{
    await act('appearance:'+name);await act('theme:'+mode);
    assert.equal(await attr('appearance'),name);
    assert.equal(await attr('theme'),mode);
  };
  assert.equal(await attr('appearance'),'native');
  assert.equal(await attr('theme'),'day');
  assert.equal(await attr('header'),'B');
  assert.equal(await attr('effects'),'duty');
  assert.equal(await p.locator('#commandArt,.focus-instrument').count(),0);
  await checkPanelFit(p);
  await act('workerMenu:more');
  const motionLabels=await p.locator('#workerMenu [data-action^="motion:"]').allTextContents();
  assert.equal(motionLabels.length,4);
  await close();await p.keyboard.press('Control+,');
  assert.deepEqual(await p.locator('#popup [data-action^="motion:"]').allTextContents(),motionLabels);
  assert.equal(await p.locator('#pref-look').getAttribute('aria-selected'),'true');
  await p.locator('#pref-look').press('ArrowRight');
  assert.equal(await p.locator('#pref-layout').getAttribute('aria-selected'),'true');
  await p.locator('#pref-layout').press('End');
  await act('notify:empty');assert.equal((await pref()).empty,false);
  await p.keyboard.press('Control+,');
  await act('inbox');assert.equal(await button(p,'notify:empty').getAttribute('aria-pressed'),'false');
  await act('notify:empty');await close();
  await act('settings');
  await choose('native','stellar');await custom('#873f67');
  await act('motion:off');await act('theme:system');
  assert.equal(await attr('theme'),'day');assert.equal((await pref()).followSystem,true);
  await p.emulateMedia({colorScheme:'dark'});
  await p.waitForSelector('html[data-theme=stellar]');
  assert.equal(await p.locator('[data-ink="0"]').inputValue(),'#873f67');
  await close();await act('theme');
  assert.equal((await pref()).followSystem,false);
  await p.emulateMedia({colorScheme:'light'});
  await p.emulateMedia({colorScheme:'dark'});
  assert.equal(await attr('theme'),'day');
  await act('settings');
  await choose('prism','stellar');
  assert.equal(await attr('effects'),'immersive');
  assert.equal(await p.locator('.prismArt:visible').count(),1);
  await act('material:frost');await act('ornament:orbit');
  assert.equal(await attr('material'),'frost');
  assert(await p.locator('.prismPlanet').isVisible());
  await act('motion:rich');await custom('#ceb2ee');
  const light=p.locator('#appearanceLight');
  await light.press('Home');
  assert.equal(await light.inputValue(),'0');
  const strength=p.locator('#glowIntensity'),radius=p.locator('#glowRadius');
  assert.equal(await strength.inputValue(),'65');
  assert.equal(await radius.inputValue(),'200');
  await strength.press('Home');
  assert.equal((await pref()).glowIntensity,0);
  await p.locator('#popup').hover();
  await p.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
  assert(await p.locator('#pointerGlow').isHidden());
  await strength.press('End');
  await radius.press('Home');
  assert.equal(await p.locator('output[for=glowRadius]').innerText(),'60 px');
  await radius.press('End');
  assert.equal((await pref()).glowRadius,400);
  assert.equal(await p.locator('output[for=glowIntensity]').innerText(),'100%');
  await light.press('End');await light.press('ArrowLeft');
  assert.equal((await pref()).lighting,99);
  assert.equal(await p.locator('output[for=appearanceLight]').innerText(),'99%');
  assert.equal((await pref()).glowIntensity,100,'Independent material lighting');
  await choose('native','stellar');
  assert.equal(await p.locator('[data-ink="0"]').inputValue(),'#873f67');
  assert.equal(await attr('effects'),'off');
  await act('appearance:prism');
  assert.equal(await attr('effects'),'rich');
  assert.equal(await p.locator('[data-ink="0"]').inputValue(),'#ceb2ee');
  await p.reload();await p.waitForSelector('.prismPlanet:visible');
  assert.equal(await attr('material'),'frost');
  assert.equal((await pref()).lighting,99);
  assert.equal((await pref()).glowIntensity,100);
  assert.equal((await pref()).glowRadius,400);
  await p.locator('.worker-row').first().hover();
  await p.locator('#pointerGlow').waitFor();
  assert.equal((await p.locator('#pointerGlow').boundingBox()).width,800);
  await p.emulateMedia({reducedMotion:'reduce'});
  await p.waitForSelector('html[data-effects=off]');
  assert.equal(await p.locator('.prismArt').evaluate(el=>el.getAnimations({subtree:true}).length),0);
  await p.emulateMedia({reducedMotion:'no-preference'});
  await p.waitForSelector('html[data-effects=rich]');
  await act('settings');await act('ornament:none');
  assert.equal(await p.locator('#commandArt,.focus-instrument').count(),0);
  await act('resetAppearance');
  assert.equal(await attr('effects'),'immersive');
  assert.equal(await attr('material'),'glass');assert.equal(await attr('ornament'),'crystal');
  assert.equal((await pref()).lighting,65);
  assert.equal((await pref()).glowIntensity,65);
  assert.equal((await pref()).glowRadius,200);
  await strength.press('End');await radius.press('Home');await act('resetAppearance');
  assert.equal(await strength.inputValue(),'65');assert.equal(await radius.inputValue(),'200');
  await light.press('Home');await act('resetAppearance');
  assert.equal(await light.inputValue(),'65','direct reset restores the slider thumb');
  assert.equal(await p.locator('output[for=appearanceLight]').innerText(),'65%');
  await custom('#ceb2ee');await act('resetColor');
  assert.notEqual(await p.locator('[data-ink="0"]').inputValue(),'#ceb2ee');
  const glow=p.locator('#pointerGlow');
  const checkGlow=async(target,modal,offset=null)=>{
    const r=await target.boundingBox(),x=Math.round(r.x+r.width/2),y=Math.round(r.y+(offset??r.height/2));
    await p.mouse.move(x,y);
    await p.waitForFunction(({x,y})=>{
      const g=document.querySelector('#pointerGlow'),b=g.getBoundingClientRect();
      return b.width>0&&Math.abs(b.x+b.width/2-x)<1&&Math.abs(b.y+b.height/2-y)<1;
    },{x,y});
    const result=await glow.evaluate(el=>{
      const b=el.getBoundingClientRect(),s=getComputedStyle(el);
      return [b.width===b.height,s.pointerEvents,el.matches(':popover-open'),s.backgroundImage];
    });
    assert.deepEqual(result.slice(0,3),[true,'none',modal]);
    assert.match(result[3],/^radial-gradient\((?:circle )?\d+px,/);
  };
  await checkGlow(p.locator('#popup'),true);
  await close();await glow.waitFor({state:'hidden'});
  const brand=p.locator('#command .brand');
  await checkGlow(brand,false);
  const steady=await glow.boundingBox();
  await p.evaluate(async()=>{
    document.querySelector('#sheet').dispatchEvent(new Event('scroll'));
    await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())));
  });
  assert.deepEqual(await glow.boundingBox(),steady,'Unrelated scrolling must not blink the title glow');
  await checkGlow(p.locator('#command'),false);
  await checkGlow(p.locator('.worker-row').first(),false);
  assert((await glow.boundingBox()).height>(await p.locator('.worker-row').first().boundingBox()).height);
  await p.locator('.focus-instrument').click();
  assert(await p.locator('#inspector').isVisible());await act('dismiss');
  await p.keyboard.press('/');await p.locator('#query').fill('52537');await close();
  const sheet=p.locator('#sheet');
  const emptyY=(await sheet.boundingBox()).height-12;
  assert(await sheet.evaluate((el,y)=>{
    const box=el.getBoundingClientRect(),target=document.elementFromPoint(box.x+box.width/2,box.y+y);
    return el.contains(target)&&!target.closest('.worker-block,.watch-board');
  },emptyY),'Blank area beneath the filtered Worker list');
  await checkGlow(sheet,false,emptyY);
  await act('inspect:1');
  const before=await state();
  assert.equal(before.ids.length,1);assert(before.drawer);
  await act('settings');await choose('native','day');await close();
  assert.deepEqual(await state(),before,'appearance switch must not reset a live view');
  await act('dismiss');await act('resetFilter');
  await p.close();

  const en=await openPage(browser,url,null,{locale:'en-US',deviceScaleFactor:1.25});
  await click(en,'settings');await click(en,'appearance:prism');await click(en,'theme:stellar');
  await click(en,'settingsTab:layout');await click(en,'density:standard');await en.keyboard.press('Escape');
  await checkPanelFit(en);await en.close();

  const old=await openPage(browser,url,p=>p.addInitScript(()=>{
    if(localStorage.getItem('ecm.v3.settings'))return;
    localStorage.setItem('ecm.v3.settings',JSON.stringify({theme:'stellar',stellarPaper:'gray',motion:'duty',workerHeader:'C',reflection:false,lighting:80}));
    localStorage.setItem('ecm.v3.colors',JSON.stringify({stellar:['#fcbcef','#a1c5fe','#ef99aa']}));
  }));
  const oldAttr=key=>old.locator('html').getAttribute('data-'+key);
  assert.equal(await oldAttr('appearance'),'classic');
  assert.equal(await oldAttr('paper'),'gray');
  assert.equal(await oldAttr('header'),'C');
  await click(old,'settings');await click(old,'appearance:prism');
  assert.equal(await old.locator('#glowIntensity').inputValue(),'0','Preserve legacy disabled glow');
  await click(old,'appearance:native');await click(old,'appearance:classic');
  assert.equal(await old.locator('[data-ink="0"]').inputValue(),'#fcbcef');
  assert.equal(await oldAttr('effects'),'duty');
  await old.close();
  console.log('Appearance profiles, live settings, keyboard, motion, palette and legacy migration OK');
}
async function preview(browser,url){
  await checkKitFiles(browser,url);
  await checkMenuBar(browser,url);
  await checkAppearance(browser,url);
  await checkWorkbench(browser,url);
  const railPage=await openPage(browser,url,null,{viewport:{width:1707,height:960}});
  await checkNavigationRail(railPage);await railPage.close();
  const p=await openPage(browser,url,null,{viewport:{width:2560,height:1440}});
  const act=k=>click(p,k);
  const attr=(selector,key)=>p.locator(selector).getAttribute(key);
  const check=async(selector,key,value)=>assert.equal(await attr(selector,key),value,selector+' '+key);
  const esc=()=>p.keyboard.press('Escape');
  const pick=()=>p.locator('#workerPick:visible').inputValue();
  async function setting(k){
    await act('settings');
    if(!/^(paper|motion):/.test(k))await act('settingsTab:layout');
    await p.locator('#popup [data-action="'+k+'"]').click();
    await esc();
    await p.locator('#popup').waitFor({state:'hidden'});
  }
  const resize=async(key,dx,dy)=>{
    const el=p.locator('[data-resize="'+key+'"]:visible');
    const bounds=await el.boundingBox();
    const x=bounds.x+bounds.width/2, y=bounds.y+bounds.height/2;
    const before=Number(await el.getAttribute('aria-valuenow'));
    await p.mouse.move(x,y);
    await p.mouse.down();
    await p.mouse.move(x+dx,y+dy,{steps:4});
    await p.mouse.up();
    const after=Number(await el.getAttribute('aria-valuenow'));
    assert.equal(after,before-dx-dy,'resizer '+key);
  };
  assert.equal(await p.locator('.worker-row').count(),16);
  assert.equal(await p.locator('.sensor').count(),5);
  assert(await button(p,'zone:archive').isEnabled());
  assert(await button(p,'zone:workflow').isEnabled());
  assert.equal(await p.locator('.expanded').count(),3);
  assert(await p.evaluate(()=>document.fonts.check('700 16px Saira')));
  await check('html','data-worker-style','track');
  const workerLife=id=>p.locator('[data-worker="'+id+'"] .worker-row .life');
  for(const [id,code] of [[1,'running'],[7,'error'],[11,'stopped'],[12,'starting'],[13,'paused'],[14,'restarting'],[15,'stopping'],[16,'empty']]){
    assert.equal(await workerLife(id).getAttribute('data-life'),code);
  }
  assert(await button(p,'control:stop:15').isDisabled());
  await checkWorkerHeaders(p,setting);
  await act('fleet:paused');
  assert.equal(await p.locator('.worker-row').count(),1);
  await workerLife(13).click();
  await p.locator('.life-info').waitFor();
  await esc();
  await p.locator('#lifeFilter').selectOption('changing');
  assert.equal(await p.locator('.worker-row').count(),3);
  await act('filter:all');
  await act('locate:1');
  await p.setViewportSize({width:1707,height:960});
  await settingsPanel(p);
  await setting('titleFont:system');
  await setting('infoFont:consolas');
  await check('html','data-title-font','system');
  await check('html','data-info-font','consolas');
  const family=selector=>p.locator(selector).first().evaluate(el=>getComputedStyle(el).fontFamily);
  assert.match(await family('.worker-row .iterations'),/Consolas/);
  assert.doesNotMatch(await family('.sheet-title h1'),/Consolas/);
  assert.equal(await p.evaluate(()=>JSON.parse(localStorage.getItem('ecm.v3.settings')).infoFont),'consolas');
  await setting('infoFont:cascadia');
  assert.match(await family('.expanded .pair b'),/Cascadia Mono/);
  await setting('titleFont:saira');
  await setting('infoFont:system');
  await setting('paper:stellar:gray');
  await check('html','data-paper','gray');
  for(const style of ['classic','badge','console','track']){
    await setting('workerStyle:'+style);
    await check('html','data-worker-style',style);
    const row=p.locator('[data-worker="1"] .worker-row');
    assert.equal((await row.locator('.actions button').count()),style==='classic'?2:1);
    assert.equal((await row.locator('.state').boundingBox()).x<(await row.locator('.engine').boundingBox()).x,style==='console');
    if(style!=='classic')assert.equal(await row.locator('.control').innerText(),'停止');
    await shot(p,'gray-'+style);
  }
  await act('theme');await act('theme');await check('html','data-paper','gray');
  await act('help');
  assert.equal(await p.locator('.guide-body .state.life').count(),9);
  assert.deepEqual(await p.locator('.guide-body h3').allTextContents(),['快捷键','鼠标操作','状态图例','界面标记']);
  assert(await p.locator('.guide-body kbd').count()>=9);
  await shot(p,'worker-guide');await esc();
  await act('settings');await shot(p,'worker-settings');await act('resetColor');await esc();
  await act('theme');
  await p.setViewportSize({width:2560,height:1440});
  await p.evaluate(()=>{window.artNode=document.querySelector('.visual svg')});
  await shot(p,'01-light');
  const artPosition=()=>p.locator('#banner .diagram').evaluate(el=>{const r=el.getBoundingClientRect();return [r.x,r.y,r.width,r.height]});
  const anchor=await artPosition();
  await act('view:tasks');
  await p.locator('.task-board tbody tr').first().waitFor();
  assert.deepEqual(await artPosition(),anchor);
  await act('board:queue');
  await p.locator('#boardScope').selectOption('2');
  assert.equal(await p.locator('.task-board tbody tr').count(),9);
  await p.locator('#boardSearch').fill('44M');
  assert.equal(await p.locator('.task-board tbody tr').count(),9);
  await p.locator('#boardSearch').fill('');
  await act('board:history');await act('board:logs');
  await act('board:active');
  await p.locator('#boardScope').selectOption('0');
  await act('zone:workflow');
  const countField=p.locator('[data-option="shared.workflow_worker_count"]');
  await countField.waitFor();
  assert.deepEqual(await artPosition(),anchor);
  await countField.fill('12');
  await act('edit:modified');
  assert.equal(await p.locator('.field-row').count(),1);
  await act('edit:undo:shared.workflow_worker_count');
  await act('edit:modified');
  assert.equal(await countField.inputValue(),'16');
  await act('zone:workers');await act('view:overview');
  assert.equal(await p.locator('.row-header>*').count(),11);
  for(const n of [1,2,5]){
    const row=p.locator('[data-worker="'+n+'"] .worker-row');
    assert.equal((await row.locator('.row-id').textContent()).trim(),String(n));
    assert(await row.evaluate(el=>el.children[1].matches('.actions')&&
      el.children[1].getBoundingClientRect().right<=el.querySelector('.engine').getBoundingClientRect().left));
    const block=p.locator('[data-worker="'+n+'"] .expanded');
    const lines=await block.evaluate(el=>['.first-line','.runtime-fields','.run-lanes'].map(key=>{
      const r=el.querySelector(key).getBoundingClientRect();
      return {top:r.top,bottom:r.bottom,left:r.left,width:r.width};
    }));
    assert(lines[0].bottom<=lines[1].top+.5&&lines[1].bottom<=lines[2].top+.5,'Separate progress line on worker '+n);
    assert.equal(lines[2].left,lines[0].left);
    assert.equal(lines[2].width,lines[0].width);
  }
  const labels=n=>p.locator('[data-worker="'+n+'"] .expanded .primary-fields .pair>span').allTextContents();
  assert.deepEqual(await labels(1),['','请求','曲线','σ','B1','B2','S2 →']);
  assert.deepEqual(await labels(2),['曲线','param','B1','B2']);
  const runLabels=n=>p.locator('[data-worker="'+n+'"] .expanded .runtime-fields>.pair>span').allTextContents();
  assert.deepEqual(await runLabels(1),['','length','位宽','NAF','内存','显存/曲线']);
  assert.deepEqual(await runLabels(2),['','length','D','P','并行','显存']);
  for(const n of [1,2]){
    const block=p.locator('[data-worker="'+n+'"] .expanded');
    assert.equal(await block.locator('.elapsed').count(),1);
    assert.equal(await block.locator('.first-line:first-child > .elapsed span').innerText(),'总用时');
    await checkFirstClock(block);
    assert.equal(await block.locator('.bound-b2 b').innerText(),'=500*B1=1,300,000,000');
  }
  assert.match(await p.locator('[data-worker="1"] .runtime-fields').innerText(),/CUDA\/NTT[\s\S]*768, 20:3x256:0[\s\S]*18,307 bit/);
  assert.match(await p.locator('[data-worker="2"] .primary-fields').innerText(),/Montgomery[\s\S]*param\s*0/);
  const fft=p.locator('[data-worker="5"] .transform');
  assert.equal(await fft.locator('span').innerText(),'FFT length');
  assert.equal(await fft.locator('b').innerText(),'4K, 64x64:1');
  assert.match(await fft.getAttribute('title'),/AVX-512 FFT length 4K, Pass1=64, Pass2=64, clm=1/);
  assert.equal(await p.locator('[data-worker="5"] .mem span').innerText(),'内存');
  assert.match(await p.locator('[data-worker="2"] .mem').getAttribute('title'),/OpenCL/);
  assert.equal(await p.locator('[data-worker="2"] .transform b').innerText(),'4K');
  assert.equal(await p.locator('[data-worker="5"] .algorithm b').innerText(),'AVX-512/GWPoly');
  await act('expandOne:9');
  assert.equal(await p.locator('[data-worker="9"] .algorithm b').innerText(),'FMA3/GWEDS');
  assert.match(await p.locator('[data-worker="9"] .transform').innerText(),/4K, ZP/);
  assert.equal(await p.locator('[data-worker="9"] .poly-isa b').innerText(),'AVX-512');
  assert(!(await runLabels(9)).includes('P'));
  await act('expandOne:10');
  assert.match(await p.locator('[data-worker="10"] .transform').innerText(),/640, 5x128/);
  await act('fold');
  const pickTask=n=>p.locator('[data-worker="'+n+'"] .task-label').click();
  await pickTask(1);
  await p.locator('#inspector').waitFor();
  await pickTask(2);
  await p.locator('#inspector [data-key="details-2"]').waitFor();
  assert.deepEqual(await p.locator('#inspector .detail-params .primary-fields .pair>span').allTextContents(),['曲线','param','B1','B2']);
  assert.deepEqual((await p.locator('#inspector .detail-params .runtime-fields .pair>span').allTextContents()).slice(0,4),['','length','D','P']);
  await p.locator('#inspector .lane-toggle[aria-expanded=false]').click();
  assert.deepEqual(await p.locator('#inspector .detail-batch .sigma b').allTextContents(),['584496775354915','68517420308816']);
  await p.setViewportSize({width:1536,height:640});
  const scroll=p.locator('#inspector .drawer-scroll');
  await scroll.evaluate(el=>el.scrollTop=el.scrollHeight);
  const events=p.locator('#inspector .detail-journal');
  await events.locator('h3').hover();
  const beforeWheel=await scroll.evaluate(el=>el.scrollTop);
  assert(beforeWheel>0);
  await p.mouse.wheel(0,-165);
  await p.waitForFunction(y=>document.querySelector('#inspector .drawer-scroll').scrollTop<y,beforeWheel);
  await pickTask(2);
  await p.locator('#inspector').waitFor({state:'hidden'});
  await p.setViewportSize({width:2560,height:1440});
  await p.locator('[data-worker="2"] .engine').click();
  await p.locator('[data-worker="2"] .expanded').waitFor();
  assert.match(await p.locator('[data-worker="2"] .expanded').innerText(),/B2[\s\S]*1,300,000,000[\s\S]*σ 584496775354915[\s\S]*σ 68517420308816/);
  await p.locator('[data-worker="2"] .engine').click();
  assert.equal(await p.locator('.expanded').count(),0);
  await act('expand');
  assert.equal(await p.locator('.expanded').count(),16);
  assert((await runLabels(8)).includes('PRAC'));
  assert.match(await p.locator('[data-worker="3"] .runtime-fields').innerText(),/CUDA\/CGBN <5632,16>[\s\S]*5,581 bit/);
  await act('filter:s2');
  assert.equal(await p.locator('.expanded').count(),8);
  await act('fold');
  await act('filter:all');
  assert.equal(await p.locator('.expanded').count(),8);
  await act('fold');
  await p.locator('#query').fill('18446744073709551614');
  await p.waitForTimeout(1170);
  assert(await p.evaluate(()=>window.artNode&&window.artNode===document.querySelector('.visual svg')),'poll replaced animated art');
  assert.equal(await p.locator('.worker-row').count(),2);
  assert(await p.locator('#query').evaluate(el=>el===document.activeElement&&el.selectionStart===el.value.length));
  await p.locator('#query').fill('nothing-here');
  await act('resetFilter');
  await act('sort:id');
  assert.equal(await p.locator('.worker-block').first().getAttribute('data-worker'),'16');
  await act('sort:id');
  await act('expandOne:10');
  assert.equal(await p.locator('[data-worker="10"] .cpu-work').count(),0);
  assert.match(await p.locator('[data-worker="10"] .runtime-fields').innerText(),/AVX-512\/IBDWT[\s\S]*640, 5x128[\s\S]*17,520 bit/);
  assert.equal(await p.locator('[data-worker="10"] .cpu-batch:visible').count(),1);
  const cpuExpanded=p.locator('[data-worker="10"] .expanded');
  await checkLaneToggle(cpuExpanded);
  await cpuExpanded.locator('.lane-toggle').click();
  assert.equal(await p.locator('[data-worker="10"] .cpu-batch:visible').count(),2);
  await checkLaneToggle(cpuExpanded);
  await act('inspect:10');
  const cpuWork=p.locator('#inspector .cpu-work');
  const fields=await cpuWork.locator('.pair b').allInnerTexts();
  assert.equal(fields.length,5);
  assert(Number(fields[1])>Number(fields[0])&&Number(fields[1])<=Number(fields[0])+4);
  assert.equal(fields[2],'4 / 2');
  assert.match(fields[3],/ s$/);
  await p.locator('#inspector .lane-toggle[aria-expanded=true]').click();
  assert.equal(await p.locator('[data-worker="10"] .cpu-batch:visible').count(),1);
  assert.equal(await p.locator('#inspector .cpu-batch:visible').count(),1);
  await p.locator('#inspector .lane-toggle').click();
  assert.equal(await p.locator('#inspector .cpu-batch:visible').count(),2);
  await act('detail:10');
  await p.locator('#sheet .cpu-work').waitFor();
  await p.locator('#sheet .detail-batch .lane-toggle[aria-expanded=true]').click();
  await p.locator('#sheet .detail-batch .lane-toggle[aria-expanded=false]').click();
  await shot(p,'01b-cpu-work');
  await esc();await esc();
  await act('expandOne:10');
  await act('expandOne:2');
  await act('inspect:2');
  await check('#columns','data-rail','mini');
  await check('#columns','data-drawer','side');
  const phases=p.locator('#inspector .phase-list');
  if(await p.locator('#inspector .lane-toggle[aria-expanded=false]').count())
    await p.locator('#inspector .lane-toggle').click();
  assert.equal(await phases.count(),2);
  assert.equal(await p.locator('#inspector .batch .meter line').count(),20);
  await phases.first().locator('summary').click();
  assert.equal(await phases.first().locator('.phase-line').count(),11);
  assert.equal(await phases.first().locator('.phase-line.current').count(),1);
  await p.waitForTimeout(1100);
  assert(await phases.first().evaluate(el=>el.open),'Polling closed the phase list');
  await p.locator('[data-worker="3"] .task-label').click();
  assert.equal(await pick(),'3');
  await p.locator('#workerPick').selectOption('4');
  await act('move:1');
  assert.equal(await pick(),'5');
  await act('theme');
  await check('html','data-theme','stellar');
  await act('pin');
  await check('#columns','data-rail','wide');
  await resize('railWidth',-40,0);
  await resize('detailWidth',-36,0);
  await resize('dockHeight',0,-25);
  await shot(p,'02-stellar-pin');
  await act('detail:5');
  assert.equal(await p.locator('#workerPick').count(),1);
  await check('html','data-view','detail');
  await shot(p,'03-detail');
  const spread=await p.locator('#sheet .bins').evaluate(el=>({
    count:Number(el.getAttribute('aria-label').split(/\s+/).at(-1)),
    total:[...el.children].reduce((sum,b)=>sum+Number(b.dataset.count),0),
    latest:el.querySelectorAll('.latest').length
  }));
  assert(spread.count>=2&&spread.total===spread.count&&spread.latest===1,'incorrect sample distribution');
  await act('journal');
  assert(await p.locator('#sheet').isHidden());
  await esc();
  await check('html','data-view','detail');
  assert.equal(await pick(),'5');
  await esc();
  assert.equal(await pick(),'5');
  await act('zone:devices');
  await check('html','data-view','devices');
  assert.equal(await p.locator('.device-panel').count(),5);
  assert.equal(await p.locator('.cpu .cores button .spark:visible').count(),32);
  assert((await p.locator('.cpu .cores .spark path').first().getAttribute('d')).includes('L'));
  await shot(p,'04-performance');
  const scaleY=()=>p.locator('.device-panel.cpu .y-labels').first().innerText();
  const fixed=await scaleY();
  await act('autoscale');
  assert.notEqual(await scaleY(),fixed,'Automatic sensor scaling had no effect');
  await act('autoscale');
  await act('logical:0,7');
  assert.equal(await p.locator('.cpu .trace').count(),2);
  await shot(p,'05-processor');
  await esc();
  assert.equal(await p.locator('.cpu .trace').count(),1);
  await esc();
  await act('device:gpu0');
  assert.equal(await p.locator('.device-panel').count(),1);
  await shot(p,'06-gpu');
  await act('device:gpu0');
  assert.equal(await p.locator('.device-panel').count(),5);
  await act('device:ram');
  assert.equal(await p.locator('.memory .plot').count(),4);
  await act('device:npu0');
  assert.equal(await p.locator('.npu .plot').count(),3);
  await esc();await esc();
  assert.equal(await pick(),'5');
  await setting('layout:float');
  await check('#columns','data-drawer','float');
  await check('#columns','data-rail','wide');
  await p.locator('[data-worker="4"] .task-label').click();
  assert.equal(await pick(),'4');
  await setting('layout:cover');
  await check('#columns','data-rail','hidden');
  await setting('layout:compact');
  await check('#columns','data-rail','mini');
  await act('dismiss');
  await check('#columns','data-rail','wide');
  await act('view:matrix');
  await act('samples:180');
  await act('autoscale');
  await shot(p,'07-matrix');
  assert.equal(await p.locator('.chart-cell').count(),16);
  assert.equal(await p.locator('.matrix .plot-empty').count(),1);
  const plot=p.locator('.matrix .graph').first();
  await plot.hover();
  await p.locator('#readout').waitFor();
  assert(await p.locator('.matrix .tracking').count()>10);
  await plot.click();
  const locked=await p.locator('#readout').innerText();
  await p.mouse.move(15,40);
  await p.waitForTimeout(2250);
  assert.match(locked,/◆/);
  assert.equal(await p.locator('#readout').innerText(),locked);
  await esc();
  assert(await p.locator('#readout').isHidden());
  await act('view:detail');await esc();
  await check('html','data-view','matrix');
  await act('view:overview');
  await act('logMax');
  await p.locator('#logKind').selectOption('task');
  assert(await p.locator('#sheet').isHidden());
  await p.locator('#logKind').selectOption('all');
  await p.locator('#journal .log-line:not(:disabled)').first().click();
  await p.locator('#inspector').waitFor();
  await esc();
  assert(await p.locator('#sheet').isHidden(),'leaving an event did not restore the maximized journal');
  await esc();
  await p.locator('#logKind').selectOption('all');
  await act('inbox');await act('readAll');await esc();
  await act('settings');await act('settingsTab:general');await act('demoHit');
  await p.locator('.hit-badge').waitFor();
  await shot(p,'07b-hit');
  await act('inbox');
  assert.equal(await p.locator('.mail-item:not(.seen)').count(),1);
  await shot(p,'08-inbox');
  await p.locator('.mail-item').first().click();
  await check('html','data-view','detail');
  await esc();
  await act('pause');
  assert(await button(p,'control:stop:1').isDisabled());
  await act('settings');
  await p.waitForFunction(()=>getComputedStyle(document.getElementById('popup')).opacity==='1');
  await p.locator('input[data-ink="0"]').evaluate(el=>{
    el.value='#0b1724';
    el.dispatchEvent(new Event('input',{bubbles:true}));
  });
  const ink=()=>p.locator('#primary [aria-current="page"]').first().evaluate(el=>getComputedStyle(el).color);
  await until(async()=>await ink()==='rgb(255, 255, 255)','custom dark accent foreground');
  await act('resetColor');
  await until(async()=>await ink()==='rgb(35, 22, 50)','restored stellar foreground');
  await esc();
  await act('pause');
  await act('control:stop:1');
  assert(await button(p,'control:start:1').isEnabled());
  await act('control:start:1');
  await act('confirmStop');await esc();
  assert(await button(p,'control:stop:1').isEnabled());
  await act('confirmStop');await act('stopAll');
  assert(await button(p,'control:start:1').isEnabled());
  await act('control:start:all');
  await setting('nav:right');await check('html','data-nav','right');
  await setting('nav:left');await check('html','data-nav','left');
  await setting('motion:duty');
  assert.equal(await p.locator('.diagram').evaluate(el=>el.getAnimations({subtree:true}).length),0);
  await setting('density:tight');
  await p.locator('#count').selectOption('64');
  await act('fold');
  await shot(p,'09-dense');
  await act('expand');
  assert.equal(await p.locator('.expanded').count(),64);
  await p.locator('#sheet').evaluate(el=>{el.scrollTop=908});
  const top=()=>p.locator('#sheet').evaluate(el=>el.scrollTop);
  const before=await top();
  await p.waitForTimeout(1400);
  assert(Math.abs(await top()-before)<5,'refresh moved the table scroll position');
  await act('view:detail');await esc();
  assert(Math.abs(await top()-before)<5,'detail lost the table position');
  await act('zone:devices');await esc();
  assert(Math.abs(await top()-before)<5,'devices lost the table position');
  await p.reload();
  await p.waitForSelector('.worker-row');
  await check('html','data-nav','left');
  await check('html','data-motion','duty');
  await check('html','data-density','tight');
  await check('html','data-theme','stellar');
  await act('inbox');
  assert.match(await p.locator('.mail-entries').innerText(),/发现因子/);
  await esc();
  await p.locator('#count').selectOption('1');
  await shot(p,'10-one');
  await act('inbox');
  const absent=p.locator('.mail-item').filter({hasNotText:'W01'}).first();
  await absent.click();
  await p.locator('#inboxContent [role=status]').waitFor();
  assert.equal(await p.locator('#inspector').isVisible(),false);
  await esc();
  await p.setViewportSize({width:1707,height:960});
  await act('zone:archive');
  await p.locator('.record-data').first().waitFor();
  for(const width of [390,790,1024,1707]){
    await p.setViewportSize({width,height:960});
    const aligned=await p.locator('.record-data').first().evaluate(row=>{
      const headers=[...document.querySelectorAll('.archive-head button')].slice(1);
      return row.offsetWidth>0&&row.children.length===headers.length&&[...row.children].every((el,i)=>{
        const cell=el.getBoundingClientRect(),head=headers[i].getBoundingClientRect();
        return Math.abs(cell.left-head.left)<1&&Math.abs(cell.right-head.right)<1;
      });
    });
    assert(aligned,'archive headers and keyboard target at '+width);
  }
  await p.locator('.record-data').first().press('Enter');
  await p.locator('#popup .record-info').waitFor();
  await esc();
  await p.locator('#archiveQuery').fill('44M');
  assert.equal(await p.locator('.record-data').count(),28);
  assert.equal(await p.locator('.col-B1').first().innerText(),'44M');
  await act('archive:digits');
  assert.equal(await p.locator('.col-B1').first().innerText(),'44,000,000');
  await act('archive:digits');
  await p.locator('#archiveQuery').fill('');
  const fits=()=>p.locator('#sheet').evaluate(el=>el.scrollWidth<=el.clientWidth+1);
  assert(await fits());
  await shot(p,'archive-ledger');
  await act('archive:history');
  const hist=p.locator('#resultHistory');
  assert.equal(await hist.locator('tbody tr').count(),28);
  await hist.locator('[name=stage]').selectOption('1');
  await hist.locator('[name=factor]').fill('89');
  await hist.locator('[type=submit]').click();
  assert.equal(await hist.locator('tbody tr').count(),1);
  assert.match(await hist.locator('tbody').innerText(),/M11/);
  await hist.locator('[data-action=clear]').click();
  assert.equal(await hist.locator('tbody tr').count(),28);
  await shot(p,'full-history');
  await esc();
  await hist.waitFor({state:'detached'});
  await p.setViewportSize({width:390,height:844});
  assert(await fits());
  await p.setViewportSize({width:1707,height:960});
  await act('archive:view:factors');
  const cover=p.locator('.book-cover');
  const currentLeaf=()=>p.locator('.atlas-recto h3').innerText();
  await p.locator('.atlas-wheel').waitFor({state:'attached'});
  await shot(p,'atlas-cover');
  await cover.click();
  await cover.waitFor({state:'hidden'});
  assert.equal(await currentLeaf(),'M11');
  assert(await button(p,'archive:turn:prev').isDisabled());
  await shot(p,'archive-index');
  await act('archive:turn:next');
  assert.equal(await currentLeaf(),'M23');
  await p.keyboard.press('ArrowLeft');
  assert.equal(await currentLeaf(),'M11');
  await p.locator('#factorQuery').fill('missing');
  await p.keyboard.press('ArrowRight');
  assert(await p.locator('.atlas-blank').isVisible());
  await act('archive:findAll');
  await p.locator('.book-tabs button[title="M83"]').click();
  assert(await button(p,'archive:turn:next').isDisabled());
  await p.setViewportSize({width:390,height:844});
  await p.waitForFunction(()=>{
    const tab=document.querySelector('.book-tabs [aria-pressed=true]'),bar=tab.parentElement;
    const r=tab.getBoundingClientRect(),b=bar.getBoundingClientRect();
    return tab.offsetWidth&&r.left>=b.left-1&&r.right<=b.right+1&&b.bottom<=document.querySelector('.atlas-recto').getBoundingClientRect().top+1;
  });
  assert(await fits());
  await shot(p,'atlas-mobile');
  await p.emulateMedia({reducedMotion:'reduce'});
  await p.setViewportSize({width:1707,height:960});
  await esc();
  await cover.waitFor();
  assert.equal(await p.locator('.atlas-shelf').evaluate(el=>el.getAnimations({subtree:true}).length),0);
  await cover.click();
  assert.equal(await currentLeaf(),'M83');
  await p.emulateMedia({reducedMotion:'no-preference'});
  await p.locator('#factorQuery').fill('M11');
  assert.equal(await p.locator('.book-entry strong').count(),2);
  await p.locator('.book-entry').first().click();
  assert.deepEqual(await p.locator('.exact-factors code').allTextContents(),['23','89']);
  await esc();
  await p.locator('#factorQuery').fill('57912614113275649087721');
  await p.locator('.book-entry').first().click();
  assert.equal(await p.locator('.exact-factors code').innerText(),'57912614113275649087721');
  await shot(p,'archive-detail');
  await esc();
  await act('archive:related');
  assert.deepEqual(await p.locator('.col-target').allTextContents(),['M83']);
  await esc();
  await p.locator('.book-open').waitFor();
  assert.equal(await p.locator('#factorQuery').inputValue(),'57912614113275649087721');
  await p.locator('#factorQuery').fill('');
  await p.locator('.book-tabs button[title="M11"]').click();
  assert.equal(await p.locator('.book-entry strong').count(),2);
  await act('zone:tools');
  assert.equal(await button(p,'gen:mode:generate').getAttribute('aria-pressed'),'true');
  await act('gen:mode:inspect');
  await act('kit:paste');
  await p.locator('#kitPaste').fill('[Worker #1]\nSample=1\nSample=1\nSample=B1=44000000 B2=248334425531\nECM2=1,2,18049,-1,44000000,0,128\n[Worker #2]\nSample=1');
  await act('kit:parse');
  assert.equal(await p.locator('.kt-queue .kt-warn').count(),1);
  assert.match(await p.locator('.kt-queue').innerText(),/B1=44M B2=248,334,425,531/);
  await p.locator('#kitQuery').fill('M18049');
  assert.equal(await p.locator('.kt-queue tbody tr').count(),1);
  assert.match(await p.locator('.kt-queue tbody').innerText(),/M18049.*44M.*128/);
  await p.locator('.kt-queue tbody button').first().click();
  assert.match(await p.locator('.kit-record').innerText(),/ECM2=1,2,18049,-1,44000000,0,128/);
  await act('archive:lookup:M18049');
  assert.equal(await hist.locator('[name=target]').inputValue(),'M18049');
  await esc();
  await hist.waitFor({state:'detached'});
  assert(await p.locator('.kit-record').isVisible());
  await esc();
  await p.locator('#kitQuery').fill('');
  await shot(p,'queue-summary');
  await act('kit:tab:reports');
  await act('kit:paste');
  await p.locator('#kitPaste').fill('Key,Note,ID,B1\nA,"first, second",12345678901234567890,44000000\nB,"two\nlines",12,1000');
  await act('kit:parse');
  await p.locator('.kt-reports tbody tr').first().waitFor();
  assert.equal(await p.locator('.kt-reports tbody tr').count(),2);
  assert.match(await p.locator('.kt-reports tbody').innerText(),/44M/);
  await p.locator('#kitQuery').fill('first');
  assert.equal(await p.locator('.kt-reports tbody tr').count(),1);
  await p.locator('.kt-reports tbody button').first().click();
  assert.match(await p.locator('.kit-record').innerText(),/12345678901234567890/);
  await esc();
  await checkLargeReports(p);
  await act('kit:tab:ui');await act('kit:size:32');await act('kit:icon:monitor');
  assert.equal(await p.locator('.kit-side strong').innerText(),'monitor');
  await shot(p,'toolkit');
  await act('kit:back');
  await p.close();
  await layout(browser,url);
  console.log('Preview, charts, panels, preferences and layout OK');
}
async function chooseKitFile(p,container,name,contents){
  const pending=p.waitForEvent('filechooser');
  await p.locator(container+' [data-action="kit:open"]').click();
  const chooser=await pending;
  assert(await chooser.element().evaluate(el=>el.isConnected&&el===document.getElementById('kitFileInput')));
  await chooser.setFiles({name,buffer:Buffer.from(contents),mimeType:'text/plain'});
}
async function checkConfiguredRefresh(p,path){
  const act=k=>click(p,k),rows=p.locator('.kt-events tbody tr');
  const later='[Worker #2] [2026-11-04 10:41:02] WARNING: sample ';
  const read=async()=>{
    const response=p.waitForResponse(r=>r.url().endsWith('/api/tools/report-file'));
    await act('kit:refreshReport');
    const r=await response;
    return {body:await r.json(),request:r.request().postDataJSON()};
  };
  const offset=fs.statSync(path).size;
  const idle=await read();
  assert.equal(idle.request.offset,offset);
  assert.equal(idle.body.text,'');
  await p.locator('[data-report-filter="4"]').selectOption('WARN');
  await p.locator('#kitQuery').fill('sample');
  const part=Buffer.from(later+'中文\n');
  fs.appendFileSync(path,part.subarray(0,part.length-5));
  const split=await read();
  assert.equal(split.request.offset,offset);
  assert.equal(split.body.text,later);
  fs.appendFileSync(path,part.subarray(part.length-5));
  const finish=await read();
  assert.equal(finish.body.text,'中文\n');
  await rows.nth(1).filter({hasText:'中文'}).waitFor();
  assert.equal(await rows.count(),2);
  assert.match(await rows.nth(1).innerText(),/PRP/);
  fs.appendFileSync(path,(later+'more\n').repeat(57));
  await read();
  await rows.nth(58).waitFor();
  const grid=p.locator('.kit-view .kit-grid');
  const top=await grid.evaluate(el=>el.scrollTop=140);
  fs.appendFileSync(path,later+'preserve\n');
  await act('kit:report:log');
  await rows.last().filter({hasText:'preserve'}).waitFor();
  assert.equal(await grid.evaluate(el=>el.scrollTop),top);
  assert.equal(await p.locator('#kitQuery').inputValue(),'sample');
  assert.equal(await p.locator('[data-report-filter="4"]').inputValue(),'WARN');
  await p.locator('#reportRate').selectOption('1');
  await act('kit:followReport');await act('kit:autoReport');
  fs.appendFileSync(path,later+'newest\n[Worker #1] [2026-11-04 10:41:03] ERROR: sample ignored\n');
  await rows.last().filter({hasText:'newest'}).waitFor();
  assert.equal(await p.locator('#reportJump').inputValue(),'2');
  await act('kit:autoReport');
  await act('kit:prev');
  assert.equal(await button(p,'kit:followReport').getAttribute('aria-pressed'),'false');
  fs.renameSync(path,path+'.previous');
  fs.writeFileSync(path,later+'rotated\n');
  await read();
  await rows.first().filter({hasText:'rotated'}).waitFor();
  assert.equal(await rows.count(),1);
  assert.equal(await p.locator('#kitQuery').inputValue(),'sample');
}
async function checkKitFiles(browser,url){
  const p=await openPage(browser,url,null,{viewport:{width:1707,height:960}});
  const act=k=>click(p,k);
  await act('zone:tools');await act('gen:mode:inspect');
  await chooseKitFile(p,'.kit-landing','queues.txt','[Worker #3]\nNote=alpha');
  await p.locator('.kt-queue tbody').filter({hasText:'W03'}).waitFor();
  await chooseKitFile(p,'#tools','queues.txt','[Worker #3]\nNote=beta');
  await p.locator('.kt-queue tbody').filter({hasText:'beta'}).waitFor();
  await act('kit:tab:reports');
  assert.equal(await p.locator('.report-guide dt').count(),4);
  await shot(p,'report-formats');
  await p.setViewportSize({width:900,height:660});
  await act('kit:toggle');
  await chooseKitFile(p,'.report-guide','events.jsonl','{"a":1,"b":2}\n\n{"a":3,"b":4}');
  const rows=p.locator('.kt-reports tbody tr');
  await rows.nth(1).waitFor();
  assert.deepEqual(await rows.nth(1).locator('td').allInnerTexts(),['3','{"a":3,"b":4}']);
  await act('kit:clear');
  await p.locator('#reportFormat').selectOption('text');
  await chooseKitFile(p,'.report-guide','example.csv','a,b\nc,d');
  await rows.nth(1).waitFor();
  assert.match(await rows.first().innerText(),/a,b/);
  await p.locator('#reportFormat').selectOption('csv');
  await rows.first().filter({hasText:'c'}).waitFor();
  assert.equal(await rows.count(),1);
  await act('kit:clear');
  await p.setViewportSize({width:1707,height:960});
  await chooseKitFile(p,'.report-guide','ecm.log',[
    '[Worker #1] [2026-11-04 10:41:00] START: ECM2=1,2,18049,-1,1000,0,2',
    '[Worker #2] [2026-11-04 10:41:01] START: PRP=1,2,31,-1',
    '[Worker #1] [2026-11-04 10:41:02] WARNING: retry',
    '[Worker #2] [2026-11-04 10:41:03] ERROR: test',
    '[Worker #1] [2026-11-04 10:41:04] WARNING: last warning',
    '[Worker #1] [2026-11-04 10:41:05] DONE: completed',
    'unmatched log line'
  ].join('\n'));
  await rows.nth(6).waitFor();
  const filter=key=>p.locator('[data-report-filter="'+key+'"]');
  await filter(2).selectOption('W01');
  await filter(3).selectOption('ECM S1');
  await filter(4).selectOption('WARN');
  assert.equal(await rows.count(),2);
  await filter('from').fill('2026-11-04T10:41:03');
  await filter('to').fill('2026-11-04T10:41:04');
  assert.equal(await rows.count(),1);
  assert.match(await rows.first().innerText(),/M18049.*last warning/s);
  await act('kit:resetFilters');
  assert.equal(await rows.count(),7);
  assert.equal(await filter('from').inputValue(),'');
  assert.equal(await filter('to').inputValue(),'');
  await shot(p,'events-by-worker');
  const result='{"status":"F","exponent":29,"worktype":"ECM","timestamp":"2026-11-04 10:41:00","stage2-engine":{"worker":2},"factors":[12345678901234567890]}';
  await chooseKitFile(p,'#tools','results.json.txt',result+'\n{bad\n{"worktype":"PRP-3","status":"C","exponent":31}');
  await rows.filter({hasText:'M29'}).waitFor();
  assert.match(await rows.first().innerText(),/W02.*ECM S2.*12345678901234567890/s);
  assert.equal(await rows.nth(2).locator('td').nth(2).innerText(),'—');
  await filter(4).selectOption('RAW');
  assert.match(await rows.first().innerText(),/bad/);
  await act('kit:resetFilters');
  await rows.first().locator('button').first().click();
  assert((await p.locator('.kit-record').innerText()).includes(result));
  await p.keyboard.press('Escape');
  await chooseKitFile(p,'#tools','long.jsonl',result+'\n'+('{"status":"NF","worktype":"ECM","exponent":31}\n').repeat(50001)+result);
  await p.locator('.kt-events tbody tr').first().waitFor();
  await filter(2).selectOption('W02');
  await rows.nth(1).filter({hasText:'M29'}).waitFor();
  assert.equal(await rows.count(),2);
  // Model a user-approved local handle. Each getFile call returns an
  // immutable snapshot, matching the File System Access API.
  await p.evaluate(first=>{
    window.liveResult=first;
    window.showOpenFilePicker=async()=>[{name:'linked.jsonl',getFile:async()=>
      new File([window.liveResult],'linked.jsonl',{lastModified:window.liveResult.length})}];
  },result);
  await act('kit:clear');
  await act('kit:linkReport');
  await rows.first().filter({hasText:'M29'}).waitFor();
  await filter(2).selectOption('W02');
  await act('kit:followReport');
  await p.evaluate(first=>{
    window.liveResult+='\n'+('{"worktype":"ECM","status":"NF","exponent":31}\n').repeat(50001)+
      first.replace('"exponent":29','"exponent":37')+'\n';
  },result);
  await act('kit:refreshReport');
  await rows.nth(1).filter({hasText:'M37'}).waitFor();
  assert.equal(await rows.count(),2);
  await act('kit:reverse');
  await rows.first().filter({hasText:'M37'}).waitFor();
  await act('kit:followReport');
  await p.evaluate(first=>{window.liveResult+=first.replace('"exponent":29','"exponent":41')+'\n'},result);
  await act('kit:refreshReport');
  await rows.first().filter({hasText:'M41'}).waitFor();
  assert.equal(await rows.count(),3);
  await shot(p,'live-report');
  await p.close();
}
async function checkLargeReports(p){
  const act=key=>click(p,key);
  const open=async(name,contents)=>{
    await chooseKitFile(p,'#tools',name,contents);
    await p.locator('.kt-reports tbody tr').first().waitFor();
  };
  const rows=p.locator('.kt-reports tbody tr');
  const line='Worker, log message · 中文 🧩 · 0123456789'.repeat(2)+'\r\n';
  await open('daily.log','marker first\r\n'+line.repeat(60000)+'marker last');
  assert.equal(await rows.count(),60);
  assert.equal(await rows.first().locator('td').count(),2);
  await p.locator('#reportJump').fill('101');
  await p.locator('#reportJump').press('Enter');
  await until(async()=>await rows.first().locator('td').first().innerText()==='6001','jump to report page');
  await act('kit:last');
  await rows.filter({hasText:'marker last'}).waitFor();
  assert.match(await rows.last().innerText(),/60002\s+marker last/);
  await act('kit:reverse');
  await rows.first().filter({hasText:'marker last'}).waitFor();
  await p.locator('#kitQuery').fill('cancel this search');
  await act('kit:cancelReport');
  await rows.first().filter({hasText:'marker last'}).waitFor();
  assert.equal(await p.locator('#kitQuery').inputValue(),'');
  await p.locator('#kitQuery').fill('discarded query');
  await p.locator('#kitQuery').fill('marker');
  await rows.nth(1).filter({hasText:'marker first'}).waitFor();
  assert.equal(await rows.count(),2);
  const dl=p.waitForEvent('download');
  await act('kit:export');
  const saved=fs.readFileSync(await (await dl).path(),'utf8');
  assert.match(saved,/60002\tmarker last\n1\tmarker first$/);
  await open('daily.csv','\uFEFFid,note,B1\n'+'1,"a, ""b""\n下一行",44000000\r\n'.repeat(55000)+'2,tail,1000');
  assert.match(await rows.first().innerText(),/44M/);
  await act('kit:last');
  await rows.last().filter({hasText:'tail'}).waitFor();
  assert.equal(await rows.last().locator('td').count(),3);
  await open('ambiguous.txt','time,message\n1,alpha\n2,beta');
  await p.locator('#reportFormat').selectOption('text');
  await rows.first().filter({hasText:'time,message'}).waitFor();
  assert.equal(await rows.count(),3);
  await p.locator('#reportFormat').selectOption('csv');
  await rows.first().filter({hasText:'alpha'}).waitFor();
  assert.equal(await rows.count(),2);
  await act('kit:clear');
}
async function layout(browser,url){
  const widths=[[2560,1440],[2048,1152],[1920,1080],[1707,960],[1536,864],[1440,900],[1366,768],[1280,720],
    [1152,720],[1024,768],[1024,576],[960,680],[900,670],[854,480],[768,420],[768,1024],[600,930],[540,820],[412,915],[390,844],[360,780]];
  const faults=[];
  for(const locale of ['zh-CN','en-US']){
    const p=await openPage(browser,url,null,{locale,deviceScaleFactor:locale==='zh-CN'?1.25:1.5,reducedMotion:'reduce'});
    const act=k=>click(p,k);
    await act('settings');await act('appearance:classic');await act('settingsTab:layout');await act('workbench:original');await p.keyboard.press('Escape');
    const inspect=async(label)=>{
      const failed=await p.evaluate(label=>{
        const issues=[];
        const root=document.documentElement;
        const check=(selector,axis=false)=>{
          for(const el of document.querySelectorAll(selector)){
            if(!el.offsetWidth||!el.offsetHeight)continue;
            if(el.scrollWidth-el.clientWidth>2||axis&&el.scrollHeight-el.clientHeight>2)
              issues.push([label,innerWidth,el.id||el.className,el.clientWidth,el.scrollWidth,el.clientHeight,el.scrollHeight]);
          }
        };
        check('html,body,#desktop,#command,#primary,#workspace,#columns,#views,#tools,#sheet,#inspector,#journal,#rail,#foot,.device-panel,.drawer-head,.worker-row,.detail-body');
        if(label==='devices'){
          check('.cores button,.metric-block,.metrics');
          if(innerWidth>=1280)check('#sheet',true);
        }
        const left=document.querySelector('#inspector').getBoundingClientRect().left;
        if(label==='drawer'&&innerWidth>=1280&&left-document.querySelector('#sheet').getBoundingClientRect().left<210)
          issues.push([label,innerWidth,'no room to switch rows']);
        const art=document.querySelector('.visual svg');
        if(innerWidth>=768&&(!art||art.getBoundingClientRect().width<100||art.getAnimations({subtree:true}).length))
          issues.push([label,innerWidth,'diagram or reduced motion']);
        if(art){
          const box=art.getBoundingClientRect();
          const center=art.querySelector('.target-rotor,circle[fill="url(#planet-shade)"]')?.getBoundingClientRect();
          if(!center||center.width<20||center.top<box.top-1||center.left<box.left-1||
             center.right>box.right+1||center.bottom>box.bottom+1)issues.push([label,innerWidth,'cropped center motif']);
        }
        const row=document.querySelector('.worker-row');
        if(row&&row.clientWidth>=950){
          const device=row.querySelector('.engine strong');
          if(row.querySelector('.actions').clientWidth>80||device.scrollWidth>device.clientWidth+1)
            issues.push([label,innerWidth,'oversized actions or truncated device',row.clientWidth,device.scrollWidth,device.clientWidth]);
        }
        const ids=Array.from(document.querySelectorAll('[id]')).map(node=>node.id);
        if(new Set(ids).size!==ids.length)issues.push([label,innerWidth,'duplicate IDs']);
        return issues;
      },label);
      for(const item of failed)faults.push([locale,...item]);
    };
    for(const [width,height] of widths){
      await p.setViewportSize({width,height});
      await p.waitForTimeout(90);
      await inspect('table');
      if(width===1707&&locale==='zh-CN'){
        for(const id of [5,9]){
          if(!await p.locator('[data-worker="'+id+'"] .expanded').count())await act('expandOne:'+id);
        }
        const cpu=p.locator('[data-worker="5"] .expanded');
        assert.equal(await cpu.locator('.algorithm b').innerText(),'AVX-512/GWPoly');
        assert(await cpu.locator('.batch').first().evaluate(row=>{
          const rect=k=>row.querySelector(k).getBoundingClientRect();
          return rect('.meter').width>=90&&rect('.meter').right<=rect('strong').left&&
            Math.abs(rect('.meter').top+rect('.meter').height/2-rect('strong').top-rect('strong').height/2)<2;
        }),'Aligned Stage 2 phase progress and percentage');
        await cpu.evaluate(el=>el.closest('.worker-block').previousElementSibling.scrollIntoView({block:'start'}));
        await shot(p,'workers-150-light');
      }
      await act('theme');await inspect('stellar');
      if(width===1707&&locale==='zh-CN')await shot(p,'workers-150-stellar');
      if(width===1024&&height===576){
        const banner=p.locator('#banner');
        assert((await banner.boundingBox()).height<=48,'Compact immersive header');
        const row=p.locator('[data-worker="1"] .worker-row');
        assert((await row.boundingBox()).height<=60,'Two-line row beside the sensor panel');
        for(const field of ['.engine','.state','.row-meter','.task-label','.speed','.eta','.actions'])
          assert(await row.locator(field).isVisible(),'Missing compact field '+field);
        await act('settings');await act('motion:duty');await act('closePopup');
        assert.equal(await banner.isVisible(),false);
        await act('settings');await act('motion:immersive');await act('closePopup');
        assert.equal(await banner.isVisible(),true);
      }
      if(width===390&&locale==='zh-CN')await shot(p,'11-mobile');
      await act('inspect:1');await inspect('drawer');
      await act('detail:1');await inspect('detail');
      await act('view:matrix');await inspect('matrix');
      await act('zone:devices');await inspect('devices');
      await act('zone:workers');await act('view:overview');await act('theme');
    }
    await p.close();
  }
  fs.writeFileSync(file('layout.json'),JSON.stringify(faults,null,2));
  if(faults.length)throw Error(faults.length+' layout issues '+JSON.stringify(faults.slice(0,6)));
}
async function checkLaneToggle(block){
  const toggle=block.locator('.lane-toggle');
  assert.equal(await toggle.count(),1);
  const label=block.locator('.run-lanes .batch>b:first-child,.run-lanes .channel-id').first();
  const arrow=await toggle.boundingBox(),key=await label.boundingBox();
  assert(arrow.x+arrow.width<=key.x+1&&Math.abs(arrow.y+arrow.height/2-key.y-key.height/2)<2,
    'Toggle must sit left of the first batch, curve or channel label');
  const bounds=await block.boundingBox();
  assert(arrow.x>=bounds.x&&arrow.x+arrow.width<=bounds.x+bounds.width,
    'The entire toggle must be inside the Worker, including on narrow screens');
}
async function checkMobileLanes(block,rows,count){
  const toggle=block.locator('.lane-toggle');
  const initial=await toggle.getAttribute('aria-expanded');
  for(const state of [initial==='true'?'false':'true',initial]){
    await checkLaneToggle(block);
    await toggle.scrollIntoViewIfNeeded();
    assert(await toggle.evaluate(el=>{
      const r=el.getBoundingClientRect();
      return r.width>=32&&r.height>=32&&r.left>=0&&r.right<=innerWidth&&
        el.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2));
    }),'Mobile toggle must have a visible, reachable touch target');
    await toggle.click();
    assert.equal(await toggle.getAttribute('aria-expanded'),state);
    assert.equal(await rows.count(),state==='true'?count:1);
  }
}
async function checkFirstClock(block){
  const clock=block.locator('.first-line:first-child > .elapsed');
  assert.equal(await clock.count(),1);
  assert(await clock.evaluate(el=>{
    const box=el.getBoundingClientRect(),row=el.parentElement.getBoundingClientRect();
    const label=el.parentElement.querySelector('.line-key').getBoundingClientRect();
    return Math.abs(box.right-row.right)<2&&Math.abs(box.top-label.top)<2&&label.right<=box.left;
  }),'Elapsed time must align with the top right of the first expanded row');
}
function laneFixture(){
  const worker=(id,device,details)=>({id,name:device,device,state:'运行中',state_code:'running',stage:'stage1',
    state_mark:'active',task:details.type,lanes:[],progress:'',fraction:null,history:[1,2,1.5,2],rate_unit:'iter/s',
    done:0,hits:0,can_stop:true,batches:[],details,rate:id===1?'22370':'6478'});
  const pm1={type:'P-1',threads:12,elapsed_s:39,ntt_length:'393216',working_set_bytes:'199753728',
    iterations:[[19416421,2097152,7471,.727,105],[19416469,983040,7452,.341,255],[19416473,851968,7447,.295,273]]
      .map(([exp,done,iter_s,fraction,eta_s],i)=>({lane:i+1,number:'M'+exp,type:'P-1',target_b1:'2000000',total:'2885581',done:String(done),iter_s,fraction,eta_s}))};
  const prp={type:'PRP-CF DC',threads:12,elapsed_s:35,working_set_bytes:'174797619',
    iterations:[{lane:1,type:'PRP-CF DC',number:'M19550581',done:'19130155',total:'19550581',iter_s:3239,fraction:.978,eta_s:129},
      {lane:3,type:'PRP-CF DC',number:'M19550623',done:'19167777',total:'19550623',iter_s:3239,fraction:.98,eta_s:117}]};
  return [worker(1,'GPU 0 / 4070 Ti',pm1),worker(2,'GPU 1 / 4060 Laptop',prp)];
}
async function checkToolRefresh(p,reads,pnPosts){
  const act=k=>click(p,k);
  await act('zone:tools');await p.locator('#genInput').waitFor();
  await act('zone:primenet');await p.locator('.pn-subtabs').waitFor();
  assert.equal(await p.locator('html').getAttribute('data-view'),'primenet');
  assert(await p.locator('#toolNav').isHidden());
  await act('pn:sub:preview');
  assert.equal(await button(p,'pn:sub:preview').getAttribute('aria-pressed'),'true');
  await act('pn:sub:overview');
  assert.equal(await button(p,'kit:auto').getAttribute('aria-checked'),'false');
  assert.equal(await p.locator('.pn-subtabs .view-tab').count(),6);
  assert.equal(await p.locator('[data-action="pn:reconcile"]').count(),0);
  assert.equal(await p.locator('.kt-net tbody tr').count(),3);
  await act('pn:alerts');
  assert.equal(await p.locator('.kt-net tbody tr').count(),1);
  await act('pn:alerts');
  await p.locator('#pnQuery').fill('18049');
  assert.equal(await p.locator('.kt-net tbody tr').count(),1);
  await p.locator('#pnQuery').fill('');
  await shot(p,'prime-overview');
  await act('pn:sub:comm');
  assert(await p.locator('#pnCommForm button[type=submit]').isDisabled());
  await act('pn:choose:reconcile');
  await shot(p,'prime-communicate');
  await p.locator('#pnCommForm button[type=submit]').click();
  await until(async()=>reads.length===2&&await button(p,'pn:choose:reconcile').isEnabled(),'finish local command while periodic reads are off');
  assert.equal(pnPosts.length,1);
  assert.equal(pnPosts[0].actions,'reconcile');
  assert(!('manual' in pnPosts[0]),'One-shot actions must leave the saved policy untouched');
  await wait(650);assert.equal(reads.length,2);
  await act('kit:auto');
  await until(()=>reads.length>=4,'PrimeNet periodic local state refresh',7500);
  assert(reads[3]-reads[2]>=4850,'PrimeNet refreshed early');
  await act('kit:auto');
  assert.equal(await button(p,'kit:auto').getAttribute('aria-checked'),'false');
  await act('pn:policy');
  await p.locator('#pnConfigForm').waitFor();
  const toggle=button(p,'pnset:toggle:auto_fetch');
  await act('pnset:group:jobs');
  const initial=await toggle.getAttribute('aria-checked');
  await toggle.click();
  assert.notEqual(await toggle.getAttribute('aria-checked'),initial);
  await shot(p,'prime-settings');
  await act('pn:sub:outbox');
  await act('pn:delivery:history');
  await p.locator('#pnHistFrom').waitFor();
  await act('pn:sub:log');
  await p.locator('.pn-log-row[data-level="WARN"]').waitFor();
  await shot(p,'prime-log');
  await p.locator('#pnLogFile').setInputFiles({name:'prime.log',mimeType:'text/plain',
    buffer:Buffer.from('[Mon Dec 28 01:23:45 2026 - ver 31.6]\nPrimeNet error 40: private-test-id\n')});
  await p.locator('.pn-log-row[data-level="ERROR"]').waitFor();
  assert(!(await p.locator('#sheet').innerHTML()).includes('private-test-id'));
  await act('pn:sub:settings');
  assert.notEqual(await toggle.getAttribute('aria-checked'),initial);
  await act('pnset:undo:auto_fetch');
  assert.equal(await toggle.getAttribute('aria-checked'),initial);
  const saved=p.viewportSize();
  for(const width of [320,540,1024,1707]){
    await p.setViewportSize({width,height:900});
    for(const tab of ['overview','outbox','comm','preview','settings','log']){
      await act('pn:sub:'+tab);
      assert(await p.locator('#sheet').evaluate(el=>el.scrollWidth<=el.clientWidth+1),'PrimeNet overflow '+tab+' at '+width);
      if(width===540&&tab==='overview')await shot(p,'prime-narrow');
    }
  }
  await p.setViewportSize(saved);
  await act('zone:tools');await p.locator('#genInput').waitFor();
  await act('kit:tab:prob');await p.locator('.prob-panel .plot').first().waitFor();
  assert(await p.locator('.prob-panel .plot .graph').first().evaluate(el=>el.clientHeight>=185));
  const slider=p.locator('#probChartHeight');
  assert.equal(await slider.inputValue(),'200');
  const anchors=()=>p.evaluate(()=>['#probChartHeight','.prob-panel .tool-col:first-child .tool-card:nth-child(2)',
    '.prob-panel .tool-col:last-child .tool-card'].map(selector=>{
    const {x,y,width}=document.querySelector(selector).getBoundingClientRect();
    return [x,y,width].map(Math.round);
  }));
  const ecmLayout=await anchors();
  for(const [key,height] of [['Home',140],['End',360],['ArrowLeft',350]]){
    await slider.press(key);
    assert.equal(await slider.inputValue(),String(height));
    assert.equal(await p.locator('.prob-height output').innerText(),height+' px');
    assert.equal(await p.evaluate(()=>localStorage.getItem('ecm.prob.chartH')),String(height));
    assert.equal(await p.locator('.prob-panel .graph').first().evaluate(el=>el.getBoundingClientRect().height),height);
  }
  await act('prob:engine:1');
  await p.locator('[data-chart="prob-pm1-size"]').waitFor();
  assert.deepEqual(await anchors(),ecmLayout);
  assert.equal(await slider.inputValue(),'350');
  await slider.press('ArrowRight');
  await act('prob:engine:0');
  assert.equal(await slider.inputValue(),'360');
  assert.equal(await p.locator('.prob-panel .graph').first().evaluate(el=>el.getBoundingClientRect().height),360);
  assert.equal(await button(p,'kit:tab:gpu').count(),0);
  await act('zone:devices');
  await act('kit:gpu:1');await p.locator('#kitClockAuto').waitFor();
  assert.match(await p.locator('.kit-main h2').innerText(),/Test GPU/);
  assert.match(await p.locator('.clock-deviation').innerText(),/\+120 MHz · 3\.5 \/ 5 s/);
  assert.equal(await p.locator('.clock-deviation progress').getAttribute('value'),'3500');
  assert.match(await p.locator('.clock-last').innerText(),/手动应用[\s\S]*\d\d:\d\d:\d\d/);
  const low=p.locator('input[type=number][data-bound=low]');
  await low.fill('1300');await low.press('Tab');
  await act('zone:tools');await p.keyboard.press('Escape');
  await p.locator('#kitClockAuto').waitFor();
  assert.equal(await low.inputValue(),'1300');
  await p.keyboard.press('Escape');
  assert.equal(await p.locator('.device-panel.gpu').count(),1);
  await act('zone:workers');
}
async function transport(browser,url,assets=null){
  let auth=false,failed=false,holdSensors=false,revision=0,epoch='probe',stuck=false;
  let slow=false,bad=false,mockHits=0,restarts=0,commands=0,watch=false,changed=false,gets=0,missingPower=false,missingGPU=false,sensorGets=0;
  let estimate=.002,missingClock=false;
  const pending=()=>new Promise(resolve=>{release=resolve});
  let release;
  let notifications,diagnostics;
  const reason='INPUT[config]\nfile=example.toml:31\nkey=stage1_cpu_memory_mib\nvalue=-1\nexpected <integer>';
  const source=[
    {id:1,name:'<i>Device 1</i>',device:'GPU <img src=x>',state:'运行',state_code:'running',stage:'stage1',state_mark:'active',
      task:'<img src=x>',lanes:['<script>bad()</script>'],progress:'40%',fraction:.4,history:[1,null,2,1.5],rate:'612',rate_unit:'iter/s',
      eta:'00:10:30',done:23,hits:0,can_start:false,can_stop:true,batches:[{label:'<img src=x>',fraction:.4}],
      details:{sigma:'18446744073709551614',number:'M123',type:'ECM',curve:'mont',param:'0',B1:'100',B2:'500',fft_length:'1024'}},
    {id:2,device:'CPU',stage:'stage2',progress_known:false,fraction:0,state:'启动',state_code:'starting',state_mark:'pending',
      task:'& <svg onload="bad()">',can_stop:true,done:0,hits:0,history:[],details:{}}
  ];
  const token='fake-token-123';
  const calls=[],reads=[],pnPosts=[];
  const p=await openPage(browser,url,async p=>{
    if(assets)await p.route('**/*',route=>{
      const target=new URL(route.request().url());
      const name=target.pathname==='/'?'index.html':target.pathname.slice(1);
      if(target.origin===new URL(url).origin&&name==='languages.json'){
        const entries=['english.xml','chineseSimplified.xml'].map(file=>({file,
          xml:fs.readFileSync(path.join(assets,'localization/v3',file),'utf8')}));
        return route.fulfill({json:entries});
      }
      if(target.origin!==new URL(url).origin||!['index.html','gui.js','gui.css','saira.ttf'].includes(name))return route.abort();
      return route.fulfill({path:path.join(assets,name)});
    });
    await p.route('**/api/**',async route=>{
      const req=route.request(),headers=req.headers(),method=req.method();
      const path=new URL(req.url()).pathname.replace('/api/','');
      const reply=(status,obj={})=>route.fulfill({status,contentType:'application/json',body:JSON.stringify(obj)});
      if(method==='GET'&&path==='workers'){
        gets++;
        if(failed)return reply(503);
        if(bad)return reply(200,{workers:[source[0],source[0]]});
        if(!stuck)revision++;
        const workers=source.map(w=>({...w}));
        workers[0].hits=mockHits;
        if(changed)Object.assign(workers[1],{state_code:'empty',state_mark:'idle',can_stop:false,can_start:true});
        if(restarts)Object.assign(workers[0],{state_code:'error',state_mark:'error',breaker:true,restarts});
        return reply(200,{schema:3,workers,epoch,revision,sample_ms:Date.now(),alerts:notifications,local:diagnostics,control:true,task_watch:watch,tools_api:true,workflow:true,
          events:[{worker:1,time:'15:21:09',number:'<img src=x>',completed:0}]});
      }
      if(method==='GET'&&path==='performance'){
        sensorGets++;
        if(holdSensors){slow=true;await wait(3600)}
        return reply(200,{sample_ms:Date.now(),devices:[
          {kind:'cpu',id:'cpu',name:'CPU',load:70,logical_load:{'0,0':50,'<img src=x>':70}},
          ...missingGPU?[]:[{kind:'gpu',id:'gpu1',index:'<img src=x>',name:'<img src=x>',load:55,used_mib:600,total_mib:800,
            power_w:missingPower?undefined:43,limit_w:100,clock_mhz:missingClock?undefined:2610}],
          {kind:'npu',id:'npu0',name:'NPU',load:0,power_w:estimate},
          {kind:'memory',id:'ram',load:32,total_mib:63000},{kind:'gpu',id:'"><img src=x>',index:1}
        ]});
      }
      if(method==='GET'&&path==='session')return reply(auth?200:401);
      // Fixtures only. No remote PrimeNet contact, GPU changes or task writes.
      if(auth&&path.startsWith('tools/')){
        if(method==='GET'&&path==='tools/generator/info')return reply(200,{workers:[{id:1,name:'Test GPU',accepts_stage1:true}]});
        const local={enabled:true,runner_state:'running',transport:'SIMULATION',status_exists:true,
          settings:{user:'Example',computer:'Workstation',options:{auto_fetch:'true'},proofs:true,upload:true},status:{
            registered:'1',last_sync_utc:'2026-12-28T01:23:45Z',activity:{last_contact_utc:'2026-12-28T01:25:59Z'},
            latest_summary:{time:'2026-12-28T01:23:45Z',fetched:'2',progress:'1'},
            outbox:{ready:'1',accepted:'37'},workers:[{worker:'1',work_preference:'5',last_preference:'5',preference_status:'synced',worktodo_tasks:'2',eta_text:'3h 12m',status:'ready'},
            {worker:'2',work_preference:'150',last_preference:'150',preference_status:'sent',worktodo_tasks:'1',eta_text:'47m',status:'cache'}],
            jobs:[{worker:'1',phase:'queued',exponent:'18049',b1:'44000000',stage1:'96',stage2:'64',curves:'256',reported_percent:'35.2',reported_eta:'12600'},
              {worker:'2',phase:'confirmed',exponent:'19550581',prp:'PRP',percent:'81.14',reported_percent:'80.1',reported_eta:'2820'},
              {worker:'1',phase:'blocked',exponent:'18311',reason:'missing_local'}]}};
        if(method==='GET'&&path==='tools/primenet/state'){reads.push(Date.now());return reply(200,local)}
        if(method==='GET'&&path==='tools/primenet/log')return reply(200,{exists:true,
          text:'[2026-12-28T01:23:45Z] simulation OK ap worker=1 exponent=18049\n[2026-12-28T01:25:59Z] simulation WARN ga worker=2 code=40\n'});
        if(method!=='POST'||headers['x-ecm-action']!=='1')return reply(403);
        if(path==='tools/primenet/action'&&req.postDataJSON().action==='communicate'){
          pnPosts.push(req.postDataJSON());
          return reply(200,{...local,command_busy:true,command_action:'communicate'});
        }
        if(path==='tools/clocks'&&req.postDataJSON().action==='list')
          return reply(200,[{index:1,uuid:'TEST-GPU',name:'Test GPU',min:300,max:2910,low:900,high:2600,profiles_valid:true,
            auto_enabled:true,auto_low:900,auto_high:2600,live_sm_mhz:2720,deviation_mhz:120,deviation_ms:3500,
            last_reason:'manual',last_applied_ms:1700000000000}]);
        if(path==='tools/probability/pm1')
          return reply(200,{prob_combined:.12,prob_stage1:.1,prob_stage2_gain:.02,prob_stage2_conditional:.022,
            resolved_b1:8000000,resolved_b2:56729222550,expected_count:.13,take_away_bits:5,
            effective_lower_bits:69,upper_bits:128,exact_one:.11,two_or_more:.01,
            by_size:[[69,.1,.12],[128,.01,.02]],sweep:[[1,.1,.11],[4,.1,.12]]});
        if(path==='tools/probability/calculate')
          return reply(200,{any_factor:{status:'available',at_least_one:.012,exact_one:.0118,two_or_more:.0002,
            curve:[[64,.01,.009],[96,.005,.003],[128,.001,.0009]]},
            t_level:{ready:true,total_level:92,already_sufficient:true,batch:{},points:[]}});
        return reply(404);
      }
      if(method!=='POST'||headers['x-ecm-action']!=='1')return reply(403);
      calls.push(path);
      if(path==='session'){
        if(headers.authorization==='Bearer delayed'){await pending();return reply(200)}
        auth=headers.authorization==='Bearer '+token;
        return reply(auth?200:401);
      }
      if(!auth||headers.authorization)return reply(401);
      if(path==='logout'){auth=false;return reply(200)}
      if(path==='watch/on')watch=true;
      if(path==='watch/off')watch=false;
      commands++;
      return reply(202);
    });
  });
  const act=k=>click(p,k);
  const authForm=async key=>{
    await p.locator('#token').fill(key);
    await p.locator('#authorize').click();
  };
  await p.locator('.sensor').first().waitFor();
  assert.equal(await p.locator('.worker-row').count(),2);
  assert.equal(await p.locator('.sensor').count(),4);
  const railCard=p.locator('#rail .focus-instrument');
  const setCard=async mode=>{
    await act('settings');await act('settingsTab:layout');await act('railWorker:'+mode);await act('closePopup');
    assert.equal(await p.evaluate(()=>JSON.parse(localStorage.getItem('ecm.v3.settings')).railWorker),mode);
  };
  assert.equal(await railCard.count(),0);
  await setCard('show');
  await railCard.waitFor();
  assert.equal(await railCard.locator('#instrumentArt').count(),0,'plain rail card added an ornament');
  await setCard('hide');
  assert.equal(await railCard.count(),0);
  await setCard('auto');
  assert.equal(await railCard.count(),0);
  // Small fleets used to get an unclosable panel on first load. Selection,
  // inline expansion and new snapshots must not opt the user back in.
  const bottom=p.locator('#sheet .watch-board');
  const toggleBottom=async checked=>{
    await p.locator('[data-menu="view"]').click();
    const item=p.locator('#appMenus [data-action="watchBoard"]');
    assert.equal(await item.getAttribute('aria-checked'),String(checked));
    await item.click();
  };
  assert.equal(await bottom.count(),0);
  await act('expandOne:1');
  await act('inspect:2');
  await p.locator('#inspector [data-key="details-2"]').waitFor();
  assert.equal(await bottom.count(),0);
  await act('dismiss');
  await toggleBottom(false);
  await bottom.waitFor();
  await bottom.locator('[data-action="watchBoard:close"]').click();
  await act('inspect:1');
  await act('dismiss');
  await p.waitForResponse(res=>res.url().endsWith('/api/workers')&&res.ok());
  assert.equal(await bottom.count(),0);
  assert.equal(await p.locator('[data-worker="1"] .expanded').count(),1);
  await toggleBottom(false);
  await act('inspect:2');
  await p.keyboard.press('Escape');
  await p.locator('#inspector').waitFor({state:'hidden'});
  assert(await bottom.isVisible());
  await p.keyboard.press('Escape');
  assert.equal(await bottom.count(),0);
  await toggleBottom(false);
  await toggleBottom(true);
  assert.equal(await bottom.count(),0);
  await toggleBottom(false);
  await p.reload();
  await p.locator('.worker-row').first().waitFor();
  assert.equal(await bottom.count(),0);
  // Reuse the live HTTP fixture so updates exercise the same keyed DOM as WebView2.
  const original=source[0],row=p.locator('[data-worker="1"]'),expanded=row.locator('.expanded');
  if(await row.locator('.engine').getAttribute('aria-expanded')!=='true')await act('expandOne:1');
  const template=async(details,needle)=>{
    source[0]={...original,lanes:[],batches:[],details:{number:'M123',backend:'ntt',platform:'cuda',...details}};
    await until(async()=> (await expanded.innerText()).includes(needle),'template '+needle);
    assert.doesNotMatch(await expanded.innerText(),/Edwards|Montgomery|σ|NAF|PRAC/);
  };
  const cpuParts=['97–104','105–112','113–120','121–128'].map((curves,i)=>({
    label:'#'+curves,curves,fraction:.72-i*.11,eta_s:32+i*15
  }));
  source[0]={...original,device:'CPU / HX370 E-Core',name:'HX370 E-Core',target:'cpu',task:'ECM M17579',
    rate_unit:'s/curve',speed:'74.5',lanes:[],batches:[{label:'#97–128',parts:cpuParts}],
    details:{type:'ECM',number:'M17579',has_factors:true,requested:'512',curve:'ed',B1:'44000000',
      backend:'cpu',cpu_impl:'simd_ibdwt',ibdwt_isa:'AVX-512',fft_length:'896',threads:4,elapsed_s:85}};
  const beforeBatches=p.viewportSize();
  await p.setViewportSize({width:1707,height:960});
  await expanded.locator('.cpu-batch').first().waitFor();
  await checkLaneToggle(expanded);
  await expanded.locator('.lane-toggle').click();
  assert.equal(await expanded.locator('.cpu-batch').count(),4);
  await checkLaneToggle(expanded);
  await row.screenshot({path:file('first-batch-toggle.png'),animations:'disabled'});
  await p.setViewportSize({width:760,height:870});
  await checkLaneToggle(expanded);
  await expanded.locator('.lane-toggle').click();
  assert.equal(await expanded.locator('.cpu-batch').count(),1);
  await p.setViewportSize({width:390,height:844});
  await checkMobileLanes(expanded,expanded.locator('.cpu-batch'),4);
  await p.setViewportSize(beforeBatches);
  source[0]={...original,stage:'stage2',target:'cpu',task:'P-1 Stage2 M3313',lanes:[],batches:[],
    history:[.25],speed:'0.25',rate_unit:'s/section',fraction:.3,progress_known:true,eta:'70 s',
    details:{number:'M3313',type:'P-1',pm1_stage2:true,phase:'main',backend:'gwnum',threads:3,
      B1:'20000',B2:'9007199254740993',D:'30030',poly1:'2880',poly2:'13117',estimated_mib:42.5,budget_mib:'4096',
      fft_length:'4096',fft_description:'AVX-512 FFT length 4K, Pass1=64, Pass2=64, clm=1',polymult_isa:'AVX-512',
      completed:'120',total:'400',current_b2:'32000',phase_eta_s:70,checkpoint_done:'120'}};
  await row.locator('.stage').filter({hasText:'P-1 S2'}).waitFor();
  assert.match(await row.locator('.row-meter').innerText(),/120\s*\/\s*400[\s\S]*30%/);
  assert.match(await expanded.innerText(),/9,007,199,254,740,993/);
  const pmExecution=expanded.locator('.runtime-fields');
  assert.match(await pmExecution.innerText(),/AVX-512\/GWNUM\s*FFT length\s*4K, 64x64:1\s*D\s*30030\s*Poly\s*2880x13117/);
  assert.equal(await pmExecution.locator('.poly-isa').count(),0);
  assert.match(await pmExecution.locator('.transform').getAttribute('title'),/Pass1=64, Pass2=64, clm=1/);
  assert.match(await expanded.locator('.batch').innerText(),/32,000[\s\S]*00:01:10/);
  assert.doesNotMatch(await expanded.innerText(),/σ|Montgomery|Edwards|s\/curve|iter\/s/);
  await act('inspect:1');
  await p.locator('#inspector .detail-batch').filter({hasText:'检查点'}).waitFor();
  const pmDetails=p.locator('#inspector .detail-params .runtime-fields');
  assert.match(await pmDetails.innerText(),/64x64:1\s*D\s*30030\s*Poly\s*2880x13117/);
  source[0].details.fft_description='FMA3 FFT length 4K, Pass1=64, Pass2=64';
  await pmDetails.locator('.poly-isa').filter({hasText:'AVX-512'}).waitFor();
  assert.match(await pmDetails.innerText(),/FMA3\/GWNUM[\s\S]*64x64(?!:)[\s\S]*Poly ISA\s*AVX-512/);
  await p.keyboard.press('Escape');
  await p.locator('#inspector').waitFor({state:'hidden'});
  const gw={number:'M123',type:'ECM',backend:'gwpoly',fft_length:'4096',fft_description:'AVX-512 FFT length 4K',
    polymult_isa:'AVX-512',current:'7',sigma:'17',D:'30',P:'5'};
  const eds={...gw,backend:'eds-gw',fft_description:'FMA3 FFT length 4K',current:'8',sigma:'29',P:undefined};
  source[0]={...original,stage:'stage2',target:'cpu',lanes:[],details:gw,batches:[gw,eds].map(details=>({details,label:'#'+details.current,fraction:.5}))};
  const toggle=n=>act('toggleLanes:'+n+':row');
  await expanded.locator('.run-lanes .algorithm').first().waitFor();
  await expanded.locator('.lane-toggle[aria-expanded=false]').waitFor();
  await checkLaneToggle(expanded);
  await toggle(1);
  await until(async()=> (await expanded.innerText()).includes('FMA3/GWEDS'),'independent CPU layouts');
  assert.deepEqual(await expanded.locator('.run-lanes .algorithm b').allTextContents(),['AVX-512/GWPoly','FMA3/GWEDS']);
  assert.equal(await expanded.locator(':scope > .runtime-fields .transform').count(),0);
  const curves=[.457,.29,.87].map((fraction,i)=>({
    label:'#'+(105+i),curves:String(105+i),fraction,
    details:{...eds,number:'M16963',current:String(105+i),sigma:String(7600455557996635n+BigInt(i)),D:'249690',
      curve:'ed',B1:'44000000',B2:'248334425531',fft_description:'AVX-512 FFT length 1K',fft_length:'1024',
      bits:'16820',memory_scope:'RAM',used_bytes:'29045555',budget_bytes:'5368709120',
      phase:'EDS giant steps',phase_key:'giant',batch:String([4,2,12][i]),batches:'14',phase_eta_s:[14,29,0][i]},
    phases:[{key:'baby',weight:.25},{key:'giant',weight:.75}]
  }));
  delete curves[1].details.fft_description;
  delete curves[1].details.B2;
  source[0]={...original,name:'HX370 P-Core',device:'CPU / HX370 P-Core',task:'ECM M16963',stage:'stage2',target:'cpu',lanes:[],fraction:.813,
    progress:'104 / 128',speed:'27.75',rate_unit:'s/curve',eta:'607 s',details:{...curves[0].details,
      source:'part',requested:'128',has_factors:true,threads:6,curve_workers:3,threads_per_curve:2,completed:'104',total:'128',elapsed_s:5},
    batches:[{label:'3x1T',fraction:.539,details:curves[0].details,parts:curves}]};
  const bars=expanded.locator('.run-lanes .batch');
  await until(async()=>await bars.count()===3,'all Stage2 parts');
  assert.deepEqual(await bars.locator('strong').allTextContents(),['45.7%','29%','87%']);
  assert.deepEqual(await bars.locator('.meter rect').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('transform'))),
    ['scale(0.4570 1)','scale(0.2900 1)','scale(0.8700 1)']);
  assert.equal(await bars.locator('.meter line').count(),3);
  assert.match(await bars.nth(1).innerText(),/#106.*EDS giant steps.*2 \/ 14[\s\S]*00:00:29/);
  assert.match(await bars.nth(2).innerText(),/00:00:00/);
  assert.match(await row.locator('.row-meter').innerText(),/104 \/ 128[\s\S]*81.3%/);
  assert.equal(await row.locator('.row-meter button').count(),0);
  await checkFirstClock(expanded);
  const summary=async block=>block.locator('.first-line, :scope > .runtime-fields').allInnerTexts();
  const fixed=await summary(expanded);
  assert.match(fixed[0],/分段存档[\s\S]*128[\s\S]*Edwards[\s\S]*44,000,000[\s\S]*=5643.96\*B1=248,334,425,531/);
  assert.match(fixed[1],/AVX-512\/GWEDS[\s\S]*1K[\s\S]*16,820 bit[\s\S]*249,690[\s\S]*3×2T[\s\S]*27.7 \/ 5120 MiB/);
  assert.equal(await expanded.locator('.run-lanes .transform').count(),0);
  const viewport=p.viewportSize(),pendingWorker=source[1];
  source[1]={...laneFixture()[0],id:2};
  await p.setViewportSize({width:1707,height:960});
  const other=p.locator('[data-worker="2"]');
  await other.locator('.stage').filter({hasText:'P-1'}).waitFor();
  const folded=await other.locator('.engine').getAttribute('aria-expanded')==='false';
  if(folded)await act('expandOne:2');
  await toggle(2);
  assert.equal(await other.locator('.channel-row').count(),3);
  const list=p.locator('.worker-list');
  await list.evaluate(el=>el.scrollIntoView({block:'start'}));
  for(const block of [row,other]){
    await checkLaneToggle(block.locator('.expanded'));
    assert.equal(await block.locator('.row-meter button').count(),0);
  }
  await list.screenshot({path:file('parallel-stage2.png'),animations:'disabled'});
  await act('theme');
  await list.screenshot({path:file('parallel-stage2-dark.png'),animations:'disabled'});
  await act('theme');
  await p.setViewportSize({width:390,height:844});
  await checkMobileLanes(expanded,bars,3);
  await p.setViewportSize({width:1707,height:960});
  await toggle(2);
  if(folded)await act('expandOne:2');
  source[1]=pendingWorker;
  await p.setViewportSize(viewport);
  await toggle(1);
  assert.equal(await bars.count(),1);
  assert.deepEqual(await summary(expanded),fixed);
  assert.equal(await bars.locator('strong').innerText(),'45.7%');
  assert.equal(await row.locator('.row-meter b').innerText(),'81.3%');
  curves[1].details.D='330330';
  curves[1].details.B2='22000000000';
  curves[1].details.used_bytes='1048576';
  curves.pop();
  await until(async()=>(await expanded.locator('.active-slots b').allTextContents())[0]==='2 / 3','fewer active curves');
  await toggle(1);
  assert.match(await expanded.locator('.first-line').innerText(),/44,000,000/);
  assert.equal(await expanded.locator('.first-line .bound-b2').count(),0);
  assert.match(await bars.nth(1).innerText(),/D 330,330[\s\S]*B2=500\*B1=22,000,000,000/);
  assert.deepEqual(await expanded.locator('.run-lanes .mem b').allInnerTexts(),['27.7 / 5120 MiB','1 / 5120 MiB']);
  assert.equal(await expanded.locator(':scope > .runtime-fields .mem').count(),0);
  await toggle(1);
  source[0]={...original,lanes:[],batches:[],details:{backend:'cpu',cpu_impl:'gwnum',fft_length:'8192',
    fft_description:'FMA3 FFT length 8K, Pass1=128, Pass2=64'}};
  await until(async()=> (await expanded.innerText()).includes('FMA3/GWNUM'),'stage 1 GWNUM');
  assert.equal(await expanded.locator('.transform b').innerText(),'8K, 128x64');
  assert.match(await expanded.locator('.transform').getAttribute('title'),/Pass1=128, Pass2=64/);
  assert.doesNotMatch(await expanded.innerText(),/GWEDS|GWPoly/);
  await template({type:'ECM',B1:'110000000',B2:'4144423730243'},'=37676.58*B1=4,144,423,730,243');
  await template({type:'ECM',B1:'1',B2:'18446744073709551615'},'=18446744073709551615*B1=18,446,744,073,709,551,615');
  await template({type:'ECM',B1:'0',B2:'500'},'=--*B1=500');
  const pm1={type:'P-1',iteration:{old_b1:'5000',target_b1:'10000',pm1_phase:'extend',done:'8',total:'16'},
    handoff:'prime95',ntt_length:'768',elapsed_s:59,working_set_bytes:'1048576'};
  await template(pm1,'5,000 → 10,000');
  assert.match(await expanded.innerText(),/Prime95[\s\S]*内存[\s\S]*1 MiB[\s\S]*8 \/ 16 iter/);
  assert.equal(await expanded.locator('.meter').count(),0);
  const position=()=>expanded.locator('.elapsed').evaluate(el=>[el.offsetTop,el.offsetLeft]);
  const before=await position();
  await template({...pm1,working_set_bytes:'11010048000',elapsed_s:36000},'10:00:00');
  assert.deepEqual(await position(),before,'RAM and time changed the position of the elapsed field');
  await template({type:'PRP-CF DC',iteration:{proof_phase:'fold',level:3,power:6,level_total:32,level_done:16,resumed_levels:2}},'证明折叠');
  assert.match(await expanded.innerText(),/3 \/ 6[\s\S]*16 \/ 32[\s\S]*50%/);
  assert.equal(await row.locator('.stage').innerText(),'PRP-CF DC');
  const second=source[1];
  const channels=n=>p.locator('[data-worker="'+n+'"] .expanded .channel-row');
  const samples=laneFixture();
  source.splice(0,2,...samples);
  await until(async()=> (await expanded.innerText()).includes('M19416421'),'first lane');
  const pmSummary=await summary(expanded);
  assert.match(pmSummary[0],/3 项并行[\s\S]*P-1[\s\S]*2,000,000/);
  assert.match(pmSummary[1],/384K[\s\S]*190.5 MiB/);
  assert.equal(await expanded.locator('.channel-bound:visible').count(),0);
  assert.equal(await expanded.locator('.parallel-layout').count(),0);
  assert.equal(await channels(1).count(),1);
  assert.equal(await p.locator('.row-meter .lane-toggle').count(),0);
  assert.equal(await expanded.locator('.run-lanes .lane-toggle').innerText(),'');
  if(await p.locator('[data-worker="2"] .expanded').count()===0)await act('expandOne:2');
  await toggle(1);
  await toggle(2);
  const checkLanes=async(n,count)=>{
    assert.equal(await channels(n).count(),count);
    const group=p.locator('[data-worker="'+n+'"] .expanded');
    await checkFirstClock(group);
    await checkLaneToggle(group);
    assert.equal(await group.locator('.run-lanes .elapsed').count(),0);
    const bounds=await channels(n).evaluateAll(rows=>rows.map(el=>{
      const geometry=k=>{const b=el.querySelector(k).getBoundingClientRect();return [b.left,b.right,b.top,b.bottom]};
      return {cells:['.channel-id','.channel-count','.channel-rate','.meter','strong','.channel-eta'].map(geometry),
        y:el.getBoundingClientRect().top,width:el.clientWidth,scroll:el.scrollWidth};
    }));
    for(const r of bounds){
      assert(r.scroll<=r.width+1,'Overflowing lane');
      assert.deepEqual(r.cells.map(c=>c.slice(0,2)),bounds[0].cells.map(c=>c.slice(0,2)),'Misaligned lanes');
      const [id,,rate,bar,percent,eta]=r.cells;
      assert(bar[1]>bar[0]&&bar[1]<=percent[0]&&percent[1]<=eta[0]&&rate[1]<=eta[1]);
      assert(Math.abs(bar[2]+bar[3]-percent[2]-percent[3])<3,'Meter and percentage on different lines');
      if(r.width>900)assert(Math.abs(id[2]-eta[2])<3,'Wide lane wrapped');
    }
  };
  await checkLanes(1,3);await checkLanes(2,2);
  assert.deepEqual(await summary(expanded),pmSummary);
  const prpSummary=await summary(other.locator('.expanded'));
  assert.match(prpSummary[0],/2 项并行[\s\S]*PRP-CF DC[\s\S]*余因子/);
  assert.match(prpSummary[1],/线程[\s\S]*12[\s\S]*166\.7 MiB/);
  assert.deepEqual(await channels(2).locator('.channel-task').allInnerTexts(),['M19550581','M19550623']);
  await toggle(2);
  assert.equal(await channels(2).count(),1);
  assert.deepEqual(await summary(other.locator('.expanded')),prpSummary);
  await toggle(2);
  assert.deepEqual(await channels(1).locator('.channel-eta').allInnerTexts(),['ETA 00:01:45','ETA 00:04:15','ETA 00:04:33']);
  assert.deepEqual(await channels(2).locator('.channel-id').allInnerTexts(),['通道 1','通道 3']);
  await toggle(1);
  assert.equal(await channels(1).count(),1);
  await checkLanes(2,2);
  await act('expandOne:1');assert.equal(await channels(1).count(),0);
  assert.equal(await row.locator('.lane-toggle').count(),0);
  await act('expandOne:1');
  await toggle(1);await checkLanes(1,3);
  const prior=p.viewportSize();
  // The shared progress slot is empty for parallel work. Large totals may
  // use it, but the speed and ETA columns must not shift as digits change.
  const rateLayout=()=>row.locator('.worker-row').evaluate(el=>{
    const wide=el.querySelector('.iterations').offsetWidth>0;
    const value=el.querySelector(wide?'.iterations':'.speed');
    const header=document.querySelector('.row-header').children[wide?6:7];
    return {text:value.innerText,clipped:value.scrollWidth>value.clientWidth+1,
      aligned:!header.offsetWidth||Math.abs(header.getBoundingClientRect().right-value.getBoundingClientRect().right)<1,
      edges:['.task-label','.speed','.eta','.totals'].map(s=>el.querySelector(s).getBoundingClientRect().right)};
  });
  await p.setViewportSize({width:1707,height:960});
  const initialRate=await rateLayout();
  samples[0].rate='1053642';
  await until(async()=> (await rateLayout()).text.includes('1,053,642'),'million-iteration rate');
  assert.deepEqual((await rateLayout()).edges,initialRate.edges);
  for(const width of [1707,1344,1090,768,390]){
    await p.setViewportSize({width,height:960});
    const reading=await rateLayout();
    assert.match(reading.text,/1,053,642/);
    assert(!reading.clipped&&reading.aligned,'Clipped or shifted iteration rate at '+width);
    await checkLanes(1,3);await checkLanes(2,2);
    if(width===390){
      await checkMobileLanes(expanded,channels(1),3);
      await checkMobileLanes(other.locator('.expanded'),channels(2),2);
    }
    if(width===1707){
      await list.evaluate(el=>el.scrollIntoView({block:'start'}));
      await list.screenshot({path:file('parallel-iterations.png'),animations:'disabled'});
    }
  }
  await p.setViewportSize(prior);
  const standard=samples[0].details.iterations;
  const split=Array.from({length:16},(_,i)=>{
    const done=i===0?190775296:i===1?168427520:720896;
    return {...standard[0],lane:i+1,number:'M'+(33013+i),target_b1:'20000000000',
      total:'2885371572',done:String(done),iter_s:40202-i,pm1_phase:'stage1',
      segment:'1',segments:'37',segment_from:'0',segment_to:'2000000000',
      segment_fraction:done/2885371572,segment_eta_s:67026,fraction:done/28853715720,eta_s:712345};
  });
  samples[0].details.iterations=split;
  await until(async()=>await expanded.locator('.segmented').count()===16,'16 split lanes');
  assert.match(await expanded.innerText(),/Stage0.*1\/37.*2,000,000,000/);
  assert.equal(await channels(1).first().locator('.local .channel-eta').innerText(),'18:37:06');
  assert.equal(await channels(1).first().locator('.whole .channel-eta').innerText(),'197:52:25');
  for(const width of [1707,1090,390]){
    await p.setViewportSize({width,height:960});
    await checkLaneToggle(expanded);
    if(width===390)await checkMobileLanes(expanded,channels(1),16);
    const layout=await channels(1).evaluateAll(rows=>rows.map(r=>{
      const count=r.querySelector('.channel-count');
      return {height:r.getBoundingClientRect().height,wrap:count.offsetHeight>parseFloat(getComputedStyle(count).lineHeight)+1,
        overflow:r.scrollWidth>r.clientWidth+1,meters:[...r.querySelectorAll('.meter')].map(b=>[b.offsetLeft,b.offsetWidth])};
    }));
    for(const item of layout){
      assert(!item.overflow,'Split lane overflow at '+width);
      if(width>390)assert(!item.wrap,'Long counter wrapped at '+width);
      assert.deepEqual(item,layout[0],'Uneven split lanes at '+width);
      assert(item.meters.length===2&&item.meters.every(([,size])=>size>0));
    }
    if(width===1707||width===390)await expanded.screenshot({path:file(width===1707?'pm1-segments.png':'pm1-segments-mobile.png'),animations:'disabled'});
  }
  await p.setViewportSize(prior);
  split[1]={...split[1],segment:'2',segment_from:'2000000000',segment_to:'2500000000',pm1_phase:'extend',old_b1:'2000000000'};
  await until(async()=> (await channels(1).nth(1).innerText()).includes('S1·2/37'),'asynchronous segment change');
  assert.match(await channels(1).nth(1).locator('.channel-task small').getAttribute('title'),/2,500,000,000/);
  samples[0].details.iterations=standard;
  await until(async()=>await channels(1).count()===3,'restore classic P-1 lanes');
  samples[0].details.iterations[1].target_b1='3000000';
  await until(async()=>await channels(1).locator('.channel-bound:visible').count()===3,'individual P-1 bounds');
  assert.deepEqual(await channels(1).locator('.channel-bound').allInnerTexts(),['B1 2,000,000','B1 3,000,000','B1 2,000,000']);
  assert.doesNotMatch((await summary(expanded))[0],/B1/);
  samples[0].details.iterations[1]={lane:2,type:'P-1',number:'M109',valid:false};
  await until(async()=> (await expanded.innerText()).includes('M109'),'pending lane sample');
  await checkLanes(1,3);
  assert.equal(await channels(1).nth(1).locator('.meter.waiting').count(),1);
  assert.equal(await channels(1).nth(1).locator('.channel-eta').innerText(),'—');
  await toggle(1);
  source[1]=second;
  await template({type:'PRP',iterations:[{type:'PRP',number:'M101',lane:1,done:12,total:60,fraction:.2},
    {type:'PRP DC',number:'M103',lane:3,done:24,total:60,fraction:.4}]},'M101');
  await toggle(1);
  assert.match(await expanded.innerText(),/M103/);
  assert.equal(await expanded.locator('.meter').count(),2);
  assert.equal(await row.locator('.row-meter .meter').count(),0);
  source[0]=original;
  await until(async()=> (await expanded.innerText()).includes('18446744073709551614'),'restore original Worker');
  await act('fold');
  const estimateText=p.locator('#rail .sensor[data-key="sensor-npu0"] .metric.ink-power b');
  await until(async()=>await estimateText.innerText()==='2 mW','milliwatt power');
  await act('device:npu0');
  const scale=p.locator('.device-panel.npu .metric-block').nth(1);
  assert.equal(new Set(await scale.locator('.y-labels span').allInnerTexts()).size,3,'indistinguishable power ticks');
  await scale.locator('.graph').hover();
  await p.locator('#readout').waitFor();
  assert.match(await p.locator('#readout').innerText(),/2 mW/);
  await p.keyboard.press('Escape');
  await p.keyboard.press('Escape');
  estimate=1.253;
  await until(async()=>await estimateText.innerText()==='1.253 W','watt power');
  const power=p.locator('#rail .sensor[data-key="sensor-gpu1"] .metric.ink-power b');
  await until(async()=>await power.innerText()==='43 W','GPU power');
  const gpuRail=p.locator('#rail [data-key="sensor-gpu1"]');
  const clock=gpuRail.locator('.metric.ink-clock b');
  const combined=gpuRail.locator('.graph:has(.ink-clock)');
  assert.equal(await clock.innerText(),'2610 MHz');
  assert.equal(await combined.locator('.trace').count(),2);
  assert.match(await gpuRail.locator('.sensor-capacity').innerText(),/100 W/);
  await combined.hover();
  await p.locator('#readout .ink-clock').waitFor();
  assert.equal(await p.locator('#readout .ink-clock b').innerText(),'2610 MHz');
  assert.equal(await p.locator('#readout .ink-power b').innerText(),'43 W');
  assert.equal(await p.locator('#readout .ink-power small').innerText(),'0–100');
  assert.equal(await p.locator('#readout .ink-clock small').innerText(),'0–3000');
  await p.mouse.move(0,0);
  missingPower=true;
  await until(async()=>await power.innerText()==='—','retained chart after skipped reading');
  assert.equal(await clock.innerText(),'2610 MHz');
  missingPower=false;
  await until(async()=>await power.innerText()==='43 W','restored power');
  const pathData=await combined.locator('.ink-power .trace').getAttribute('d');
  assert.equal(pathData.match(/M/g)?.length,2,'power trace filled in a missing sample');
  missingClock=true;
  await until(async()=>await clock.innerText()==='—','retained chart after skipped clock');
  assert.equal(await power.innerText(),'43 W');
  missingClock=false;
  await until(async()=>await clock.innerText()==='2610 MHz','restored clock');
  assert.equal((await combined.locator('.ink-clock .trace').getAttribute('d')).match(/M/g)?.length,2,'clock trace filled in a missing sample');
  await act('device:gpu1');
  missingGPU=true;
  await p.locator('.device-panel.gpu .sensor-title em').waitFor();
  assert.equal(await p.locator('.device-panel').count(),1,'a missed device cleared the selected panel');
  assert(await p.locator('.device-panel.gpu .metric-block .trace').count()>0);
  missingGPU=false;
  await p.locator('.device-panel.gpu .sensor-title em').waitFor({state:'detached'});
  assert.equal(await p.locator('.device-panel').count(),1);
  const hide=hidden=>p.evaluate(hidden=>{
    Object.defineProperty(document,'hidden',{value:hidden,configurable:true});
    document.dispatchEvent(new Event('visibilitychange'));
  },hidden);
  await act('refreshPolicy');
  await act('background:1');await p.keyboard.press('Escape');
  await hide(true);
  const initial=sensorGets;
  await until(()=>sensorGets>=initial+2,'hidden performance refresh',3600);
  await hide(false);
  await act('refreshPolicy');await act('background:0');await p.keyboard.press('Escape');
  await hide(true);await wait(300);
  const stopped=sensorGets;
  await wait(1250);assert.equal(sensorGets,stopped,'disabled background refresh sent a request');
  await hide(false);
  await until(()=>sensorGets>stopped,'immediate visibility refresh',1200);
  await act('zone:tools');await wait(250);
  const offPage=sensorGets;
  await wait(1250);assert.equal(sensorGets,offPage,'background off must also apply when no panel is visible');
  await act('zone:devices');
  await until(()=>sensorGets>offPage,'immediate performance page refresh',1200);
  await act('refreshPolicy');await act('foreground:5');await p.keyboard.press('Escape');
  await wait(250);
  const longInterval=sensorGets;
  await wait(1400);assert.equal(sensorGets,longInterval,'worker heartbeat changed the foreground interval');
  await act('refreshPolicy');await act('foreground:1');await act('background:5');await p.keyboard.press('Escape');
  await act('zone:workers');
  await act('inspect:1');
  assert.match(await p.locator('#inspector').innerText(),/18446744073709551614/);
  assert.equal(await p.locator('img,iframe,object,svg[onload]').count(),0);
  assert.equal(await p.locator('[data-worker="2"] .meter.waiting').count(),1);
  await act('control:stop:1');
  await authForm('invalid');
  await p.locator('#authError:not(:empty)').waitFor();
  assert.equal(commands,0);
  await authForm(token);
  await until(()=>commands===1,'authorized command');
  await button(p,'logout').waitFor();
  assert.deepEqual(calls.slice(0,4),['stop/1','session','session','stop/1']);
  assert.equal(await p.evaluate(secret=>JSON.stringify(localStorage).includes(secret),token),false);
  await act('control:watch:on');
  await button(p,'control:watch:off').waitFor();
  assert.equal(watch,true);
  await checkToolRefresh(p,reads,pnPosts);
  await act('logout');
  await button(p,'login').waitFor();
  await act('control:stop:1');
  await authForm('delayed');
  await until(()=>release,'delayed authorization');
  await p.keyboard.press('Escape');
  release();
  await p.waitForTimeout(480);
  assert.equal(commands,2,'cancelled operation was replayed');
  holdSensors=true;
  await until(()=>slow,'delayed sensor request');
  const previous=gets;
  await until(()=>gets>previous+1,'independent heartbeat',2900);
  holdSensors=false;
  await act('logHold');
  const eventText=()=>p.locator('#journal .log-scroll').innerText();
  const paused=await eventText();
  mockHits=1;restarts=3;changed=true;
  await until(async()=>await button(p,'inbox').innerText()==='3','notifications');
  assert.equal(await eventText(),paused,'held journal moved during an alert');
  assert.match(await button(p,'logHold').innerText(),/\+[1-9]/);
  await act('logHold');
  assert.notEqual(await eventText(),paused,'journal did not catch up');
  await act('inbox');
  assert.equal(await p.locator('.mail-item').count(),3);
  await act('readAll');await p.keyboard.press('Escape');
  await shot(p,'12-reported');
  failed=true;
  await p.waitForFunction(()=>document.documentElement.dataset.offline==='true');
  assert(await button(p,'control:start:2').isDisabled());
  assert.equal(await p.locator('.worker-row').count(),2);
  await shot(p,'13-offline');
  failed=false;bad=true;
  const invalidBefore=gets;
  await act('refresh');
  await until(()=>gets>invalidBefore,'invalid response');
  assert.equal(await p.locator('.worker-row').count(),2);
  bad=false;
  await act('refresh');
  await p.waitForFunction(()=>document.documentElement.dataset.offline==='false');
  stuck=true;
  await p.waitForFunction(()=>document.documentElement.dataset.offline==='true');
  assert(await button(p,'control:start:2').isDisabled());
  stuck=false;epoch='probe-2';
  await act('refresh');
  await p.waitForFunction(()=>document.documentElement.dataset.offline==='false');
  assert(await p.locator('#inspector').isHidden(),'stale selection survived a new workflow');
  assert(!await p.evaluate(()=>document.body.innerText.includes('模拟评测')));
  mockHits=2;changed=false;restarts=0;
  notifications=[{id:1,time_ms:Date.now()-7000,kind:'hit',worker:1,count:1}];
  epoch='probe-3';
  await act('refresh');
  await until(async()=>await button(p,'inbox').innerText()==='1','retained notification');
  assert.equal(await p.locator('.hit-badge').count(),0,'old hit replayed its animation');
  await act('inbox');await act('readAll');await p.keyboard.press('Escape');
  await p.reload();
  await p.locator('.worker-row').first().waitFor();
  await act('inbox');
  assert.equal(await p.locator('.mail-item').count(),1);
  assert.equal(await p.locator('.mail-item:not(.seen)').count(),0);
  await act('notify:empty');await p.keyboard.press('Escape');
  notifications.push({id:2,time_ms:Date.now(),kind:'empty',worker:2,count:1},
    {id:3,time_ms:Date.now(),kind:'hit',worker:1,count:1});
  mockHits=3;
  await act('refresh');
  await p.locator('.hit-badge').waitFor();
  await act('inbox');
  assert.equal(await p.locator('.mail-item').count(),2,'duplicate or muted alert');
  assert.equal(await p.locator('.mail-item:not(.seen)').count(),1);
  diagnostics={alert_errors:{4:reason},worker_errors:{1:'later error'}};
  notifications.push({id:4,time_ms:Date.now(),kind:'error',worker:1,count:1});
  await p.locator('.mail-item').filter({hasText:'example.toml:31'}).waitFor({timeout:10000});
  assert((await p.locator('.mail-item').first().textContent()).includes(reason));
  await p.keyboard.press('Escape');
  await p.locator('[data-menu="view"]').click();
  await p.locator('[data-submenu="pop"]').click();
  assert(await p.locator('#appMenus [data-action="bar:pop:archive"]').isDisabled());
  await p.keyboard.press('Escape');await p.keyboard.press('Escape');
  // An independent tools window restores the session after its first render.
  auth=true;
  await p.evaluate(()=>history.replaceState(null,'','#popout='+encodeURIComponent(JSON.stringify({zone:'tools',view:'queue'}))));
  const initialized=p.waitForResponse(res=>res.url().endsWith('/api/tools/generator/info')&&res.ok());
  await p.reload();await initialized;
  await p.locator('#genInput').waitFor();
  await p.close();
  console.log('Live transport, auth, stalled sensors, escapes and recovery OK');
}
async function monitor(browser,url){
  const duration=Number(argument||0);
  assert(Number.isInteger(duration)&&duration>=0&&duration<=600);
  const p=await openPage(browser,url,null,{viewport:{width:2560,height:1440}});
  const devices=await until(async()=>{
    const result=await fetch(url+'api/performance').then(r=>r.json());
    assert.equal(result.schema,3);
    const cpu=result.devices.find(d=>d.id==='cpu');
    const ram=result.devices.find(d=>d.kind==='memory');
    if(!cpu||!ram||!Number.isFinite(cpu.load)||!ram.total_mib)return;
    assert(cpu.load>=0&&cpu.load<=100&&ram.used_mib<=ram.total_mib);
    return result.devices.map(d=>({id:d.id,kind:d.kind,cores:d.cores,threads:d.threads,load:d.load,columns:d.columns,power:d.power_w,logical:Object.keys(d.logical_load||{}).length}));
  },'live CPU and memory',18000);
  await p.locator('.device-panel .graph').first().waitFor();
  assert.equal(await button(p,'zone:workers').isDisabled(),true);
  assert.equal(await p.locator('[data-action^="control:"]').count(),0);
  await wait(3200);
  const catchup=await fetch(url+'api/performance?after=0').then(r=>r.json());
  assert(catchup.sequence>=3&&catchup.samples.length>=3);
  const background=await fetch(url+'api/performance?after=0&background=1').then(r=>r.json());
  assert(background.sequence>=catchup.sequence&&background.samples.length>=3);
  for(const suffix of ['','-1','18446744073709551616','0&background=2','1&background=1&background=1']){
    assert.equal((await fetch(url+'api/performance?after='+suffix)).status,400,'invalid history cursor '+suffix);
  }
  const tail=await fetch(url+'api/performance?after='+catchup.sequence).then(r=>r.json());
  assert.equal(tail.samples.length,tail.sequence-catchup.sequence);
  for(const row of tail.samples)assert(row.sample_ms>catchup.samples.at(-1).sample_ms);
  const second=await openPage(browser,url);
  await second.locator('.device-panel.cpu .graph').waitFor();
  assert(await second.locator('.device-panel.memory .trace').first().evaluate(path=>(path.getAttribute('d').match(/L/g)||[]).length>=2),'late subscriber starts with empty history');
  await second.close();
  await shot(p,'local');
  await click(p,'device:cpu');
  await shot(p,'local-cpu');
  assert.equal(await p.locator('.device-panel').count(),1);
  if(duration){
    await click(p,'device:cpu');
    if(duration>=180)await click(p,'window:180');
    await wait(duration*1000);
    const result=await fetch(url+'api/performance?after=0').then(r=>r.json());
    assert(result.sequence>tail.sequence);
    assert(result.samples.length<=180&&result.samples.length>=Math.min(175,Math.floor(duration*.8)));
    assert(result.samples.every((s,i,a)=>!i||s.sample_ms>a[i-1].sample_ms));
    await shot(p,'local-'+duration);
    await click(p,'theme');
    await shot(p,'local-stellar-'+duration);
    console.log('Sensor history',result.samples.length,'samples, sequence',result.sequence);
  }
  await p.close();
  console.log('Read-only monitor OK',devices);
}
async function soak(p,url){
  const seconds=Number(argument);
  const cdp=await p.context().newCDPSession(p);
  await cdp.send('Performance.enable');
  // WebView2 can throttle consecutive animation frames when its host is
  // hidden. Use actual keyboard activation here and keep mouse interaction
  // in the dedicated desktop test. Edge runs the same sequence with clicks.
  async function activate(action){
    if(mode!=='--desktop-soak')return click(p,action);
    const control=button(p,action);
    await control.waitFor({state:'visible'});
    assert(await control.isEnabled(),action);
    await control.press('Enter');
  }
  await activate('settings');await activate('settingsTab:layout');await activate('workbench:original');await activate('closePopup');
  await p.locator('#count').selectOption('64');
  await activate('expand');
  const state=async()=>p.evaluate(()=>({
    native:typeof window.chrome?.webview?.postMessage==='function',visible:!document.hidden,
    workersCPU:document.querySelectorAll('[data-worker="10"] .cpu-work .pair b').length,
    parallelParts:document.querySelectorAll('[data-worker="10"] .run-lanes .cpu-batch').length,
    width:innerWidth,height:innerHeight,
    clock:document.querySelector('#foot time').textContent,
    theme:document.documentElement.dataset.theme,
    view:document.documentElement.dataset.view,
    motion:document.documentElement.dataset.motion,
    inspector:!document.getElementById('inspector').hidden,
    pinned:document.querySelector('#inspector [data-action="pin"]')?.getAttribute('aria-pressed')==='true',
    rail:document.getElementById('columns').dataset.rail,
    expanded:document.querySelectorAll('.worker-block .expanded').length,
    matrix:document.querySelectorAll('.chart-cell').length,
    panels:document.querySelectorAll('.device-panel').length,
    offline:document.documentElement.dataset.offline,
    rows:document.querySelectorAll('.worker-block').length,
    plots:document.querySelectorAll('.plot').length,
    nodes:document.getElementsByTagName('*').length,
    events:document.querySelectorAll('#journal .log-line').length,
    storage:JSON.stringify(localStorage).length,
    faults:document.querySelectorAll('img,iframe').length
  }));
  const start=performance.now();
  const log=file('samples.jsonl');
  const observations=[];
  let previous,cycle=-1;
  const modes=['overview','matrix','detail','devices','drawer','duty'];
  const step=Math.min(300,Math.max(15,Math.ceil(seconds/12)));
  const interval=Math.min(30,Math.floor(step/2));
  while(true){
    // Screenshots and WebView2 actions can take a substantial part of a short
    // segment. Follow the original schedule and never skip over the next view.
    const due=(performance.now()-start)/1000;
    if(due>=(cycle+1)*step&&due<seconds){
      const boot=await fetch(url+'api/workers',{signal:AbortSignal.timeout(5000)}).then(r=>r.json());
      assert.equal(boot.preview,true,'Preview host stopped');
      cycle++;
      const view=modes[cycle%modes.length];
      if(cycle){
        if(previous.view==='devices')await activate('zone:workers');
        else if(previous.view!=='overview'||previous.inspector)await activate('view:overview');
        const motion=view==='duty'?'duty':'immersive';
        if(previous.motion!==motion){await activate('settings');await activate('motion:'+motion);await activate('closePopup')}
        if(view==='devices')await activate('zone:devices');
        else if(view==='matrix'||view==='detail')await activate('view:'+view);
        else if(view==='drawer'){await activate('inspect:3');await activate('pin')}
        if(cycle%2)await activate('theme');
      }
      if(cycle<modes.length)await shot(p,'soak-'+view);
    }
    assert.deepEqual(errors,[]);
    const current=await state();
    const elapsed=Math.floor((performance.now()-start)/1000);
    const expected=modes[cycle%modes.length];
    assert.equal(current.view,['duty','drawer'].includes(expected)?'overview':expected);
    assert.equal(current.offline,'false');
    assert.equal(current.native,mode==='--desktop-soak');
    assert.equal(current.width,2560);
    assert.equal(current.height,1440);
    assert.equal(current.inspector,expected==='drawer');
    if(current.inspector){
      // The pin is persisted between visits. Exercise both sensor layouts.
      const pinned=Math.floor(cycle/modes.length)%2===0;
      assert.equal(current.pinned,pinned);
      assert.equal(current.rail,pinned?'wide':'mini');
    }
    assert.equal(current.motion,expected==='duty'?'duty':'immersive');
    assert.equal(current.faults,0);
    assert(current.events<=120);
    if(current.view==='overview'){
      assert.equal(current.rows,64);
      assert.equal(current.expanded,64);
      assert.equal(current.workersCPU,0);
      assert.equal(current.parallelParts,2);
    }
    if(current.view==='matrix')assert.equal(current.matrix,64);
    if(current.view==='devices')assert.equal(current.panels,5);
    if(previous&&elapsed-previous.elapsed>2)assert.notEqual(current.clock,previous.clock,'UI heartbeat stalled');
    if(!previous||previous.cycle!==cycle||elapsed>=seconds)await cdp.send('HeapProfiler.collectGarbage');
    const {metrics}=await cdp.send('Performance.getMetrics');
    const counters=Object.fromEntries(metrics.filter(m=>['JSHeapUsedSize','TaskDuration','ScriptDuration','LayoutDuration','RecalcStyleDuration','Nodes','Documents','JSEventListeners'].includes(m.name)).map(m=>[m.name,m.value]));
    const entry={elapsed,cycle,...current,...counters,observedAt:new Date().toISOString()};
    fs.appendFileSync(log,JSON.stringify(entry)+'\n');
    observations.push(entry);
    previous=entry;
    if(elapsed>=seconds)break;
    const target=Math.min(seconds,(cycle+1)*step,elapsed+interval);
    await wait(Math.max(250,start+target*1000-performance.now()));
  }
  const seen=observations.filter((entry,i)=>!i||entry.cycle!==observations[i-1].cycle);
  const summary={seconds,interval,observations:observations.length,first:observations[0],last:observations.at(-1),
    cycles:seen.length,byView:Object.fromEntries(modes.map(view=>{
      const sample=seen.filter(row=>modes[row.cycle%modes.length]===view);
      const range=field=>sample.length?[Math.min(...sample.map(v=>v[field])),Math.max(...sample.map(v=>v[field]))]:[];
      return [view,{cycles:sample.length,heapAfterGC:range('JSHeapUsedSize'),elements:range('nodes'),listeners:range('JSEventListeners')}];
    }))};
  assert.deepEqual(errors,[]);
  assert.equal(summary.cycles,Math.ceil(seconds/step),'A scheduled view was skipped');
  if(seconds>=180)for(const metric of Object.values(summary.byView))assert(metric.cycles>=2);
  fs.writeFileSync(file('summary.json'),JSON.stringify(summary,null,2));
  console.log('Soak complete',summary);
}
run().catch(e=>{console.error(e);process.exitCode=1});
