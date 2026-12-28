// node test/gui/v3/primenet_log.cjs — no WebView, PrimeNet access or local profile.
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const logFile=path.join(__dirname,'../../../src/gui/v3/web/primenet_log.js');
let online=false;
const ctx={document:{addEventListener(){}},ui:{zone:'primenet'},pnState:{subtab:'log'},draw(){},
  pnWorkflowView:()=>online,t:key=>key,integer:String,dash:'-',pad:value=>String(value).padStart(2,'0'),activeLanguage:'en'};
vm.runInNewContext(fs.readFileSync(logFile,'utf8'),ctx);

const stamp='[2026-12-28T01:23:45Z] ';
const event=stamp+'simulation WARN ga worker=2 code=40 | No assignments available';
const fakeSecret='PRIVATE_TEST_SECRET';
const feed=[stamp+'https OK ap worker=1 exponent=19331 | '+fakeSecret,event,
  stamp+'simulation ERROR ar code=33',stamp+'simulation OK sync contacted=0 requests=0',
  '[2026-02-30T00:00:00Z] simulation OK uc',stamp+'https OK uc user=1',
  stamp+'https OK constructor',stamp+'https WARN proof worker=0',
  stamp+'https OK ga worker=1 worker=2',stamp+'https OK ar exponent=4294967296',
  stamp+'simulation OK communicate contacted=2'].join('\n');
const parsed=ctx.pnLogParse(feed);
assert.equal(parsed.rows.length,4);
assert.equal(parsed.skipped,7);
assert.equal(parsed.rows[0].kind,'sync');
assert.equal(parsed.rows[3].exponent,'19331');
assert.equal(parsed.counts.WARN,1);
assert.equal(parsed.counts.ERROR,1);
assert.match(ctx.pnLogDetails(parsed.rows[0]),/pnlog.local/);
assert.match(ctx.pnLogDetails(parsed.rows[2]),/pnlog.no_work/);
assert(!JSON.stringify(parsed).includes(fakeSecret));
assert.equal(ctx.pnLogMatches({...parsed,filter:'all',query:'w02'}).length,1);
assert.equal(ctx.pnLogMatches({...parsed,filter:'ERROR',query:'19331'}).length,0);

const prime95=['Prior log file entries removed.','[Mon Dec 28 01:23:45 2026 - ver 30.19]',
  'Getting assignment from server','Got assignment '+fakeSecret+': PRP M98765',
  'Sending expected completion date for M98765: Jan 01 2027','[2026-12-28 01:29 - ver 30.19]',
  'Sending result to server: '+fakeSecret+' 2^77777-1',
  'URL: http://localhost.invalid/?password='+fakeSecret,'PrimeNet error 2: Bad request',
  'CURL library error: '+fakeSecret].join('\r\n');
const old=ctx.pnLogParse(prime95);
assert.equal(old.skipped,1);
assert.equal(old.rows.length,6);
assert.equal(old.rows[0].level,'ERROR');
assert.equal(old.rows[1].code,'2');
assert.equal(old.rows[2].exponent,'77777');
assert.equal(old.rows[2].stamp,'2026-12-28 01:29');
assert.equal(old.rows[4].stamp,'Mon Dec 28 01:23:45 2026');
assert.equal(old.rows[4].exponent,'98765');
assert.equal(old.rows[4].level,'OK');
assert.equal(old.rows[5].level,'INFO');
assert(!JSON.stringify(old).includes(fakeSecret));

async function testLogSources(){
  const file=new Blob(['x'.repeat(4*1024*1024)+'\n'+prime95]);
  file.name='prime.log';
  // Loading renders an initial empty match list before file.text resolves.
  ctx.draw=()=>ctx.pnLogMatches(ctx.pnState.log);
  await ctx.pnLogImport(file);
  assert.equal(ctx.pnState.log.truncated,true);
  assert.equal(ctx.pnState.log.rows.length,6);
  assert.equal(ctx.pnLogMatches(ctx.pnState.log).length,6);
  let calls=0,resolve;
  ctx.toolCall=async endpoint=>{
    assert.equal(endpoint,'primenet/log');calls++;
    return new Promise(f=>{resolve=f});
  };
  await ctx.pnLogRefresh();
  online=true;
  await ctx.pnLogRefresh();
  assert.equal(calls,0,'Imported files must not cause any host log requests');
  ctx.pnState.log=null;
  const initial=ctx.pnLogRefresh();
  await ctx.pnLogRefresh();
  assert.equal(calls,1);
  resolve({exists:true,text:event,skipped:3});
  await initial;
  assert.equal(ctx.pnState.log.ignored,3);
  assert.equal(ctx.pnState.log.rows[0].code,'40');
  const inFlight=ctx.pnLogRefresh();
  await ctx.pnLogImport(file);
  resolve({exists:true,text:event});
  await inFlight;
  assert.equal(ctx.pnState.log.file,'prime.log');
  assert.equal(ctx.pnState.log.rows.length,6,'Late host results must not replace an imported file');
  ctx.pnState.log=null;
  const change=ctx.pnLogRefresh();
  ctx.pnState={subtab:'log'};
  resolve({exists:true,text:event});
  await change;
  assert.equal(ctx.pnState.log,undefined,'Previous workflow data leaked after switching workflows');
}
testLogSources().then(()=>console.log('PrimeNet log parser, import and refresh isolation passed'))
  .catch(e=>{console.error(e);process.exitCode=1});
