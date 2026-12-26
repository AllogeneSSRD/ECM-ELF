// Review input only. It has no transport and never posts to the Worker service.
// This source emits the same public DTOs that the two native endpoints publish.
function createReview(count=16){
  const rows=[
    ['52537',1,832,1024,8.71],['62701',2,316,512,26.08],['51193',1,528,768,12.86],['48817',2,189,512,38.24],
    ['86531',2,127,160,54.17],['93601',1,67,256,39.02],['106451',2,56,192,82.51],['100003',1,294,384,51.33],
    ['122011',2,64,128,92.86],['89003',1,82,256,37.62],['69313',2,98,144,62.14],['77617',1,113,256,41.26],
    ['85159',2,103,128,78.93],['115001',1,152,256,62.65],['92333',2,37,128,59.04],['91813',1,0,192,0]
  ];
  const sigmas=['320289107620271','584496775354915','2311754628033087','4282937642772448',
    '8652079118655741','18446744073709551614','375061195084002','68517420308816'];
  const start=Date.now();
  const sections=['read','plan','baby','ftree','inverse','giant','descent','gcd','check','factor','publish'];
  const weights=[.02,.05,.11,.13,.08,.43,.07,.05,.03,.01,.02];
  function reviewBatch(batch,rate){
    let edge=0;
    batch.phases=sections.map((key,i)=>({
      key,weight:weights[i],source:i%3===0?'tune':'previous',seconds:rate*weights[i]
    }));
    const segment=batch.phases.find(s=>(edge+=s.weight)>batch.fraction)||batch.phases.at(-1);
    const d=batch.details;
    d.phase=d.phase_key=segment.key;
    d.phase_eta_s=Math.max(0,Math.round(10*(edge-batch.fraction)*rate)/10);
    d.curve_elapsed_s=Math.round(batch.fraction*rate);
    if(segment.key==='giant'){
      d.batch=String(1+Math.floor(16*(1-(edge-batch.fraction)/segment.weight)));
      d.batches='16';
    }else{delete d.batch;delete d.batches}
  }
  let step=0, revision=0, watch=true;
  const wave=(n,i)=>Math.sin(n*.173+i)*.4+Math.cos(n*.089+i*9)*.35+Math.sin(n*3.5+i*1.7)*.25;
  const speed=(n,i,v)=>Math.round(100*v*(1+.098*wave(n,i)+(n%41===4?.14:0)))/100;
  const units=list(count,i=>{
    const [m,s,done,total,rate]=rows[i%rows.length];
    const gpu=i%16<4, npu=i%16===5, second=s===2, ix=i%2;
    const target=gpu?'gpu':npu?'npu':'cpu';
    const backend=gpu?(ix?'OpenCL':'CUDA'):npu?'XDNA':second?'GWPoly':'GWNUM';
    const code=({6:'error',10:'stopped',11:'starting',12:'paused',13:'restarting',14:'stopping',15:'empty'})[i%16]||'running';
    const details={number:'M'+m,type:'ECM',backend,curve:i%3===1?'mont':'ed',B1:'2600000',B2:'1300000000',
      sigma:sigmas[i%8],completed:String(done),total:String(total),version:'ECM-ELF / DEMO'};
    if(!second&&i%4===0)Object.assign(details,{has_factors:true,receivers:[3,4]});
    if(details.curve==='mont')details.param=ix?'0':'2';
    if(second)Object.assign(details,{D:'60060',P:'5760',
      memory_scope:gpu?backend:'RAM',used_bytes:'1124073472',budget_bytes:'4294967296'});
    if(gpu||npu)details.ntt_length='4096';
    else if(i!==9){
      Object.assign(details,{threads:2,fft_length:'4096',fft_description:'AVX-512 FFT length 4K, Pass1=64, Pass2=64, clm=1'});
      if(second)details.polymult_isa='AVX-512';
      if(i===8){
        details.backend='eds-gw';
        details.fft_description='zero-padded FMA3 FFT length 4K';
        delete details.P;
      }
    }else details.threads=2;
    if(!second&&details.curve==='ed')details.naf='12';
    if(!second&&details.curve==='mont')details.prac='2';
    if(i===0)Object.assign(details,{backend:'ntt',platform:'cuda',ntt_bits:'18307',ntt_length:'768',ntt_shape:'20:3×256:0',
      ntt_memory_per_curve_bytes:'19084083',working_set_bytes:'397934592',requested:String(total)});
    if(i===2){
      delete details.ntt_length;
      Object.assign(details,{backend:'cgbn',kernel_weight:'5632',tpi:'16',modulus_bits:'5581'});
    }
    if(i===9)Object.assign(details,{backend:'cpu',cpu_impl:'simd_ibdwt',ibdwt_isa:'AVX-512',fft_length:'640',
      fft_shape:'5×128',modulus_bits:'17520',working_set_bytes:'524288000'});
    const device=gpu?['RTX 4090','RTX 4070 Ti'][ix]:npu?'Ryzen AI':'CPU '+pad(i-3);
    const w={id:i+1,name:device,device,target,device_index:gpu?ix:null,stage:'stage'+s,details,state_code:code,
      state_mark:'idle',done:((i*37+47)%64)+1,hits:[1,4,10].includes(i)?1:0,rate_unit:'s/curve',
      task:details.number+' / '+backend,lanes:[],progress_lines:done,history:rate?list(180,n=>i===4&&n>105&&n<111?null:speed(n-180,i,rate)):[],
      restarts:code==='error'?3:0,breaker:code==='error',batches:[]};
    return {w,rate:rate||43.2,total,done,percent:((i*19+53)%99)/100};
  });
  function updateRows(advance){
    units.forEach((entry,i)=>{
      const {w,rate,total}=entry;
      const active=w.state_code==='running';
      const parallelCpu=i%16===9;
      const width=()=>parallelCpu&&entry.done+4<=total?4:1;
      w.state_mark=active?'active':w.state_code==='error'?'error':'idle';
      w.scheduled_pause=w.state_code==='paused';
      w.can_start=['stopped','empty','error'].includes(w.state_code);
      w.can_stop=active||['starting','restarting'].includes(w.state_code);
      if(['stopping','restarting'].includes(w.state_code))w.state_mark='pending';
      const s=speed(step,i,rate);
      if(advance&&active){
        entry.percent+=1/(s*width());
        if(entry.percent>=1){
          entry.percent-=1;
          entry.done+=width();
          if(entry.done>=total){entry.done=0;w.done++}
        }
        w.progress_lines++;
        w.history.push(s);
        if(w.history.length>180)w.history.shift();
      }
      const d=w.details;
      d.completed=String(entry.done);
      w.fraction=entry.done/total;
      w.progress=entry.done+' / '+total;
      w.progress_known=w.state_code!=='empty';
      w.speed=w.rate=active?s.toFixed(2):'--';
      w.iterations=active&&stage(w)===1?String(Math.round(30500+6750*wave(step,i))):'--';
      const worked=entry.done+width()*entry.percent;
      w.eta=active?duration((total-worked)*s):'--';
      w.sample_age_ms=active?0:null;
      d.elapsed_s=active?Math.round(worked*rate):0;
      w.batches=active?[{label:'#'+(entry.done+1),fraction:entry.percent,
        details:stage(w)===2?{...d,current:String(entry.done+1)}:{}}]:[];
      delete d.cpu_work;
      if(active&&width()===4){
        const batch=w.batches[0];
        const lead=entry.percent*(1-entry.percent);
        batch.parts=[entry.percent-lead,entry.percent+lead].map((fraction,index)=>{
          const eta_s=Math.round((1-fraction)*rate*4),first=entry.done+1+index*2;
          return {label:'curve '+first+'–'+(first+1)+'   '+pc(fraction)+'   ETA '+eta_s+' s',fraction,eta_s};
        });
        batch.fraction=(batch.parts[0].fraction+batch.parts[1].fraction)/2;
        batch.label='#'+(entry.done+1)+'–'+(entry.done+4);
        d.cpu_work={equivalent_curves:entry.done+4*batch.fraction,active_curves:4,active_batches:2,
          active_eta_s:Math.max(...batch.parts.map(p=>p.eta_s)),s_per_curve:s};
        w.fraction=d.cpu_work.equivalent_curves/total;
      }
      if(i===1&&active&&entry.done+2<=total)w.batches.push({label:'#'+(entry.done+2),fraction:(entry.percent+.36)%1,
        details:{...d,sigma:sigmas[7],current:String(entry.done+2)}});
      if(active&&stage(w)===2){
        for(const batch of w.batches)reviewBatch(batch,rate);
        w.details=w.batches[0].details;
      }
    });
  }
  function hardware(n){
    const load=(avg,span,i)=>Math.round(clamp(avg+span*wave(n,i),0,100)*10)/10;
    const devices=[
      {id:'cpu',kind:'cpu',name:'Ryzen 9 7950X',cores:16,threads:32,nominal_mhz:4500,load:load(76,16,3),
       l1_kib:1024,l2_kib:16384,l3_kib:65536,
       logical_load:Object.fromEntries(list(32,i=>['0,'+i,Math.round(load(i%7===0?45:81,23,i))]))},
      {id:'ram',kind:'memory',name:'DDR5',total_mib:65536,used_mib:Math.round(load(63,3,8)*655.36),
       commit_mib:Math.round(load(64,4,14)*819.2),commit_limit_mib:81920,commit_peak_mib:59910,
       cache_mib:Math.round(load(58,3,7)*256),kernel_mib:1861},
      ...list(2,i=>({id:'gpu'+i,kind:'gpu',index:i,name:['NVIDIA GeForce RTX 4090','NVIDIA GeForce RTX 4070 Ti'][i],
        load:load(92-i*9,10+i*7,i),memory_busy:load(66-i*12,15,i+15),
        clock_mhz:Math.round(load(89,7,i)*30),memory_clock_mhz:i?10501:10601,
        power_w:Math.round(load(83,14,i)*(i?2.8:4.5)),limit_w:i?285:450,temp_c:Math.round(load(64+i*5,4,i)),
        used_mib:Math.round(load(70-i*9,3,7+i)*(i?122.88:245.76)),total_mib:i?12288:24576,
        cores:i?7680:16384,throttle:''})),
      {id:'npu0',kind:'npu',name:'AMD Ryzen AI',columns:8,load:load(51,27,9),power_w:load(7,2,9),used_mib:632}
    ];
    devices[1].load=100*devices[1].used_mib/devices[1].total_mib;
    devices[1].available_mib=devices[1].total_mib-devices[1].used_mib;
    return {schema:3,devices,sample_ms:start+n*1000};
  }
  const events=units.slice(0,12).map(({w},i)=>({worker:w.id,time:timeOf(start-1000*(90-7*i)),number:w.details.number,completed:i%3===1?w.done:0}));
  return {
    history:()=>list(179,i=>hardware(i-179)),
    read(advance=true){
      if(advance)step++;
      updateRows(advance);
      return [{preview:true,schema:3,control:true,epoch:'preview',revision:++revision,task_watch:watch,
        sample_ms:start+1000*step,workers:units.map(({w})=>({...w})),events},hardware(step)];
    },
    command(action,target){
      if(action==='watch')watch=target==='on';
      else for(const {w} of units){
        if(target!=='all'&&String(w.id)!==String(target))continue;
        if(action==='start'&&w.can_start){w.state_code='running';w.breaker=false;w.restarts=0}
        if(action==='stop'&&w.can_stop)w.state_code='stopped';
        if(action==='hit')w.hits++;
      }
      if(action==='stop'&&target==='all')watch=false;
      return this.read(false);
    }
  };
}
