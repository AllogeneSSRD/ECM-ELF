"""Portable workflow discovery and worker dispatch without capability probes; no ECM work."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path
from portable_runtime import copy_tls_runtime

def main():
    p=argparse.ArgumentParser()
    for name in ['exe','worker','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir();worker=a.worker.resolve()
    portable=out/'portable-中文';portable.mkdir();exe=portable/'ecm_gui_v2.exe';shutil.copy2(a.exe.resolve(),exe)
    copy_tls_runtime(a.exe.resolve().parent, portable)
    cwd=out/'unrelated-cwd';cwd.mkdir();(cwd/'ecm.toml').write_text('config_version=4\n[shared]\nworker_count=7\n[worker.1]\nautostart=false\n')
    missing=out/'missing-worker.exe'
    probe=out/'unexpected-probe.txt';os.environ['ECM_TEST_PROTOCOL_PROBE']=str(probe)
    queue=portable/'worktodo.txt';queue.write_text('[Worker #1]\nECMSTAGE2=1,2,127,-1,"absent.save",0,0,10\n')
    def config(path,first,second):
        path.write_text('config_version=4\n[shared]\nworktodo_file='+json.dumps(queue.as_posix(),ensure_ascii=False)+'\n[gui]\nexit_confirm="stop"\ngraceful_stop_ms=1000\nstage1_exe='+json.dumps(first.as_posix(),ensure_ascii=False)+'\nstage2_exe='+json.dumps(second.as_posix(),ensure_ascii=False)+'\n[worker.1]\nautostart=false\nextra_args="--scenario ok --lines 0 --delay-ms 0"\n',encoding='utf-8')
    adjacent=portable/'ecm.toml';config(adjacent,worker,worker)
    explicit=out/'explicit.toml';config(explicit,worker,missing)
    startup=subprocess.STARTUPINFO();startup.dwFlags=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
    results={}
    def run(name,args):
        log=out/(name+'.log');cmd=[str(exe),'--frames','10','--no-nvml','--no-pet','--diagnostics',str(log),*args]
        proc=subprocess.run(cmd,cwd=cwd,startupinfo=startup,timeout=30);assert proc.returncode==0,(name,proc.returncode)
        return log.read_text(encoding='utf-8')
    text=run('stage2-only',['--config',str(adjacent),'--start-worker','1'])
    results['stage2_starts_without_probe']='started pid=' in text and 'lacks queue ownership' not in text and 'state Restarting' not in text
    text=run('adjacent-default',[])
    results['adjacent_config_found']=('config='+str(adjacent)) in text
    results['cwd_decoy_ignored']=('config='+str(cwd/'ecm.toml')) not in text
    text=run('explicit-override',['--config',str(explicit),'--start-worker','1'])
    results['explicit_config_overrides_adjacent']=('config='+str(explicit)) in text
    results['missing_stage2_reports_spawn_error']='CreateProcessW failed (2)' in text and str(missing) in text and 'started pid=' not in text
    text=run('explicit-missing',['--config',str(out/'missing.toml')])
    results['missing_explicit_does_not_fallback']='config=' not in text
    config(adjacent,worker,worker);marker=out/'switch.marker'
    adjacent.write_text(adjacent.read_text(encoding='utf-8').replace('--scenario ok --lines 0 --delay-ms 0','--scenario v2-queue-switch --marker '+str(marker).replace('\\','/')),encoding='utf-8')
    log=out/'automatic-switch.log';proc=subprocess.Popen([str(exe),'--config',str(adjacent),'--start-worker','1','--frames','50','--no-nvml','--no-pet','--diagnostics',str(log)],cwd=cwd,startupinfo=startup)
    end=time.monotonic()+12;started=False
    try:
        while proc.poll() is None and time.monotonic()<end:
            if log.exists() and 'started pid=' in log.read_text(encoding='utf-8'):started=True;break
            time.sleep(.03)
        if started:
            queue.write_text('[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n');marker.write_text('switch')
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    text=log.read_text(encoding='utf-8')
    results['automatic_switch_without_probe']=started and 'dispatch ECMSTAGE1' in text and 'dispatched pid=' in text and 'lacks queue ownership' not in text and proc.returncode==0
    results['no_capability_child_started']=not probe.exists()
    adjacent.unlink();text=run('missing-adjacent',[])
    results['absent_config_keeps_gui_open']='config=' not in text and 'frame: 1' in text
    report=dict(passed=all(results.values()),cases=results,scope='Isolated locking worker rejects protocol queries; no real queue or compute worker modified')
    (out/'result.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report));assert report['passed'],results

if __name__=='__main__':main()
