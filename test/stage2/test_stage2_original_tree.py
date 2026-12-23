"""Exercise balanced G roots with independent GMP nodes and fault sensitivity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from test_edwards_stage2_relocation import save,fields
from test_stage2_request_program import verify_topology,verify_s4_memory,native_records

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_repeated_tree_fold(exe, out, device, config, case):
    hashes = []
    runs = []
    for name, direct_mode, window_mode in (('copied_fold',0,0), ('direct_fold',1,0), ('window_fold',1,1)):
        folder = out / name
        folder.mkdir()
        case_save = folder/'case.save'
        case_save.write_bytes(Path(case['save']).read_bytes())
        env = {key:value for key,value in os.environ.items() if not key.startswith('NTT_')}
        overrides = dict(NTT_GROOT_DEVICE_CHECK='1', NTT_FOLD_DEVICE_CHECK='1', NTT_SCALED_FRONTIER_CHECK='1',
                         NTT_TARGET_LEAF_HASH='1',
                         NTT_STAGE2_GROOT_PLAN_CACHE=str(direct_mode), NTT_STAGE2_FOLD_DIRECT_OPERANDS=str(direct_mode),
                         NTT_STAGE2_FOLD_WINDOW=str(window_mode))
        env.update(overrides)
        cmd = list(map(str,[exe,'--config',config,'--save',case_save,'--device',device,'--b2',45570,'--d',210,
            '--groot-layout',1,'--two-axis-ntt',0,'--factor-only','--b2-round-chain',0,'--relocation',0,
            '--short-calibration',0,'--tune-runtime',0,'--results',folder/'internal.jsonl',
            '--submission',folder/'results.json.txt','--log',folder/'engine.log','--debug-log-file',folder/'debug.log']))
        (folder/'command.json').write_text(json.dumps(dict(command=cmd,environment=overrides),indent=2))
        run = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, timeout=60)
        (folder/'driver.log').write_bytes(run.stdout+run.stderr)
        assert run.returncode==0, folder
        result = json.loads((folder/'internal.jsonl').read_text())
        assert result['status']=='NF' and result['b2']==45570 and result['poly-size']==24, result
        debug = (folder/'debug.log').read_text()
        engine = (folder/'engine.log').read_text()
        fold = fields('\n'.join(line[line.index('real_batched_folddevice:'):] for line in engine.splitlines()
                                 if 'real_batched_folddevice:' in line), 'real_batched_folddevice')
        frontier = fields('\n'.join(line[line.index('scaled_frontier_device:'):] for line in engine.splitlines()
                                     if 'scaled_frontier_device:' in line), 'scaled_frontier_device')
        assert frontier['enabled']=='1' and int(frontier['check_d2h_bytes'])>0, frontier
        assert (int(frontier['split_source_groups'])>0)==bool(window_mode), frontier
        assert int(fold['checked_words'])>0 and int(fields(debug,'real_batched_gdevice')['checked_nodes'])>0
        if direct_mode:
            direct = fields(debug,'fold_direct_operands')
            assert int(direct['roots'])>0 and int(direct['reverse_copy_avoided_bytes'])>0
            assert 'groot_plan_reuse: leaves=24' in debug
        else:
            assert 'fold_direct_operands:' not in debug and 'groot_plan_reuse:' not in debug
        if window_mode:
            epilogue=fields(debug,'fold_window_epilogue')
            tail=fields(debug,'fold_window_shape')
            assert epilogue['subtractions']==fold['folds'] and int(epilogue['quotient_product_copy_avoided_bytes'])>0
            assert int(epilogue['owner_saved_bytes'])==(24+1)*2*8
            assert 0<int(tail['mb'])<int(tail['packed_p'])<24
        else:
            assert 'fold_window_epilogue:' not in debug
        hashes.append(fields(debug,'target_descent_values')['hash'])
        runs.append(dict(fold_mode=name,files={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    assert len(set(hashes))==1, hashes
    print('PASS repeated G-tree plan, direct fold and fused low window with independent GMP checks',flush=True)
    return runs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--exe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',type=int,default=1)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use a fresh evidence directory')
    case=save(out/'ed.save',(1<<127)-1,26,20)
    config=out/'ecm.toml'
    config.write_text('config_version=4\n[shared]\ntune_file=""\n[stage2]\ncurve_concurrency="serial"\nb2_round_chain=false\n')
    rows=[]
    for fault in (0,1):
        folder=out/('fault' if fault else 'checked');folder.mkdir()
        case_save=folder/'case.save';case_save.write_bytes(Path(case['save']).read_bytes())
        env={k:v for k,v in os.environ.items() if not k.startswith('NTT_')}
        env.update(NTT_GROOT_DEVICE_TEST='1',NTT_GROOT_DEVICE_CHECK='1',NTT_GROOT_DEVICE_TEST_BAD=str(fault),
                   NTT_TARGET_LEAF_HASH='1',NTT_REQUEST_AUDIT='1')
        cmd=list(map(str,[a.exe.resolve(),'--config',config,'--save',case_save,'--b2',1000000,'--d',2310,
            '--device',a.device,'--relocation',0,'--factor-only','--short-calibration',0,'--tune-runtime',0,
            '--results',folder/'internal.jsonl','--submission',folder/'results.json.txt',
            '--log',folder/'engine.log','--debug-log-file',folder/'debug.log','--log-level','debug']))
        (folder/'command.json').write_text(json.dumps(dict(command=cmd,environment={k:v for k,v in env.items() if k.startswith('NTT_')}),indent=2))
        run=subprocess.run(cmd,cwd=folder,env=env,capture_output=True,timeout=300)
        (folder/'driver.log').write_bytes(run.stdout+run.stderr)
        text=(run.stdout+run.stderr).decode('utf-8',errors='replace')+(folder/'debug.log').read_text()
        if fault:
            assert run.returncode!=0 and 'resident GMP node mismatch' in text
            assert not (folder/'internal.jsonl').exists()
        else:
            assert run.returncode==0
            fixture=fields(text,'gdevice_fixture');assert fixture['cases']=='48' and fixture['bad']=='0'
            result=json.loads((folder/'internal.jsonl').read_text())
            assert result['status']=='NF' and not result.get('factors') and not result.get('relocation')
        rows.append(dict(fault=fault,exit=run.returncode,files={str(f.relative_to(folder)):sha(f) for f in folder.iterdir() if f.is_file()}))
        print('PASS','fault rejected' if fault else '48 independent GMP products and nodes',flush=True)
    # Both runtime policies use a 258-leaf tail. The wide arithmetic target
    # is a valid 8255-bit carrier of M127, independent of external datasets.
    for label,carrier,full in [('request_order',0,2),('request_order_wide',127*65,4)]:
        folder=out/label;folder.mkdir();b2=30030*(full*2880+258-2)
        case_save=folder/'case.save';case_save.write_bytes(Path(case['save']).read_bytes())
        common=list(map(str,[a.exe.resolve(),'--config',config,'--save',case_save,'--b2',b2,'--d',30030,'--device',a.device,
            '--relocation',0,'--carrier-exponent',carrier,'--two-axis-ntt',0,'--short-calibration',0,'--tune-runtime',0,
            '--arena-mb',6300,'--owner-budget-mb',640,'--batch-mb',256]))
        env={k:v for k,v in os.environ.items() if not k.startswith('NTT_')};env.update(NTT_REQUEST_AUDIT='1')
        cmd=common+list(map(str,['--factor-only','--results',folder/'internal.jsonl','--submission',folder/'results.json.txt',
            '--log',folder/'engine.log','--debug-log-file',folder/'debug.log','--log-level','debug']))
        run=subprocess.run(cmd,cwd=folder,env=env,capture_output=True,timeout=300)
        (folder/'driver.log').write_bytes(run.stdout+run.stderr);assert run.returncode==0
        query=subprocess.run(common+['--plan-only'],cwd=folder,env=env,capture_output=True,timeout=60)
        (folder/'plan.log').write_bytes(query.stdout+query.stderr);assert query.returncode==0
        records=[json.loads(s) for s in query.stdout.decode().splitlines() if s.startswith('{')]
        plans=[r for r in records if r.get('type')=='stage2_plan'];assert len(plans)==1
        plan=plans[0];request=verify_topology(plan);memory=verify_s4_memory(plan);assert memory
        text=(folder/'debug.log').read_text();assert int(fields(text,'groot_layout')['balanced'])==bool(carrier);signatures=native_records(text,'stage2_request_audit')
        for phase in request['phases']:
            for key in ('multiplier','addend'):assert int(signatures[phase['phase']][key])==phase[key]
        for key in ('multiplier','addend'):
            assert int(signatures['all'][key])==request[key]
            assert int(fields(text,'stage2_s4_program_audit')[key])==memory[key]
        rows.append(dict(request_order=True,carrier=carrier,files={str(f.relative_to(folder)):sha(f) for f in folder.iterdir() if f.is_file()}))
        print('PASS',label,'complete request/route order and 258-leaf tail',flush=True)
    rows.extend(check_repeated_tree_fold(a.exe.resolve(), out, a.device, config, case))
    (out/'summary.json').write_text(json.dumps(dict(complete=True,engine_sha256=sha(a.exe),source_sha256=sha(__file__),runs=rows),indent=2)+'\n')
if __name__=='__main__':main()
