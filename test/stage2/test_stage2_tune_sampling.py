"""Compare sampling diagnostics with native scoped predictions, without a GPU."""
import argparse
import copy
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

from stage2_probe import ROOT, fresh_dir, run_logged, write_json

sys.path.insert(0, str(ROOT / 'tools/bench'))
from analyze_stage2_tune_sampling import SCOPE
from stage2_tune_tables import write_profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--profile',type=Path,nargs='+',required=True)
    p.add_argument('--b2',type=int,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    out = fresh_dir(a.output)
    tool=ROOT/'tools/bench/analyze_stage2_tune_sampling.py';fixture=a.fixture.resolve()
    command=[sys.executable,str(tool),'--profile',*[str(path.resolve()) for path in a.profile],
        '--b2',*map(str,a.b2),'--output',str(out/'diagnosis')]
    proc=run_logged(command, out/'diagnosis.console.log', text=True, timeout=60)
    assert proc.returncode==0,proc.stderr
    report=json.loads((out/'diagnosis/result.json').read_text(encoding='utf-8'))
    assert report['complete'] and 'not independent' in report['scope']
    checked=eligible=0;first=None
    for path in a.profile:
        data=tomllib.loads(path.read_text(encoding='utf-8-sig'));groups={}
        for sample in data['ecm'].values():groups.setdefault(tuple(sample[k] for k in SCOPE),[]).append(sample)
        for key,samples in groups.items():
            dest=out/f'scope_{checked}.toml';write_profile(dest, data, samples)
            if first is None:first=(data,samples)
            diagnostic=next(g for g in report['groups'] if tuple(g['scope'][k] for k in SCOPE)==key
                and g['profile_sha256']==next(x['sha256'] for x in report['profiles'] if x['path']==str(path.resolve())))
            for query in diagnostic['queries']:
                proc=subprocess.run([str(fixture),'--predict',str(dest),str(query['b2'])],capture_output=True,text=True,timeout=60)
                assert proc.returncode==0,proc.stderr
                native=json.loads(proc.stdout);reference=query['reference_prediction']
                assert native['eligible']==bool(reference),(key,query,native)
                if reference:
                    assert math.isclose(native['seconds'],reference['seconds'],rel_tol=1e-9,abs_tol=1e-9)
                    assert math.isclose(native['max_relative_error'],reference['fit_relative_error'],rel_tol=1e-9,abs_tol=1e-9)
                    eligible+=1
                checked+=1
    rejected=0
    for name in ['route_mismatch','nonpositive_time','duplicate_I','wrong_unit']:
        data,samples=copy.deepcopy(first);dest=out/(name+'.toml')
        if name=='route_mismatch':samples[0]['giant_ladder_steps']+=1
        elif name=='nonpositive_time':samples[0]['median_seconds']=0
        elif name=='duplicate_I':samples.append(copy.deepcopy(samples[0]))
        else:data['profile']['unit']='field_convolution'
        write_profile(dest, data, samples)
        proc=run_logged([sys.executable,str(tool),'--profile',str(dest),'--output',str(out/name)], out/(name+'.console.log'),
            text=True, timeout=60)
        assert proc.returncode and not (out/name/'result.json').exists(),name
        rejected+=1
    result=dict(complete=True,native_queries=checked,eligible=eligible,ineligible=checked-eligible,
        bad_profiles_rejected=rejected,exploratory_model_not_used_in_production=True)
    write_json(out/'result.json', result);print(json.dumps(result))
if __name__=='__main__':main()
