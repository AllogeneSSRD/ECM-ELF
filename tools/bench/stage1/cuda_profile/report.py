"""Offline comparison report from completed capture receipts and raw Nsight exports."""

from collections import Counter, defaultdict
import csv
from datetime import datetime
from html import escape
import json
from math import prod
import os
from statistics import median

import counters
from profile_stage1 import check_digests, check_kernels, completed, manifest
from workloads import json_file, result as app_result


def scope(kernels, denominator):
    groups = Counter()
    for kernel in kernels:
        groups.update(kernel['groups'])
    total = groups.total()
    steps = dict(warp_inst=total/denominator, pct={k:100*v/total for k,v in groups.items()})
    steps['active_lanes'] = sum(sum(k['lane_opcodes'].values()) for k in kernels)/total
    steps['fp32_lanes'] = sum(v for k in kernels for op,v in k['lane_opcodes'].items() if counters.op_group(op)=='fp32')/denominator
    for key in ('lts__t_bytes.sum','dram__bytes.sum'):
        steps[key] = sum(k['counters'][key] for k in kernels)/denominator
    return steps


def telemetry(root, spec, cases):
    selected = {d['uuid'] for d in spec['devices']}
    times = defaultdict(list)
    for record in cases:
        for sample in record['timing']:
            if 'started_at' in sample:
                times[record['case']['uuid']].append(tuple(datetime.fromisoformat(sample[key]).replace(tzinfo=None)
                                                           for key in ('started_at','finished_at')))
    rows = defaultdict(list)
    for file in sorted(root.glob('nvml-timing-*.csv')):
        with file.open(encoding='utf-8', errors='replace') as stream:
            for row in csv.reader(stream,skipinitialspace=True):
                if len(row)==6 and row[2].isdecimal() and int(row[2])>=80:
                    uuid = row[1].removeprefix('GPU-').replace('-','').lower()
                    if uuid in selected:
                        stamp = datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f')
                        if not times[uuid] or any(left<=stamp<=right for left,right in times[uuid]):
                            rows[uuid].append(row)
    output = {}
    for uuid, values in rows.items():
        output[uuid] = {'samples':len(values)}
        for i,key in enumerate(('sm_mhz','board_watts','gpu_celsius'),3):
            numbers = [float(row[i]) for row in values if row[i].replace('.','',1).isdecimal()]
            if numbers:
                output[uuid][key]=median(numbers)
    return output


def summarize(root, timing_only):
    spec = manifest(root)
    repeats = int((root/'timing-repeats.txt').read_text())
    all_cases, selected = [], []

    def require(case, phase, job):
        sample = completed(root,case,phase,job)
        if not sample:
            raise ValueError(f"Incomplete {phase} capture for {case['id']}/{job}")
        measured = app_result(root/sample['path'],spec,case,phase)
        if any(measured[key]!=sample[key] for key in ('digests','plan','steps','device_ms')):
            raise ValueError(f"Result changed after capture: {sample['path']}")
        selected.append((case,sample))
        return sample

    for case in spec['cases']:
        timing = [require(case,'timing',f'r{i+1:02d}') for i in range(repeats)]
        if len({row['steps'] for row in timing})!=1:
            raise ValueError(f"Measured work changed for {case['id']}")
        rates = [row['aggregate_iter_s'] for row in timing]
        center = median(rates)
        record = dict(case=case, timing=timing, iter_s=center, device_ms=median(row['device_ms'] for row in timing),
                      min_iter_s=min(rates),max_iter_s=max(rates),mad_iter_s=median(abs(r-center) for r in rates))
        if not timing_only:
            traced = require(case,'nsys','main')
            record['systems'] = counters.sys_capture(root/traced['path']/'trace.sqlite',spec['workload'],case)
            jobs = list(record['systems']['selectors']) if spec['workload']=='type20' else ['main']
            computed = {}
            for job in jobs:
                replay = require(case,'ncu',job)
                base = root/replay['path']
                launches = counters.ncu(base/'metrics.csv',base/'sass.csv',case['device'])
                check_kernels(root,case,base,launches,record['systems']['selectors'].get(job))
                divisor = (sum(prod(k['grid']) for k in launches)
                           if spec['workload']=='type20' else case['batch'])
                computed[job] = dict(path=replay['path'], launches=launches, distribution=scope(launches,divisor))
            record['compute']=computed
        all_cases.append(record)
    check_digests(spec,selected)
    for record in all_cases:
        case = record['case']
        peers = [r for r in all_cases if (r['case']['device'],r['case']['batch'])==(case['device'],case['batch'])]
        baselines = [r for r in peers if r['case']['variant']=='single' or
                     (r['case'].get('kind')==71 and r['case'].get('requested_length')==0)]
        if len(baselines)==1:
            record['vs_baseline_pct'] = 100*(record['iter_s']/baselines[0]['iter_s']-1)
    tools = {f.stem:json.loads(f.read_text(encoding='utf-8')) for f in root.glob('*-tool.json')}
    return dict(experiment=spec,cases=all_cases,timing_only=timing_only,nvml_active=telemetry(root,spec,all_cases),profilers=tools)


def table(headings, rows, caption):
    header=''.join(f'<th scope="col">{escape(str(name))}</th>' for name in headings)
    lines = []
    for title, *values in rows:
        cells = ''.join(f'<td>{escape(str(value))}</td>' for value in values)
        lines.append(f'<tr><th scope="row">{escape(str(title))}</th>{cells}</tr>')
    body = '\n'.join(lines)
    return f'<div class="scroll"><table><caption>{escape(caption)}</caption><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def html(root, path, summary):
    spec = summary['experiment']
    devices = {device['ordinal']:device['name'] for device in spec['devices']}
    rows = summary['cases']
    title = ('Type 20 Edwards Stage1' if spec['workload']=='type20' else 'PRPLL P−1 Stage1') + f" · M{spec['settings']['p']}"
    table1 = table(('设备','配置','batch','设备 ms','全批 iter/s','比基线','MAD iter/s'),
                   [(devices[r['case']['device']],r['case']['variant'],r['case']['batch'],f"{r['device_ms']:.3f}",
                     f"{r['iter_s']:,.0f}",f"{r['vs_baseline_pct']:+.2f}%" if 'vs_baseline_pct' in r else '—',
                     f"{r['mad_iter_s']:,.0f}") for r in rows], '无插桩计时中位数')
    content = [table1]
    if not summary['timing_only']:
        system, mix, kernels = [], [], []
        for record in rows:
            case = record['case']
            label = case['id']
            sys = record['systems']
            pct = [f"{sys['metrics'][name+' [Throughput %]']['mean']:.2f}" for name in counters.GPU_KEYS]
            host_waits = sum(v for api,v in sys['cuda_api'].items() if api.startswith(('cudaEventSynchronize','cuEventSynchronize')))
            stream_waits = sum(v for api,v in sys['cuda_api'].items() if api.startswith(('cudaStreamWaitEvent','cuStreamWaitEvent')))
            system.append((label,f"{sys['busy_pct']:.2f}",f"{sys['overlap_pct']:.2f}",sum(sys['streams'].values()),*pct,host_waits,stream_waits))
            for name, record in record['compute'].items():
                result = record['distribution']
                mix.append((label,name, f"{result['warp_inst']:,.0f}",*(f"{result['pct'].get(group,0):.2f}" for group in ('integer','fp32','memory')),
                            f"{result['fp32_lanes']:,.0f}",f"{result['active_lanes']:.2f}",f"{result['lts__t_bytes.sum']/1024:,.1f}",
                            f"{result['dram__bytes.sum']/1024:,.1f}"))
                for k in record['launches']:
                    label_kernel = k['name'].split('<',1)[0].removeprefix('void ').rsplit('::',1)[-1]
                    lead = [key for key in sorted(k['stalls'],key=k['stalls'].get,reverse=True) if key not in ('selected','not_selected')][:2]
                    kernels.append((label,label_kernel,'×'.join(map(str,k['grid'])),
                                    *(f"{k['counters'][field]:.2f}" if field in k['counters'] else '—' for field in
                                      (counters.ACTIVE,counters.ELIGIBLE,counters.ISSUE,counters.BRANCH,counters.LANES)),', '.join(lead)))
        content.append(table(('配置','GPU 忙时 %','重叠 / 忙时 %','内核次数',*(x+' %' for x in counters.GPU_KEYS),'主机事件等待','流事件等待'),
                             system,'真实并发时间线与 GPU 计数'))
        basis = '按 CTA 归一' if spec['workload']=='type20' else '稳态 step1 按每任务归一'
        content.append(table(('配置','采样阶段','warp 指令','整数 %','FP32 %','访存 %','FP32 lane 指令','有效 lane / 32','L2 KiB','DRAM KiB'),mix,f'动态指令与访存，{basis}'))
        content.append(table(('配置','内核','grid','活跃 warp %','eligible warp','issue %','分支一致 %','有效 lane / 32','主要停顿'),kernels,'单内核重放中的调度'))
    settings = escape(json.dumps(spec['settings'], ensure_ascii=False))
    active = summary['nvml_active']
    board = ', '.join(f"{d['name']} {active[d['uuid']]}" for d in spec['devices'] if d['uuid'] in active)
    version = escape(spec['version'])
    dll = spec['binaries_and_inputs']['bin/ecm_cuda.dll'][:12]
    try:
        data_link = os.path.relpath(root/'summary.json',path.parent).replace(os.sep,'/')
    except ValueError:
        data_link = (root/'summary.json').as_uri()
    method = ('Edwards 主循环处理的 NAF 列数乘曲线数。单流、同步双流和异步双流通过隔离 tune 行固定。' if spec['workload']=='type20' else
              'P−1 主循环的指数步数乘并发任务数。batch 2 使用同一 CUDA context 的两个独立 PRPLL 状态和两条流。'
              'Graph 16，重复位模式 0xb269，预热 512 步。CUDA event 计时排除生产 Gerbicz 块校验。')
    markup = f'''<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>
body{{margin:0;background:#f3f7f8;color:#172b38;font:16px/1.6 system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:2rem 1rem}}
h1{{line-height:1.18}}.scroll{{overflow-x:auto;margin:1rem 0;border:1px solid #cedde1;background:white;border-radius:.4rem}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9rem}}caption{{padding:.65rem;text-align:left;font-weight:bold}}
th,td{{text-align:left;white-space:nowrap;padding:.4rem .6rem;border-top:1px solid #cedde1}}thead{{background:#e8f0f2}}
code{{overflow-wrap:anywhere}}a{{color:#12617c}}</style></head><body><main>
<h1>{escape(title)}</h1><p>{version} · CUDA DLL SHA-256 <code>{dll}</code></p>
{''.join(content)}
<h2>计时边界与证据</h2><p>{method} 吞吐量只使用无插桩设备计时。Systems 保留并发。Compute 重放用于逐内核归因。</p>
<p>Systems 的 overlap 分母为 GPU 忙时。eligible 为每调度器每活跃周期平均可发射的 warp 数。有效 lane 为谓词开启的线程数除以 warp 指令数。</p>
<p>参数 <code>{settings}</code></p><p>GPU 利用率至少 80% 的 NVML 样本 <code>{escape(board or '无')}</code></p>
<p><a href="{escape(data_link,quote=True)}">汇总 JSON 和样本路径</a></p></main></body></html>'''
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(markup,encoding='utf-8')


def build(root, output, timing_only):
    summary = summarize(root,timing_only)
    json_file(root/'summary.json',summary)
    print(root/'summary.json')
    if output:
        html(root,output.resolve(),summary)
        print(output.resolve())
