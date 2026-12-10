"""Extract clock-domain counters and verify dynamic SASS against raw exports."""

from collections import Counter, defaultdict
import csv
import re
import sqlite3
from statistics import fmean, median
import sys

from workloads import HERE, PROBE_RANGE

sys.path.insert(0, str(HERE.parents[1]))
from summarize_stage1_profile import union_ns

OPCODE = re.compile(r'^\s*(?:@!?\w+\s+)?([A-Z][A-Z0-9.]*)\b')
CRT_INVERSE = re.compile(r'crt32::inverse<[^>]+>, \(bool\)0, \(bool\)[01], \(bool\)([01])')
SECTIONS = ('SpeedOfLight', 'Occupancy', 'SchedulerStats', 'WarpStateStats', 'InstructionStats', 'SourceCounters')
METRICS = ('lts__t_bytes.sum', 'dram__bytes.sum', 'smsp__inst_issued.sum')
ISSUE = 'smsp__issue_active.avg.pct_of_peak_sustained_active'
ELIGIBLE = 'smsp__warps_eligible.avg.per_cycle_active'
ACTIVE = 'sm__warps_active.avg.pct_of_peak_sustained_active'
BRANCH = 'smsp__sass_average_branch_targets_threads_uniform.pct'
LANES = 'smsp__thread_inst_executed_pred_on_per_inst_executed.ratio'
GPU_KEYS = ('SM Issue', 'SMs Active', 'Compute Warps in Flight', 'Tensor Active', 'DRAM Read Bandwidth', 'DRAM Write Bandwidth')

OP_GROUPS = {
    'fp32': ('FADD','FFMA','FMUL','FMNMX','FSET'),
    'tensor': ('IMMA','HMMA','BMMA','DMMA','MMA'),
    'memory': ('LD','ST','ATOM','RED','ULDC'),
    'warp_sync': ('SHFL','VOTE','MATCH','BAR','WARPSYNC','MEMBAR','DEPBAR'),
    'control': ('BRA','CALL','RET','EXIT','BSSY','BSYNC','JMP','BRX','YIELD','NOP'),
    'integer': ('IADD','IMAD','IMUL','ISETP','ISET','LEA','LOP','PLOP','POPC','FLO','SEL','SHF','SHL','SHR','BMSK','BFE','BFR','BREV'),
}


def op_group(op):
    base = op.split('.')[0]
    if base in ('MOV','UMOV','PRMT','UPRMT','S2R','S2UR','CS2R','R2UR','R2P','P2R') or '.MOV.' in op:
        return 'move_permute'
    for group, prefixes in OP_GROUPS.items():
        if base.startswith(prefixes):
            return group
    if base.startswith('U'):
        return 'uniform'
    return 'sfu' if base=='MUFU' else 'other'


def distribution(path):
    kernels = []
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.reader(file):
            if not row:
                continue
            if row[0]=='Kernel Name':
                warps, lanes, groups = Counter(), Counter(), Counter()
                kernels.append(dict(name=row[1], opcodes=warps, lane_opcodes=lanes, groups=groups))
            elif row[0]=='Address':
                cols = [row.index(name) for name in ('Instructions Executed','Predicated-On Thread Instructions Executed')]
            elif row[0].startswith('0x') and (op:=OPCODE.match(row[1])):
                warp, lane = (row[i].replace(',','') for i in cols)
                if warp.isdecimal() and int(warp):
                    warps[op[1]] += int(warp)
                    lanes[op[1]] += int(lane) if lane.isdecimal() else 0
                    groups[op_group(op[1])] += int(warp)
    return kernels


def signature(name):
    # The raw page can omit namespace and demangler type annotations, while
    # the SASS page and CUPTI trace retain them. Keep template argument values.
    head = name.split('>(',1)[0] if '>(' in name else name.split('(',1)[0]
    head = re.sub(r'\((?:unsigned\s+)?(?:int|bool|long(?:\s+long)?)\)', '', head)
    return re.sub(r'\s+|\b\w+::', '', head)


def ncu(raw, sass, device):
    with raw.open(encoding='utf-8-sig', newline='') as file:
        table = list(csv.reader(file))
    header = next(i for i,row in enumerate(table) if row and row[0]=='ID')
    names, unit_row = table[header:header+2]
    units = dict(zip(names, unit_row))
    rows = [dict(zip(names,row)) for row in table[header+2:] if row and row[0].isdecimal()]
    out = []
    for ops, row in zip(distribution(sass), rows, strict=True):
        if signature(ops['name'])!=signature(row['Kernel Name']) or int(row['Device'])!=device:
            raise ValueError(f'Raw CSV and SASS refer to different kernels or wrong CUDA device: {raw}')
        found = {}
        stalls = {}
        for key, number in row.items():
            if not key or not number or not re.fullmatch(r'\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?',number):
                continue
            value = float(number.replace(',',''))
            if '_warps_issue_stalled_' in key and key.endswith('_per_issue_active.ratio'):
                stalls[key.split('_warps_issue_stalled_')[1].split('_per_issue_')[0]]=value
            if key in METRICS or key in (ISSUE,ELIGIBLE,ACTIVE,BRANCH,LANES,'smsp__inst_executed.sum',
                                         'gpu__time_duration.sum','launch__registers_per_thread') or key.startswith('sm__pipe_'):
                if key in ('lts__t_bytes.sum','dram__bytes.sum'):
                    value *= {'byte':1,'Kbyte':1e3,'Mbyte':1e6,'Gbyte':1e9,'Tbyte':1e12}[units[key]]
                if key=='gpu__time_duration.sum':
                    value *= {'ns':1,'us':1e3,'ms':1e6,'s':1e9}[units[key]]
                found[key]=value
        counts = sum(ops['opcodes'].values())
        # Hardware total and patched source counts can differ slightly. Catch
        # wrong launch/column alignment without treating counters as exact equals.
        recorded = found.get('smsp__inst_executed.sum',0)
        if not counts or not recorded or abs(counts/recorded-1)>.01 or any(k not in found for k in (*METRICS,ISSUE,ELIGIBLE)):
            raise ValueError(f'Incomplete or inconsistent instruction counters for {ops["name"]}: {raw}')
        if not any(op.split('.')[0] in ('BRA','BRX','JMP') for op in ops['opcodes']):
            found.pop(BRANCH, None)
        out.append(dict(**ops, counters=found, stalls=stalls, warp_inst=counts, stream=int(row['Stream']),
                        grid=tuple(map(int,re.findall(r'\d+',row['Grid Size']))),
                        block=tuple(map(int,re.findall(r'\d+',row['Block Size'])))))
    if not out:
        raise ValueError(f'No captured kernel rows: {raw}')
    return out


def crt_stage(name):
    if 'crt32::forward<' in name:
        return 'forward'
    if match:=CRT_INVERSE.search(name):
        return 'fused_inverse' if match[1]=='1' else 'product_inverse'
    return 'other'


def sys_capture(path, workload, case):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        found = db.execute('SELECT id FROM TARGET_INFO_GPU WHERE replace(lower(uuid),\'-\',\'\')=?',(case['uuid'],)).fetchall()
        if len(found)!=1:
            raise ValueError(f'Cannot identify GPU {case["uuid"]} in {path}')
        [gpu] = [x['id'] for x in found]
        kernels = db.execute('''SELECT k.start,k.end,k.streamId AS stream,ds.value AS demangled,ms.value AS mangled,
              ss.value AS name,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds ds ON ds.id=k.demangledName
              LEFT JOIN StringIds ms ON ms.id=k.mangledName JOIN StringIds ss ON ss.id=k.shortName
              WHERE k.deviceId=? ORDER BY k.start''',(gpu,)).fetchall()
        selectors = {}
        if workload=='pm1':
            bounds = db.execute('''SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
                                    WHERE n.text=? OR s.value=?''',(PROBE_RANGE,PROBE_RANGE)).fetchall()
            if len(bounds)!=1 or bounds[0]['end'] is None:
                raise ValueError(f'Missing closed NVTX main loop range: {path}')
            lo,hi = bounds[0]
            main = [k for k in kernels if lo<=k['start'] and k['end']<=hi]
        else:
            grouped = defaultdict(list)
            for kernel in kernels:
                grouped[kernel['stream']].append(kernel)
            main = []
            for seq in grouped.values():
                inverses = [i for i,k in enumerate(seq) if 'crt32::inverse<' in k['demangled']]
                if not inverses:
                    continue
                first = inverses[0]-1
                if first<0 or crt_stage(seq[first]['demangled'])!='forward':
                    raise ValueError(f'Cannot isolate Type 20 main loop: {path}')
                main.extend(seq[first:inverses[-1]+1])
            main.sort(key=lambda k:k['start'])
            for kernel in main:
                stage = crt_stage(kernel['demangled'])
                if stage=='other' or stage in selectors:
                    continue
                symbol = kernel['mangled']
                if not symbol:
                    raise ValueError(f'Missing mangled CUDA symbol for {stage}: {path}')
                launch_skip = sum(k['mangled']==symbol and k['start']<kernel['start'] for k in kernels)
                # Odd groups can race for the first launch. Accept either first-grid
                # signature of this phase while checking the exact kernel symbol.
                grids = {tuple(k['grid'+axis] for axis in 'XYZ') for k in main if k['mangled']==symbol and
                         k['gridY']==kernel['gridY'] and abs(k['gridX']-kernel['gridX'])<=1}
                selectors[stage] = dict(symbol=symbol, name=kernel['demangled'], skip=launch_skip, grids=sorted(grids),
                                        block=[kernel['block'+axis] for axis in 'XYZ'])
            expected = {'forward','product_inverse'}
            if case['row']['dataflow']:
                expected.add('fused_inverse')
            if selectors.keys()!=expected:
                raise ValueError(f'Missing Type 20 kernel phase in {path}: {selectors.keys()}')
        if not main:
            raise ValueError(f'Missing main loop kernels for {case["id"]}: {path}')
        lo, hi = min(k['start'] for k in main), max(k['end'] for k in main)
        spans, per_kernel = defaultdict(list), defaultdict(lambda:dict(launches=0, duration_ns=0, ctas=0))
        for k in main:
            spans[k['stream']].append((k['start'],k['end']))
            key = (f"{crt_stage(k['demangled'])}: {k['name']}" if workload=='type20' else k['name'])
            item = per_kernel[key]
            item['launches']+=1
            item['duration_ns']+=k['end']-k['start']
            item['ctas']+=k['gridX']*k['gridY']*k['gridZ']
        expected_streams = case['batch'] if workload=='pm1' else (1 if case['variant']=='single' else 2)
        if len(spans)!=expected_streams:
            raise ValueError(f'Expected {expected_streams} CUDA streams in {path}, found {len(spans)}')
        total = union_ns([interval for stream in spans.values() for interval in stream])
        overlap = sum(union_ns(s) for s in spans.values())-total
        gpu_data = defaultdict(list)
        for key,value in db.execute('''SELECT t.metricName,m.value FROM GPU_METRICS m JOIN TARGET_INFO_GPU_METRICS t
                    USING (typeId,metricId) WHERE m.timestamp BETWEEN ? AND ?''',(lo,hi)):
            gpu_data[key].append((int(value)&0xffffffff)/1e6 if key.endswith('[MHz]') else value)
        if not all(name+' [Throughput %]' in gpu_data for name in GPU_KEYS):
            raise ValueError(f'Missing Ada GPU hardware counters in {path}; check GPU metric set and permissions')
        apis = dict(db.execute('''SELECT s.value,count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
               WHERE r.start<? AND r.end>? GROUP BY r.nameId''',(hi,lo)))
    return dict(span_ns=hi-lo, busy_pct=100*total/(hi-lo), overlap_pct=100*overlap/total,
                streams={k:len(v) for k,v in spans.items()}, kernels=per_kernel, cuda_api=apis, selectors=selectors,
                metrics={name:dict(mean=fmean(v), median=median(v), p95=sorted(v)[int((len(v)-1)*.95)], samples=len(v))
                         for name,v in gpu_data.items()})
