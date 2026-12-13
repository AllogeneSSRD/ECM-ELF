"""Layout-aware portable tune matrices. Full receipts stay in the original JSONL."""
import json
import math
import re
from pathlib import Path
from datetime import datetime, timezone

SHAPE = ('condition', 'target_bits', 'arithmetic_bits', 'carrier_exponent', 'modulus_kind',
         'b1', 'b2', 'd', 'groot_balanced', 'groot_subtree', 'fold_resident', 'frontier_resident', 'execution_path',
         'giant_chunk_points', 'giant_chain_min', 'giant_force_ladder', 'giant_tail_balance', 'giant_chain_block', 'baby_coop', 'giant_coop', 'seed_coop', 'reduce_coop', 'reduce_threads', 'reduce_kernel')
PHASES = ('shape', 'setup', 'baby', 'ftree', 'main_setup', 'inverse_setup',
          'giant_loop', 'descent', 'accum', 'finalize')
KEEP = set(SHAPE) | {'program_version', 'updated_at', 'p', 'source', 'benchmark_kind', 'verified', 'repeats', 'mean_seconds',
    'stddev_seconds', 'required_free_bytes', 'preferred_order', 'validation_count',
    'validation_max_relative_error', 'giant_seconds', 'gtrees_seconds', 'fold_seconds',
    'model_relative_error_allowance', 'point_check_seconds'} | {f'phase_{p}_seconds' for p in PHASES}


def matrix_column_order(section='ecm'):
    path=Path(__file__).resolve().parents[2]/'src/common/stage2/planning/tune_columns.def'
    result={'ecm':[], 'ntt':[]}
    for line in path.read_text(encoding='utf-8').splitlines():
        line=line.strip()
        if not line or line.startswith('//'):continue
        match=re.fullmatch(r'ECM_STAGE2_TUNE_(NTT_)?COLUMN\(([a-z_][a-z_0-9]*)\)',line)
        if not match:raise ValueError('Invalid shared tune column definition')
        columns=result['ntt' if match[1] else 'ecm']
        if match[2] in columns:raise ValueError('Duplicate shared tune column')
        columns.append(match[2])
    return tuple(result[section])

COLUMN_ORDER=matrix_column_order()
NTT_COLUMN_ORDER=matrix_column_order('ntt')

def matrix_row_order():
    path=Path(__file__).resolve().parents[2]/'src/common/stage2/planning/tune_rows.def'
    result={'ecm':[], 'ntt':[]}
    for line in path.read_text(encoding='utf-8').splitlines():
        line=line.strip()
        if not line or line.startswith('//'):continue
        match=re.fullmatch(r'ECM_STAGE2_TUNE_(ECM|NTT)_ROW\(([a-z_][a-z_0-9]*),\s*(integer|optional_integer|string|optional_string)\)',line)
        if not match:raise ValueError('Invalid shared tune row definition')
        keys=result[match[1].lower()]
        if any(name==match[2] for name,_ in keys):raise ValueError('Duplicate tune row sort key')
        keys.append((match[2],match[3]))
    if not all(result.values()):raise ValueError('Missing tune row sort definition')
    return {name:tuple(keys) for name,keys in result.items()}

ROW_ORDER=matrix_row_order()

STAGE1_NTT_NAMES = {0: "stage1_linear", 1: "stage1_weighted", 13: "stage1_crt13",
                    20: "stage1_crt20", 21: "stage1_crt21"}


def ntt_type_name(value):
    return STAGE1_NTT_NAMES.get(value, str(value))


def length_in_points(value):
    if isinstance(value, str) and re.fullmatch(r"[0-9]+[Kk]", value):
        return int(value[:-1]) * 1024
    return int(value)


def ntt_matrix_lengths(matrix, *, type_names=False):
    """Return lengths in points and optionally translate Stage1 IDs for display."""
    columns, *rows = matrix
    index = columns.index("length")
    type_index = columns.index("ntt_type") if type_names and "ntt_type" in columns else None
    normalized = [columns]
    for cells in rows:
        row = cells.copy()
        if row[index] != "":
            row[index] = length_in_points(row[index])
        if type_index is not None:
            row[type_index] = ntt_type_name(row[type_index])
        normalized.append(row)
    return normalized


def matrix_row_key(row,section='ecm'):
    return tuple(ntt_type_name(min(row.get('pm1_type', 1), 1) if row.get('pm1_type') else row[name])
                 if name == 'ntt_type' and isinstance(row.get(name), int) else
                 str(row.get(name,'')) if kind in ('string','optional_string') else
                 int(row.get(name,0) or 0) if kind=='optional_integer' else
                 length_in_points(row[name]) if name=='length' else int(row[name])
                 for name,kind in ROW_ORDER[section])

def utc_updated_at(nanoseconds):
    seconds,fraction=divmod(int(nanoseconds),1_000_000_000)
    return datetime.fromtimestamp(seconds,timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')+f'.{fraction:09d}Z'

def merge_provenance(target, source):
    a,b=target.get('updated_at',''),source.get('updated_at','')
    if b>a or (b==a and not target.get('program_version')):
        for k in ('program_version','updated_at','env_giant_seed_coop','env_s4_coop_reduce','env_s4_coop_tpb','env_s4_coop_kernel'):
            if k in source:target[k]=source[k]
            else:target.pop(k,None)

def validate_provenance(row):
    version=row.get('program_version','')
    if not isinstance(version,str) or len(version)>256:raise ValueError('Invalid source version')
    time=row.get('updated_at','')
    if time:
        if not isinstance(time,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{9}Z',time):
            raise ValueError('updated_at requires UTC nanosecond format')
        datetime.strptime(time[:19],'%Y-%m-%dT%H:%M:%S')


def literal(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return str(value).lower()
    if not math.isfinite(value):
        raise ValueError('Non-finite tune value')
    return repr(value)


def sample_groot_layout(row):
    if 'groot_balanced' in row:
        value = int(row['groot_balanced'])
        if value not in (0, 1):
            raise ValueError('Invalid G-root layout')
        return value
    # Historical rows predate automatic NTT-cliff selection. Infer their actual
    # legacy policy rather than relabeling them with the new planner.
    d = int(row['d'])
    if d < 6:
        raise ValueError('Invalid D')
    n, phi, prime = d, d, 2
    while prime * prime <= n:
        if n % prime == 0:
            phi -= phi // prime
            while n % prime == 0:
                n //= prime
        prime += 1
    if n > 1:
        phi -= phi // n
    bits = int(row.get('arithmetic_bits') or row.get('carrier_exponent') or row['target_bits'])
    return int((bits + 63) // 64 > 128 and (int(row['b2']) // d + 2) // (phi // 2) >= 4)


def aggregate(samples, *, fresh=True):
    groups = {}
    for original in samples:
        row = {k:v for k,v in original.items() if k in KEEP}
        row['groot_balanced'] = sample_groot_layout(original)
        row.setdefault('groot_subtree', 0)
        row['giant_tail_balance'] = int(original.get('giant_tail_balance',0))
        row['giant_chain_block'] = int(original.get('giant_chain_block',64))
        row['baby_coop']=int(original.get('baby_coop',0))
        row['giant_coop']=int(original.get('giant_coop',0))
        row['seed_coop']=int(original.get('seed_coop',0))
        for k in ('reduce_coop','reduce_threads','reduce_kernel'):row[k]=int(original.get(k,0))
        m,t,v=(row[k] for k in ('reduce_coop','reduce_threads','reduce_kernel'))
        if m not in (0,32,255) or (m==32 and (t not in (64,96,128) or v not in (1,2,3,4))) or (m!=32 and (t or v)):
            raise ValueError('Invalid S4 backend')
        if m==32 and (int(row['arithmetic_bits'])<=8192 or row['modulus_kind']=='mersenne'):
            raise ValueError('Unsupported cooperative S4 width/modulus')
        if any(type(original.get(k,0)) is not int for k in ('baby_coop','giant_coop','seed_coop')):
            raise ValueError('Point backend must be an integer')
        if row['baby_coop'] not in (0,32,255) or row['giant_coop'] not in (0,16,32,255) or row['seed_coop'] not in (0,32,255):
            raise ValueError('Invalid point backend')
        if any(row[k] not in (0,255) for k in ('baby_coop','giant_coop','seed_coop')) and int(row['arithmetic_bits'])<=8192:
            raise ValueError('Unsupported cooperative arithmetic width')
        if 'point_check_seconds' in row and not (math.isfinite(row['point_check_seconds']) and row['point_check_seconds']>=0):
            raise ValueError('Invalid point startup check time')
        if row['giant_tail_balance'] not in (0,1) or row['giant_chain_block'] not in (32,64):
            raise ValueError('Invalid point policy')
        if not row.get('updated_at') and original.get('runtime_completed_ns'):
            row['updated_at']=utc_updated_at(original['runtime_completed_ns'])
        validate_provenance(row)
        if row['source'] == 'measured':
            row['verified'] = 1
        if 'required_free_bytes' in row and (type(row['required_free_bytes']) is not int or row['required_free_bytes']<=0):
            raise ValueError('Invalid Stage2 memory requirement')
        if not original.get('runtime_probe', 1):
            row['preferred_order'] = original.get('runtime_completed_ns', 0)
        key = tuple(row.get(k) for k in SHAPE) + (row.get('benchmark_kind') == 'runtime_save',)
        if key not in groups:
            groups[key] = row
            continue
        old = groups[key]
        if old['source']!='measured':
            groups[key]=row
            continue
        if row['source']!='measured':
            continue
        if not fresh:
            memory = max(old.get('required_free_bytes',0),row.get('required_free_bytes',0))
            order = max(old.get('preferred_order',0),row.get('preferred_order',0))
            if (row['repeats'],row.get('updated_at',''))>(old['repeats'],old.get('updated_at','')):
                groups[key] = old = row
            if memory:
                old['required_free_bytes'] = memory
            if order:
                old['preferred_order'] = order
            continue
        n, m = old['repeats'], row['repeats']
        delta = row['mean_seconds']-old['mean_seconds']
        m2 = (n-1)*old['stddev_seconds']**2+(m-1)*row['stddev_seconds']**2+delta**2*n*m/(n+m)
        if 'point_check_seconds' in row and 'point_check_seconds' not in old:old['point_check_seconds']=0.
        for k in old.keys() & row.keys():
            if k.endswith('_seconds') and k != 'stddev_seconds':
                old[k] += (row[k]-old[k])*m/(n+m)
        old.update(repeats=n+m, stddev_seconds=math.sqrt(max(0, m2/(n+m-1))))
        if 'required_free_bytes' in row:
            old['required_free_bytes']=max(old.get('required_free_bytes',0),row['required_free_bytes'])
        order = max(old.get('preferred_order',0),row.get('preferred_order',0))
        if order:
            old['preferred_order'] = order
        checks = old.get('validation_count',0)+row.get('validation_count',0)
        if checks:
            old['validation_count'] = checks
            old['validation_max_relative_error'] = max(old.get('validation_max_relative_error',0),
                                                       row.get('validation_max_relative_error',0))
        merge_provenance(old,row)
    return list(groups.values())


def hydrate_point_backends(row,condition):
    bits=int(row.get('arithmetic_bits') or row.get('carrier_exponent') or row['target_bits'])
    for key in ('baby_coop','giant_coop'):
        if key not in row:
            row[key]=255 if int(condition.get('env_'+key,0)) and 8192<bits<=16384 else 0
    if 'seed_coop' not in row:row['seed_coop']=255 if int(condition.get('env_giant_seed_coop',0)) else 0
    if 'reduce_coop' not in row:
        possible=8192<bits<=16384 and (row['modulus_kind']!='mersenne' or not int(condition.get('env_s4_mersenne',1)))
        row['reduce_coop']=255 if int(condition.get('env_s4_coop_reduce',0)) and possible else 0
    row.setdefault('reduce_threads',0);row.setdefault('reduce_kernel',0)


def write_profile(conditions, samples):
    lines = ['# Stage2 mean timings; identical parameters share one repeated measurement row.',
             '[profile]', 'format = 16', 'unit = "full_stage2"']
    canonical=[];remap={};prepared=[]
    for i,c in enumerate(conditions):
        condition={k:v for k,v in c.items() if k not in ('program_version','updated_at','env_giant_seed_coop','env_s4_coop_reduce','env_s4_coop_tpb','env_s4_coop_kernel')}
        if condition not in canonical:canonical.append(condition)
        remap[i]=canonical.index(condition)
    for s in samples:
        row=dict(s);old=int(row['condition'])
        if not row.get('program_version') and conditions[old].get('program_version'):
            row['program_version']=conditions[old]['program_version']
        hydrate_point_backends(row,conditions[old])
        row['condition']=remap[old];prepared.append(row)
    for i,condition in enumerate(canonical):
        lines += [f'\n[condition.{i}]']
        lines += [f'{k} = {literal(v)}' for k,v in sorted(condition.items())]
    widths = {}
    for s in aggregate(prepared,fresh=False):
        widths.setdefault(s['target_bits'], []).append(s)
    omit = {'target_bits','arithmetic_bits','p','execution_path'}
    for width, rows in sorted(widths.items()):
        names = (set().union(*(r.keys() for r in rows)) | {'program_version','updated_at'})-omit
        columns = [k for k in COLUMN_ORDER if k in names]+sorted(names-set(COLUMN_ORDER))
        rows.sort(key=matrix_row_key)
        matrix = [[literal(c) for c in columns]]+[[literal(r.get(c,'')) for c in columns] for r in rows]
        col_widths = [max(len(r[i]) for r in matrix) for i in range(len(columns))]
        lines += [f'\n[width.{width}]', 'matrix = [']
        lines += ['    ['+', '.join(v.rjust(w) for v,w in zip(row,col_widths))+'],' for row in matrix]
        lines += [']']
    return '\n'.join(lines)+'\n'
