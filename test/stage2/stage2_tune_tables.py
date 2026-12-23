"""Read portable tune matrices and write test profiles."""
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools/bench"))
from stage2_tune_matrix import ntt_matrix_lengths as normalize_ntt_matrix


def ntt_matrix_lengths(matrix):
    return normalize_ntt_matrix(matrix, type_names=True)


def summaries(document, kind='sample'):
    if document.get('profile',{}).get('format') not in range(8,31):
        raise ValueError('This reader requires portable profile format 8–30')
    result=[]
    tables=document.get({'sample':'width','ntt':'ntt','parallel':'stage2_parallel'}[kind],{})
    for key, table in ([(None,tables)] if 'matrix' in tables else tables.items()):
        if kind == 'ntt' and key == 'opencl':
            continue
        columns,*rows=ntt_matrix_lengths(table['matrix']) if kind=='ntt' else table['matrix']
        assert len(columns)==len(set(columns))
        for values in rows:
            row={k:v for k,v in zip(columns,values) if v!=''}
            assert len(values)==len(columns)
            if kind=='sample':
                row['target_bits']=int(key)
                row['arithmetic_bits']=row.get('carrier_exponent') or int(key)
                row['execution_path']='resident' if row['fold_resident'] and row['frontier_resident'] else 'host_frontier' if row['fold_resident'] else 'host_fold_frontier'
            elif kind=='ntt':
                if key is not None:row['condition']=int(key)
                row.setdefault('log2_length',row['length'].bit_length()-1)
                if row.get('ntt_type','stage2_convolution')=='stage2_convolution' and 'mean_seconds' not in row:
                    row['mean_seconds']=row['batch']/row['iter_per_s']
                    row['batch_iter_per_s']=1/row['mean_seconds']
            if document['profile']['format']==30:
                assert 'condition' not in row and 'condition' not in document
                row['condition']=0
            elif 'program_version' not in row and document['condition'][str(row['condition'])].get('program_version'):
                row['program_version']=document['condition'][str(row['condition'])]['program_version']
            result.append(row)
    return result


def _literal(value):
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return '['+', '.join(map(_literal, value))+']'
    return repr(value)


def write_profile(path, data, samples, *, summary=None):
    """Keep fixture fields and their order, including intentionally invalid values."""
    tables = [
        ('profile', data['profile']),
        ('device', data['device']),
        ('policy', {k: v for k, v in data['policy'].items() if k != 'environment'}),
        ('policy.environment', data['policy']['environment']),
    ]
    tables.extend((f'ecm.sample_{i}', row) for i, row in enumerate(samples))
    if summary is None:
        summary = dict(data['summary'], measured=len(samples))
    tables.append(('summary', summary))
    lines = []
    for name, fields in tables:
        lines.append(f'\n[{name}]\n')
        lines.extend(f'{key} = {_literal(value)}\n' for key, value in fields.items())
    path.write_text(''.join(lines), encoding='utf-8')
