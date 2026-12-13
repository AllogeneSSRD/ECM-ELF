"""Replay PARAM3 on the exact primes of the AM / 7/25 comparison."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean, stdev
from plane_panel import run

ROOT = Path(__file__).resolve().parents[2] / "data/experiments/plane_isogeny"


def batch(pairs, bound):
    code = 'read("pari_sweep.gp");\n'
    code += f"v={pairs};\n"
    code += (
        "for(i=1,#v,q=v[i][1];s=v[i][2];m=pari_curve(5,s,q);"
        'if(!#m || !ellisoncurve(m[1],m[2]),error("invalid PARAM3"));'
        f"h=mt_hit(m[1],m[2],{bound},{100*bound});"
        'if(h[1]%4 || h[1]%h[2],error("order mismatch"));'
        'print(q,",",s,",",h[1],",",h[2],",",h[3]))'
    )
    return [list(map(int, line.split(","))) for line in run(code).splitlines()]


def compare(bits, reps, bound):
    with (ROOT / f"twist_{bits}_{reps}.csv").open() as source:
        data = list(csv.DictReader(source))
    assert len(data) == 12*reps == len({row["q"] for row in data})
    rng = Random(20261213 + bits)
    pairs = [[int(row["q"]), rng.randrange(1, 2**32)] for row in data]
    chunks = [pairs[i:i+64] for i in range(0,len(data),64)]
    with ThreadPoolExecutor(6) as pool:
        rows = [r for block in pool.map(lambda group: batch(group,bound),chunks) for r in block]
    assert [r[:2] for r in rows] == pairs
    path = ROOT / f"param3_{bits}_{reps}.csv"
    text = "q,sigma,n,r,hit\n" + "".join(",".join(map(str, r))+"\n" for r in rows)
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    print(bits, "B1",bound,"B2",100*bound,"N",len(rows),flush=True)
    hits = [r[-1] for r in rows]
    for name in ["AM","7/25","param3"]:
        ref = hits if name=="param3" else [int(r["hit_"+name]) for r in data]
        diff = [int(x>0)-int(y>0) for x,y in zip(hits,ref)]
        total = sum(x>0 for x in ref)
        print(name, "S1",ref.count(2),"S2 only",ref.count(1),"total",total,
              "rate",total/len(ref),"param3/ref",sum(x>0 for x in hits)/total,
              "wins",diff.count(1),"losses",diff.count(-1),"delta",mean(diff),
              "halfwidth",1.96*stdev(diff)/len(diff)**0.5,flush=True)


if __name__ == "__main__":
    compare(45,2048,4096)
    compare(80,64,50000)
