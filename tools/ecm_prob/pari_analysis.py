"""Pool independent prime/seed panels and invert the existing Stage 1 model."""

from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from functools import cache
import json
import math
from pathlib import Path
import random

import model
import rho
from pari_sweep import count_rows, write_json


def quantile(samples, q):
    ordered = sorted(samples)
    position = q*(len(ordered)-1)
    left = int(position)
    return ordered[left]+(position-left)*(ordered[math.ceil(position)]-ordered[left])


def confidence(samples):
    return [quantile(samples, q) for q in (0.025, 0.975)] if samples else [None, None]


def calibrator(exposures):
    """Monotone inverse of the exposure-weighted Stage 1 curves."""
    scales = [(b1, 2**(bits-0.5), count) for (bits,b1),count in sorted(exposures.items())]
    if len(scales) == 1:
        b1, n, _ = scales[0]

        @cache
        def single_case(fraction):
            return math.exp(model.fit_delta(fraction,b1,n,iters=45)) if 0 < fraction < 1 else None

        return single_case
    total = sum(exposures.values())
    first, step = -20, 0.005
    grid = [sum(weight*rho.stage1_prob(b1,n,first+i*step) for b1,n,weight in scales)/total
            for i in range(12001)]

    def to_d(fraction):
        if not 0 < fraction < 1:
            return None
        index = bisect_left(grid, fraction)
        if not 0 < index < len(grid):
            return None
        offset = (fraction-grid[index-1])/(grid[index]-grid[index-1])
        return math.exp(first+(index-1+offset)*step)

    return to_d


def panel_samples(directory, manifest, counts, families, prior_primes):
    actual = {(panel["bits"],panel["replicate"]): panel["totals"] for panel in counts["panels"]}
    expected = {(panel["bits"],panel["replicate"]) for panel in manifest["panels"]}
    if len(actual)!=len(expected) or len(actual)!=len(counts["panels"]) or actual.keys()!=expected:
        raise ValueError("counts do not match the measurement manifest")
    indices = [manifest["families"].index(family) for family in families]
    panels = defaultdict(list)
    removed = 0
    for panel in manifest["panels"]:
        bits = panel["bits"]
        observed = actual[bits,panel["replicate"]]
        duplicates = prior_primes.intersection(panel["primes"]["1"]+panel["primes"]["7"])
        if duplicates:
            filename = f"{bits}_{panel['replicate']:03d}.txt"
            raw = (directory/filename).read_text(encoding="utf-8").splitlines()
            observed = count_rows(raw,panel,manifest["families"],exclude=duplicates)
            removed += len(duplicates)
        blocks = {}
        for residue,primes in panel["primes"].items():
            count = len(primes)-len(duplicates.intersection(primes))
            for j,(b1,b2) in enumerate(panel["bounds"]):
                items = []
                for family,i in zip(families,indices):
                    tried = count*len(panel["rosters"][family])
                    one,two,bad = observed[residue][i][j]
                    if not 0 <= one <= two <= tried-bad <= tried:
                        raise ValueError("invalid panel totals")
                    items.append((one,two,bad,tried))
                blocks[bits,b1,b2,residue] = items
        panels[bits].append(blocks)
    return panels, removed


def sum_rows(rows):
    return [list(map(sum,zip(*values))) for values in zip(*rows)]


def summarize_scope(panels, families, keys, residue, draws, rng):
    exposures = Counter()
    strata = []
    for rows in panels.values():
        group = []
        for values in rows:
            selected = []
            for key in keys:
                if key in values:
                    selected.append(values[key])
                    exposures[key[:2]] += values[key][0][3]
            if selected:
                group.append(sum_rows(selected))
        if group:
            strata.append(group)
    to_d = calibrator(exposures)
    totals = sum_rows(row for group in strata for row in group)
    boot = []
    if all(len(group)>1 for group in strata):
        for _ in range(draws):
            boot.append(sum_rows(row for group in strata for row in rng.choices(group,k=len(group))))
    base = families.index("am")

    def rate(row, stage):
        return row[stage]/(row[3]-row[2]) if row[3]>row[2] else None

    def assess(sample, idx):
        return [rate(sample[idx],0),rate(sample[idx],1)]

    curves = {}
    for index,family in enumerate(families):
        one,two,bad,tried = totals[index]
        f1,f12 = assess(totals,index)
        curve = {"attempts":tried,"valid":tried-bad,"bad":bad,"stage1_hits":one,"stage12_hits":two,
                 "stage1":f1,"stage12":f12,"D_eff":to_d(f1) if f1 is not None else None}
        for stage,key in enumerate(("stage1","stage12")):
            paired = [(rate(s[index],stage),rate(s[base],stage)) for s in boot]
            paired = [(a,b) for a,b in paired if a is not None and b is not None]
            curve[key+"_ci"] = confidence([a for a,_ in paired])
            curve[key+"_delta_ci"] = confidence([a-b for a,b in paired])
            if stage==0:
                ratios = [(to_d(a),to_d(b)) for a,b in paired]
                curve["D_eff_ratio_ci"] = confidence([a/b for a,b in ratios if a is not None and b is not None])
                curve["D_eff_ci"] = [to_d(f) if f is not None else None for f in curve[key+"_ci"]]
        curves[family] = curve
    return {"cases":sorted({key[:3] for key in keys}),"residue":residue,"curves":curves}


def analyze(inputs, directory, draws, seed):
    manifests = [json.loads((source/"manifest.json").read_text(encoding="utf-8")) for source in inputs]
    families = [name for name in manifests[0]["families"] if all(name in m["families"] for m in manifests)]
    multiplier = manifests[0]["multiplier"]
    if any(m["multiplier"]!=multiplier for m in manifests):
        raise ValueError("merge requires the same scalar multiplier across measurements")
    panels, sources, prior_primes = {}, [], set()
    prior_seeds = {family:set() for family in families}
    for i,(source,manifest) in enumerate(zip(inputs,manifests)):
        counts = json.loads((source/"counts.json").read_text(encoding="utf-8"))
        for family in families:
            seeds = {seed for panel in manifest["panels"] for seed in panel["rosters"][family]}
            if seeds.intersection(prior_seeds[family]):
                raise ValueError(f"merge requires independent {family} seed rosters across runs")
            prior_seeds[family].update(seeds)
        measured, removed = panel_samples(source,manifest,counts,families,prior_primes)
        panels.update({(i,bits):group for bits,group in measured.items()})
        prior_primes.update(p for panel in manifest["panels"] for row in panel["primes"].values() for p in row)
        sources.append({"input":str(source),"seed":manifest["seed"],"overlap_primes_removed":removed})
    conditions = sorted({key for group in panels.values() for rows in group for key in rows})
    cases = sorted({key[:3] for key in conditions})
    rng = random.Random(seed)
    summaries = []
    for selected in [[case] for case in cases]+([cases] if len(cases)>1 else []):
        for residue in ("both","1","7"):
            keys = [key for key in conditions if key[:3] in selected and (residue=="both" or key[3]==residue)]
            summaries.append(summarize_scope(panels,families,keys,residue,draws,rng))

    output = {"families":families,"multiplier":multiplier,"measurements":sources,
              "bootstrap_draws":draws,"bootstrap_seed":seed,
              "groups":summaries}
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/"summary.json",output)
    with (directory/"summary.csv").open("w",encoding="utf-8",newline="") as file:
        fields = ("attempts","valid","bad","stage1_hits","stage12_hits","stage1","stage12","D_eff",
                  "stage1_delta_ci","stage12_delta_ci","D_eff_ci","D_eff_ratio_ci")
        writer = csv.writer(file)
        writer.writerow(("cases","mod8","family",*fields))
        for group in summaries:
            for name,curve in group["curves"].items():
                cases_str = ";".join(":".join(map(str, case)) for case in group["cases"])
                writer.writerow((cases_str,group["residue"],name,*(curve[k] for k in fields)))
    print(directory/"summary.json")


def command(args):
    if args.draws<100:
        raise SystemExit("use at least 100 bootstrap draws")
    if len(args.input)>1 and args.output is None:
        raise SystemExit("use --output for a merged report")
    try:
        analyze(args.input,args.output or args.input[0],args.draws,args.seed)
    except ValueError as error:
        raise SystemExit(str(error)) from None


def add_parser(sub):
    p = sub.add_parser("pari-report", help="pool PARI panels, report D_eff and paired intervals")
    p.add_argument("--input",type=Path,required=True,action="append",help="repeat to merge independent runs")
    p.add_argument("--output",type=Path,help="report directory for merged runs")
    p.add_argument("--draws",type=int,default=4000)
    p.add_argument("--seed",type=int,default=20261201)
    p.set_defaults(func=command)
