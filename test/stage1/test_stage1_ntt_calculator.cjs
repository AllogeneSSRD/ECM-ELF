"use strict";

const assert = require("node:assert/strict");
const calculator = require("../../docs/web/stage1-ntt-calculator-model.js");

const defaults = {
    type: 20, curve: "edwards", bits: 20058, length: 768, curves: 512, window: 8, b1: 128, lcm: 1,
    convolution: "weighted", builder: "cpu", builderBytes: null, extraTables: null, prpllExtra: null,
    fusion: "auto", streams: 1, extraPasses: 0, goldFused: false, prpllPlan: null, projective: false,
    columns: null, nonzero: null,
};
const calculate = options => calculator.calculate({ ...defaults, ...options });

// Type 20 single-stream rows in colab/T4/tune-T4.toml.
const wide = calculate();
assert.equal(wide.shape.path, "separate");
assert.equal(wide.shape.bpw, 27);
assert.equal(wide.scalar.columns, 187);
assert.equal(wide.scalar.nonzero, 21);
assert.equal(wide.memory.entries, 64);
assert.equal(wide.memory.dictionary, 1134034944);
assert.equal(wide.memory.planned, 1163373940);
assert.equal(wide.iteration.hotSpectra, 9 * 1024 ** 2);
assert.equal(wide.iteration.steps[1].dictionaryRead, 4 * 8 * 768);
assert.equal(wide.iteration.steps[0].square, 3);
assert.equal(wide.iteration.steps[0].multiply, 4);
assert.equal(wide.iteration.steps[1].multiply, 12);
assert.equal(wide.iteration.steps[0].forward, 7);
assert.equal(wide.iteration.steps[1].inverse, 15);
assert.throws(() => calculate({ fusion: "four" }), /四路/);
assert.throws(() => calculate({ bits: 65000 }), /packing/);

const short = calculate({ bits: 13018, length: 512 });
assert.equal(short.shape.path, "four");
assert.equal(short.memory.planned, 769522452);
assert.equal(short.memory.dictionary, 750256128);
assert.equal(calculate({ bits: 13018, length: 512, window: 12 }).scalar.columns, 182);
assert.equal(calculate({ bits: 13018, length: 512, window: 12 }).scalar.nonzero, 14);
assert.throws(() => calculate({ bits: 13018, length: 512, fusion: "shared" }), /共享倍点/);
assert.throws(() => calculate({ columns: 50, nonzero: 51 }), /非零列/);
assert.equal(calculate({ columns: 50, nonzero: 5 }).iteration.fraction, 0.1);

const shared = calculate({ fusion: "shared", streams: 2 });
assert.equal(shared.shape.path, "shared");
assert.equal(shared.shape.lifted, true);
assert.equal(shared.iteration.hotSpectra, wide.iteration.hotSpectra / 2);
assert.equal(shared.memory.planned - wide.memory.planned, 4 * 768);
assert.equal(calculate({ curves: 511, streams: 2 }).iteration.leadCurves, 256);
assert.equal(calculate({ builder: "gpu", builderBytes: 100 }).memory.setup, 100);
const extra = calculate({ extraPasses: 1 }).iteration.steps;
extra.forEach((step, index) => {
    const base = wide.iteration.steps[index];
    assert.equal(step.spectralWrite - base.spectralWrite, (base.forward + base.inverse) * 8 * 768);
});
assert.equal(calculate({ type: 13, length: null }).shape.length, 2048);
assert.equal(calculate({ type: 21 }).shape.path, "separate");

const mont = calculate({ type: 1, curve: "montgomery", length: null, b1: 2, lcm: 12 });
assert.equal(mont.scalar.columns, 4);
assert.equal(mont.memory.dictionary, 0);
assert.equal(mont.iteration.average.square, 4);
assert.equal(mont.iteration.average.multiply, 6);
assert.equal(mont.iteration.average.add, 8);
assert.ok(calculate({ type: 1, length: null, b1: 100000 }).scalar.source.includes("估算"));
assert.throws(() => calculate({ curve: "montgomery" }), /PARAM0/);
assert.throws(() => calculate({ streams: 2, curves: 1 }), /双流/);

const manifest = "ECM_PRPLL_PLAN_V4\n74 20058 768 89 20100\n1 1 1 1 1\n2 0\n120 1\n200 0\n";
const plan = calculator.parsePrpllPlan(manifest);
assert.deepEqual(plan, { type: 74, bits: 20058, length: 768, sm: 89, shared: 120, perCurve: 200 });
assert.throws(() => calculator.parsePrpllPlan(manifest.replace("200 0", "200 2")), /缓冲区/);
assert.throws(() => calculate({ type: 74, length: 1024, prpllPlan: plan }), /不一致/);
const prpll = calculate({ type: 74, length: null, prpllPlan: plan });
assert.equal(prpll.memory.rows.find(row => row.name.includes("共享")).live, 120);
assert.equal(prpll.memory.rows.find(row => row.name.includes("私有")).live, 200 * 512);
assert.equal(prpll.memory.rows.find(row => row.name.includes("20 个")).live, 20 * 768 * 8 * 512);
assert.equal(prpll.iteration.average.fieldMultiply, null);
assert.equal(calculate({ type: 71, projective: true }).iteration.steps[1].multiply, 13);

console.log("Stage 1 NTT calculator checks passed.");
