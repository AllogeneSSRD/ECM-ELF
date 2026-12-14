#pragma once
#include "engine.h"
#include <map>
#include "ecm/stage1/task.h"

namespace ecm_opencl_stage1::param3 {
int tune(const ecm_stage1::Stage1Options&, const std::string& spec, unsigned bits, double b1);
// A read-only snapshot for one task. Re-score between runs and after a restored batch.
struct Schedule {
    struct Sample { Plan plan; double rate; std::string message; };
    Plan base;
    unsigned total = 0;
    std::map<unsigned,Sample> samples;
    const ecm_stage1::Stage1NttOptions* settings = nullptr;
    BatchRun select(unsigned remaining, unsigned restored, int verbose, Plan&);
};
bool prepare(const ecm_stage1::Stage1Options&, size_t bits, unsigned total, double b1, Operators, Schedule&);
} // namespace ecm_opencl_stage1::param3
