#pragma once
#include "common/stage2/geometry.h"
#include "io/config_format.h"
#include "common/stage2/types.h"
#include "ecm/io/stage2_checkpoint.h"
namespace s2prod {
struct TaskPaths {
    fs::path cwd,ini,worktodo,finished,tmp,results,log,legacy_progress,progress_dir;
    bool explicit_results;
};
struct QueuePolicy {
    uint64_t b2_ratio;
    ecm_config::QueueOrder worktodo_priority;
    int worktodo_skip;
    std::string finished;
    bool shared_finished = false;
    bool prp_cf_auto = false;
    const std::vector<ecm_config::TomlLine>* config = nullptr;
};
using QueueReport=std::function<void(const std::string &,bool)>;
// Caller owns the destination. True means reselect after a transfer or a
// concurrent edit. Save validation runs outside QueueEdit.
bool pull_idle_task(const TaskPaths&, int worker, int skip, const std::vector<ecm_config::TomlLine>&,
                    unsigned input_limit, const std::function<void(const Record&,uint64_t,uint64_t)>&,
                    const QueueReport&);
struct CurveQueue {
    const std::vector<Record> &plan;
    const std::vector<uint64_t> &task_ordinals;
    uint64_t task_total, restored;
    const fs::path &save,&results,&log,&progress;
    const TaskDefaults &defaults;
    stage2_queue::State &state;
    uint64_t &completed;
    const QueueReport &report;
    std::function<bool()> cancelled;
    std::function<void(const Record&, const std::string&)> commit_shared;
    uint64_t ordinal(size_t position) const {
        return task_ordinals.empty() ? position+1 : task_ordinals.at(position);
    }
    void commit(uint64_t position,const std::string &outcome) const;
};

std::string checkpoint_outcome(const Record &,uint64_t b2,const std::string &report,uint64_t b2_min=0);
void persist_time_adjustment(const fs::path& config,int worker,double ratio,const QueueReport& report);
struct TaskEngine {
    const char *name;
    unsigned input_max_bits = ecm_stage2::max_input_bits; // Zero leaves size admission to the engine.
    EdwardsPreparation edwards_preparation = EdwardsPreparation::Construct;
    std::function<void()> begin;
    std::function<void(const Record &,uint64_t)> validate;
    std::function<uint64_t(Options &,const Record &,const QueueReport &)> resolve_b2;
    std::function<void(Options &,const Record &)> prepare;
    std::function<void(const Options &,const Record &,uint64_t,uint64_t)> plan;
    std::function<bool(const CurveQueue &,Options &,uint64_t,uint64_t)> run;
    // Optional P-1 Stage 2 handler (returns 0=completed, 1=stopped, 2=retained, 3=invalid).
    std::function<int(const std::string&, const TaskPaths&, int, const QueueReport&)> run_pm1;
    bool direct_comparison = false;
};
int run_task_queue(const TaskEngine &,Options,const TaskPaths &,const QueuePolicy &,const TaskDefaults &);
void append_fatal_log(const std::string& message);
int run_tasks(Options o,const TaskPaths &paths,const QueuePolicy &cfg,const TaskDefaults &defaults);
int curve_worker(Options o);
int child_run(Options &o,const fs::path &save,const Record &r,
              uint64_t b2,uint64_t d,int device,const fs::path &results,const fs::path &log,
              uint64_t batch,const TaskDefaults &ini_settings);
}
