#pragma once

#include "workflow.h"
#include "worker_progress.h"
#include "worker_web_snapshot.h"
#include "worker_web.h"

namespace ecmgui {
// A workflow's display clocks and baselines are reused by all of its viewers.
// Only the owner thread reads mutable WorkerViews or updates these clocks.
class WorkerDisplay {
public:
    struct PhaseView {std::string identity,phase,clock_curve;unsigned long long phase_at=0,batch_at=0,batch=0;ui::Stage2Timing timing;float high_water=0;};
    using DeviceId = std::function<std::string(int)>;
    void tick(const Workflow& workflow,unsigned long long now,const DeviceId& id,
              const std::string& source={},const std::string& tune_file={});
    const PhaseView& visual(const WorkerView& worker,const Stage2Curve& curve);
    ui::Stage2TimingHistory history;
    std::map<int,ui::AsyncStage2Tune> tunes;
private:
    std::string source_,tune_file_,path_;
    std::map<int,std::string> devices_;
    std::map<int,std::string> stage2_engine_ids_;
    unsigned long long stage2_tune_poll_=0;
    std::map<int,std::map<unsigned long long,PhaseView>> stage2_views_;
};

struct WorkerSnapshots {
    std::string epoch;
    unsigned long long revision=0;
    web_snapshot::RecentAlerts alerts;
    void reset();
    using Label = std::function<std::string(const WorkerView&)>;
    web_snapshot::Value build(const Workflow& workflow,WorkerDisplay& display,
                              unsigned long long now,ui::ProgressLanguage language,
                              const Label& state_label,const Label& task_label);
};

bool dispatch(Workflow& workflow,const WorkerWeb::Command& command);
} // namespace ecmgui
