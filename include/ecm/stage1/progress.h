#pragma once
#include <cstdint>
#include <deque>
#include <string>

namespace ecm_log {
// A display interval, never a checkpoint or a count of completed iterations.
struct IterationSegment {
    uint64_t index=0, count=0, from=0, to=0, target=0;
    double percent=0, eta=-1;

    // A build sample describes preparation only. Do not advance the task
    // until the segment starts, or charge resumed work to this session.
    void estimate(uint64_t done, uint64_t total, double seconds_left, double rate, bool preparing) {
        const double fraction=preparing ? 0. : total ? double(done)/double(total) : 1.;
        percent=100.*(double(from)+fraction*double(to-from))/double(target);
        eta=-1;
        if (preparing || seconds_left<0) return;
        if (to==target) eta=seconds_left;
        else if (rate>0 && total)
            eta=seconds_left+(double(total)/rate)*(double(target-to)/double(to-from));
    }
};
}

namespace ecm_stage1_gpu_progress {
// Shared Stage1 stdout protocol. Percent is clamped to [0,100].
std::string line(double pct,uint64_t done,uint64_t delta,const char *unit,
                 double per_curve_s,double elapsed_s,double remaining_s,double iter_per_s=0);

// Display policy is set once after worker configuration is resolved.
void set_average_seconds(double seconds);
double average_seconds();

// Baseline starts after preparation; callers exclude checkpoint I/O. Samples
// carry their measured duration: a time window never assumes a slice cadence.
class SpeedWindow {
    struct Sample { double work, milliseconds; };
    std::deque<Sample> samples_;
    double window_ms_, work_=0, milliseconds_=0;
public:
    explicit SpeedWindow(double seconds=average_seconds());
    void add(double delta,double milliseconds);
    double speed() const;
    double per_curve(uint64_t total,uint32_t curves) const;
    double remaining(uint64_t total,uint64_t done) const;
};
}

namespace ecm_stage1 {
long long stage1_now_ms();
bool stdout_is_tty_local();
}
