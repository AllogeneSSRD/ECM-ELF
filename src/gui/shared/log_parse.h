#pragma once
#include "ecm/stage1/progress.h"
#include <optional>

// Parsing of the driver's stdout/stderr into the pieces the UI needs
// (docs/usage/GUI.md sections 7.2 / 7.3).
//
// Line parsers and deterministic progress reducers are unit-testable without
// a GPU, a window or a worker process (see test/gui/legacy/log_parse_test.cpp).
//
// Facts this encodes (all measured from the driver source):
//   * every line printed by ecm_ts_fprintf() carries a "[YYYY-MM-DD HH:MM:SS] "
//     prefix (src/opencl_ecm_log.cpp:39);
//   * ANSI SGR codes ARE written into a pipe (default progress colour is
//     "\033[36m", src/opencl_ecm_log.cpp:27), so they must be stripped or shown;
//   * progress lines come in two shapes with the same fields:
//       stage1: [bar] 42.3%  42.3/100 (~1.20 s/curve)  elapsed 51.0s  ETA 69.0s
//       GPU: [bar] 42.3%  123456, +789 bits (~1.20 s/curve)  elapsed 51.0s  remaining 69.0s
//     (src/core/ecm_driver.cpp:1263 and src/cuda/stage1/montgomery.cu:102);
//   * a finished queue prints "===== queue done, N task(s) processed ====="
//     (src/core/ecm_driver.cpp, end of run_queue_manager());
//   * a hit prints "factor[i]=<decimal>" and "FACTOR FOUND aid=... task=...".

#include <string>
#include <vector>
#include <map>

namespace ecmgui {

enum class LogKind {
    Raw,        // everything else: shown only when "raw output" is on
    Progress,   // stage1:/GPU: progress lines -> status columns, not the log
    Event,      // START:, Checkpoint, Resuming, FACTOR FOUND -> the log pane
    Error,      // ERROR: / # ERROR / FATAL: / warnings
    QueueDone,  // the queue manager finished its worktodo section
};

struct CpuBatchProgress {
    std::vector<unsigned> curves; // One-based, possibly sparse after recovery.
    double pct = 0, eta = -1;
};

struct ProgressInfo {
    bool valid = false;
    bool gpu = false;                    // "GPU:" line instead of "stage1:"
    double pct = 0.0;
    double iter_per_s = 0.0;
    double s_per_curve = 0.0;
    double elapsed_s = 0.0;
    double eta_s = 0.0;                  // "ETA 69.0s" or "remaining 69.0s"
    unsigned long long curves_done = 0;  // 42.3 -> 42, 123456 -> 123456
    unsigned long long curves_total = 0; // only in the stage1: form
    double equivalent_curves = -1; // Optional CPU work, independent of completed records.
    CpuBatchProgress cpu_active;
    std::vector<CpuBatchProgress> cpu_batches;
    unsigned long long bits = 0;         // "+789 bits"
    unsigned long long columns = 0;      // "+256 columns" (GPU Edwards NAF)
    unsigned long long pm1_done = 0, pm1_total = 0; // Verified iterations of this task or proof phase.
    bool prp = false;
    unsigned proof_exponent = 0, lane = 0, batch = 0, factor_bits = 0;
    unsigned proof_level = 0, proof_power = 0, level_done = 0, level_total = 0, resumed_levels = 0;
    double fold_eta = -1;
    double throughput = 0, prepare_eta = -1;
    bool prp_dc = false, prp_cf = false, retired = false;
    std::string proof_phase;
    bool pm1 = false;                               // Zero-iteration endpoints also report progress.
    bool pm1_first_known = false;
    unsigned long long pm1_first_total = 0, pm1_old_b1 = 0, pm1_target_b1 = 0;
    std::string pm1_phase;
    ecm_log::IterationSegment pm1_segment;
    double pm1_segment_eta=-1;
};

// In admission order. A P-1 refill may reuse a slot before its neighbours
// finish. Proof events identify a task by exponent after its chain stops.
void apply_iteration_event(std::vector<ProgressInfo>& active, const ProgressInfo& event);

// NTT Stage1 reports scalar columns/bits within a curve batch. Keep the two
// coordinates separate: a scalar cursor is never a task-level curve counter.
struct Stage1NttEvent {
    enum class Kind {None, Batch, Resume, Plan, Progress, Timing, BatchComplete};
    Kind kind = Kind::None;
    unsigned long long offset=0, total=0, curves=0, cursor=0, units=0, resume=0;
    double seconds=-1, batch_eta_s=-1;
    std::optional<double> iter_per_s;
    bool columns=false;
};
struct Stage1NttStatus {
    bool valid=false, batched=false, active=false;
    unsigned long long total=0, completed=0, first=0, curves=0, cursor=0, units=0, resume=0;
    double measured_seconds=0, measured_curves=0;
    double elapsed=0, sample_clock=-1, iter_per_s=0, batch_eta_s=-1;
    std::optional<double> sampled_s_per_curve; // Present once the worker reports an iteration rate.
    unsigned long long sample_cursor=0;
    void start(unsigned long long requested=0);
    // Returns true when an explicit worker rate yields a new curve-time sample.
    bool apply(const Stage1NttEvent& event, double now_seconds=-1);
    double batch_fraction() const;
    ProgressInfo progress() const;
};

// One hit as reported by the driver's D3 hit line (docs/usage/GUI.md):
//   factor[i]=<decimal> curve=<i> sigma=<64-bit> param=<p>
//             curve_model=<model> execution_target=<target> save=<name>
// Only `factor` is guaranteed: the extra fields are optional on the line, and the CPU
// back-ends also print their own (different) hit lines, which set `factor` alone.
struct HitInfo {
    std::string factor;                  // decimal factor
    int curve = -1;
    unsigned long long sigma = 0;
    bool has_sigma = false;
    int param = -1;
    std::string curve_model;
    std::string execution_target;
    std::string save;                    // save-file name (may be empty)
    std::string task_key;                // P-1 modulus and B1 for retry deduplication.
};

// P-1 sections are independent of ECM curves and of the launching queue.
struct Pm1Stage2Event {
    unsigned exponent=0,threads=0;
    unsigned long long b1=0,start_b2=0,b2=0,current_b2=0,d=0,poly1=0,poly2=0;
    unsigned long long done=0,total=0,budget=0,fft=0;
    double memory=0,elapsed=0,init_s=0,main_s=0,gcd_s=0,maxerr=0;
    bool checkpoint=false;
    std::string phase,result,fft_description,polymult_isa;
};
struct Pm1Stage2Status : Pm1Stage2Event {
    unsigned long long baseline_done=0,checkpoint_done=0;
    double baseline_s=-1,seconds_per_section=0,eta=-1;
    std::vector<float> history;
    void apply(const Pm1Stage2Event& event);
};

struct Stage2Memory {
    enum class Scope {None,Ram,CudaArena,OpenClBuffers};
    Scope scope=Scope::None;
    std::optional<unsigned long long> used_bytes,budget_bytes;
};

struct CpuThreadLayout {
    unsigned p=0,e=0,smt_p=0,smt_e=0;
    bool stage2=false;
};

struct Stage2Event {
    enum class Kind {None,Plan,Queue,Schedule,CurvePrepare,CurveStart,GpuFree,CurveFailed,Modulus,Shape,Estimate,Memory,Phase,Batch,FullWall,Result,CurveDone,TaskDone,Complete};
    Kind kind=Kind::None;
    unsigned long long total=0,done=0,record=0,sigma=0,b1=0,b2=0,d=0,p=0,bits=0,batch=0,batches=0,carrier_exponent=0;
    unsigned long long fft_length=0,ntt_length=0;
    std::string fft_description,polymult_isa;
    bool carrier_known=false,has_completed=false;
    unsigned long long curve=0,completed=0,memory_mib_per_curve=0;
    unsigned workers=1,threads_per_curve=0;
    double seconds=0,elapsed=0,left=0,eta=-1;
    double active_seconds=-1; // Negative when the worker uses the older log format.
    double queue_s_per_curve=-1; // Effective per-curve throughput when reported by parallel queues.
    double estimated_stage1=0,estimated_stage2=0,runtime_ratio=0;
    std::string save,phase,curve_model,backend,schedule_mode,schedule_reason;
    Stage2Memory memory;
    int param=-1;
    std::vector<std::string> factors;
};
struct Stage2Curve {
    bool valid=false;
    unsigned long long total=0,current=0,record=0,sigma=0,b1=0,b2=0,d=0,p=0,bits=0,batch=0,batches=0,carrier_exponent=0;
    unsigned long long fft_length=0,ntt_length=0;
    std::string fft_description,polymult_isa;
    bool carrier_known=false,admitted=false,gpu_free=false;
    unsigned workers=1;
    double engine_seconds=0,elapsed=0,batch_left=0;
    double estimated_stage1=0,estimated_stage2=0,runtime_ratio=0;
    std::string save,phase,curve_model="mont",backend;
    Stage2Memory memory;
    int param=0; // Legacy Stage2 lines describe Suyama PARAM0.
    void apply(const Stage2Event &event);
    HitInfo factor_hit(const std::string &factor)const;
};
std::string format_stage2_estimate(const Stage2Curve&);
struct Stage2Status : Stage2Curve {
    unsigned long long done=0,measured_curves=0;
    unsigned long long planned_b2=0,planned_d=0,memory_mib_per_curve=0;
    unsigned threads_per_curve=0;
    std::string schedule_mode,schedule_reason;
    double seconds_sum=0,last_curve_seconds=0,queue_eta=-1;
    bool queue_events=false;
    std::map<unsigned long long,Stage2Curve> curves;
    void apply(const Stage2Event &event);
    ProgressInfo progress(bool average=true)const;
    const Stage2Curve& curve_for(unsigned long long position)const;
    std::vector<const Stage2Curve*> visible_curves()const;
};

// One `p95_add:` notice, i.e. the outcome of handing a finished task to Prime95 through
// worktodo.add (docs/usage/GUI.md). The driver emits exactly four shapes:
//   p95_add: ready workers="1-8" file="<...>" pending=<n>
//   p95_add: ok worker=<n> added=<n> pending_delivered=<n> file="<...>"
//   p95_add: warn worker=<n> added=<n> pending_delivered=<n> file="<...>" note="<text>"
//   p95_add: pending worker=<n> lines=<n> file="<...>" error="<text>"
// Values are quoted; the escaping is exactly what the driver's p95_quote() writes:
// `\"` is a quote in the text, `\\` is one backslash, and any other `\x` is literal (so a
// Windows path is NOT doubled and reads normally in the log pane).
struct P95Notice {
    enum class Level { Ready, Ok, Warn, Pending };
    bool valid = false;
    Level level = Level::Ready;
    int worker = 0;                       // section the line went to (0 = no header)
    long long added = 0;                  // lines appended by that delivery
    long long pending_delivered = 0;      // parked lines re-delivered with it
    long long lines = 0;                  // lines still parked (Pending shape)
    long long pending_at_start = 0;       // waiting when the worker started (Ready shape)
    std::string file;                     // worktodo.add that was written
    std::string note;                     // why the routing fell back (Warn)
    std::string error;                    // failure reason (Pending)
};

struct Stage1Execution {
    std::string curve, param, backend;
    std::map<std::string, std::string> details;
    bool valid() const { return !backend.empty(); }
};

struct Stage1HandoffStatus {
    std::size_t bits = 0;
    int worker = 0;
};

// Manager history contains queue tasks only. A zero count marks a start.
struct TaskLogEntry {
    int worker;
    std::string timestamp;
    std::string task;
    long long completed;
};

struct ParsedLine {
    LogKind kind = LogKind::Raw;
    std::string text;        // the line as received, ANSI codes removed
    std::string plain;       // text without the "[timestamp] " prefix
    std::string timestamp;   // "2026-09-28 18:42:41", empty when absent
    std::string application_version; // actual child banner, e.g. ECM-ELF 0.39.0
    ProgressInfo progress;
    Stage1Execution stage1;
    std::string pm1_focus;
    Stage1HandoffStatus handoff;
    Stage1NttEvent stage1_ntt;
    Stage2Event stage2;
    Pm1Stage2Event pm1_stage2;
    std::optional<CpuThreadLayout> cpu_layout;
    bool is_hit = false;
    std::string factor;      // decimal factor of a hit ("factor[i]=<dec>")
    HitInfo hit;             // full D3 hit details (factor + friends)
    bool queue_done = false;
    bool task_completed = false; // Successful queue-row completion, separate from curve progress.
    long long tasks_processed = -1;
    std::string start_line;  // the worktodo line of a START: event
    P95Notice p95;           // set when the line is a `p95_add:` notice
    // Set when the line proves the worker executable does NOT understand the queue-mode
    // invocation (`-ini … --worker N`). Measured case (2026-09-28): a driver built before
    // D1/D2 puts `--worker` into its positional list, takes the single-run path and dies
    // with "No input number on stdin" + a "mode: cpu-stub" banner -- which the GUI used to
    // report only as "worker keeps restarting". See kOldDriverHint.
    bool old_driver = false;
};

// What a `--worker`-unaware driver prints; the GUI turns `old_driver` into this hint.
extern const char *const kOldDriverHint;

// Removes ANSI escape sequences (CSI ... final byte, and the 2-byte forms).
std::string strip_ansi(const std::string &s);

// Splits "[2026-09-28 18:42:41] rest" -> timestamp + rest (rest = whole input when
// there is no timestamp). A malformed prefix is left in `plain`.
void split_timestamp(const std::string &s, std::string &timestamp, std::string &plain);

ParsedLine parse_line(const std::string &line);
struct Stage2Device {
    int device = -1;
    std::string backend; // Empty for stage2_plan, which only reports the device.
};
std::optional<Stage2Device> parse_stage2_device(const std::string& line);

// Incremental splitter for a byte stream from a pipe: handles "\r\n", lone "\n"
// and lone "\r" (the driver's in-place TTY updates). Returns complete lines only.
class LineSplitter {
public:
    void push(const char *data, std::size_t len);
    bool next(std::string &line);
    std::size_t pending() const { return buffer_.size(); }

private:
    std::string buffer_;
};

} // namespace ecmgui
