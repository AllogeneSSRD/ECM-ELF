#include "pm1_workflow.h"
#if defined(ECM_HAS_OPENCL_STAGE1_NTT)
#include "opencl/stage1/ntt/pm1.h"
#else
#include "cuda/stage1/ntt/workflow.h"
#endif
#include "common/stage1/ntt/pm1.h"
#include "ecm/integer.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/scalar.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/stop.h"
#include "io/exponent_cache.h"
#include "io/files.h"
#include "io/exclusive_lease.h"
#include "io/pm1_saves.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ecm_pm1 {
using ecm_edwards::Integer;
using ecm_mersenne_ntt::Pm1Progress;

std::vector<Pm1Task> batch_prefix(const std::string& path, size_t source_line, Pm1Task first,
                                  const ecm_stage1::Stage1NttOptions& options) {
    std::vector<Pm1Task> tasks{std::move(first)};
    const auto limit = options.pm1_batch_limit();
    if (limit <= 1 || (options.tune_file.empty() && options.max_batch_pm1 <= 1))
        return tasks;
    std::ifstream in(path);
    std::string raw;
    for (size_t n = 0; n < source_line; ++n)
        if (!std::getline(in, raw))
            return tasks;
    if (ecm_queue::task_text(raw) != tasks.front().raw_line)
        return tasks;
    std::set<unsigned> moduli{tasks.front().p};
    while (tasks.size() < limit && std::getline(in, raw)) {
        const auto kind = ecm_queue::classify_line(raw, nullptr, nullptr);
        if (kind == ecm_queue::LineKind::Comment)
            continue;
        if (kind != ecm_queue::LineKind::Task)
            break;
        const auto text = ecm_queue::task_text(raw);
        Pm1Task next;
        std::string error;
        if (!ecm_is_pm1_line(text) || !ecm_parse_pm1_line(text, next, error))
            break;
        if (!moduli.insert(next.p).second)
            break; // A later bound can depend on this lane's endpoint.
        tasks.push_back(std::move(next));
    }
    if (in.bad())
        throw std::runtime_error("cannot read Pminus1 queue prefix: " + path);
    return tasks;
}

std::vector<Pm1Task> refill_prefix(const std::string& path, int worker, WorktodoSelection selection,
                                   const std::vector<const Pm1Task*>& active, size_t vacancies,
                                   const std::function<bool(unsigned)>& accepts) {
    std::ifstream in(path);
    if (!in)
        return {}; // A queue writer may be replacing the file.
    std::string raw;
    size_t source = 0;
    const auto selected = ecm_queue::read_next_task(in, worker, selection, WorktodoStage::Stage1, raw, &source);
    if (selected == WorktodoReadResult::Error)
        throw std::runtime_error("cannot read Pminus1 queue: " + path);
    if (selected != WorktodoReadResult::Task)
        return {};
    std::set<std::string> tickets;
    std::set<unsigned> moduli;
    for (const auto* task : active) {
        tickets.insert(task->raw_line);
        moduli.insert(task->p);
    }
    const auto head = raw;
    if (!tickets.erase(head))
        return {};
    in.clear();
    in.seekg(0);
    for (size_t n = 1; n < source; ++n)
        if (!std::getline(in, raw))
            return {};
    if (!std::getline(in, raw) || ecm_queue::task_text(raw) != head)
        return {};
    std::vector<Pm1Task> next;
    while (next.size() < vacancies && std::getline(in, raw)) {
        const auto kind = ecm_queue::classify_line(raw, nullptr, nullptr);
        if (kind == ecm_queue::LineKind::Comment)
            continue;
        if (kind != ecm_queue::LineKind::Task)
            break;
        const auto text = ecm_queue::task_text(raw);
        if (tickets.erase(text))
            continue;
        // Validate the whole admitted prefix again before acting on live queue edits.
        if (!tickets.empty())
            break;
        Pm1Task task;
        std::string error;
        if (!ecm_is_pm1_line(text) || !ecm_parse_pm1_line(text, task, error) || !moduli.insert(task.p).second ||
            !accepts(task.p))
            break;
        next.push_back(std::move(task));
    }
    if (in.bad())
        throw std::runtime_error("cannot read Pminus1 queue prefix: " + path);
    return next;
}

void BatchProgress::admit(size_t index, unsigned p) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& lane = lanes_.at(index);
    lane = {};
    lane.active = true;
    lane.p = p;
    ecm_ts_fprintf(stdout, "iteration_lane: start lane=%zu batch=%zu p=%u kind=pm1\n", index + 1, lanes_.size(),
                   p);
}

void BatchProgress::retire(size_t index) {
    std::lock_guard<std::mutex> lock(mutex_);
    lanes_.at(index).active = false;
    ecm_ts_fprintf(stdout, "iteration_lane: end lane=%zu batch=%zu p=%u\n", index + 1, lanes_.size(),
                   lanes_[index].p);
}

void BatchProgress::pool(size_t active, size_t head, const Pm1Task* focus, uint64_t b2) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (focus)
        ecm_ts_fprintf(stdout, "pm1_stage1_pool: active=%zu batch=%zu B2=%llu task=%s\n", active, lanes_.size(),
                       (unsigned long long)b2, focus->raw_line.c_str());
    else
        ecm_ts_fprintf(stdout, "pm1_stage1_pool: active=%zu batch=%zu\n", active, lanes_.size());
    if (!active)
        return;
    const auto& lane = lanes_.at(head);
    if (head_ != head && !lane.ntt.empty())
        ecm_ts_fprintf(stdout, "%s\n", lane.ntt.c_str());
    head_ = head;
    if (lane.phase && lane.cursor < lane.total)
        report(head, true);
}

void BatchProgress::ready(size_t index, std::string ntt) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& lane = lanes_.at(index);
    lane.ntt = std::move(ntt);
    if (index == head_)
        ecm_ts_fprintf(stdout, "%s\n", lane.ntt.c_str());
}

void BatchProgress::segment(size_t index, ecm_log::IterationSegment interval) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& lane = lanes_.at(index);
    lane.segment = interval;
    lane.phase = nullptr; // A pool update during preparation must not repeat the previous segment.
    lane.cursor = lane.total = 0;
}

static std::string segment_status(ecm_log::IterationSegment segment, uint64_t done = 0, uint64_t total = 0,
                                  double eta = -1, double rate = 0, bool preparing = true) {
    if (!segment.count)
        return {};
    segment.estimate(done, total, eta, rate, preparing);
    char remaining[64] = "--";
    if (segment.eta >= 0 && segment.eta <= INT32_MAX)
        std::snprintf(remaining, sizeof(remaining), "%.1fs", segment.eta);
    return std::string(segment.from ? " stage=1" : " stage=0") + " segment=" + std::to_string(segment.index) +
           "/" + std::to_string(segment.count) + " segment_B1=" + std::to_string(segment.from) + "/" +
           std::to_string(segment.to) + " full_B1=" + std::to_string(segment.target) +
           " overall_pct=" + std::to_string(segment.percent) + " overall_ETA=" + remaining;
}

void BatchProgress::start(size_t index, uint64_t done, uint64_t total, uint64_t old_b1, uint64_t target_b1,
                          const char* phase) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (begin_ == Clock::time_point{})
        begin_ = Clock::now();
    auto& lane = lanes_.at(index);
    lane.cursor = done;
    lane.total = total;
    lane.old_b1 = old_b1;
    lane.target_b1 = target_b1;
    lane.phase = lane.segment.count ? (lane.segment.from ? "extend" : "stage0") : phase;
    lane.speed = ecm_stage1_gpu_progress::SpeedWindow{};
    report(index, true);
}

void BatchProgress::update(size_t index, uint64_t done, double block_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& lane = lanes_.at(index);
    lane.speed.add(double(done - lane.cursor), block_ms);
    lane.cursor = done;
    const bool complete = done == lane.total;
    report(index, complete);
}

void BatchProgress::b1_start(size_t index, uint64_t old_b1, uint64_t target_b1) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& lane = lanes_.at(index);
    lane.b1_old = old_b1;
    lane.b1_target = target_b1;
    lane.b1_done = 0;
    lane.b1_total = 0;
    lane.b1_begin = Clock::now();
    lane.b1_last = Clock::time_point{};
    lane.b1_reported = false;
}

void BatchProgress::b1_update(size_t index, uint64_t done, uint64_t total) {
    if (!total)
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = Clock::now();
    auto& lane = lanes_.at(index);
    if (done > total)
        done = total;
    lane.b1_done = done;
    lane.b1_total = total;
    const bool complete = done == total;
    if (!complete && lane.b1_reported && now - lane.b1_last < std::chrono::milliseconds(250))
        return;
    const double elapsed = std::chrono::duration<double>(now - lane.b1_begin).count();
    const double eta = !complete && done > 0 && elapsed > 0 ? elapsed * double(total - done) / double(done) : -1.;
    char remaining[64] = "--";
    if (complete)
        std::snprintf(remaining, sizeof(remaining), "0.0s");
    else if (eta >= 0)
        std::snprintf(remaining, sizeof(remaining), "%.1fs", eta);
    ecm_ts_fprintf(stdout,
                   "pm1_b1_progress: done=%llu/%llu %.2f%% elapsed=%.1fs ETA=%s"
                   " old_B1=%llu target_B1=%llu lane=%zu batch=%zu p=%u%s\n",
                   (unsigned long long)done, (unsigned long long)total, total ? 100. * done / total : 100.,
                   elapsed, remaining, (unsigned long long)lane.b1_old, (unsigned long long)lane.b1_target,
                   index + 1, lanes_.size(), lane.p, segment_status(lane.segment).c_str());
    lane.b1_last = now;
    lane.b1_reported = true;
}

void BatchProgress::report(size_t index, bool force) {
    const auto now = Clock::now();
    auto& lane = lanes_.at(index);
    if (!force && now - lane.last < std::chrono::milliseconds(250))
        return;
    const auto done = lane.cursor, total = lane.total;
    // If K is 1, the old phase reaches the final cursor before the phase change.
    if (done == total && std::string_view(lane.phase) == "finish_old")
        return;
    const double elapsed = std::chrono::duration<double>(now - begin_).count();
    const double iter_per_s = 1000. * lane.speed.speed();
    double throughput = iter_per_s;
    for (const auto& other : lanes_)
        if (&other != &lane && other.active && other.cursor < other.total)
            throughput += 1000. * other.speed.speed();
    const double seconds_per_task = throughput > 0 ? total / throughput : 0;
    char remaining[64] = "--";
    const double eta = done == total ? 0. : iter_per_s > 0 ? lane.speed.remaining(total, done) : -1.;
    if (eta >= 0 && eta <= INT32_MAX)
        std::snprintf(remaining, sizeof(remaining), "%.1fs", eta);
    ecm_ts_fprintf(stdout,
                   "pm1_stage1_progress: iter=%llu/%llu %.2f%% iter_per_s=%.3f elapsed=%.1fs ETA=%s"
                   " first_iter=%llu old_B1=%llu target_B1=%llu phase=%s s_per_curve=%.6f"
                   " batch=%zu p=%u lane=%zu throughput=%.3f%s\n",
                   (unsigned long long)done, (unsigned long long)total, total ? 100. * done / total : 100.,
                   iter_per_s, elapsed, remaining, (unsigned long long)total, (unsigned long long)lane.old_b1,
                   (unsigned long long)lane.target_b1, lane.phase, seconds_per_task, lanes_.size(), lane.p,
                   index + 1, throughput,
                   segment_status(lane.segment, done, total, eta, iter_per_s, false).c_str());
    lane.last = now;
}

namespace {
namespace fs = std::filesystem;

struct Phase {
    fs::path root;
    uint64_t bound;
    std::optional<OwlSave> owl;
    std::optional<ExtensionSave> extension;
    std::vector<uint32_t> exponent;
    std::shared_ptr<EcmStreamedExponent> streamed;
    uint64_t bits = 0;

    uint64_t cursor() const { return extension ? extension->k : owl ? owl->k : 1; }
};

bool load_phase(Phase& phase, unsigned p) {
    phase.extension = load_extension(phase.root, p, phase.bound);
    if (!phase.extension)
        phase.owl = load_owl(phase.root, p, phase.bound, 0);
    if (phase.owl && phase.owl->k == 1)
        phase.owl.reset(); // Only the initial base has been loaded.
    return phase.extension.has_value() || phase.owl.has_value();
}

std::map<uint64_t, fs::path, std::greater<uint64_t>> previous_roots(const fs::path& root, unsigned p,
                                                                    uint64_t bound) {
    std::map<uint64_t, fs::path, std::greater<uint64_t>> roots;
    const auto prefix = "M" + std::to_string(p) + "-B1-";
    for (const auto& entry : fs::directory_iterator(root.parent_path())) {
        const auto name = entry.path().filename().u8string();
        if (name.compare(0, prefix.size(), prefix) || !fs::is_directory(entry.symlink_status()))
            continue;
        uint64_t value = 0;
        const auto end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + prefix.size(), end, value);
        if (parsed.ec == std::errc{} && parsed.ptr == end && value >= 2 && value < bound)
            roots.emplace(value, entry.path());
    }
    return roots;
}

uint64_t pm1_stage0_max_b1(const ecm_stage1::Stage1Options& options) {
    uint64_t value = options.execution.ntt.pm1_stage0_max_b1;
    if (const char* env = std::getenv("ECM_PM1_STAGE0_MAX_B1"); env && *env) {
        uint64_t parsed_val = 0;
        const std::string_view text(env);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), parsed_val);
        if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
            (parsed_val == 0 || (parsed_val >= 1000 && parsed_val <= ecm_stage1::max_b1)))
            value = parsed_val;
    }
    return value;
}

// Internal streaming batch span for Stage 1 extensions above pm1_stage0_max_b1.
// Keeps host RAM under ~350 MiB (~86 MiB per 5e8 batch) without exposing chunking config
// or creating chunk-* subdirectories.
uint64_t pm1_internal_stage1_batch_span() {
    uint64_t span = 500000000ULL;
    if (const char* env = std::getenv("ECM_PM1_INTERNAL_BATCH_SPAN"); env && *env) {
        uint64_t parsed_val = 0;
        const std::string_view text(env);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), parsed_val);
        if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && parsed_val >= 1000 &&
            parsed_val <= ecm_stage1::max_b1)
            span = parsed_val;
    }
    return span;
}

uint64_t next_stage1_batch_bound(uint64_t from, uint64_t target_b1, uint64_t batch_span) {
    if (target_b1 <= from || target_b1 - from <= batch_span)
        return target_b1;
    const uint64_t aligned = (from / batch_span + 1) * batch_span;
    return std::min(aligned, target_b1);
}

size_t pm1_stream_window_bytes(bool& explicit_override) {
    explicit_override = false;
    if (const char* env = std::getenv("ECM_PM1_STREAM_WINDOW_MIB"); env && *env) {
        uint64_t mib = 0;
        const std::string_view text(env);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), mib);
        if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size()) {
            explicit_override = true;
            return mib ? size_t(std::min<uint64_t>(mib, 1024ull) * 1024ull * 1024ull) : 0;
        }
    }
    return 64ull * 1024ull * 1024ull; // Default 64 MiB window for large full B1 caches
}

bool prepare(Phase& phase, const Pm1Task& task, const ecm_stage1::Stage1Options& options, BatchProgress& progress,
             size_t lane) {
    bool stream_override = false;
    const size_t stream_window = pm1_stream_window_bytes(stream_override);
    const uint64_t span = phase.extension ? (phase.bound - phase.extension->from) : phase.bound;
    const std::string cache_path =
        (!options.persistence.exponent_cache_dir.empty() && span >= ECM_EXP_CACHE_MIN_B1)
            ? (phase.extension ? ecm_exp_extension_cache_path(options.persistence.exponent_cache_dir,
                                                              phase.extension->from, phase.bound)
                               : ecm_exp_cache_path(options.persistence.exponent_cache_dir, phase.bound, 1))
            : std::string();
    const bool want_stream =
        stream_window > 0 && !cache_path.empty() &&
        (stream_override || ecm_stage1::estimated_lcm_final_bytes(span) >= 256ull * 1024ull * 1024ull);

    auto try_open_streamed = [&]() -> bool {
        if (!want_stream)
            return false;
        auto streamed = std::make_shared<EcmStreamedExponent>();
        std::string why;
        const bool opened =
            phase.extension
                ? streamed->open_extension(cache_path, phase.extension->from, phase.bound, stream_window, &why)
                : streamed->open_base(cache_path, phase.bound, 1, 2ull * task.p, stream_window, &why);
        if (!opened)
            return false;
        phase.streamed = std::move(streamed);
        phase.bits = phase.streamed->total_bits;
        phase.exponent.clear();
        phase.exponent.shrink_to_fit();
        ecm_ts_fprintf(stdout,
                       "P-1 exponent streamed from disk: M%u B1=%llu bits=%llu window=%zu MiB (%zu windows)\n",
                       task.p, (unsigned long long)phase.bound, (unsigned long long)phase.bits,
                       stream_window / (1024ull * 1024ull), phase.streamed->window_carries.size());
        return true;
    };

    // Fast path: if the on-disk cache already exists and is large, stream directly without
    // loading the full multi-GiB mpz_t into host RAM.
    if (try_open_streamed()) {
        if (phase.extension && phase.extension->bits && phase.extension->bits != phase.bits)
            throw std::runtime_error("P-1 extension checkpoint exponent mismatch");
        if (phase.owl && phase.owl->bits != phase.bits)
            phase.owl = load_owl(phase.root, task.p, phase.bound, phase.bits);
        return true;
    }

    Integer exponent;
    std::string detail;
    progress.b1_start(lane, phase.extension ? phase.extension->from : 0, phase.bound);
    const EcmExponentProgress report = [&](uint64_t done, uint64_t total) {
        progress.b1_update(lane, done, total);
    };
    const EcmExponentCancel cancel = []() { return ecm_stage1_stop_requested(); };
    if (phase.extension) {
        if (!ecm_build_lcm_extension_cached(exponent.v, phase.extension->from, phase.bound,
                                            options.persistence.exponent_cache_dir, &detail, report, cancel,
                                            options.execution.exp_build_threads)) {
            if (ecm_stage1_stop_requested() || detail == "cancelled")
                return false;
            throw std::runtime_error("cannot build P-1 extension exponent: " + detail);
        }
        if (!detail.empty())
            ecm_ts_fprintf(stdout, "P-1 extension exponent [%llu -> %llu]: %s\n",
                           (unsigned long long)phase.extension->from, (unsigned long long)phase.bound,
                           detail.c_str());
    } else {
        if (!ecm_build_lcm_exponent_cached(exponent.v, phase.bound, 1, options.persistence.exponent_cache_dir,
                                           &detail, report, cancel, options.execution.exp_build_threads)) {
            if (ecm_stage1_stop_requested() || detail == "cancelled")
                return false;
            throw std::runtime_error("cannot build Pminus1 exponent: " + detail);
        }
        if (!detail.empty())
            ecm_ts_fprintf(stdout, "P-1 exponent [1 -> %llu]: %s\n", (unsigned long long)phase.bound,
                           detail.c_str());
    }

    // If we just built & cached a huge exponent, drop the full mpz_t immediately and switch
    // to windowed disk streaming so GPU execution uses only one ~64 MiB window.
    if (want_stream) {
        mpz_set_ui(exponent.v, 0);
        if (try_open_streamed()) {
            if (phase.extension && phase.extension->bits && phase.extension->bits != phase.bits)
                throw std::runtime_error("P-1 extension checkpoint exponent mismatch");
            if (phase.owl && phase.owl->bits != phase.bits)
                phase.owl = load_owl(phase.root, task.p, phase.bound, phase.bits);
            return true;
        }
        // Fallback if cache save failed (e.g. read-only directory): rebuild in memory.
        if (phase.extension) {
            if (!ecm_build_lcm_extension(exponent.v, phase.extension->from, phase.bound, report, cancel,
                                         options.execution.exp_build_threads))
                return false;
        } else {
            if (!ecm_build_lcm_exponent(exponent.v, phase.bound, 1, report, cancel,
                                        options.execution.exp_build_threads))
                return false;
        }
    }

    if (!phase.extension)
        mpz_mul_ui(exponent.v, exponent.v, 2UL * task.p);
    phase.bits = mpz_sizeinbase(exponent.v, 2);
    if (phase.extension && phase.extension->bits && phase.extension->bits != phase.bits)
        throw std::runtime_error("P-1 extension checkpoint exponent mismatch");
    if (phase.owl && phase.owl->bits != phase.bits)
        phase.owl = load_owl(phase.root, task.p, phase.bound, phase.bits);
    phase.exponent.resize((phase.bits + 31) / 32);
    mpz_export(phase.exponent.data(), nullptr, -1, 4, 0, 0, exponent.v);
    return true;
}

Pm1Progress advance(Phase& phase, const Pm1Task& task, uint64_t b2, const ecm_stage1::Stage1Options& options,
                    BatchProgress& progress, size_t lane, uint64_t offset, uint64_t pending, uint64_t old_b1,
                    uint64_t skipped = 1) {
    Pm1Progress state;
    double previous_seconds = 0;
    if (phase.extension) {
        auto& ext = *phase.extension;
        ext.bits = phase.bits;
        if (ext.residue.empty()) {
            ext.residue = ext.base;
            write_extension(phase.root, task.p, phase.bound, ext);
        }
        state = {ext.k, std::move(ext.residue), ext.errors};
        ecm_ts_fprintf(stdout, "P-1 Stage1 extend M%u B1=%llu -> %llu K_bits=%llu k=%llu/%llu lane=%zu\n", task.p,
                       (unsigned long long)ext.from, (unsigned long long)phase.bound,
                       (unsigned long long)phase.bits, (unsigned long long)state.k, (unsigned long long)phase.bits,
                       lane + 1);
    } else if (phase.owl) {
        state = {phase.owl->k, std::move(phase.owl->residue), phase.owl->errors};
        previous_seconds = phase.owl->seconds;
    } else {
        state.residue.assign((task.p + 31) / 32, 0);
        state.residue.front() = 3;
    }
#if defined(ECM_HAS_OPENCL_STAGE1_NTT)
    constexpr const char* backend = "OpenCL";
#else
    constexpr const char* backend = "CUDA";
#endif
    ecm_ts_fprintf(stdout, "P-1 Stage1 M%u B1=%llu B2=%llu %s device=%d k=%llu/%llu lane=%zu\n", task.p,
                   (unsigned long long)phase.bound, (unsigned long long)b2, backend,
                   options.execution.device_index, (unsigned long long)state.k, (unsigned long long)phase.bits,
                   lane + 1);
    const auto start_k = state.k;
    const bool extending = old_b1 != 0;
    const char* phase_name = !extending ? "stage1" : phase.bound < task.b1 ? "finish_old" : "extend";
    if (extending)
        ecm_ts_fprintf(stdout,
                       "P-1 Stage1 phase M%u old_B1=%llu target_B1=%llu phase=%s remaining_iter=%llu lane=%zu\n",
                       task.p, (unsigned long long)old_b1, (unsigned long long)task.b1, phase_name,
                       (unsigned long long)(phase.bits - start_k), lane + 1);
    progress.start(lane, offset + start_k - skipped, offset + phase.bits - skipped + pending, old_b1, task.b1,
                   phase_name);
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    auto last_save = begin, block_start = begin;
    const auto ready = [&](const std::string& plan) {
        progress.ready(lane, plan);
        block_start = Clock::now();
    };
    const auto verified = [&](const Pm1Progress& block) {
        const auto now = Clock::now();
        const bool stop = ecm_stage1_stop_requested();
        progress.update(lane, offset + block.k - skipped,
                        std::chrono::duration<double, std::milli>(now - block_start).count());
        if (stop || block.k == phase.bits ||
            (options.persistence.ckpt_ms &&
             now - last_save >= std::chrono::milliseconds(options.persistence.ckpt_ms))) {
            if (phase.extension) {
                auto& ext = *phase.extension;
                ext.k = block.k;
                ext.errors = block.errors;
                ext.residue = block.residue;
                write_extension(phase.root, task.p, phase.bound, ext);
            } else {
                const auto elapsed = previous_seconds + std::chrono::duration<double>(now - begin).count();
                write_owl(phase.root, task.p, phase.bound, b2, phase.bits,
                          {block.k, block.errors, elapsed, block.residue}, options.persistence.ckpt_backups);
            }
            last_save = now;
            ecm_ts_fprintf(stdout, "P-1 verified k=%llu/%llu errors=%u M%u B1=%llu lane=%zu\n",
                           (unsigned long long)block.k, (unsigned long long)phase.bits, block.errors, task.p,
                           (unsigned long long)phase.bound, lane + 1);
        }
        block_start = Clock::now();
        return !stop;
    };
    if (state.k < phase.bits) {
        auto run_backend = [&](const std::vector<uint32_t>& exp_words, Pm1Progress initial,
                               const std::function<bool(const Pm1Progress&)>& cb) -> Pm1Progress {
            const auto* base = phase.extension ? &phase.extension->base : nullptr;
#if defined(ECM_HAS_OPENCL_STAGE1_NTT)
            return ecm_opencl_stage1::run_pm1(options, task.p, phase.bound, exp_words, std::move(initial), cb,
                                              base, ready);
#else
            return ecm_cuda_stage1::run_pm1(options, task.p, exp_words, std::move(initial), cb, base, ready);
#endif
        };

        if (!phase.streamed) {
            state = run_backend(phase.exponent, std::move(state), verified);
        } else {
            const uint64_t window_bits = phase.streamed->stride_words * 64ull;
            while (state.k < phase.bits && !ecm_stage1_stop_requested()) {
                const uint64_t slice_bits = std::min<uint64_t>(window_bits, phase.bits - state.k);
                std::vector<uint32_t> slice_words;
                std::string why;
                if (!phase.streamed->extract_msb_window(state.k, slice_bits, slice_words, &why))
                    throw std::runtime_error("cannot read streamed P-1 exponent window: " + why);
                const uint64_t window_start_k = state.k;
                Pm1Progress local_state{1, std::move(state.residue), state.errors};
                auto map_verified = [&](const Pm1Progress& local_block) -> bool {
                    Pm1Progress global_block{window_start_k + (local_block.k - 1), local_block.residue,
                                             local_block.errors};
                    return verified(global_block);
                };
                local_state = run_backend(slice_words, std::move(local_state), map_verified);
                state.k = window_start_k + (local_state.k - 1);
                state.residue = std::move(local_state.residue);
                state.errors = local_state.errors;
                // Release window memory immediately before loading the next window.
                slice_words.clear();
                slice_words.shrink_to_fit();
                if (local_state.k < slice_bits + 1)
                    break;
            }
        }
    }
    return state;
}
} // namespace

Outcome run(const Pm1Task& task, uint64_t b2, const ecm_stage1::Stage1Options& options,
            const std::filesystem::path& owl_root, const std::filesystem::path& prime95_dir,
            BatchProgress& progress, size_t lane) {
    if (options.execution.selection.target != ecm_stage1::ExecutionTarget::Gpu)
        throw std::runtime_error("Pminus1 requires a Stage1 NTT worker with target=gpu");
    Integer target;
    std::string detail;
    if (!ecm_compute_pm1_target(task, target.v, detail))
        throw std::runtime_error(detail);
    fs::create_directories(owl_root);
    const auto owner = "p1-" + std::to_string(task.p);
    ecm_io::ExclusiveLease lease(owl_root / owner), prior_lease;
    const auto name = prime95_name(task.p);
    const auto destination = prime95_dir / name;
    auto existing = load_prime95(destination, task.p);
    const auto legacy = "m" + std::to_string(task.p);
    const auto read_legacy = [&](const fs::path& dir) {
        return task.p >= 10000000 && legacy != name ? load_prime95(dir / legacy, task.p)
                                                    : std::optional<Prime95Save>{};
    };
    const auto read_endpoint = [&](const fs::path& dir) {
        auto save = load_prime95(dir / name, task.p);
        if (save)
            return save;
        return read_legacy(dir);
    };
    const auto legacy_destination = existing ? std::optional<Prime95Save>{} : read_legacy(prime95_dir);
    const auto& published = existing ? existing : legacy_destination;
    const auto local =
        ecm_io::same_file_resource(destination, owl_root / name) ? published : read_endpoint(owl_root);
    if (published && published->b1 > task.b1)
        throw std::runtime_error("requested B1 is below the existing Prime95 endpoint: " + destination.u8string());

    Phase current{owl_root, task.b1};
    std::optional<Phase> prior;
    bool prior_owned = false;
    std::optional<Prime95Save> source;
    auto display = load_extension_progress(owl_root, task.p, task.b1);
    auto try_load_current = [&]() {
        const uint64_t stage0_max_hint = pm1_stage0_max_b1(options);
        if (stage0_max_hint > 0 && task.b1 > stage0_max_hint) {
            try {
                return load_phase(current, task.p);
            } catch (const std::exception&) {
                current.extension.reset();
                current.owl.reset();
                return false;
            }
        }
        return load_phase(current, task.p);
    };
    if (local && local->done && local->b1 == task.b1) {
        source = local;
    } else if (!try_load_current()) {
        const auto roots = previous_roots(owl_root, task.p, task.b1);
        // Reuse the old phase chosen when this expansion began, even if its
        // endpoint was already saved before the new exponent could start.
        if (display) {
            if (const auto found = roots.find(display->from); found != roots.end()) {
                prior_lease.acquire(found->second / owner);
                Phase candidate{found->second, found->first};
                if (load_phase(candidate, task.p)) {
                    prior = std::move(candidate);
                    prior_owned = true;
                } else
                    prior_lease.release();
            }
            if (!prior)
                display.reset();
        }
        // An unfinished local exponent must run to its own boundary first.
        if (!display)
            for (const auto& [bound, path] : roots) {
                Phase candidate{path, bound};
                if (!load_phase(candidate, task.p))
                    continue;
                const bool unfinished = candidate.extension ? candidate.extension->k < candidate.extension->bits
                                                            : candidate.owl->k < candidate.owl->bits;
                if (unfinished) {
                    prior_lease.acquire(path / owner);
                    candidate = {path, bound};
                    if (!load_phase(candidate, task.p))
                        throw std::runtime_error("P-1 checkpoint disappeared");
                    prior = std::move(candidate);
                    prior_owned = true;
                    break;
                }
                if (!prior)
                    prior = std::move(candidate);
            }
        const bool unfinished = prior && (prior->extension ? prior->extension->k < prior->extension->bits
                                                           : prior->owl->k < prior->owl->bits);
        if (!display && !unfinished) {
            source = published;
            auto consider = [&](const fs::path& dir) {
                if (ecm_io::same_file_resource(dir / name, destination))
                    return;
                auto candidate = read_endpoint(dir);
                if (candidate && candidate->b1 <= task.b1 && (!source || candidate->b1 > source->b1))
                    source = std::move(candidate);
            };
            consider(owl_root);
            consider(owl_root.parent_path().parent_path()); // Imported m file next to ecm.toml.
            for (const auto& [bound, path] : roots) {
                if (source && bound <= source->b1)
                    break;
                consider(path);
            }
            if (source && (!prior || source->b1 >= prior->bound))
                prior.reset();
            else
                source.reset();
        }
        if (prior || (source && source->b1 < task.b1)) {
            current.extension.emplace();
            current.extension->from = prior ? prior->bound : source->b1;
            if (source)
                current.extension->base = std::move(source->residue);
        }
    }
    Pm1Progress state;
    const uint64_t stage0_max = pm1_stage0_max_b1(options);
    const uint64_t batch_span = pm1_internal_stage1_batch_span();
    const bool has_direct_checkpoint =
        current.owl.has_value() ||
        (current.extension.has_value() && (current.extension->k > 1 || current.extension->bits > 0));
    const uint64_t start_b1 = prior ? prior->bound : (source ? source->b1 : 0);
    // Only split into Stage 0 (base-3) + transparent Stage 1 streaming batches when:
    //  - starting from 0 with B1 > pm1_stage0_max_b1 (> 0), OR
    //  - extending an existing save across a span larger than the internal Stage 1 batch span.
    // Whenever start_b1 == 0 && (stage0_max == 0 || task.b1 <= stage0_max), 100% single Stage 0 base-3 path.
    const bool needs_two_stage = !has_direct_checkpoint && !(source && source->b1 == task.b1 && !prior) &&
                                 ((start_b1 == 0 && stage0_max > 0 && task.b1 > stage0_max) ||
                                  (start_b1 > 0 && task.b1 > start_b1 && (task.b1 - start_b1) > batch_span));
    if (source && source->b1 == task.b1 && !prior) {
        state.residue = std::move(source->residue);
        ecm_ts_fprintf(stdout, "P-1 Stage1 M%u B1=%llu using completed Prime95 endpoint\n", task.p,
                       (unsigned long long)task.b1);
        progress.start(lane, 0, 0, 0, task.b1, "completed");
    } else if (needs_two_stage) {
        // Count the actual intervals including a short first/last extension.
        // An imported endpoint represents one previously completed interval.
        const uint64_t first = start_b1 ? start_b1 : stage0_max;
        const uint64_t next = next_stage1_batch_bound(first, task.b1, batch_span);
        uint64_t part = 1;
        if (stage0_max && first > stage0_max && first % batch_span == 0)
            part += first / batch_span - stage0_max / batch_span;
        const uint64_t parts = part + 1 + (task.b1 - next) / batch_span + ((task.b1 - next) % batch_span != 0);
        uint64_t cur_b1 = 0;
        std::vector<uint32_t> cur_residue;
        if (prior) {
            if (!prior_owned) {
                prior_lease.acquire(prior->root / owner);
                if (!load_phase(*prior, task.p))
                    throw std::runtime_error("P-1 checkpoint disappeared");
            }
            progress.segment(lane, {part, parts, prior->extension ? prior->extension->from : 0, first, task.b1});
            if (!prepare(*prior, task, options, progress, lane))
                return {};
            const auto saved_b2 = prior->owl ? prior->owl->b2 : b2;
            const auto remaining = prior->bits - prior->cursor();
            auto old = remaining ? advance(*prior, task, saved_b2, options, progress, lane, 0, 0, prior->bound)
                                 : Pm1Progress{prior->bits,
                                               prior->extension ? std::move(prior->extension->residue)
                                                                : std::move(prior->owl->residue),
                                               0};
            if (old.k != prior->bits || ecm_stage1_stop_requested())
                return {};
            const auto old_archive = load_prime95(prior->root / name, task.p);
            write_prime95(prior->root, task.p, prior->bound, old.residue, nullptr,
                          old_archive ? &*old_archive : nullptr);
            cur_b1 = prior->bound;
            cur_residue = std::move(old.residue);
            remove_pm1_checkpoints(prior->root, task.p);
            prior.reset();
        } else if (source && source->b1 < task.b1) {
            cur_b1 = source->b1;
            cur_residue = std::move(source->residue);
        }

        // Stage 0: [1 -> stage0_max] using fast base-3 path, checkpointed directly in owl_root.
        if (cur_b1 == 0 && stage0_max > 0 && task.b1 > stage0_max) {
            Phase stage0{owl_root, stage0_max};
            stage0.owl = load_owl(owl_root, task.p, stage0_max, 0);
            if (stage0.owl && stage0.owl->k == 1)
                stage0.owl.reset();
            ecm_ts_fprintf(stdout, "P-1 Stage0 M%u [1 -> %llu] target_B1=%llu lane=%zu\n", task.p,
                           (unsigned long long)stage0_max, (unsigned long long)task.b1, lane + 1);
            progress.segment(lane, {part, parts, 0, stage0_max, task.b1});
            if (!prepare(stage0, task, options, progress, lane))
                return {};
            state = advance(stage0, task, b2, options, progress, lane, 0, 0, 0);
            if (state.k != stage0.bits)
                return {};
            cur_b1 = stage0_max;
            cur_residue = state.residue;
            const auto prev_local = load_prime95(owl_root / name, task.p);
            write_prime95(owl_root, task.p, cur_b1, cur_residue, nullptr, prev_local ? &*prev_local : nullptr);
            if (ecm_io::same_file_resource(prime95_dir / name, owl_root / name))
                existing = load_prime95(prime95_dir / name, task.p);
            remove_pm1_checkpoints(owl_root, task.p);
        }

        // Stage 1: transparent internal streaming batches above cur_b1 with GPU sliding-window
        // exponentiation; checkpoints live directly in owl_root (no chunk-* directories).
        while (cur_b1 < task.b1) {
            const uint64_t next_hi = next_stage1_batch_bound(cur_b1, task.b1, batch_span);
            Phase batch{owl_root, next_hi};
            try {
                batch.extension = load_extension(owl_root, task.p, next_hi);
            } catch (const std::exception&) {
                batch.extension.reset();
            }
            if (!batch.extension || batch.extension->from != cur_b1) {
                batch.extension.emplace();
                batch.extension->from = cur_b1;
                batch.extension->base = cur_residue;
            }
            ecm_ts_fprintf(stdout, "P-1 Stage1 batch M%u [%llu -> %llu] target_B1=%llu lane=%zu\n", task.p,
                           (unsigned long long)cur_b1, (unsigned long long)next_hi, (unsigned long long)task.b1,
                           lane + 1);
            progress.segment(lane, {++part, parts, cur_b1, next_hi, task.b1});
            if (!prepare(batch, task, options, progress, lane))
                return {};
            state = advance(batch, task, b2, options, progress, lane, 0, 0, cur_b1);
            if (state.k != batch.bits)
                return {};
            cur_b1 = next_hi;
            cur_residue = state.residue;
            if (cur_b1 < task.b1) {
                const auto prev_local = load_prime95(owl_root / name, task.p);
                write_prime95(owl_root, task.p, cur_b1, cur_residue, nullptr, prev_local ? &*prev_local : nullptr);
                if (ecm_io::same_file_resource(prime95_dir / name, owl_root / name))
                    existing = load_prime95(prime95_dir / name, task.p);
            }
            remove_pm1_checkpoints(owl_root, task.p);
        }
        state.residue = std::move(cur_residue);
    } else {
        // The last interval may be resumed directly from a saved endpoint.
        if (!prior && !display && current.extension && stage0_max && task.b1 > stage0_max &&
            current.extension->from >= stage0_max && current.extension->from < task.b1) {
            const auto from = current.extension->from;
            const auto parts = 2 + from / batch_span - stage0_max / batch_span;
            progress.segment(lane, {parts, parts, from, task.b1, task.b1});
        }
        if (!prepare(current, task, options, progress, lane))
            return {};
        const uint64_t old_b1 = current.extension ? current.extension->from : 0;
        uint64_t offset = display && display->from == old_b1 ? display->old_iterations : 0;
        if (prior) {
            if (!prior_owned) {
                prior_lease.acquire(prior->root / owner);
                if (!load_phase(*prior, task.p))
                    throw std::runtime_error("P-1 checkpoint disappeared");
            }
            if (!prepare(*prior, task, options, progress, lane))
                return {};
            const auto saved_b2 = prior->owl ? prior->owl->b2 : b2;
            const auto remaining = prior->bits - prior->cursor();
            if (offset >= prior->bits)
                offset = 0;
            if (remaining > offset) {
                offset = remaining;
                write_extension_progress(owl_root, task.p, task.b1, {old_b1, offset});
            }
            auto old = remaining ? advance(*prior, task, saved_b2, options, progress, lane, 0, current.bits - 1,
                                           old_b1, prior->bits - offset)
                                 : Pm1Progress{prior->bits,
                                               prior->extension ? std::move(prior->extension->residue)
                                                                : std::move(prior->owl->residue),
                                               0};
            if (old.k != prior->bits || ecm_stage1_stop_requested())
                return {};
            const auto old_archive = load_prime95(prior->root / name, task.p);
            write_prime95(prior->root, task.p, prior->bound, old.residue, nullptr,
                          old_archive ? &*old_archive : nullptr);
            current.extension->base = std::move(old.residue);
            current.extension->bits = current.bits;
            current.extension->residue = current.extension->base;
            write_extension(owl_root, task.p, task.b1, *current.extension);
            remove_pm1_checkpoints(prior->root, task.p);
            prior.reset();
        }
        state = advance(current, task, b2, options, progress, lane, offset, 0, old_b1);
        if (state.k != current.bits)
            return {};
    }
    Outcome result;
    auto path = write_prime95(prime95_dir, task.p, task.b1, state.residue, &result.save_hash,
                              existing ? &*existing : nullptr, owl_root);
    Integer g;
    mpz_import(g.v, state.residue.size(), -1, sizeof(uint32_t), 0, 0, state.residue.data());
    mpz_sub_ui(g.v, g.v, 1);
    mpz_gcd(g.v, g.v, target.v);
    result.completed = true;
    result.whole_target = mpz_cmp(g.v, target.v) == 0;
    if (!result.whole_target && mpz_cmp_ui(g.v, 1) > 0) {
        std::vector<char> digits(mpz_sizeinbase(g.v, 10) + 2);
        result.factor = mpz_get_str(digits.data(), 10, g.v);
    }
    remove_pm1_checkpoints(owl_root, task.p);
    ecm_ts_fprintf(stdout, "P-1 Stage1 complete M%u B1=%llu lane=%zu result=%s save=%s\n", task.p,
                   (unsigned long long)task.b1, lane + 1,
                   result.whole_target     ? "gcd=target"
                   : result.factor.empty() ? "no factor"
                                           : result.factor.c_str(),
                   path.u8string().c_str());
    return result;
}
} // namespace ecm_pm1
