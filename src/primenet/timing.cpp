#include "client.h"
#include "common/prpcf/cache.h"
#include "ecm/platform/calendar_time.h"
#include "ecm/platform/log_scan.h"
#include "ecm/stage1/iteration_progress.h"
#include "ecm/stage1/ntt_length.h"
#include "ecm/stage1/prp_points.h"
#include "ecm/stage1/prp_power.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/prp_proof_progress.h"
#include "io/binary.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>

namespace primenet {
namespace {
using Stamp = fs::file_time_type;

uint64_t age(Stamp stamp) {
    const auto delta =
        std::chrono::duration_cast<std::chrono::seconds>(Stamp::clock::now() - stamp).count();
    return delta < -60 ? UINT64_MAX : uint64_t(std::max<int64_t>(0, delta));
}
} // namespace

// ECM and PRP reports share one bounded log snapshot per worker log.
const std::string& Config::log_tail(const Worker& w) const {
    auto [it, created] = log_tails.try_emplace(w.log);
    auto& data = it->second;
    if (created && !w.log.empty()) {
        std::error_code err;
        auto stamp = fs::last_write_time(w.log, err);
        if (err || age(stamp) > 7200)
            return data;
        std::ifstream f(w.log, std::ios::binary | std::ios::ate);
        const std::streamoff length = f.tellg();
        if (length <= 0)
            return data;
        constexpr std::streamoff limit = 512 * 1024;
        const auto bytes = std::min(length, limit + 1);
        data.resize(size_t(bytes));
        f.seekg(length - bytes);
        if (!f.read(data.data(), bytes)) {
            data.clear();
        } else if (bytes > limit) {
            // A cut worker tag must never turn another worker's sample into an untagged one.
            const auto end = data.find('\n');
            data.erase(0, end == data.npos ? data.size() : end + 1);
        }
    }
    return data;
}

// ECM timing and progress.
namespace {
using View = std::string_view;

std::string local_stamp(std::time_t value) {
    std::tm local{};
    char stamp[24]{};
    if (!ecm_platform::local_time(value, local) ||
        !std::strftime(stamp, sizeof(stamp), "[%Y-%m-%d %H:%M:%S]", &local))
        return {};
    return stamp;
}

View field_value(View line, View name) {
    const auto pos = line.find(name);
    return pos == View::npos ? View{} : ecm_log::token(line.substr(pos + name.size()));
}

// A single slow curve should not multiply a transient stall across the whole queue.
struct Recent {
    std::array<double, 5> values{};
    size_t next = 0, size = 0;

    double add(double seconds) {
        values[next] = seconds;
        next = (next + 1) % values.size();
        size = std::min(size + 1, values.size());
        auto ordered = values;
        std::sort(ordered.begin(), ordered.begin() + size);
        return (ordered[(size - 1) / 2] + ordered[size / 2]) / 2;
    }
};

struct Window {
    unsigned batch = 0;
    Recent first, second;
    bool cadence = false;
};

void observe(View line, Window& window, CurveTiming& sample) {
    const auto kind = ecm_log::token(line);
    auto& batch = window.batch;
    double seconds = 0;
    if (kind == "START:" || kind == "ECM-ELF") {
        // Keep the last estimate until the new task has a valid reading.
        window = {};
    } else if (kind == "stage1_ntt_batch_complete:") {
        batch = 0;
    } else if (kind == "stage1_ntt_batch:" || kind == "stage1_ntt_plan:" ||
               line.substr(0, 17) == "Stage1 execution:") {
        // Older NTT progress rows depend on the preceding batch header.
        batch = 0;
        ecm_log::number(field_value(line, kind == "Stage1" ? " ntt_batch=" : " curves="), batch);
    } else if (kind == "stage1_ntt_progress:") {
        unsigned done = 0, total = 0;
        double rate = 0;
        if (line.find(" curves=") != View::npos) {
            batch = 0;
            ecm_log::number(field_value(line, " curves="), batch);
        }
        const auto units =
            field_value(line, line.find(" columns=") != View::npos ? " columns=" : " bits=");
        if (!batch || batch > ecm_stage1::stage1_ntt_max_curves ||
            !ecm_log::pair(units, done, total) || !total || done > total ||
            !ecm_log::number(field_value(line, " iter_per_s="), rate) || rate <= 0)
            return;
        // The rate measures the whole batch. Elapsed time may start at a checkpoint.
        seconds = total / rate / batch;
    } else if (kind == "GPU:" || kind == "stage1:") {
        const auto start = line.find(" (~");
        const auto end = line.find(" s/curve)");
        if (start == View::npos || end == View::npos || end <= start + 3 ||
            line.find("%") > start ||
            !ecm_log::number(line.substr(start + 3, end - start - 3), seconds))
            return;
    } else if (kind == "curve_done:") {
        // Parallel workers report the queue cadence separately from each curve's latency.
        const bool cadence = line.find(" queue_s_per_curve=") != View::npos;
        const auto key = cadence ? " queue_s_per_curve=" : " wall=";
        unsigned long long ordinal = 0, total = 0;
        if (!ecm_log::pair(field_value(line, "curve_done: "), ordinal, total) || !ordinal ||
            ordinal > total || !ecm_log::number(field_value(line, key), seconds) || seconds <= 0 ||
            seconds > 31536000)
            return;
        if (cadence != window.cadence)
            window.second = {};
        window.cadence = cadence;
        sample.stage2 = window.second.add(seconds);
        return;
    }
    if (seconds > 0 && seconds <= 31536000)
        sample.stage1 = window.first.add(seconds);
}
} // namespace

CurveTiming Config::curve_timing(const Worker& w) const {
    auto [it, created] = curve_timings.try_emplace(w.log);
    auto& samples = it->second;
    if (created) {
        // Scan each shared tail once per sync. A busy worker can keep the file
        // fresh long after another worker's last sample has expired.
        std::string_view data = log_tail(w);
        const auto now = std::time(nullptr);
        const auto oldest = local_stamp(now - 7200), newest = local_stamp(now + 60);
        std::map<int, Window> windows;
        while (!data.empty()) {
            const auto end = data.find('\n');
            if (end == View::npos)
                break;
            auto line = data.substr(0, end);
            data.remove_prefix(end + 1);
            if (!ecm_log::single_line(line))
                continue;
            int n = 1;
            if (line.substr(0, 9) == "[Worker #") {
                const auto close = line.find("] ");
                if (close == View::npos || close <= 9 ||
                    !ecm_log::number(line.substr(9, close - 9), n) || n < 1 ||
                    size_t(n) > workers.size())
                    continue;
                line.remove_prefix(close + 2);
            }
            if (!line.empty() && line.front() == '[') {
                const auto stamp = line.substr(0, 21);
                if (line.size() < 22 || line.substr(20, 2) != "] " || stamp < oldest ||
                    stamp > newest ||
                    stamp.substr(1, 19).find_first_not_of("0123456789-: ") != View::npos)
                    continue;
                line.remove_prefix(22);
            }
            observe(line, windows[n], samples[n]);
        }
    }
    return samples[w.number];
}

// PRP timing, proof progress and remaining work.
namespace {
bool usable_rate(double rate) {
    return std::isfinite(rate) && rate > 0 && rate < 1e10;
}

struct Snapshot {
    unsigned step;
    Stamp stamp;
};

// Read an atomic file once. A proof point binds its absolute iteration in the
// filename AND the CRC-protected header. Rotating checkpoints encode it in the body.
std::optional<Snapshot> read_point(const fs::path& dir, unsigned p, const std::string& name,
                                   unsigned step, bool rotating, std::string* endpoint = nullptr) {
    const auto path = dir / name;
    const size_t bytes = (p + 7) / 8;
    const auto stamp = fs::last_write_time(path);
    auto data = ecm_prpcf::read_record(dir, p, name, bytes + (rotating ? 8 : 0));
    if (data.empty() || fs::last_write_time(path) != stamp)
        return {};
    ecm_io::binary::Reader in(data);
    if (rotating) {
        step = in.u32();
        in.u32();
    }
    const auto x = in.take(bytes);
    const unsigned mask = 255u >> ((8 - p % 8) % 8);
    if (step > p || x.find_first_not_of('\0') == x.npos ||
        static_cast<unsigned char>(x.back()) > mask ||
        (static_cast<unsigned char>(x.back()) == mask &&
         x.substr(0, bytes - 1).find_first_not_of(char(255)) == x.npos))
        return {};
    if (endpoint)
        *endpoint = std::move(data);
    return Snapshot{step, stamp};
}

PrpReading checkpoint(const Worker& w, unsigned p) {
    require(p >= 3 && p <= 2147483647, "invalid PRP exponent");
    const auto dir = w.prp_cache / ("M" + std::to_string(p) + "-3");
    PrpReading result;
    if (!fs::exists(dir))
        return result;
    const auto power = w.s1.prp_cf_proof ? ecm_prpcf::proof_power(p, w.s1.prp_cf_power, true) : 0;
    const auto ends = ecm_prpcf::points(p, power);
    std::vector<Snapshot> samples;
    // Only contiguous points for the current power qualify. Validate the
    // leading edge, avoiding a reread of gigabytes of residues on each poll.
    size_t contiguous = 0;
    using ecm_prpcf::point_name;
    for (auto i : ends) {
        const auto f = dir / point_name(i);
        if (!fs::is_regular_file(f))
            break;
        ++contiguous;
    }
    const bool points_present = contiguous != 0;
    // Completed chains can discard intermediate points. Match load_proof:
    // a lone endpoint cannot substitute for a checked fold of this power.
    const auto key = "fold-" + std::to_string(power);
    if (power && contiguous < ends.size() && fs::is_regular_file(dir / key) &&
        fs::is_regular_file(dir / point_name(p))) {
        std::string endpoint;
        if (auto last = read_point(dir, p, point_name(p), p, false, &endpoint)) {
            const auto fold = ecm_prpcf::read_record(dir, p, key, (power + 3) * endpoint.size());
            if (fold.compare(0, endpoint.size(), endpoint) == 0) {
                result.iteration = p;
                result.sample_age = age(last->stamp);
                return result;
            }
        }
    }
    while (contiguous && samples.size() < 3) {
        auto i = ends[--contiguous];
        auto v = read_point(dir, p, point_name(i), i, false);
        if (v)
            samples.push_back(*v);
        else
            samples.clear();
    }
    bool rotating = false;
    for (auto key : {"resume", "backup"}) {
        if (!fs::exists(dir / key))
            continue;
        rotating = true;
        auto v = read_point(dir, p, key, 0, true);
        if (v)
            samples.push_back(*v);
    }
    if (samples.empty()) {
        if (rotating || points_present)
            result.error = "no valid PRP checkpoint for M" + std::to_string(p);
        return result;
    }
    std::sort(samples.begin(), samples.end(), [](auto& a, auto& b) { return a.step > b.step; });
    const auto& last = samples.front();
    result.iteration = last.step;
    result.sample_age = age(last.stamp);
    if (result.sample_age > 7 * 86400)
        return result;
    double best = 0;
    for (auto& prior : samples) {
        const double span = std::chrono::duration<double>(last.stamp - prior.stamp).count();
        if (last.step <= prior.step || span < 1 || span > 1800 || span <= best)
            continue;
        const double rate = (last.step - prior.step) / span;
        if (usable_rate(rate)) {
            result.rate = rate;
            result.source = "checkpoint";
            best = span;
        }
    }
    return result;
}

// Only complete records belong to a sampling window. Worker 1 also accepts
// historical untagged rows. A timestamp may follow the worker tag.
std::string_view next_sample(std::string_view& data, std::string_view marker, std::string_view tag,
                             bool allow_untagged) {
    while (!data.empty()) {
        const auto pos = data.find(marker);
        if (pos == data.npos)
            break;
        const auto end = data.find('\n', pos);
        if (end == data.npos)
            break;
        const auto start = data.rfind('\n', pos) + 1;
        auto prefix = data.substr(start, pos - start);
        const auto line = data.substr(pos, end - pos);
        data.remove_prefix(end + 1);
        if (prefix.substr(0, tag.size()) == tag)
            prefix.remove_prefix(tag.size());
        else if (!allow_untagged)
            continue;
        const auto first = prefix.find_first_not_of(" \t");
        if (first != prefix.npos) {
            prefix = prefix.substr(first, prefix.find_last_not_of(" \t") - first + 1);
            if (prefix.front() != '[' || prefix.back() != ']' ||
                prefix.substr(1, prefix.size() - 2).find_first_not_of("0123456789-: .") !=
                    prefix.npos)
                continue;
        }
        return line;
    }
    return {};
}

// New logs carry per-task iter and iter_per_s. In older logs only lane_iter
// was per-task. Never divide the new rate by the batch width a second time.
void from_log(const Config& c, const Worker& w, unsigned p, PrpReading& out) {
    std::string_view data = c.log_tail(w);
    const auto tag = "[Worker #" + std::to_string(w.number) + "]";
    double beginning = 0, last = 0, average = 0;
    unsigned first = 0, step = 0, batch = 0;
    bool individual = false;
    for (;;) {
        const auto line = next_sample(data, "prp_progress:", tag, w.number == 1);
        if (line.empty())
            break;
        const auto sample = ecm_log::iteration_progress(line);
        if (!sample || !sample->prp || sample->p != p || !sample->batch)
            continue;
        const unsigned lane = static_cast<unsigned>(sample->done); // bounded by p in both formats
        const unsigned width = sample->batch;
        const bool current = sample->lane != 0;
        const double elapsed = sample->elapsed;
        if (!batch || current != individual || width != batch || elapsed < last || lane < step ||
            elapsed - beginning > 180) {
            beginning = elapsed;
            first = lane;
        }
        step = lane;
        last = elapsed;
        batch = width;
        individual = current;
        average = sample->rate;
    }
    if (!batch || last < 5 || !step)
        return;
    const double slope =
        last - beginning >= 5 && step > first ? (step - first) / (last - beginning) : 0;
    const auto rate = usable_rate(slope) ? slope : average;
    if (!usable_rate(rate))
        return;
    out.batch = batch;
    if (slope > 0 || !out.rate) {
        std::error_code ec;
        const auto stamp = fs::last_write_time(w.log, ec);
        if (ec || age(stamp) > 7200)
            return;
        out.sample_age = age(stamp);
        out.rate = rate;
        out.source = slope > 0 || individual ? "lane_log" : "batch_log";
    }
}

uint64_t seconds(double value) {
    return uint64_t(std::ceil(std::clamp(value, 1., double(INT32_MAX))));
}

using ProofSample = ecm_prpcf::ProofSample;

unsigned proof_power(const Worker& w, unsigned exponent) {
    return w.s1.prp_cf_proof ? ecm_prpcf::proof_power(exponent, w.s1.prp_cf_power, true) : 0;
}

bool cpu_proof(const Worker& w, unsigned exponent) {
    return w.s1.execution_target == "cpu" || exponent < ecm_stage1::prpll_short_carry_min_exponent;
}

std::string timing_group(unsigned power, unsigned batch, bool chain) {
    return std::to_string(power) + (chain ? "-chain-" : "-endpoint-") + std::to_string(batch);
}

// A worker can finish and publish a proof between two syncs. Retain that
// observation even when its assignment has already left the queue.
std::map<unsigned, ProofSample> proof_samples(const Config& c, const Worker& w, Json& latch,
                                              const std::string& profile, uint64_t now) {
    std::map<unsigned, ProofSample> latest;
    if (!w.s1.prp_cf_proof)
        return latest;
    std::string_view data = c.log_tail(w);
    const auto tag = "[Worker #" + std::to_string(w.number) + "]";
    for (;;) {
        const auto line = next_sample(data, "prp_proof:", tag, w.number == 1);
        if (line.empty())
            break;
        ProofSample v;
        if (!v.parse(line) || !v.at || v.at > now || now - v.at > 7200 ||
            v.power != proof_power(w, v.p))
            continue;
        const auto span = (v.p + (1u << v.power) - 1) >> v.power;
        if (v.phase != "prepare" || v.backend != "pending") {
            if (v.backend != "cpu" && v.backend != "cuda" && v.backend != "opencl")
                continue;
            if (cpu_proof(w, v.p) != (v.backend == "cpu"))
                continue;
            if (v.backend != "cpu" &&
                (w.s1.gpu_backend == "cuda" || w.s1.gpu_backend == "opencl") &&
                v.backend != w.s1.gpu_backend)
                continue;
        }
        if (v.phase == "prepare") {
            if (v.total != std::max(1u, v.factor_bits) || v.done > v.factor_bits)
                continue;
        } else if (v.total != (v.phase == "fold" ? (1u << v.power) - 1 + v.power : span))
            continue;
        if (v.phase == "complete" && (v.done != span || v.fold <= 0 || v.elapsed <= 0 ||
                                      v.prep + v.fold + v.elapsed >= 7 * 86400))
            continue;
        // A resumed job paid for only a suffix. Keep its live status but
        // never teach the full-job estimator that shortened duration.
        if (v.phase == "complete" && !v.resumed) {
            auto& history = field(latch, "proof_timing");
            const auto remember = [&](Json& saved) {
                if (count(saved, "at") >= v.at)
                    return;
                saved.set("at", num(v.at));
                saved.set("profile", str(profile));
                saved.set("exponent", num(v.p));
                saved.set("batch", num(v.batch));
                saved.set("prep_ms", num(uint64_t(std::ceil(v.prep * 1000))));
                saved.set("factor_bits", num(v.factor_bits));
                saved.set("test_us", num(uint64_t(std::round(v.test * 1e6))));
                saved.set("fold_ms", num(uint64_t(std::ceil(v.fold * 1000))));
                saved.set("verify_ms", num(uint64_t(std::ceil(v.elapsed * 1000))));
            };
            remember(field(history, std::to_string(v.power)));
            if (v.ran_chain >= 0)
                remember(field(history, timing_group(v.power, v.batch, v.ran_chain != 0)));
        }
        if (now - v.at <= 1800 && v.at >= latest[v.p].at)
            latest[v.p] = v;
    }
    return latest;
}

uint64_t proof_time(const Worker& w, const Json& latch, const std::string& profile,
                    const PrpLane& lane, unsigned power, uint64_t now, const ProofSample& v,
                    double rate, unsigned width, uint64_t& prepare_ms) {
    const auto exponent = lane.exponent;
    if (!power)
        return 0;
    if (v.phase == "complete")
        return 1;
    if (v.eta > 0)
        return seconds(v.eta);
    const auto& history = latch.get("proof_timing");
    const auto& matching =
        history.get(timing_group(power, v.batch ? v.batch : width, v.ran_chain != 0));
    const auto usable = [&](const Json& sample) {
        const auto ref = count(sample, "exponent"), at = count(sample, "at");
        return sample.get("profile").text() == profile && at <= now && now - at <= 7 * 86400 &&
               ref >= 3 && ref <= INT32_MAX &&
               cpu_proof(w, exponent) == cpu_proof(w, unsigned(ref)) && exponent >= .5 * ref &&
               exponent <= 2. * ref;
    };
    const auto& sample = usable(matching) ? matching : history.get(std::to_string(power));
    const auto ref = count(sample, "exponent");
    double prep = 0, fold = 0, verify = 0;
    if (usable(sample)) {
        const double scale = ecm_prpcf::prp_cost(exponent) / ecm_prpcf::prp_cost(double(ref));
        const auto bits = count(sample, "factor_bits");
        const double test = count(sample, "test_us") * .000001;
        const double duration = count(sample, "prep_ms") * .001;
        prep = ecm_prpcf::PreparationCost{duration - test, test}.seconds(
            lane.factor_bits, bits <= ref ? bits : 0, scale);
        fold = count(sample, "fold_ms") * .001 * scale;
        verify = count(sample, "verify_ms") * .001 * scale;
    }
    if (v.phase == "verify" || (v.phase == "fold" && v.done == v.total)) {
        const auto span = (exponent + (1u << power) - 1) >> power;
        if (v.phase == "verify" && v.done && v.elapsed > 0)
            return seconds(v.elapsed * (span - v.done) / v.done);
        if (!verify && usable_rate(rate))
            verify = span / rate;
        return verify ? seconds(verify) : 0;
    }
    if (v.phase.empty() || v.phase == "prepare") {
        if (v.phase == "prepare") {
            if (v.prep_eta >= 0)
                prep = v.prep_eta;
            else if (prep)
                prep = std::max(0., prep - v.elapsed);
        }
        if (prep > 0)
            prepare_ms = uint64_t(std::ceil(std::min(prep, double(INT32_MAX)) * 1000));
    }
    if (v.phase == "fold" && v.fold_eta > 0) {
        if (!verify && usable_rate(rate))
            verify = ((exponent + (1u << power) - 1) >> power) / rate;
        if (verify)
            return seconds(v.fold_eta + verify);
    }
    if (!fold)
        return 0;
    if (v.phase == "fold")
        return seconds(fold * (v.total - v.done) / v.total + verify);
    return seconds(prep + fold + verify);
}
} // namespace

PrpLoad measure_prp(const Config& c, const Worker& w, std::vector<PrpLane>& lanes, const Json& jobs,
                    Json& latch, std::map<std::string, TaskProgress>& progress, uint64_t now) {
    PrpLoad load;
    const auto profile = id(w.s1.execution_target + "|" + w.s1.gpu_backend + "|" +
                            std::to_string(w.s1.device) + "|" + w.prp_cache.u8string());
    const auto proofs = proof_samples(c, w, latch, profile, now);
    if (lanes.empty())
        return load;
    load.tasks = lanes.size();
    std::stable_sort(lanes.begin(), lanes.end(), [](auto& a, auto& b) { return a.rank < b.rank; });
    unsigned reference = 0, width = 1;
    double speed = 0;
    const auto& saved = latch.get("prp_speed");
    if (saved.get("profile").text() == profile && count(saved, "at") <= now &&
        now - count(saved, "at") <= 7 * 86400) {
        reference = unsigned(count(saved, "exponent"));
        width = unsigned(count(saved, "batch"));
        speed = std::atof(saved.get("rate").text().c_str());
        if (!usable_rate(speed) || reference < 3 || width < 1 || width > 512) {
            speed = 0;
            width = 1;
        }
    }
    std::vector<PrpReading> readings;
    std::vector<double> normalized;
    unsigned observed = 0, proof_width = 0;
    uint64_t sampled_at = 0;
    for (const auto& lane : lanes) {
        const auto exponent = lane.exponent;
        auto [it, fresh] = c.readings.try_emplace(std::make_pair(w.number, exponent));
        if (fresh) {
            try {
                it->second = checkpoint(w, exponent);
                from_log(c, w, exponent, it->second);
            } catch (const std::exception&) {
                it->second.error = "unreadable PRP checkpoint for M" + std::to_string(exponent);
            }
        }
        auto reading = it->second;
        if (!lane.aid.empty() &&
            reading.iteration < count(jobs.get(lane.aid), "reported_iterations"))
            reading.error = "PRP checkpoint regressed for M" + std::to_string(exponent);
        if (!reading.error.empty())
            load.damaged = true;
        if (const auto it = proofs.find(exponent);
            it != proofs.end() && reading.iteration == exponent && reading.error.empty())
            proof_width = std::max(proof_width, it->second.batch);
        if (reading.error.empty() && usable_rate(reading.rate)) {
            if (normalized.empty())
                reference = exponent;
            normalized.push_back(reading.rate * ecm_prpcf::prp_cost(exponent) /
                                 ecm_prpcf::prp_cost(reference));
            observed = std::max(observed, reading.batch);
            sampled_at = std::max(sampled_at, now - std::min(reading.sample_age, now));
        }
        readings.push_back(reading);
    }
    if (!normalized.empty()) {
        std::sort(normalized.begin(), normalized.end());
        speed = normalized[(normalized.size() - 1) / 2];
        width = observed;
        auto value = object();
        value.set("exponent", num(reference));
        value.set("rate", Json::number(std::to_string(speed)));
        value.set("batch", num(width));
        value.set("at", num(sampled_at));
        value.set("profile", str(profile));
        latch.set("prp_speed", std::move(value));
    }
    const auto limit =
        unsigned(w.s1.ntt_max_batch_pm1 ? w.s1.ntt_max_batch_pm1 : w.s1.ntt_max_batch);
    // Log rotation can leave proof events as the only surviving evidence of
    // parallelism. A resumed cached proof may also run alone after a wider batch.
    width = std::max(1u, std::min(proof_width ? proof_width : width, limit));
    // Only use parallelism observed on this worker. A batch ends at a
    // priority boundary, a non-PRP line, or a repeated exponent.
    uint64_t longest = 0;
    std::set<unsigned> batch;
    bool unknown_before = false, unknown_batch = false;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        // An appended job cannot join a batch that is already computing.
        const bool waiting =
            i && readings[i - 1].iteration && !readings[i].iteration && !readings[i].rate;
        if (i && (waiting || batch.size() >= width || batch.count(lane.exponent) ||
                  lane.rank != lanes[i - 1].rank || lane.position != lanes[i - 1].position + 1)) {
            load.seconds += longest;
            longest = 0;
            batch.clear();
            unknown_before |= unknown_batch;
            unknown_batch = false;
        }
        batch.insert(lane.exponent);
        auto& v = readings[i];
        auto rate = v.rate;
        if (!rate && speed > 0 && lane.exponent >= reference * .5 &&
            lane.exponent <= reference * 2.) {
            rate = speed * ecm_prpcf::prp_cost(reference) / ecm_prpcf::prp_cost(lane.exponent);
            v.source = "worker";
        }
        const bool endpoint = v.iteration == lane.exponent && v.error.empty();
        const auto power = proof_power(w, lane.exponent);
        const auto sample = proofs.find(lane.exponent);
        const ProofSample empty;
        const auto& proof =
            endpoint && sample != proofs.end() &&
                    (!sample->second.factor_bits || sample->second.factor_bits == lane.factor_bits)
                ? sample->second
                : empty;
        uint64_t prepare_ms = 0;
        const auto extra =
            proof_time(w, latch, profile, lane, power, now, proof, rate, width, prepare_ms);
        uint64_t work = 0;
        if (endpoint)
            work = power ? extra : 1;
        else if (usable_rate(rate) && v.error.empty())
            work = std::min<uint64_t>(INT32_MAX,
                                      seconds((lane.exponent - v.iteration) / rate) + extra);
        if (!work) {
            load.sampling = true;
            unknown_batch = true;
        }
        longest = std::max(longest, work);
        if (lane.aid.empty())
            continue;
        auto& p = progress[lane.aid];
        p.iterations = std::max(v.iteration, count(jobs.get(lane.aid), "reported_iterations"));
        p.percent = std::min(99.9999, 100. * p.iterations / lane.exponent);
        p.rate = rate;
        p.rate_source = v.source;
        p.proof_phase = proof.phase;
        p.proof_done = proof.done;
        p.proof_total = proof.total;
        p.proof_power = proof.power;
        p.proof_level = proof.level;
        p.level_done = proof.level_done;
        p.level_total = proof.level_total;
        p.resumed_levels = proof.resumed;
        p.proof_seconds = extra;
        p.prepare_ms = prepare_ms;
        p.factor_bits = lane.factor_bits;
        p.remaining = work;
        p.eta = work && !unknown_before ? std::min<uint64_t>(INT32_MAX, load.seconds + work) : 0;
        p.error = v.error;
    }
    load.seconds += longest;
    return load;
}
} // namespace primenet
