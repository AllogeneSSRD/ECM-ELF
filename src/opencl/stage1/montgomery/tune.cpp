#include "tune.h"
#include "common/stage1/cached_scalar.h"
#include "common/tune/table_text.h"
#include "io/tune_file.h"
#include "common/stage1/ntt/batch_policy.h"
#include "common/stage1/ntt/tune_spec.h"
#include "engine.h"
#include "program.h"
#include "opencl/runtime/device.h"
#include "opencl/stage1/tune_device.h"
#include "common/stage1/libecm_compat.h"
#include "io/stage1_checkpoint.h"
#include "ecm/application/configuration/runtime.h"
#include "ecm/stage1/bounds.h"
#include "ecm/integer.h"
#include "ecm/platform/program_version.h"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

namespace ecm_opencl_stage1::param3 {
namespace {
namespace profile {
using namespace ecm_tune;
using std::string;
using std::to_string;
using Cells = std::vector<string>;

uint64_t number(std::string_view s, uint64_t lo, uint64_t hi) {
    uint64_t n = 0;
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < lo || n > hi ||
        (s.size() > 1 && s.front() == '0'))
        throw std::invalid_argument("invalid PARAM3 number: " + string(s));
    return n;
}

struct Row {
    string device, driver, kernel;
    unsigned width, bits, batch;
    uint64_t b1, scalar_bits;
    string mul, sqr;
    unsigned wg, wide, repeats;
    uint64_t loop_ns; // Wall time of the median active-time run, including final readback.
    unsigned multiplier = 1;
    uint64_t active_ns = 0, spread_ns = 0; // Zero active_ns identifies a migrated format-1 row.

    auto key() const {
        return std::make_tuple(device, driver, width, batch, b1, bits, mul, sqr, wg, wide,
                               multiplier);
    }

    Cells cells() const {
        std::ostringstream ips;
        ips.imbue(std::locale::classic());
        ips << std::fixed << std::setprecision(3)
            << iterations_per_second(batch, scalar_bits - 1, active_ns);
        return {to_string(width),
                to_string(width - ECM_STAGE1_MONT_CARRY_BITS),
                ips.str(),
                to_string(batch),
                '"' + mul + '"',
                '"' + sqr + '"',
                to_string(wg),
                to_string(wide),
                to_string(bits),
                to_string(b1),
                to_string(multiplier),
                to_string(scalar_bits),
                to_string(repeats),
                to_string(active_ns),
                to_string(spread_ns),
                to_string(loop_ns),
                '"' + device + '"',
                '"' + driver + '"',
                '"' + kernel + '"'};
    }
};

using Rows = std::map<decltype(Row{}.key()), Row>;
const Cells header = {"\"length\"",
                      "\"max_exp\"",
                      "\"iter/s\"",
                      "\"batch\"",
                      "\"mul\"",
                      "\"sqr\"",
                      "\"work_group\"",
                      "\"wide_inputs\"",
                      "\"reference_bits\"",
                      "\"b1\"",
                      "\"scalar_multiplier\"",
                      "\"scalar_bits\"",
                      "\"repeats\"",
                      "\"active_ns\"",
                      "\"spread_ns\"",
                      "\"loop_ns\"",
                      "\"device_key\"",
                      "\"driver_key\"",
                      "\"kernel_key\""};
const Cells previous = {"\"device_key\"",
                        "\"driver_key\"",
                        "\"kernel_key\"",
                        "\"container_bits\"",
                        "\"reference_bits\"",
                        "\"batch\"",
                        "\"b1\"",
                        "\"scalar_bits\"",
                        "\"mul\"",
                        "\"sqr\"",
                        "\"work_group\"",
                        "\"wide_inputs\"",
                        "\"repeats\"",
                        "\"loop_ns\"",
                        "\"scalar_multiplier\"",
                        "\"active_ns\"",
                        "\"spread_ns\""};

Row parse(const Cells& cells, unsigned format) {
    const bool legacy = format == 1;
    if (cells.size() != (format == 3 ? header.size() : previous.size() - (legacy ? 3 : 0)))
        throw std::runtime_error("invalid PARAM3 matrix row width");
    // Decode old layouts once. All timing and compatibility checks use the same fields.
    const auto& c = cells;
    const auto id = [](const string& v) {
        if (v.size() < 3 || v.size() > 66 || v.front() != '"' || v.back() != '"' ||
            v.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_", 1) != v.size() - 1)
            throw std::runtime_error("invalid PARAM3 identifier");
        return v.substr(1, v.size() - 2);
    };
    const auto u = [&](int i, unsigned lo, unsigned hi) { return unsigned(number(c[i], lo, hi)); };
    Row r{};
    if (format == 3) {
        r = {id(c[16]),
             id(c[17]),
             id(c[18]),
             u(0, 128, 1024),
             u(8, 32, 1018),
             u(3, 1, UINT32_MAX),
             number(c[9], 2, ecm_stage1::max_b1),
             number(c[11], 2, INT64_MAX),
             id(c[4]),
             id(c[5]),
             u(6, 0, 1024),
             u(7, 0, 1),
             u(12, 1, 21),
             number(c[15], 1, INT64_MAX),
             u(10, 1, 12),
             number(c[13], 0, INT64_MAX),
             number(c[14], 0, INT64_MAX)};
        const auto derived = r.cells();
        if (c[1] != derived[1] || c[2] != derived[2])
            throw std::runtime_error("invalid PARAM3 max_exp or iter/s");
    } else {
        r = {id(c[0]),
             id(c[1]),
             id(c[2]),
             u(3, 192, 1024),
             u(4, 32, 1018),
             u(5, 1, UINT32_MAX),
             number(c[6], 2, ecm_stage1::max_b1),
             number(c[7], 2, INT64_MAX),
             id(c[8]),
             id(c[9]),
             u(10, 0, 1024),
             u(11, 0, 1),
             u(12, 1, 21),
             number(c[13], 1, INT64_MAX)};
        if (!legacy) {
            r.multiplier = u(14, 1, 12);
            r.active_ns = number(c[15], 0, r.loop_ns);
            r.spread_ns = number(c[16], 0, INT64_MAX);
        }
    }
    if (r.active_ns > r.loop_ns || (r.multiplier != 1 && r.multiplier != 12) ||
        (!r.active_ns && (r.multiplier != 1 || r.spread_ns)) || (r.repeats == 1 && r.spread_ns))
        throw std::runtime_error("invalid PARAM3 timing");
    if (r.bits + ECM_STAGE1_MONT_CARRY_BITS > r.width || !(r.repeats & 1))
        throw std::runtime_error("invalid PARAM3 matrix bounds");
    return r;
}

struct Section {
    Rows rows;
    string other;
};

Section read(const string& bytes, bool keep_other) {
    Section result;
    enum class State { Other, Format, Matrix, Header, Data, Done };
    State state = State::Other;
    bool seen = false;
    unsigned format = 0;
    std::istringstream in(bytes);
    for (string line; std::getline(in, line);) {
        std::string_view s(line);
        if (s.substr(0, 3) == "\xef\xbb\xbf")
            s.remove_prefix(3);
        s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \t\r")));
        s = s.substr(0, s.find_last_not_of(" \t\r") + 1);
        if (is_tune_section(s)) {
            if (state != State::Other && state != State::Done)
                throw std::runtime_error("incomplete PARAM3 matrix");
            if (has_tune_header(s, opencl_param3_section)) {
                if (seen)
                    throw std::runtime_error("duplicate [param3.opencl]");
                seen = true;
                state = State::Format;
                continue;
            }
            state = State::Other;
        }
        if (state == State::Other) {
            if (keep_other)
                result.other += line + '\n';
            continue;
        }
        if (s.empty() || s.front() == '#')
            continue;
        if (state == State::Format &&
            (s == "format = 1" || s == "format = 2" || s == "format = 3")) {
            format = unsigned(s.back() - '0');
            state = State::Matrix;
        } else if (state == State::Matrix && s == "matrix = [")
            state = State::Header;
        else if (state == State::Data && s == "]")
            state = State::Done;
        else if (state == State::Header || state == State::Data) {
            if (s.back() == ',')
                s.remove_suffix(1);
            const auto cells = read_matrix_row(s);
            if (state == State::Header) {
                if (format == 1 ? cells != Cells(previous.begin(), previous.end() - 3)
                                : cells != (format == 2 ? previous : header))
                    throw std::runtime_error("invalid PARAM3 matrix header");
                state = State::Data;
            } else {
                const auto r = parse(cells, format);
                if (!result.rows.emplace(r.key(), r).second)
                    throw std::runtime_error("duplicate PARAM3 row");
            }
        } else
            throw std::runtime_error("unexpected [param3.opencl] content");
    }
    if (state != State::Other && state != State::Done)
        throw std::runtime_error("incomplete PARAM3 matrix");
    return result;
}

Rows load(const string& path) {
    const auto bytes = ecm_io::read_tune_file(std::filesystem::u8path(path));
    if (!bytes || bytes->find(opencl_param3_section) == string::npos)
        return {};
    return read(*bytes, false).rows;
}

// Reload while holding the shared writer lock. GPU work never holds the lock.
void publish(const string& path, const Rows& measured, bool force) {
    if (measured.empty())
        return;
    ecm_io::TuneFileWriter writer(std::filesystem::u8path(path));
    auto section = read(writer.read().value_or(""), true);
    for (const auto& [key, row] : measured) {
        auto it = section.rows.find(key);
        if (!force && it != section.rows.end() && it->second.kernel == row.kernel &&
            it->second.active_ns && it->second.repeats > row.repeats)
            continue;
        section.rows[key] = row;
    }
    std::vector<Cells> matrix{header};
    for (const auto& entry : section.rows)
        matrix.push_back(entry.second.cells());
    std::ostringstream out;
    out << section.other << opencl_param3_section << "\nformat = 3\n";
    write_aligned_matrix(out, matrix);
    writer.write(out.str());
}
} // namespace profile

using ecm_stage1::Stage1Options;
using profile::Row;
using profile::Rows;
using std::string;
using std::to_string;

struct Grid {
    std::vector<unsigned> bits, batches, groups{0, 64};
    ecm_stage1::NttTuneGrid scoring;
    bool sweep = true;
    unsigned repeats = 3;
    bool force = false;
};

Grid parse_grid(const string& spec, unsigned bits) {
    Grid grid;
    std::set<string> seen;
    string scoring = "ntt";
    if (bits) {
        grid.bits = {bits};
        seen.insert("bits");
    }
    const auto list = [](const string& s, unsigned lo, unsigned hi) {
        std::vector<unsigned> values;
        if (s.empty() || s.back() == ':')
            throw std::invalid_argument("empty grid value");
        std::istringstream stream(s);
        for (string item; std::getline(stream, item, ':');) {
            auto n = unsigned(profile::number(item, lo, hi));
            if (std::find(values.begin(), values.end(), n) != values.end())
                throw std::invalid_argument("duplicate grid value");
            values.push_back(n);
        }
        return values;
    };
    if (spec.empty() || spec.back() == ',')
        throw std::invalid_argument("empty grid option");
    std::istringstream stream(spec);
    string part;
    std::getline(stream, part, ',');
    while (std::getline(stream, part, ',')) {
        auto eq = part.find('=');
        auto key = part.substr(0, eq);
        if (!seen.insert(key).second)
            throw std::invalid_argument("duplicate " + key);
        if (part == "force") {
            grid.force = true;
            continue;
        }
        if (eq == string::npos)
            throw std::invalid_argument("expected key=value");
        const auto value = part.substr(eq + 1);
        if (key == "bits")
            grid.bits = list(value, 32, 1018);
        else if (key == "batch") {
            if (value != "auto") {
                grid.batches = list(value, 1, UINT32_MAX);
                grid.sweep = false;
            }
        } else if (key == "policy" || key == "penalty" || key == "latency" || key == "find")
            scoring += "," + part;
        else if (key == "wg")
            grid.groups = list(value, 0, 1024);
        else if (key == "repeat")
            grid.repeats = unsigned(profile::number(value, 1, 21));
        else
            throw std::invalid_argument("unknown PARAM3 option " + key);
    }
    ecm_stage1::parse_ntt_tune_spec(scoring, grid.scoring);
    if (grid.sweep)
        grid.batches = {4096, 1,    32,   64,    128,   256,   512,   1024,  2048,
                        3072, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536};
    if (!(grid.repeats & 1))
        throw std::invalid_argument("repeat must be odd");
    if (grid.bits.empty())
        grid.bits = {122, 127, 224, 378, 506, 521, 1018};
    if (bits && (bits < 32 || bits > 1018))
        throw std::invalid_argument("expected 32..1018 modulus bits");
    return grid;
}

string hash_id(const string& text) {
    std::ostringstream out;
    out << std::hex << tune_identity_hash(text);
    return out.str();
}

struct Identity {
    string device, driver;
};

Identity identify(cl_device_id device) {
    const auto query = [&](cl_device_info field) {
        char s[1024]{};
        if (clGetDeviceInfo(device, field, sizeof(s), s, nullptr))
            throw std::runtime_error("device identity");
        return string(s);
    };
    cl_uint units = 0;
    if (clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(units), &units, nullptr))
        throw std::runtime_error("compute unit count");
    return {
        hash_id(query(CL_DEVICE_VENDOR) + '\n' + query(CL_DEVICE_NAME) + '\n' + to_string(units)),
        hash_id(query(CL_DRIVER_VERSION) + '\n' + query(CL_DEVICE_VERSION))};
}

// Never treat a row as source code or as a command. Rebuild its plan from the
// registry, then match the exact assembled source and compiler options.
string kernel_key(const Plan& p) {
    const auto source = opencl_ecm_stage1_assemble_kernel_source(
        p.build, [](const char* path) { return cgbn::opencl::load_ecm_stage1_kernel_file(path); });
    if (source.empty())
        throw std::runtime_error("missing PARAM3 kernel source");
    return hash_id(string(ecm_program::version) + '\n' +
                   opencl_ecm_stage1_generate_build_options(p.build) + '\n' + source);
}

bool candidate(Program& program, size_t bits, const char* mul, const char* sqr, unsigned wg,
               bool wide, Plan& p) {
    const auto& cfg = ecm_runtime_config();
    Request r{bits,  {mul, sqr}, ecm_path_host_os_mask(), program.vendor(),        cfg.tpi,
              false, int(wg),    wide ? -1 : 0,           cfg.add_mod_fused_unroll};
    string error;
    if (!resolve(r, p, error))
        return false;
    const auto& b = p.build;
    return b.mul->canonical_from_2n && b.sqr->canonical_from_2n && b.wide_inputs == wide &&
           (opencl_ecm_path_is_auto(mul) || std::string_view(mul) == b.mul->id) &&
           (opencl_ecm_path_is_auto(sqr) || std::string_view(sqr) == b.sqr->id);
}

bool automatic(Operators ops) {
    for (const char* op : {ops.mul, ops.sqr, ops.add, ops.sub, ops.short_mul})
        if (!opencl_ecm_path_is_auto(op))
            return false;
    const auto& cfg = ecm_runtime_config();
    return !cfg.gpu_local && !cfg.wg_size && cfg.stage1_force_normalize < 0;
}

unsigned scalar_multiplier(const Stage1Options& options) {
    return options.execution.selection.scalar_construction ==
                   ecm_stage1::ScalarConstruction::PrimePowerLcmTimes12
               ? 12u
               : 1u;
}

std::string timing(const Row& row) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(10) << " scalar_multiplier=" << row.multiplier
        << " steps=" << row.scalar_bits - 1 << " active_ns=" << row.active_ns
        << " iter_per_s=" << iterations_per_second(row.batch, row.scalar_bits - 1, row.active_ns)
        << " repeats=" << row.repeats;
    if (row.repeats > 1)
        out << " spread_pct=" << 100.0 * row.spread_ns / row.active_ns;
    return out.str();
}

void collect(Program& program, const Rows& rows, size_t bits, unsigned total, double b1,
             unsigned multiplier, Schedule& schedule) {
    if (rows.empty())
        return;
    const auto id = identify(program.context().device);
    const auto limbs = schedule.base.build.limbs;
    cl_ulong max_alloc = 0;
    if (clGetDeviceInfo(program.context().device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc),
                        &max_alloc, nullptr))
        throw std::runtime_error("cannot query allocation limit");
    std::vector<const Row*> ranked;
    for (const auto& [key, r] : rows)
        if (r.device == id.device && r.driver == id.driver && r.active_ns &&
            r.multiplier == multiplier && r.width == limbs * 32 &&
            uint64_t(r.batch) * 5 * limbs * sizeof(uint32_t) <= max_alloc)
            ranked.push_back(&r);
    const auto rank = [b1, total](const Row* r) {
        return std::make_tuple(std::abs(std::log(double(r->b1) / b1)), r->b1, r->batch > total,
                               double(r->active_ns) / (r->scalar_bits - 1));
    };
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&](auto a, auto b) { return rank(a) < rank(b); });
    // Compare batches from one scalar length only. Hash each recipe once per task.
    std::map<std::tuple<string, string, unsigned, unsigned>, string> keys;
    uint64_t bound = 0;
    for (auto r : ranked) {
        if (bound && bound != r->b1)
            break;
        // Oversized rows can price a tail but must never choose the B1 cohort.
        if (!bound && r->batch > total)
            continue;
        if (schedule.samples.count(r->batch))
            continue;
        Plan p;
        if (!candidate(program, bits, r->mul.c_str(), r->sqr.c_str(), r->wg, r->wide, p) ||
            p.build.limbs != limbs)
            continue;
        auto& hash = keys[{r->mul, r->sqr, r->wg, r->wide}];
        if (hash.empty())
            hash = kernel_key(p);
        if (hash != r->kernel)
            continue;
        bound = r->b1;
        if (r->repeats >= 3 && r->spread_ns <= 0.1 * r->active_ns)
            p.ns_per_step = double(r->active_ns) / double(r->scalar_bits - 1);
        std::ostringstream hit;
        hit << "PARAM3 tune hit: container=" << r->width << " batch=" << r->batch << " B1=" << r->b1
            << " mul=" << r->mul << " sqr=" << r->sqr << " wg=" << r->wg
            << " wide_inputs=" << r->wide << " loop_ns=" << r->loop_ns << timing(*r);
        schedule.samples[r->batch] = {
            p, iterations_per_second(r->batch, r->scalar_bits - 1, r->active_ns), hit.str()};
    }
}

// Compare only the last full batch plus its remainder. The prefix retains
// the shared NTT policy, including its preference for smaller measured batches.
// Charge the next larger measurement in full: GPU time can jump by a wave
// for a single extra curve. This is a forecast, never proof of a latency cap.
unsigned tail_quote(const Schedule& schedule, const ecm_stage1::NttBatchDecision& pick,
                    unsigned remaining) {
    using namespace ecm_stage1;
    const auto& policy = schedule.settings->batch_policy;
    if (!pick.rate || !pick.single || policy.max_latency_factor ||
        policy.mode == NttBatchPolicy::Latency ||
        (policy.mode == NttBatchPolicy::Balanced && policy.penalty == 1))
        return 0;
    const unsigned width = pick.batch, tail = remaining % width;
    if (!tail)
        return 0;
    const unsigned merged = width + tail;
    const auto& samples = schedule.samples;
    const auto upper = samples.lower_bound(merged);
    if (upper == samples.end() || upper->first == merged)
        return 0;
    const auto& lead = samples.at(width).plan;
    const auto& quote = upper->second.plan;
    // Only infer across consistent, repeated measurements of the same kernel.
    if (!lead.ns_per_step || !quote.ns_per_step ||
        !opencl_ecm_stage1_build_plan_equal(lead.build, quote.build))
        return 0;

    // The residual may use a different recipe. When unmeasured, charge
    // only a single curve, without assuming any extra kernel-switch cost.
    auto residual = samples.find(tail);
    if (residual == samples.end())
        residual = samples.find(1);
    if (!residual->second.plan.ns_per_step)
        return 0;
    const double tail_time = residual->first / residual->second.rate;
    const double split = width / pick.rate + tail_time;
    const double joined = std::max(width / pick.rate, upper->first / upper->second.rate);
    const auto score = [&](unsigned largest, double seconds) {
        return ntt_batch_score(policy, largest, merged / seconds);
    };
    return score(merged, joined) > score(width, split) ? upper->first : 0;
}
} // namespace

bool prepare(const Stage1Options& options, size_t bits, unsigned total, double b1, Operators ops,
             Schedule& schedule) {
    const auto& exec = options.execution;
    auto& program = worker_program();
    if (!ecm_opencl::configure_device_index(exec.device_index, true) ||
        !program.select(exec.device_index, bits, ops, schedule.base))
        return false;
    if (automatic(ops) && schedule.base.build.limbs <= 32) {
        schedule.total = total;
        schedule.settings = &exec.ntt;
        if (!exec.ntt.tune_file.empty())
            try {
                collect(program, profile::load(exec.ntt.tune_file), bits, total, b1,
                        scalar_multiplier(options), schedule);
            } catch (const std::exception& e) {
                schedule.samples.clear();
                std::cerr << "PARAM3 tune ignored: " << e.what() << '\n';
            }
    }
    return true;
}

BatchRun Schedule::select(unsigned remaining, unsigned restored, int verbose, Plan& plan) {
    auto& program = worker_program();
    // A short tail can reuse the running kernel, but never its timing estimate.
    if (remaining == total || restored || !settings)
        plan = base;
    plan.ns_per_step = 0;
    if (!settings)
        return program.prepare(plan, verbose) ? BatchRun{restored ? restored : remaining}
                                              : BatchRun{};
    for (;;) {
        ecm_stage1::NttBatchRates rates;
        for (const auto& [batch, sample] : samples)
            if (batch <= remaining)
                rates.add(batch, sample.rate);
        // A lone calibration point is not a throughput curve. Keep the original
        // whole-task fallback for target and avoid serializing unmeasured tails.
        const auto& policy = settings->batch_policy;
        if (rates.rows.size() == 1 && !rates.rows.count(remaining) &&
            (policy.legacy() || (!policy.max_latency_factor && rates.single() &&
                                 policy.mode != ecm_stage1::NttBatchPolicy::Latency)))
            rates.rows.clear();
        auto pick = ecm_stage1::choose_ntt_batch(rates, *settings, remaining);
        const unsigned batch = restored ? restored : (pick.batch ? pick.batch : remaining);
        BatchRun run{batch, restored ? 1u : remaining / batch};
        const unsigned quote = restored ? 0 : tail_quote(*this, pick, remaining);
        if (quote) {
            if (run.repeats > 1)
                --run.repeats; // Re-evaluate before the final full batch.
            else
                run.width = remaining;
        }
        if (restored) {
            pick = {};
            pick.reason = "checkpoint";
        }
        auto it = samples.find(batch);
        if (it != samples.end()) {
            if (!program.prepare(it->second.plan, verbose)) {
                samples.erase(it);
                continue;
            }
            plan = it->second.plan;
            std::cout << it->second.message << '\n';
        } else if (!program.prepare(plan, verbose))
            return {};
        const bool merged = run.width != batch;
        if (merged) {
            // Do not report a measured rate or prime dispatches from a different width.
            plan.ns_per_step = 0;
            pick = {};
            pick.reason = "merge_tail";
        }
        const auto source = restored            ? "checkpoint"
                            : merged            ? "estimate"
                            : pick.rate         ? "tune"
                            : remaining < total ? "tail"
                                                : "default";
        std::cout << "stage1_param3_batch_selection: source=" << source
                  << " remaining=" << remaining << " batch=" << run.width
                  << pick.details(*settings);
        if (merged)
            std::cout << " base_batch=" << batch << " upper_batch=" << quote;
        std::cout << std::endl;
        return run;
    }
}

namespace {
constexpr unsigned first_sigma = 20261203;

Row measure(const Stage1Options& options, const Grid& grid, unsigned bits, unsigned batch,
            uint64_t b1, mpz_srcptr scalar, const Rows& cached, const Row* recipe,
            Trial& reference) {
    auto& program = worker_program();
    const auto& exec = options.execution;
    Plan base;
    if (!program.select(exec.device_index, bits, {}, base))
        throw std::runtime_error("device selection failed");
    const auto id = identify(program.context().device);
    const unsigned width = base.build.limbs * 32;
    const auto steps = mpz_sizeinbase(scalar, 2);
    cl_ulong max_alloc = 0;
    if (clGetDeviceInfo(program.context().device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc),
                        &max_alloc, nullptr))
        throw std::runtime_error("cannot query allocation limit");
    if (grid.sweep && uint64_t(batch) * 5 * base.build.limbs * 4 > max_alloc) {
        std::cerr << "PARAM3 tune skipped batch=" << batch << " above device allocation limit\n";
        return {};
    }
    if (batch > UINT32_MAX - first_sigma || batch > UINT32_MAX / (5 * base.build.limbs) ||
        uint64_t(batch) * 5 * base.build.limbs * 4 > max_alloc)
        throw std::invalid_argument("batch too large");

    // A fixed odd N near the top of the requested width exercises the same carry
    // boundary on every device. Compare projective slots, so factors need no special case.
    ecm_edwards::Integer modulus;
    mpz_setbit(modulus.v, bits);
    mpz_sub_ui(modulus.v, modulus.v, 159);
    ecm_stage1_checkpoint::Context checkpoint;
    Trial actual;
    const auto run = [&](const Plan& p, Trial& data, unsigned count) {
        if (ecm_stage1_stop_requested())
            throw std::runtime_error("interrupted");
        uint32_t sigma = first_sigma;
        ecm_stage1::ComputationResult result;
        float ms = 0;
        if (execute(checkpoint, result, modulus.v, scalar, count, sigma, 0, ms, 0, {}, &p, &data) ==
                ECM_ERROR ||
            !data.active_ns || data.wall_ns < data.active_ns)
            throw std::runtime_error("incomplete PARAM3 trial");
        return std::make_pair(data.active_ns, data.wall_ns);
    };
    Rows measured;
    unsigned reused = 0;
    Row best{};
    auto consider = [&](const Row& row) {
        if (!best.active_ns || std::tie(row.active_ns, row.mul, row.sqr, row.wg, row.wide) <
                                   std::tie(best.active_ns, best.mul, best.sqr, best.wg, best.wide))
            best = row;
    };
    const auto trial = [&](const char* mul, const char* sqr, unsigned wg, bool wide) {
        Plan p;
        if (!candidate(program, bits, mul, sqr, wg, wide, p))
            return;
        const auto& b = p.build;
        Row row{id.device,    id.driver, kernel_key(p),
                width,        bits,      batch,
                b1,           steps,     b.mul->id,
                b.sqr->id,    wg,        unsigned(wide),
                grid.repeats, 0,         scalar_multiplier(options)};
        const auto key = row.key();
        auto previous = cached.find(key);
        if (!grid.force && previous != cached.end() && previous->second.kernel == row.kernel &&
            previous->second.active_ns && previous->second.scalar_bits == steps &&
            previous->second.repeats >= grid.repeats) {
            consider(previous->second);
            ++reused;
            return;
        }
        // All sweep batches start at the same sigma. A single full reference
        // checks every prefix and keeps the candidate kernel resident while sweeping.
        const auto words = size_t(batch) * 5 * width / 32;
        if (reference.rows.size() < words) {
            base.build.stage1_force_normalize = 1;
            base.build.wide_inputs = false;
            const unsigned count =
                grid.sweep && uint64_t(grid.batches.back()) * 5 * base.build.limbs * 4 <= max_alloc
                    ? grid.batches.back()
                    : batch;
            run(base, reference, count);
        }
        if (!program.prepare(p, 0)) {
            std::cerr << "PARAM3 tune skipped unavailable " << row.mul << '/' << row.sqr
                      << " wg=" << wg << '\n';
            return;
        }
        std::vector<std::pair<uint64_t, uint64_t>> times;
        for (unsigned i = 0; i <= grid.repeats; ++i) {
            const auto ns = run(p, actual, batch);
            if (actual.rows.size() != words ||
                !std::equal(actual.rows.begin(), actual.rows.end(), reference.rows.begin()))
                throw std::runtime_error("PARAM3 endpoint mismatch: " + row.mul + "/" + row.sqr);
            if (i)
                times.push_back(ns); // exclude the complete warmup run
        }
        std::sort(times.begin(), times.end());
        std::tie(row.active_ns, row.loop_ns) = times[times.size() / 2];
        row.spread_ns = times.back().first - times.front().first;
        measured.emplace(key, row);
        consider(row);
        std::cout << "PARAM3 tune: container=" << width << " batch=" << batch << " mul=" << row.mul
                  << " sqr=" << row.sqr << " wg=" << wg << " wide_inputs=" << wide
                  << " loop_ms=" << row.loop_ns / 1e6
                  << " ns_per_curve_bit=" << double(row.active_ns) / batch / (steps - 1)
                  << timing(row) << std::endl;
    };
    // Automatic sweep isolates the effect of parallelism. An explicit grid races all recipes.
    if (recipe)
        trial(recipe->mul.c_str(), recipe->sqr.c_str(), recipe->wg, recipe->wide != 0);
    else
        for (auto wg : grid.groups) {
            trial("auto", "auto", wg, true);
            trial("auto", "auto", wg, false);
            trial("fios", "fios", wg, true);
            if (width <= 768)
                trial("fios", "fios_sym", wg, true);
            if (width <= 512) {
                trial("fips", "fips", wg, true);
                trial("fips_ptx", "fips_ptx", wg, true);
                trial("auto", "fips_ptx", wg, true);
                trial("fios", "fips_ptx", wg, true);
            }
        }
    if (measured.empty() && !reused)
        throw std::runtime_error("no supported PARAM3 candidates");
    if (ecm_stage1_stop_requested())
        throw std::runtime_error("interrupted");
    profile::publish(exec.ntt.tune_file, measured, grid.force);
    std::cout << "PARAM3 tune complete: length=" << width
              << " max_exp=" << width - ECM_STAGE1_MONT_CARRY_BITS << " bits=" << bits
              << " batch=" << batch << " measured=" << measured.size() << " reused=" << reused
              << " best=" << best.mul << '/' << best.sqr << " wg=" << best.wg
              << " wide_inputs=" << best.wide << " loop_ms=" << best.loop_ns / 1e6 << timing(best)
              << std::endl;
    return best;
}
} // namespace

int tune(const Stage1Options& options, const string& spec, unsigned bits, double b1) {
    try {
        const auto grid = parse_grid(spec, bits);
        const auto& exec = options.execution;
        if (exec.ntt.tune_file.empty())
            throw std::invalid_argument("missing shared tune_file");
        if (!std::isfinite(b1) || b1 < 2 || b1 > double(ecm_stage1::max_b1) || std::floor(b1) != b1)
            throw std::invalid_argument("expected integer B1 in 2..2^53");
        const auto cached = profile::load(exec.ntt.tune_file);
        if (!ecm_opencl::configure_device_index(exec.device_index, true))
            throw std::runtime_error("invalid device");
        ecm_edwards::Integer scalar;
        if (!ecm_stage1::prepare_cached_scalar(scalar.v, b1, scalar_multiplier(options),
                                               options.persistence.exponent_cache_dir))
            throw std::runtime_error("failed to build LCM");
        auto settings = exec.ntt;
        settings.batch_policy.apply(grid.scoring);
        if (grid.scoring.find_percent)
            settings.batch_target_percent = grid.scoring.find_percent;
        for (auto n : grid.bits) {
            ecm_stage1::NttBatchRates rates;
            Row anchor{};
            Trial reference;
            for (auto batch : grid.batches) {
                const auto row =
                    measure(options, grid, n, batch, uint64_t(b1), scalar.v, cached,
                            grid.sweep && anchor.active_ns ? &anchor : nullptr, reference);
                if (!row.active_ns)
                    continue;
                if (!anchor.active_ns)
                    anchor = row;
                rates.add(batch, iterations_per_second(batch, row.scalar_bits - 1, row.active_ns));
            }
            if (rates.rows.empty())
                throw std::runtime_error("no feasible batch");
            const auto pick = ecm_stage1::choose_ntt_batch(rates, settings);
            std::cout << "stage1_param3_batch_selection: source=tune bits=" << n
                      << " batch=" << pick.batch << pick.details(settings) << std::endl;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "OpenCL PARAM3 tune: " << e.what() << '\n';
        return 1;
    }
}
} // namespace ecm_opencl_stage1::param3
