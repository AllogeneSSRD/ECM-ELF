#pragma once
#include "common/stage1/cached_scalar.h"
#include "stage1_profile.h"
#include "gwnum_curve.h"
#include "common/stage1/execution.h"
#include "common/stage1/edwards/memory.h"
#include <condition_variable>
#include <thread>

namespace ecm_cpu_loop {
#ifdef _WIN64
struct Grid {
    std::vector<unsigned> exponents{12511}, bounds{100000}, windows{8,9,10}, threads{1};
    std::vector<std::string> curves{"e"};
    unsigned segments = 1, iterations = 4096, warmup = 256, repeats = 3, duration_ms = 0;
    unsigned fine_iters = 0, fine_ms = 0, fine_repeats = 0, keep = 2, fft_ms = 100;
    bool steady = false, layouts = false, nearby = false;
};

inline Grid parse(const std::string& spec) {
    Grid grid;
    auto list = fft::fields(spec, ',');
    std::set<std::string> keys;
    for (size_t i = 1; i < list.size(); ++i) {
        const auto at = list[i].find('=');
        const auto key = list[i].substr(0, at);
        if (at == std::string::npos || !keys.insert(key).second)
            throw std::runtime_error("missing or duplicate parameter: " + key);
        const auto parts = fft::fields(list[i].substr(at+1), ':');
        auto numbers = [&](unsigned low, unsigned high) {
            std::vector<unsigned> values;
            for (const auto& part : parts) {
                const auto value = unsigned(fft::integer(part, high));
                if (value < low || std::find(values.begin(), values.end(), value) != values.end())
                    throw std::runtime_error("out of range or duplicate " + key);
                values.push_back(value);
            }
            return values;
        };
        if (key == "curve") {
            grid.curves = parts;
            if (std::set<std::string>(parts.begin(), parts.end()).size() != parts.size() ||
                std::any_of(parts.begin(), parts.end(), [](const auto& v){ return v != "e" && v != "m0"; }))
                throw std::runtime_error("curve must be e, m0 or e:m0");
        } else if (key == "exp") grid.exponents = numbers(64, 100000000);
        else if (key == "b1") grid.bounds = numbers(2, 2000000000);
        else if (key == "naf") grid.windows = numbers(3, 12);
        else if (key == "segments" && parts.size() == 1) grid.segments = numbers(1, 64).front();
        else if (key == "threads") grid.threads = numbers(1, 64);
        else if (key == "mode" && parts.size() == 1 && (parts[0] == "sync" || parts[0] == "steady"))
            grid.steady = parts[0] == "steady";
        else if (key == "fft" && parts.size() == 1 &&
                 (parts[0] == "all" || parts[0] == "default" || parts[0] == "nearby")) {
            grid.nearby = parts[0] == "nearby";
            grid.layouts = parts[0] != "default";
        }
        else if (key == "fft_ms" && parts.size() == 1) grid.fft_ms = numbers(1, 60000).front();
        else if (key == "keep" && parts.size() == 1) grid.keep = numbers(1, 256).front();
        else if ((key == "repeat" || key == "iter" || key == "time") && parts.size() <= 2) {
            for (size_t j=0; j<parts.size(); ++j) {
                unsigned value;
                if (key == "time") {
                    const auto seconds = fft::real(parts[j]);
                    if (seconds < 0.001 || seconds > 3600) throw std::runtime_error("time outside 0.001..3600");
                    value = unsigned(std::round(seconds * 1000));
                    (j ? grid.fine_ms : grid.duration_ms) = value;
                } else {
                    value = unsigned(fft::integer(parts[j], key == "repeat" ? 1000 : UINT32_MAX));
                    if (!value) throw std::runtime_error("zero " + key);
                    if (key == "repeat") (j ? grid.fine_repeats : grid.repeats) = value;
                    else (j ? grid.fine_iters : grid.iterations) = value;
                }
            }
        }
        else if (parts.size() == 1 && key == "warmup") grid.warmup = numbers(0, UINT32_MAX).front();
        else throw std::runtime_error("unknown or invalid parameter: " + key);
    }
    if (keys.count("naf") && grid.curves == std::vector<std::string>{"m0"})
        throw std::runtime_error("Montgomery ladder has no NAF window");
    if (grid.nearby && !std::all_of(grid.exponents.begin(), grid.exponents.end(), gwnum_medium_exponent))
        throw std::runtime_error("fft=nearby requires exponents in 10000..65536");
    if (grid.steady && keys.count("segments")) throw std::runtime_error("segments requires mode=sync");
    if (grid.steady && keys.count("iter")) throw std::runtime_error("steady mode uses time, not iter");
    if (!grid.steady && grid.duration_ms) throw std::runtime_error("time requires mode=steady");
    if (grid.steady && !grid.duration_ms) grid.duration_ms = 1000;
    if (keys.count("fft_ms") && !grid.layouts) throw std::runtime_error("fft_ms requires fft=all or nearby");
    if (grid.fine_iters || grid.fine_ms) {
        if (!grid.fine_repeats) grid.fine_repeats = grid.repeats;
        if (grid.fine_iters ? grid.fine_iters <= grid.iterations : grid.fine_ms <= grid.duration_ms)
            throw std::runtime_error("fine samples must be longer than scan samples");
    }
    if (keys.count("keep") && !grid.fine_repeats) throw std::runtime_error("keep requires a fine pass");
    return grid;
}

// One rendezvous before timing, one before readback. Wake all waiting workers
// even if another thread fails during curve construction or thread launch.
class Gate {
    std::condition_variable cv;
    std::mutex mutex;
    unsigned size, arrived = 0, generation = 0;
    std::exception_ptr failure;
public:
    explicit Gate(unsigned count) : size(count) {}
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failure) failure = std::current_exception();
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const auto phase = generation;
        if (++arrived == size) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else cv.wait(lock, [&]{ return failure || generation != phase; });
        if (failure) std::rethrow_exception(failure);
    }
    void check() const { if (failure) std::rethrow_exception(failure); }
};

inline void measure(Row& row, const std::vector<unsigned>& cpus, mpz_srcptr n, const GwnumTarget& target,
                    const EdwardsNafPlan* naf, const uint8_t* bits, unsigned chunk,
                    std::vector<std::string>* endpoints = nullptr) {
    Gate gate(row.threads);
    std::vector<GwnumLoopProbe> probes(row.threads);
    std::vector<std::thread> tasks;
    tasks.reserve(row.threads);
    const auto worker = [&](unsigned i) {
        try {
            if (cpus[i] >= 64 || !SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpus[i]))
                throw std::runtime_error("cannot bind tuning worker");
            auto& probe = probes[i];
            probe.warmup = row.warmup;
            probe.iterations = row.iterations;
            probe.segments = row.segments;
            probe.duration_ms = row.duration_ms;
            probe.layout = row.layout;
            probe.synchronize = [&]{ gate.wait(); };
            using namespace ecm_edwards;
            Integer factor;
            Array point(4);
            const uint64_t sigma = 20260922 + i;
            if (naf) {
                GwnumEdwards engine(target, n, &probe);
                CurveSeed seed;
                engine.prepare(seed, n, sigma);
                edwards_checkpoint_t unused{};
                if (seed.status != Setup::Ready ||
                    engine.multiply(point[0], point[1], point[2], factor.v, n, seed, *naf,
                                    chunk, nullptr, unused, nullptr, nullptr) != EdwardsNafEngine::Result::Complete)
                    throw std::runtime_error("Edwards construction or point loop failed");
                // (XZ, YZ, Z^2, XY) validates the point without inverting Z over composite N.
                mpz_mul(point[3], point[0], point[1]);
                mpz_mod(point[3], point[3], n);
                for (auto j : {0,1,2}) {
                    mpz_mul(point[j], point[j], point[2]);
                    mpz_mod(point[j], point[j], n);
                }
                if (!point_valid(n, seed.d.v, point.data()))
                    throw std::runtime_error("Edwards sample failed curve validation");
            } else {
                const int status = mont_stage1_curve_gwnum_bits_ex(factor.v, point[0], point[1], n, sigma,
                    bits, size_t(row.total)+1, 0, nullptr, nullptr, nullptr, 0, target, &probe);
                if (status != MONT_LADDER_HIT && status != MONT_LADDER_MISS)
                    throw std::runtime_error("Montgomery point loop failed");
            }
            if (endpoints) {
                auto& s = endpoints->at(i);
                for (unsigned j = 0; j < (naf ? 3u : 2u); ++j) s += hex(point[j]) + "/";
            }
            if (!probe.length || !std::isfinite(probe.roundoff) || probe.roundoff > 0.40)
                throw std::runtime_error("invalid GWNUM loop diagnostics");
        } catch (...) { gate.cancel(); }
    };
    try {
        for (unsigned i = 0; i < row.threads; ++i)
            tasks.emplace_back(worker, i);
    } catch (...) { gate.cancel(); }
    for (auto& task : tasks) task.join();
    gate.check();
    auto first = probes.front().begin, last = probes.front().end;
    double sum = 0;
    row.sum_iters = 0;
    row.min_iters = UINT32_MAX;
    row.max_iters = 0;
    for (const auto& sample : probes) {
        if (!sample.iterations || sample.iterations > UINT32_MAX) throw std::runtime_error("invalid loop count");
        row.sum_iters += sample.iterations;
        row.min_iters = std::min(row.min_iters, unsigned(sample.iterations));
        row.max_iters = std::max(row.max_iters, unsigned(sample.iterations));
        sum += std::chrono::duration<double>(sample.end - sample.begin).count();
        if (row.length && row.length != sample.length) throw std::runtime_error("inconsistent FFT length");
        row.length = sample.length;
        row.error = std::max(row.error, sample.roundoff);
        first = std::min(first, sample.begin);
        last = std::max(last, sample.end);
    }
    row.seconds = std::chrono::duration<double>(last-first).count();
    row.worker_us = sum * 1e6 / row.sum_iters;
    if (!(row.worker_us > 0 && row.seconds > 0)) throw std::runtime_error("empty sample");
}

inline double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size()-1)/2] + values[values.size()/2])/2;
}

struct Trial {
    Row plan;
    std::vector<Row> samples;

    Row summary() const {
        // Use one actual observation for steady mode: durations and lane
        // counts covary. For a fixed workload keep the V1 median of times.
        std::vector<double> rates, seconds, worker, transforms;
        double error = 0;
        for (const auto& x : samples) {
            rates.push_back(x.rate());
            seconds.push_back(x.seconds);
            worker.push_back(x.worker_us);
            transforms.push_back(x.fft_rate);
            error = std::max(error, x.error);
        }
        auto result = samples.front();
        const auto mid = median(rates);
        if (plan.duration_ms) {
            for (const auto& x : samples)
                if (std::abs(x.rate()-mid) < std::abs(result.rate()-mid)) result = x;
        } else {
            result.seconds = median(seconds);
            result.worker_us = median(worker);
        }
        result.fft_rate = median(transforms);
        result.error = error;
        for (auto& value : rates) value = std::abs(value-mid);
        result.mad = 100 * median(rates) / mid;
        return result;
    }
};

inline double fft_sample(const Row& row, unsigned ordinal, ecm_gw_fft_layout& layout, unsigned ms) {
    ecm_gw_fft_request request{row.length, row.exponent, ordinal, row.threads,
                               unsigned(row.threads > 1), ms * 0.001, nullptr};
    ecm_gw_fft_sample sample{};
    char error[256]{};
    const auto status = device()->measure(&request, &sample, error, sizeof(error));
    if (status < 0) throw std::runtime_error(error);
    if (!status) return 0;
    layout = sample.layout;
    if (ms && (!(sample.transforms_per_second > 0) || !std::isfinite(sample.transforms_per_second)))
        throw std::runtime_error("invalid FFT measurement");
    return ms ? sample.transforms_per_second : 1;
}

inline std::vector<Row> shortlist(const std::vector<Row>& scan, unsigned keep) {
    std::vector<Row> result;
    const auto add = [&](const Row& row) {
        if (std::none_of(result.begin(), result.end(), [&](const Row& r) { return r.key() == row.key(); }))
            result.push_back(row);
    };
    // Keep the corresponding default implementation and the production
    // window, when included in the scan, as controls in the fine pass.
    const auto stock = scan.front().window ?
        unsigned(gwnum_auto_window(scan.front().exponent, scan.front().b1)) : 0u;
    for (size_t i=0; i<std::min<size_t>(keep, scan.size()); ++i) {
        add(scan[i]);
        // Retain the FFT winner too. A noisy scan can otherwise discard
        // precisely the implementation the fine pass needs to compare.
        const Row* pure = nullptr;
        const Row* control = nullptr;
        for (const auto& r : scan) {
            if (r.window != scan[i].window) continue;
            if (!r.layout.ordinal) control = &r;
            else if (!pure || r.fft_rate > pure->fft_rate) pure = &r;
        }
        if (control) add(*control);
        if (pure) add(*pure);
        // Do not discard the best explicit native implementation when
        // a longer transform wins a noisy scan.
        if (control && scan[i].length != control->length) {
            for (const auto& r : scan)
                if (r.window == control->window && r.length == control->length && r.layout.ordinal) {
                    add(r);
                    break;
                }
        }
    }
    for (const auto& r : scan) if (r.window == stock && !r.layout.ordinal) add(r);
    return result;
}

inline std::vector<Row> tournament(const Grid& grid, const fs::path& path, const std::vector<unsigned>& cpus,
        mpz_srcptr n, const GwnumTarget& target, mpz_srcptr scalar, const uint8_t* bits, size_t nbits,
        unsigned chunk, const std::vector<Row>& options, bool fine) {
    using namespace ecm_edwards_memory;
    const auto scalar_bits = mpz_sizeinbase(scalar, 2);
    const bool packed = edwards_naf_bytes(scalar_bits) > 64*mib;
    const auto repeats = fine ? grid.fine_repeats : grid.repeats;
    const auto run = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    std::vector<Trial> trials;
    // Only one scalar representation is live, even for very large B1.
    std::unique_ptr<EdwardsNafPlan> naf;
    auto prepare = [&](const Row& row) {
        if (naf && unsigned(naf->window()) == row.window) return;
        naf.reset();
        if (row.window) naf = std::make_unique<EdwardsNafPlan>(scalar, row.window, packed);
    };
    const auto native = gwnum_plan_info(target.exponent);
    if (grid.nearby && !native.lengths[0])
        throw std::runtime_error("fft=nearby needs Stage1 plan diagnostics from gwnum.dll");
    auto fits = [&](Row& row) {
        auto plan = row.layout.ordinal ? gwnum_plan_info(row.exponent, row.layout) : native;
        if (row.layout.ordinal && native.operand_bytes && !plan.operand_bytes)
            throw std::runtime_error("Stage1 FFT failed plan validation");
        if (plan.operand_bytes) {
            row.formula = row.window ? plan.doubling : plan.ladder;
            row.extra_bits = plan.extra_bits;
            plan.operand_bytes = std::max(native.operand_bytes, plan.operand_bytes);
            plan.setup_bytes = std::max(native.setup_bytes, plan.setup_bytes);
        }
        row.worker_bytes = gwnum_worker_bytes(row.exponent, row.entries(), plan);
        const uint64_t memory = row.threads * row.worker_bytes
                              + (row.window ? edwards_naf_bytes(scalar_bits, packed) : 0);
        const auto available = cap_budget(usable_bytes(host_free_bytes().value_or(0), 64*mib),
                                          "ECM_EDWARDS_CPU_MEMORY_LIMIT_MIB");
        if (memory > available) {
            std::cerr << "cpu_stage1_skip: curve=" << row.curve << " exp=" << row.exponent << " b1=" << row.b1
                      << " threads=" << row.threads << " naf_window=" << row.window
                      << " estimate_bytes=" << memory << " budget_bytes=" << available
                      << " length=" << (row.layout.ordinal ? row.length : native.lengths[0]) << '\n';
            return false;
        }
        return true;
    };
    for (auto row : options) {
        naf.reset();
        if (!fits(row)) continue;
        row.phase = fine ? "fine" : "scan";
        row.run = run;
        row.repeats = repeats;
        prepare(row);
        row.total = unsigned(naf ? naf->size() : nbits-1);
        if (row.warmup >= row.total) throw std::runtime_error("warmup consumes entire scalar");
        row.duration_ms = fine && grid.fine_ms ? grid.fine_ms : grid.duration_ms;
        row.iterations = row.duration_ms ? 0 :
            std::min(fine && grid.fine_iters ? grid.fine_iters : grid.iterations, row.total-row.warmup);
        row.segments = grid.segments;
        if (row.segments > 1 && row.segments > row.iterations)
            throw std::runtime_error("segments exceeds available sample iterations");
        GwnumLoopProbe sample;
        sample.warmup = row.warmup;
        sample.iterations = row.iterations;
        sample.segments = row.segments;
        row.nonzero = 0;
        for (size_t i = 0; i < row.iterations;) {
            const auto span = sample.span(row.total, row.warmup + i, row.iterations - i);
            for (size_t j = span.offset; j < span.offset + span.count; ++j)
                row.nonzero += naf ? ((*naf)[row.total-1-j] != 0) : bits[1+j];
            i += span.count;
        }
        trials.push_back({row, {}});
        if (!grid.layouts || fine) continue;
        // Compare the same deterministic prefix before timing any forced
        // implementation. Include every lane, even in a timed sweep.
        Row check = row;
        check.duration_ms = check.warmup = 0;
        check.segments = 1;
        check.iterations = std::min(256u, row.total);
        std::vector<std::string> reference(row.threads);
        measure(check, cpus, n, target, naf.get(), bits, chunk, &reference);
        const unsigned native_length = check.length;
        if (native.lengths[0] && native_length != native.lengths[0])
            throw std::runtime_error("inconsistent native Stage1 length");
        for (unsigned index = 0; index < (grid.nearby ? std::size(native.lengths) : 1); ++index) {
            row.length = index ? native.lengths[index] : native_length;
            if (!row.length) break;
            for (unsigned k = 1; k <= 256; ++k) {
                if (!fft_sample(row, k, row.layout, 0)) break;
                if (!fits(row)) continue;
                check.layout = row.layout;
                check.length = row.length;
                std::vector<std::string> actual(row.threads);
                measure(check, cpus, n, target, naf.get(), bits, chunk, &actual);
                if (actual != reference) throw std::runtime_error("FFT implementation changed sample endpoint");
                row.fft_ms = grid.fft_ms;
                trials.push_back({row, {}});
            }
        }
        if (!row.fft_ms && !grid.nearby) throw std::runtime_error("no comparable FFT layout at native Stage1 length");
    }
    if (trials.empty()) return {};
    // Reverse each adjacent pair of rounds, rotating the first candidate of
    // each pair. AB/BA cancels order effects while larger grids also rotate.
    for (unsigned rep=0; rep<repeats; ++rep) {
        for (size_t slot=0; slot<trials.size(); ++slot) {
            const auto i = ((rep & 1 ? trials.size()-1-slot : slot) + rep/2) % trials.size();
            auto& trial = trials[i];
            Row sample = trial.plan;
            prepare(sample);
            const auto transforms = [&] {
                if (!sample.layout.ordinal) return;
                ecm_gw_fft_layout observed{};
                sample.fft_rate = fft_sample(sample, sample.layout.ordinal, observed, sample.fft_ms);
                if (!sample.fft_rate || observed.length != sample.length || observed.type != sample.layout.type ||
                    observed.arch != sample.layout.arch || observed.pass1 != sample.layout.pass1 ||
                    observed.pass2 != sample.layout.pass2 || observed.clm != sample.layout.clm)
                    throw std::runtime_error("FFT implementation changed during sampling");
            };
            if (!(rep & 1)) transforms();
            measure(sample, cpus, n, target, naf.get(), bits, chunk);
            if (rep & 1) transforms();
            trial.samples.push_back(sample);
            std::cout << "cpu_stage1_sample: curve=" << sample.curve << " exp=" << sample.exponent
                      << " length=" << sample.length << " b1=" << sample.b1 << " threads=" << sample.threads
                      << " naf_window=" << sample.window << " phase=" << sample.phase
                      << " mode=" << (sample.duration_ms ? "steady" : "sync") << " fft_impl=" << sample.layout.ordinal
                      << " repeat=" << rep+1 << " iterations=" << sample.iterations << " sum_iters=" << sample.sum_iters
                      << " min_iters=" << sample.min_iters << " max_iters=" << sample.max_iters << " segments=" << sample.segments << " nonzero=" << sample.nonzero
                      << " formula=" << sample.formula << " extra_bits=" << sample.extra_bits
                      << " worker_bytes=" << sample.worker_bytes << " seconds=" << numeric(sample.seconds) << " worker_us_per_iter=" << numeric(sample.worker_us)
                      << " iter_per_s=" << numeric(sample.rate()) << " fft_per_s=" << numeric(sample.fft_rate) << std::endl;
        }
    }
    std::vector<Row> measured;
    for (const auto& trial : trials) measured.push_back(trial.summary());
    persist(path, measured);
    std::stable_sort(measured.begin(), measured.end(), [](const Row& a, const Row& b) {return a.score() > b.score();});
    const auto& best = measured.front();
    std::cout << "cpu_stage1_best: curve=" << best.curve << " exp=" << best.exponent << " b1=" << best.b1
              << " threads=" << best.threads << " naf_window=" << best.window << " phase=" << best.phase
              << " length=" << best.length << " formula=" << best.formula
              << " fft_impl=" << best.layout.ordinal << " iter_per_s=" << best.rate()
              << " us_per_iter=" << best.us() << " mad_pct=" << best.mad << '\n';
    if (grid.layouts) {
        std::set<unsigned> reported;
        for (const auto& fast : measured) {
            if (!fast.layout.ordinal || !reported.insert(fast.window).second) continue;
            const auto* pure = &fast;
            unsigned count = 0;
            for (const auto& r : measured) {
                if (r.window != fast.window || !r.layout.ordinal) continue;
                ++count;
                if (r.fft_rate > pure->fft_rate) pure = &r;
            }
            std::cout << "cpu_stage1_fft: exp=" << fast.exponent << " curve=" << fast.curve
                      << " threads=" << fast.threads << " naf_window=" << fast.window << " phase=" << fast.phase
                      << " candidates=" << count << " fft_best=" << pure->layout.ordinal << " loop_best=" << fast.layout.ordinal
                      << " fft_length=" << pure->length << " loop_length=" << fast.length
                      << " loop_gain_pct=" << 100*(fast.score()/pure->score()-1) << '\n';
        }
    }
    return measured;
}

inline void sweep(const Grid& grid, const fs::path& path, const std::string& affinity) {
    const auto api = device();
    const auto build = loop_build();
    if (!api) throw std::runtime_error("updated gwnum.dll with loop diagnostics required");
    if (GetActiveProcessorGroupCount() != 1)
        throw std::runtime_error("CPU Stage1 tuning currently requires one Windows processor group");
    fft::AffinityRestore restore;
    bool saved = false;
    for (auto exponent : grid.exponents) {
        ecm_edwards::Integer n;
        mpz_setbit(n.v, exponent);
        mpz_sub_ui(n.v, n.v, 1);
        const GwnumTarget target(n.v, {}, true);
        if (target.exponent != exponent) throw std::runtime_error("expected a Mersenne arithmetic plan");
        for (auto b1 : grid.bounds) for (const auto& curve : grid.curves) {
            using namespace ecm_edwards_memory;
            const bool ed = curve == "e";
            const auto budget = [] {
                return cap_budget(usable_bytes(host_free_bytes().value_or(0), 64*mib),
                                  "ECM_EDWARDS_CPU_MEMORY_LIMIT_MIB");
            };
            const auto scalar_budget = budget();
            if (scalar_preparation_bytes(b1) > scalar_budget) {
                std::cerr << "cpu_stage1_skip: b1=" << b1 << " scalar_bytes=" << scalar_preparation_bytes(b1)
                          << " budget_bytes=" << scalar_budget << '\n';
                continue;
            }
            ecm_edwards::Integer s;
            if (!ecm_stage1::prepare_cached_scalar(s.v, b1, ed ? 48 : 1, {}))
                throw std::runtime_error("cannot create Stage1 scalar");
            const size_t scalar_bits = mpz_sizeinbase(s.v, 2);
            const auto chunk = edwards_chunk_bits(scalar_bits, exponent, true);
            if (!ed && scalar_bits > budget()) {
                std::cerr << "cpu_stage1_skip: b1=" << b1 << " ladder_bytes=" << scalar_bits
                          << " budget_bytes=" << budget() << '\n';
                continue;
            }
            size_t nbits = 0;
            std::unique_ptr<uint8_t, decltype(&std::free)> bits(
                ed ? nullptr : mont_expand_bits(s.v, &nbits), std::free);
            if (!ed && (!bits || nbits <= 1)) throw std::runtime_error("invalid Montgomery scalar");
            const auto windows = ed ? grid.windows : std::vector<unsigned>{0};
            for (auto threads : grid.threads) {
                if (!restore.restore()) throw std::runtime_error("cannot restore CPU mask");
                uint64_t actual = threads;
                const auto bound = ecm_cpu_tune::bind_worker(affinity, actual, false);
                if (!bound || actual != threads) {
                    std::cerr << "Skipping unavailable CPU layout threads=" << threads << '\n';
                    continue;
                }
                const auto cpus = ecm_config::affinity_indices(bound->logical_cpus);
                if (cpus.size() != threads) throw std::runtime_error("invalid CPU pool");
                Row base{ecm_program::version, api->build, api->cpu, cpu_list(cpus), curve,
                         exponent, 0, b1, threads};
                base.build = build;
                base.cores = bound->threads;
                base.smt = bound->smt_extra;
                base.warmup = grid.warmup;
                auto run = [&](const std::vector<Row>& options, bool fine) {
                    return tournament(grid, path, cpus, n.v, target, s.v, bits.get(), nbits, chunk, options, fine);
                };
                std::vector<Row> candidates;
                for (auto w : windows) {
                    base.window = w;
                    candidates.push_back(base);
                }
                const auto scan = run(candidates, false);
                if (scan.empty()) continue;
                saved = true;
                if (grid.fine_repeats) run(shortlist(scan, grid.keep), true);
            }
        }
    }
    if (!saved) throw std::runtime_error("no requested layout fits the CPU or memory budget");
}
#endif

inline int run(const std::string& spec, const std::filesystem::path& path, const std::string& affinity) {
#ifdef _WIN64
    try {
        const auto grid = parse(spec);
        if (auto error = mont_stage1_gwnum_load_error()) throw std::runtime_error(error);
        parse_profile(ecm_io::read_tune_file(path).value_or(""));
        sweep(grid, path, affinity);
        std::cout << "CPU Stage1 tune saved to " << path.u8string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU Stage1 tune: " << error.what() << '\n';
        return 1;
    }
#else
    std::cerr << "CPU Stage1 tuning requires Windows x64 and gwnum.dll\n";
    return 1;
#endif
}
} // namespace ecm_cpu_loop
