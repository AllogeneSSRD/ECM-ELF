#pragma once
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
    unsigned iterations = 4096, warmup = 256, repeats = 3;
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
        else if (key == "threads") grid.threads = numbers(1, 64);
        else if (parts.size() == 1 && key == "repeat") grid.repeats = numbers(1, 1000).front();
        else if (parts.size() == 1 && key == "iter") grid.iterations = numbers(1, UINT32_MAX).front();
        else if (parts.size() == 1 && key == "warmup") grid.warmup = numbers(0, UINT32_MAX).front();
        else throw std::runtime_error("unknown or invalid parameter: " + key);
    }
    if (keys.count("naf") && grid.curves == std::vector<std::string>{"m0"})
        throw std::runtime_error("Montgomery ladder has no NAF window");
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
                    const EdwardsNafPlan* naf, const uint8_t* bits, unsigned chunk) {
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
    for (const auto& sample : probes) {
        sum += std::chrono::duration<double>(sample.end - sample.begin).count();
        if (row.length && row.length != sample.length) throw std::runtime_error("inconsistent FFT length");
        row.length = sample.length;
        row.error = std::max(row.error, sample.roundoff);
        first = std::min(first, sample.begin);
        last = std::max(last, sample.end);
    }
    row.seconds = std::chrono::duration<double>(last-first).count();
    row.worker_us = sum * 1e6 / (double(row.iterations) * row.threads);
    if (!(row.worker_us > 0 && row.seconds > 0)) throw std::runtime_error("empty sample");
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
            if (!ecm_stage1::compute_batch_s(s.v, b1, ed ? 48 : 1, {}))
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
                std::vector<Row> measured;
                for (auto window : windows) {
                    Row row{ecm_program::version, api->build, api->cpu, cpu_list(cpus), curve,
                            exponent, 0, b1, threads, window};
                    row.build = build;
                    row.cores = bound->threads;
                    row.smt = bound->smt_extra;
                    const bool packed = ed && edwards_naf_bytes(scalar_bits) > 64*mib;
                    const uint64_t memory = threads * gwnum_worker_bytes(exponent, row.entries())
                                          + (ed ? edwards_naf_bytes(scalar_bits, packed) : 0);
                    const auto available = budget();
                    if (memory > available) {
                        std::cerr << "cpu_stage1_skip: curve=" << curve << " exp=" << exponent << " b1=" << b1
                                  << " threads=" << threads << " naf_window=" << window
                                  << " estimate_bytes=" << memory << " budget_bytes=" << available << '\n';
                        continue;
                    }
                    std::unique_ptr<EdwardsNafPlan> naf;
                    if (ed) naf = std::make_unique<EdwardsNafPlan>(s.v, window, packed);
                    row.total = unsigned(ed ? naf->size() : nbits-1);
                    if (grid.warmup >= row.total) throw std::runtime_error("warmup consumes entire scalar");
                    row.warmup = grid.warmup;
                    row.iterations = std::min(grid.iterations, row.total - row.warmup);
                    row.repeats = grid.repeats;
                    for (size_t i=0; i<row.iterations; ++i)
                        row.nonzero += ed ? ((*naf)[row.total-1-row.warmup-i] != 0) : bits.get()[1+row.warmup+i];
                    std::vector<std::pair<double, double>> samples;
                    for (unsigned rep=0; rep<row.repeats; ++rep) {
                        measure(row, cpus, n.v, target, naf.get(), bits.get(), chunk);
                        samples.emplace_back(row.seconds, row.worker_us);
                        std::cout << "cpu_stage1_sample: curve=" << curve << " exp=" << exponent << " length=" << row.length
                                  << " b1=" << b1 << " threads=" << threads << " naf_window=" << window
                                  << " repeat=" << rep+1 << " iterations=" << row.iterations
                                  << " seconds=" << numeric(row.seconds) << " worker_us_per_iter=" << numeric(row.worker_us)
                                  << " iter_per_s=" << numeric(row.rate()) << '\n';
                    }
                    std::sort(samples.begin(), samples.end());
                    const auto& a = samples[(row.repeats-1)/2];
                    const auto& b = samples[row.repeats/2];
                    row.seconds = (a.first + b.first)/2;
                    row.worker_us = (a.second + b.second)/2;
                    measured.push_back(row);
                }
                if (measured.empty()) continue;
                persist(path, measured);
                saved = true;
                const auto best = std::max_element(measured.begin(), measured.end(),
                    [](const auto& a, const auto& b) { return a.score() < b.score(); });
                std::cout << "cpu_stage1_best: curve=" << curve << " exp=" << exponent << " b1=" << b1
                          << " threads=" << threads << " naf_window=" << best->window
                          << " iter_per_s=" << best->rate() << " us_per_iter=" << best->us() << '\n';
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
