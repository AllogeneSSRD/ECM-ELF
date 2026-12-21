// SPDX-License-Identifier: GPL-3.0-only
#include "prpcf.h"
#include "io/prp_assignment.h"
#include "io/json.h"
#include "ecm/io/results.h"
#include "ecm/stage1/prp_proof_progress.h"
#include <mutex>
#include <climits>
#include <chrono>
#include <ctime>
#include <future>
#include <fstream>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#include <nmmintrin.h>
#endif
#include <set>
#include "ecm/platform/program_version.h"
#include "ecm/platform/logging.h"
#include <charconv>
#include <iostream>
#include <sstream>

namespace ecm_prpcf {
namespace bin = ecm_stage1_binary;

void Options::execute(Chain& chain) const {
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
    if (!cpu) return run_gpu(chain, gpu);
#endif
    run_cpu(chain);
}

void run_cpu(Chain& chain) {
    using namespace ecm_mersenne_ntt::pm1_detail;
    ecm_edwards::Array a(SlotCount);
    Integer m, hi;
    mpz_setbit(m.v, chain.p);
    mpz_sub_ui(m.v, m.v, 1);
    auto mul = [&](Slot d, Slot x, Slot y) {
        mpz_mul(a[d], a[x], a[y]);
        mpz_fdiv_q_2exp(hi.v, a[d], chain.p);
        mpz_fdiv_r_2exp(a[d], a[d], chain.p);
        mpz_add(a[d], a[d], hi.v);
        if (mpz_cmp(a[d], m.v) >= 0) mpz_sub(a[d], a[d], m.v);
    };
    auto restore = [&](const Words& w) { unpack(a[Current], w); };
    restore(chain.state.residue);
    run_segments(chain, 256,
        [&](unsigned, unsigned count, Boundary) { while (count--) mul(Current, Current, Current); },
        [&](Slot d, Slot x) { mpz_set(a[d], a[x]); }, mul,
        [&](Slot x) { return words(a[x], chain.p); }, restore);
}

// Bind the file name (point index or proof power), exponent and base to
// the payload CRC. The final point is X_p, before modular division by 9.
static std::string header(unsigned p, const std::string& name) {
    return "ECM-PRPCF/1 M" + std::to_string(p) + " base=3 " + name + "\n";
}

// Large proof caches are scanned on restart and read again in tree order.
// Keep the exact Stage1 CRC32C format even on CPUs without SSE4.2.
static uint32_t cache_crc(std::string_view bytes) {
#if defined(_MSC_VER) && defined(_M_X64)
    static const bool hardware = [] {
        int regs[4]{};
        __cpuid(regs, 1);
        return (regs[2] & (1 << 20)) != 0;
    }();
    if (hardware) {
        uint32_t crc = ~0u;
        while (bytes.size() >= 8) {
            uint64_t word;
            std::memcpy(&word, bytes.data(), sizeof(word));
            crc = uint32_t(_mm_crc32_u64(crc, word));
            bytes.remove_prefix(sizeof(word));
        }
        for (unsigned char b : bytes) crc = _mm_crc32_u8(crc, b);
        return ~crc;
    }
#endif
    return bin::crc32c(bytes);
}

std::string Store::load(const std::string& name, size_t size) const {
    const auto file = dir / name;
    if (!fs::exists(file)) return {};
    const auto prefix = header(p, name);
    const auto length = prefix.size() + size + 4;
    if (fs::file_size(file) == length) {
        std::ifstream in(file, std::ios::binary);
        std::string bytes(length, '\0');
        if (!in.read(bytes.data(), std::streamsize(length)) || in.peek() != std::char_traits<char>::eof() || in.bad())
            throw std::runtime_error("incomplete PRP cache read: " + file.u8string());
        bin::Reader r(bytes);
        if (r.take(prefix.size()) == prefix && r.left() == size + 4) {
            auto payload = r.take(size);
            if (r.u32() == cache_crc(std::string_view(bytes).substr(0, bytes.size()-4)))
                return std::string(payload);
        }
    }
    ecm_ts_fprintf(stderr, "Ignoring damaged PRP-CF cache file %s (M%u)\n", name.c_str(), p);
    return {};
}
void Store::save(const std::string& name, const std::string& body) const {
    auto bytes = header(p, name) + body;
    bin::u32(bytes, cache_crc(bytes));
    ecm_io::write_atomic(dir / name, bytes);
}
static std::string point_name(unsigned i) { return "X-" + std::to_string(i) + ".bin"; }
bool Store::point(unsigned i, mpz_ptr x) const {
    const auto data = load(point_name(i), (p + 7) / 8);
    import(x, data);
    return mpz_sgn(x) > 0 && mpz_cmp(x, modulus) < 0;
}
void Store::checkpoint(const Progress& s, bool permanent, bool rotating) const {
    Integer x;
    unpack(x.v, s.residue);
    if (mpz_cmp(x.v, modulus) >= 0) throw std::runtime_error("noncanonical PRP checkpoint");
    std::string data = encode(x.v, p);
    const auto i = unsigned(s.k - 1);
    if (permanent) save(point_name(i), data);
    if (!rotating) return;
    std::string record;
    bin::u32(record, i);
    bin::u32(record, s.errors);
    const auto prev = load("resume", 8 + data.size());
    if (!prev.empty()) save("backup", prev);
    save("resume", record + data);
}
Progress Store::resume(unsigned limit) const {
    Integer x;
    Progress best;
    mpz_set_ui(x.v, 3);
    best.residue = words(x.v, p);
    for (const auto name : {"resume", "backup"}) {
        auto data = load(name, 8 + (p + 7) / 8);
        if (data.empty()) continue;
        bin::Reader r(data);
        unsigned i = r.u32(), errors = r.u32();
        import(x.v, r.take(r.left()));
        if (i < limit && i >= best.k && mpz_sgn(x.v) > 0 && mpz_cmp(x.v, modulus) < 0)
            best = {i + 1, words(x.v, p), errors};
    }
    return best;
}

static unsigned number(std::string_view text) {
    unsigned x = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, x);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("expected an unsigned decimal integer");
    return x;
}
Options parse(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument(
        "usage: ecm prpcf p factor [factor ...] [--cache dir] [--out dir] "
        "[--power auto|0..10|+N|-N] [--cert] [--gpu-backend cuda|opencl|auto] [--device n] [--type auto|71|74] [--tune-file path] [--tune] [--timings] [--stop-after squarings] [--stop-after-level n] [--import-proof file]");
    Options o;
    o.p = number(argv[1]);
    std::string_view power = "auto";
    std::set<std::string> seen;
    for (int i=2; i<argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind("--", 0) != 0) {
            if (arg.empty() || arg.front() == '0' || arg.find_first_not_of("0123456789") != arg.npos)
                throw std::invalid_argument("expected a decimal factor");
            o.factors.push_back(arg);
            continue;
        }
        if (!seen.insert(arg).second) throw std::invalid_argument("duplicate option " + arg);
        if (arg == "--cert") { o.cert = true; continue; }
        if (arg == "--tune") { o.tune = true; continue; }
        if (arg == "--timings") { o.gpu.timings = true; continue; }
        if (++i == argc || !*argv[i] || std::string_view(argv[i]).substr(0,2) == "--") throw std::invalid_argument("missing value for " + arg);
        if (arg == "--out") o.out = fs::u8path(argv[i]);
        else if (arg == "--cache") o.cache = fs::u8path(argv[i]);
        else if (arg == "--import-proof") o.import_proof = fs::u8path(argv[i]);
        else if (arg == "--power") power = argv[i];
        else if (arg == "--stop-after") o.stop_after = number(argv[i]);
        else if (arg == "--stop-after-level") o.stop_after_level = number(argv[i]);
        else if (arg == "--gpu-backend") o.backend = argv[i];
        else if (arg == "--device") o.gpu.device = number(argv[i]);
        else if (arg == "--tune-file") o.gpu.ntt.tune_file = argv[i];
        else if (arg == "--type") {
            if (std::string_view(argv[i]) == "auto") continue;
            o.gpu.type = number(argv[i]);
            if (o.gpu.type != 71 && o.gpu.type != 74) throw std::invalid_argument("expected auto, 71 or 74");
        } else throw std::invalid_argument("unknown option " + arg);
    }
    o.power = power == "0" ? 0 : proof_power(o.p, power);
    if (seen.count("--stop-after-level") &&
        (!o.stop_after_level || o.stop_after_level > o.power || !o.import_proof.empty()))
        throw std::invalid_argument("--stop-after-level requires a generated proof and a level from 1 to power");
    if (o.cert && !o.power) throw std::invalid_argument("--cert requires proof generation");
    o.cpu = o.backend.empty();
    if (!o.cpu && o.backend != "cuda" && o.backend != "opencl" && o.backend != "auto")
        throw std::invalid_argument("--gpu-backend must be auto, cuda or opencl");
    if (o.cpu && (seen.count("--device") || seen.count("--type") || seen.count("--tune-file") || o.tune))
        throw std::invalid_argument("device, type and tuning require --gpu-backend");
    if (o.tune && (o.gpu.type || !o.import_proof.empty()))
        throw std::invalid_argument("--tune requires a main chain and automatic type selection");
    if (o.gpu.device > unsigned(INT_MAX)) throw std::invalid_argument("invalid GPU device");
    if (o.factors.empty() || o.power > 10 ||
        (!o.import_proof.empty() && (!o.power || o.stop_after)))
        throw std::invalid_argument("invalid factors, PRPLL type or proof power for this exponent");
    return o;
}

static std::string low(mpz_srcptr v, unsigned bits) {
    Integer x;
    mpz_fdiv_r_2exp(x.v, v, bits);
    auto s = ecm_edwards::hex(x.v);
    for (char& c : s) if (c >= 'a' && c <= 'f') c -= 'a' - 'A';
    return std::string(bits/4 - s.size(), '0') + s;
}

static std::string target(const Options& o, Integer& m, Integer& f, Integer& c) {
    if (o.p < 3 || !(o.p & 1) || o.p > ecm_stage1::pm1_ntt_max_exponent || o.power > 10)
        throw std::invalid_argument("unsupported PRP exponent or proof power");
    for (unsigned i=3; i<=o.p/i; i+=2)
        if (o.p%i == 0) throw std::invalid_argument("expected a prime exponent");
    Integer q;
    mpz_setbit(m.v, o.p);
    mpz_sub_ui(m.v, m.v, 1);
    mpz_set(c.v, m.v);
    mpz_set_ui(f.v, 1);
    std::string factors;
    for (const auto& factor : o.factors) {
        if (mpz_set_str(q.v, factor.c_str(), 10) || mpz_cmp_ui(q.v, 2) < 0 || !mpz_divisible_p(c.v, q.v))
            throw std::invalid_argument("factor does not divide the remaining target exactly");
        mpz_divexact(c.v, c.v, q.v);
        mpz_mul(f.v, f.v, q.v);
        if (!factors.empty()) factors += ",";
        factors += "\"" + factor + "\"";
    }
    if (mpz_cmp_ui(c.v, 1) <= 0) throw std::invalid_argument("no cofactor left");
    return factors;
}

// Read-only preflight. Don't echo assignment IDs or factors in diagnostics.
int check_assignments(std::istream& in, std::string_view power) {
    size_t count=0, line_number=0;
    bool failed=false;
    for (std::string line; std::getline(in,line);) {
        ++line_number;
        if (!is_assignment(line)) continue;
        try {
            Assignment a;
            std::string error;
            if (!parse_assignment(line,a,error)) throw std::invalid_argument(error);
            Options o;
            o.p=a.p;
            o.factors=a.factors;
            Integer m,f,c;
            target(o,m,f,c);
            const auto selected = power == "0" ? 0 : proof_power(o.p, power, true);
            ++count;
            std::cout << (a.factors.empty() ? "PRP" : "PRP-CF") << (a.dc ? " DC" : "")
                      << " M" << a.p << " type=" << a.residue_type << " factors=" << a.factors.size()
                      << " depth=" << a.sieve_depth << " saved=" << a.tests_saved
                      << " cofactor-bits=" << mpz_sizeinbase(c.v,2)
                      << " power=" << selected << '\n';
        } catch (const std::invalid_argument& e) {
            std::cerr << "PRP line " << line_number << ": " << e.what() << '\n';
            failed=true;
        }
    }
    if (in.bad() || (!count && !failed)) throw std::invalid_argument("no readable PRP assignments");
    return failed ? 1 : 0;
}

// Publish only PrimeNet fields. Never turn a local Cert into a second assignment.
static std::string submission_line(const Options& o, const std::string& result) {
    using ecm_results::json::Value;
    const auto local = ecm_results::json::parse(result);
    Value row;
    row.type = 'o';
    for (const auto key : {"status", "exponent", "worktype", "fft-length"})
        row.set(key, local.get(key));
    if (local.get("status").text() == "C")
        for (const auto key : {"res64", "residue-type", "res2048"})
            row.set(key, local.get(key));
    auto program = local.get("program");
#ifdef _WIN64
    program.set("port", Value::number("4"));
#endif
    row.set("program", program);
    row.set("timestamp", Value::string(ecm_results::utc_timestamp()));
    if (o.power) {
        Value proof;
        proof.type = 'o';
        for (const auto key : {"version", "power", "hashsize", "md5"})
            proof.set(key, local.get("proof").get(key));
        row.set("proof", proof);
    }
    if (!o.factors.empty()) row.set("known-factors", local.get("known-factors"));
    if (!o.user.empty()) row.set("user", Value::string(o.user));
    if (!o.computer.empty()) row.set("computer", Value::string(o.computer));
    if (!o.aid.empty()) row.set("aid", Value::string(o.aid));
    return row.dump();
}

using Clock = std::chrono::steady_clock;

// A worker stays alive across batches. A new main chain has already opened
// its device plan. An endpoint-only restart may still have to compile one.
// Keep those observations separate, including in offline mode without PrimeNet.
struct PreviousPreparation {
    unsigned p=0, bits=0, batch=0, device=0, type=0;
    PreparationCost cost;
};
static std::mutex preparation_lock;
static PreviousPreparation previous_preparation[3]; // CPU, GPU endpoint, GPU after chain

static double prepare_estimate(const Options& o, const PreparationCost* measured=nullptr) {
    std::lock_guard<std::mutex> lock(preparation_lock);
    auto& s=previous_preparation[o.cpu ? 0 : o.chain_rate>0 ? 2 : 1];
    if (measured) {
        s={o.p,o.factor_bits,o.gpu.batch,o.gpu.device,o.gpu.type,*measured};
    } else if (s.p && s.batch==o.gpu.batch && s.device==o.gpu.device && s.type==o.gpu.type &&
               o.p>=s.p*.5 && o.p<=s.p*2. && s.bits && o.factor_bits) {
        return s.cost.seconds(o.factor_bits,s.bits,prp_cost(o.p)/prp_cost(s.p));
    }
    return -1;
}

// For odd p, M is coprime to 9. Add at most eight multiples of M before
// exact division. The resulting value is already in [0,M).
static void divide_by_nine(mpz_ptr v, mpz_srcptr x, mpz_srcptr m) {
    const auto a = mpz_fdiv_ui(x, 9), b = mpz_fdiv_ui(m, 9);
    for (unsigned k = 0; k < 9; ++k) {
        if ((a + k * b) % 9) continue;
        mpz_set(v, x);
        mpz_addmul_ui(v, m, k);
        mpz_divexact_ui(v, v, 9);
        return;
    }
    throw std::runtime_error("noninvertible base");
}

// The Type 5 comparison is modulo C=M/F. Because C divides M exactly,
// both backends can do the costly exponentiation modulo M first.
static void compare_power(const Options& o, mpz_ptr right, mpz_srcptr exponent, mpz_srcptr m,
                          const Power3& power, const std::function<void(unsigned)>& progress) {
    if (!o.factor_bits) { mpz_set_ui(right, 1); return; }
    if (power) {
        const auto value = power(words(exponent, o.factor_bits), [&](const Progress& state) {
            progress(unsigned(state.k));
            return true;
        });
        unpack(right, value);
        if (mpz_sgn(right) <= 0 || mpz_cmp(right, m) >= 0)
            throw std::runtime_error("invalid GPU cofactor residue");
        return;
    }
    Integer hi;
    mpz_set_ui(right, 3);
    for (unsigned i = o.factor_bits - 1; i; --i) {
        mpz_mul(right, right, right);
        if (mpz_tstbit(exponent, i - 1)) mpz_mul_ui(right, right, 3);
        if (mpz_sizeinbase(right, 2) >= o.p) {
            mpz_fdiv_q_2exp(hi.v, right, o.p);
            mpz_fdiv_r_2exp(right, right, o.p);
            mpz_add(right, right, hi.v);
            // The pre-reduction value is at most 3*(M-1)^2.
            while (mpz_cmp(right, m) >= 0) mpz_sub(right, right, m);
        }
        progress(o.factor_bits - i + 1);
    }
}

// Benchmark verified square chains only. Never publish test residues or
// reinterpret PRP timings as measurements of a P-1 workload.
static unsigned tune_type(const Options& o, const Progress& start) {
    Words reference;
    unsigned selected = 0;
    double best = 0;
    for (unsigned type : {71u, 74u}) {
        auto candidate = o;
        candidate.gpu.type = type;
        Clock::time_point warm, finish;
        Chain trial{o.p, {1, start.residue, 0}, {1024, 5120, 9216}, [&](const Progress& s) {
            if (s.k == 1025) warm = Clock::now();
            if (s.k == 9217) finish = Clock::now();
            return !o.stopped || !o.stopped();
        }};
        try {
            candidate.execute(trial);
        } catch (const std::exception& e) {
            std::cerr << "PRP tune type=" << type << " unavailable: " << e.what() << '\n';
            continue;
        }
        if (o.stopped && o.stopped()) throw Interrupted{};
        if (trial.state.k != 9217 || trial.state.errors) throw std::runtime_error("PRP tuning verification failed");
        if (!reference.empty() && reference != trial.state.residue)
            throw std::runtime_error("PRP tuning residue mismatch");
        reference = std::move(trial.state.residue);
        const double rate = 8192 / std::chrono::duration<double>(finish - warm).count();
        std::cerr << "PRP tune type=" << type << " verified_iter_per_s=" << rate << '\n';
        if (rate > best) { best = rate; selected = type; }
    }
    if (!selected) throw std::runtime_error("no usable PRPLL plan for PRP tuning");
    std::cerr << "PRP tune selected type=" << selected << '\n';
    return selected;
}

int run(const Options& input, std::string* summary, std::string* submission) try {
    auto o = input;
    Integer m, f, c, x, v, left, right;
    const auto factors = target(o,m,f,c);
    const auto id = "M" + std::to_string(o.p);
    auto ends = points(o.p, o.power);
    fs::create_directories(o.out);
    if (fs::is_directory(o.out / (id + ".json")))
        throw std::invalid_argument("PRP result path is a directory");
    Store store{o.cache / directory(o.p), o.p, m.v};
    fs::create_directories(store.dir);
    ecm_queue::OwnerLease lease((store.dir / "chain").u8string(), 0);
    // Separate residue roots can still publish to the same exponent directory.
    ecm_queue::OwnerLease output;
    if (!fs::equivalent(store.dir, o.out))
        output.acquire((o.out / (o.out.filename() == directory(o.p) ? "chain" : id)).u8string(), 0);
    const bool hit = store.point(o.p, x.v);
    unsigned done = 0, fft_length = 0;
    // Carry the main chain's actual length through cache hits. A proof check
    // or a tuning trial may use a different plan.
    if (hit && o.import_proof.empty()) {
        const auto meta = store.load("fft-length", 4);
        if (!meta.empty()) fft_length = bin::Reader(meta).u32();
    }
    // Only a complete, CRC-checked proof package can replace earlier proof points.
    std::string folded;
    if (o.power) folded = load_proof(o, store, x.v, hit);
    if (folded.empty()) {
        unsigned prev = 0;
        for (auto i : ends) {
            if (!store.point(i, x.v)) break;
            prev = i;
        }
        if (prev < o.p) {
            const auto first = *std::upper_bound(ends.begin(), ends.end(), prev);
            auto state = store.resume(first);
            if (prev >= state.k) {
                if (!store.point(prev, x.v)) throw std::runtime_error("missing verified point");
                state = {prev + 1, words(x.v, o.p), 0};
            }
            const auto start = unsigned(state.k - 1);
            ecm_ts_fprintf(stderr, "M%u starting at %u/%u\n", o.p, start, o.p);
            if (o.progress && !o.progress(start)) return 3;
            if (o.tune) o.gpu.type = tune_type(o, state);
            // At most one owned snapshot may overlap GPU work. The next
            // boundary propagates I/O errors before any subsequent save.
            std::future<void> pending;
            auto last_save = Clock::now();
            Chain chain{o.p, std::move(state), ends, [&](const Progress& s) {
                const auto i = unsigned(s.k - 1);
                const bool point = std::binary_search(ends.begin(), ends.end(), i);
                const bool pause = (o.stopped && o.stopped()) || (o.progress && !o.progress(i)) ||
                                   (o.stop_after && i >= o.stop_after);
                const auto now = Clock::now();
                if (pending.valid()) pending.get();
                const bool due = o.checkpoint_ms && now - last_save >= std::chrono::milliseconds(o.checkpoint_ms);
                const bool rotating = pause || (due && !point);
                const bool background = !o.cpu && !pause && i < o.p && (point || due);
                if (point || rotating) {
                    if (background) {
                        pending = std::async(std::launch::async, [&store, snapshot = s, point, rotating] {
                            store.checkpoint(snapshot, point, rotating);
                        });
                    } else store.checkpoint(s, point, rotating);
                    last_save = Clock::now();
                }
                if (o.gpu.timings) {
                    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - now).count();
                    ecm_ts_fprintf(stderr, "PRP verified=%u point=%d resume=%d background=%d blocking_ms=%.4f p=%u\n",
                                   i, point, rotating, background, ms, o.p);
                }
                if (point) ecm_ts_fprintf(stderr, "verified %u/%u errors=%u\n", i, o.p, s.errors);
                return !pause;
            }};
            const auto chain_start = Clock::now();
            o.execute(chain);
            if (pending.valid()) pending.get();
            if (chain.state.k != o.p + 1 || (o.stopped && o.stopped())) {
                ecm_ts_fprintf(stderr, "M%u paused at verified squaring %u\n", o.p, unsigned(chain.state.k - 1));
                return 3;
            }
            done = o.p - start;
            const double elapsed = std::chrono::duration<double>(Clock::now() - chain_start).count();
            if (elapsed > 0) o.chain_rate = done / elapsed;
            fft_length = chain.fft_length;
            std::string meta;
            bin::u32(meta, fft_length);
            store.save("fft-length", meta);
        }
    }
    if (!done && o.progress && !o.progress(o.p)) return 3;
    const auto begin = o.preparation_start = Clock::now();
    mpz_sub_ui(f.v, f.v, 1);
    o.factor_bits = mpz_sgn(f.v) ? unsigned(mpz_sizeinbase(f.v, 2)) : 0;
    const bool generating = o.power && folded.empty();
    auto last = begin;
    const auto report = [&](unsigned done, const char* backend, double eta) {
        if (!generating) return;
        last = Clock::now();
        auto* stream = o.progress ? stdout : stderr;
        ecm_ts_fprintf(stream, "prp_proof: phase=prepare done=%u/%u p=%u power=%u batch=%u elapsed=%.6f ETA=-1 "
                               "backend=%s prep=0 fold=0 at=%llu factor_bits=%u test=0 prep_eta=%.6f chain=%d\n",
                       done, std::max(1u, o.factor_bits), o.p, o.power, o.gpu.batch,
                       std::chrono::duration<double>(last - begin).count(), backend,
                       static_cast<unsigned long long>(std::time(nullptr)), o.factor_bits, eta, int(o.chain_rate>0));
        std::fflush(stream);
    };
    const double estimate = generating ? prepare_estimate(o) : -1;
    report(0, "pending", estimate);
    if (!store.point(o.p, x.v)) throw std::runtime_error("missing final residue");
    const auto loaded = Clock::now();
    divide_by_nine(v.v, x.v, m.v);
    mpz_mod(left.v, v.v, c.v);
    if (o.stopped && o.stopped()) return 3;
    ecm_queue::OwnerLease out_lock((o.out / id).u8string(), 0, ".result.lock");
    std::string extra;
    const auto ready = Clock::now();
    PreparationCost measured;
    const Prepare check = [&](const Power3& power, const char* backend) {
        if (o.stopped && o.stopped()) throw Interrupted{};
        const auto setup=std::chrono::duration<double>(Clock::now()-begin).count();
        if (generating && o.factor_bits) {
            const auto fallback=o.chain_rate>0 ? (o.factor_bits-1)/o.chain_rate : -1;
            report(1,backend,estimate>setup ? estimate-setup : fallback);
        }
        const auto start = Clock::now();
        compare_power(o, right.v, f.v, m.v, power, [&](unsigned done) {
            if (o.stopped && o.stopped()) throw Interrupted{};
            const auto now = Clock::now();
            if (done > 1 && done < o.factor_bits && now - last >= std::chrono::milliseconds(500)) {
                const double elapsed = std::chrono::duration<double>(now - start).count();
                report(done, backend, elapsed * (o.factor_bits - done) / (done-1));
            }
        });
        o.test_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        mpz_mod(right.v, right.v, c.v);
        measured={std::chrono::duration<double>(Clock::now()-begin).count()-o.test_seconds,o.test_seconds};
        if (o.gpu.timings)
            ecm_ts_fprintf(stderr, "prp_prepare: p=%u backend=%s factor_bits=%u read=%.6f divide=%.6f "
                           "setup=%.6f test=%.6f total=%.6f compare64=%s\n", o.p, backend, o.factor_bits,
                           std::chrono::duration<double>(loaded - begin).count(),
                           std::chrono::duration<double>(ready - loaded).count(),
                           std::chrono::duration<double>(start - ready).count(), o.test_seconds,
                           std::chrono::duration<double>(Clock::now() - begin).count(), low(right.v, 64).c_str());
        if (o.stopped && o.stopped()) throw Interrupted{};
    };
    if (!generating) {
        // A complete proof cache hit remains usable without a device plan.
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
        if (!o.cpu && !o.power && o.factor_bits)
            with_gpu_fold(o.p, o.gpu, [&](const FoldDevice&, const Power3& power, const char* backend) {
                check(power, backend);
            });
        else
#endif
            check({}, "cpu");
    }
    if (o.power) extra = proof(o, store, encode(x.v, o.p), std::move(folded), check);
    if (generating && o.factor_bits) prepare_estimate(o,&measured);
    const bool passed = mpz_cmp(left.v, right.v) == 0;
    std::ostringstream result;
    result << "{\"program\":{\"name\":\"" << ecm_program::name << "\",\"version\":\"" << ecm_program::version << "\"},";
    if (!o.aid.empty()) result << "\"aid\":\"" << o.aid << "\",";
    result << "\"exponent\":" << o.p << ",\"known-factors\":[" << factors
           << "],\"worktype\":\"PRP-3\",\"residue-type\":" << (o.factors.empty() ? 1 : 5) << ",\"status\":\"" << (passed ? "P" : "C")
           << "\",\"res64\":\"" << low(v.v,64) << "\",\"res2048\":\"" << low(v.v,2048)
           << "\",\"fft-length\":" << fft_length << ",\"cofactor-bits\":" << mpz_sizeinbase(c.v,2)
           << ",\"squarings\":" << done << ",\"cache-hit\":" << (hit && !done && o.import_proof.empty() ? "true" : "false")
           << extra << "}\n";
    if (submission) *submission = submission_line(o, result.str());
    ecm_io::write_atomic(o.out / (id + ".json"), result.str());
    if (summary) *summary = std::string(passed ? "P" : "C") + " res64=" + low(v.v,64) +
        " squarings=" + std::to_string(done) + " proof=" + std::to_string(o.power);
    if (submission) ecm_ts_fprintf(stdout, "%s", result.str().c_str());
    else std::cout << result.str();
    return 0;
} catch (const Interrupted&) {
    return 3;
}
}
