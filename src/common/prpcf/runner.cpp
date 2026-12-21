// SPDX-License-Identifier: GPL-3.0-only
#include "prpcf.h"
#include "io/prp_assignment.h"
#include "io/json.h"
#include "ecm/io/results.h"
#include <climits>
#include <chrono>
#include <ctime>
#include <future>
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
std::string Store::load(const std::string& name, size_t size) const {
    const auto file = dir / name;
    if (!fs::exists(file)) return {};
    const auto prefix = header(p, name);
    if (fs::file_size(file) == prefix.size() + size + 4) {
        auto bytes = ecm_io::read_file(file);
        bin::Reader r(bytes);
        if (r.take(prefix.size()) == prefix && r.left() == size + 4) {
            auto payload = r.take(size);
            if (r.u32() == bin::crc32c(std::string_view(bytes).substr(0, bytes.size()-4)))
                return std::string(payload);
        }
    }
    ecm_ts_fprintf(stderr, "Ignoring damaged PRP-CF cache file %s (M%u)\n", name.c_str(), p);
    return {};
}
void Store::save(const std::string& name, const std::string& body) const {
    auto bytes = header(p, name) + body;
    bin::u32(bytes, bin::crc32c(bytes));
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
        "[--power auto|0..10|+N|-N] [--cert] [--gpu-backend cuda|opencl|auto] [--device n] [--type auto|71|74] [--tune-file path] [--tune] [--timings] [--stop-after squarings] [--import-proof file]");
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
    Integer m, f, q, c, x, v, left, right;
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
    const auto prepare = Clock::now();
    if (o.power && folded.empty()) {
        auto* stream = o.progress ? stdout : stderr;
        ecm_ts_fprintf(stream, "prp_proof: phase=prepare done=0/1 p=%u power=%u batch=%u elapsed=0 ETA=-1 "
                               "backend=pending prep=0 fold=0 at=%llu\n",
                       o.p, o.power, o.gpu.batch, static_cast<unsigned long long>(std::time(nullptr)));
        std::fflush(stream);
    }
    if (!store.point(o.p, x.v)) throw std::runtime_error("missing final residue");
    mpz_set_ui(q.v, 9);
    if (!mpz_invert(q.v, q.v, m.v)) throw std::runtime_error("noninvertible base");
    mpz_mul(v.v, x.v, q.v);
    mpz_mod(v.v, v.v, m.v);
    mpz_mod(left.v, v.v, c.v);
    mpz_sub_ui(f.v, f.v, 1);
    mpz_set_ui(q.v, 3);
    mpz_powm(right.v, q.v, f.v, c.v);
    const bool passed = mpz_cmp(left.v, right.v) == 0;
    if (o.stopped && o.stopped()) return 3;
    ecm_queue::OwnerLease out_lock((o.out / id).u8string(), 0, ".result.lock");
    std::string extra;
    o.preparation_seconds = std::chrono::duration<double>(Clock::now() - prepare).count();
    if (o.power) extra = proof(o, store, encode(x.v, o.p), std::move(folded));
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
