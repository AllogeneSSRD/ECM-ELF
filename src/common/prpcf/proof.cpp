// SPDX-License-Identifier: GPL-3.0-only
#include "prpcf.h"
#include "ecm/platform/logging.h"
#include "../../../third_party/prpll/src/sha3.h"
#include "../../../third_party/prpll/src/MD5.h"
#include <iostream>
#include <chrono>
#include <ctime>

namespace ecm_prpcf {
static std::string sha3(std::string_view bytes) {
    SHA3Context ctx;
    SHA3Init(&ctx, 256);
    SHA3Update(&ctx, reinterpret_cast<const unsigned char*>(bytes.data()), unsigned(bytes.size()));
    return std::string(reinterpret_cast<const char*>(SHA3Final(&ctx)), 32);
}

static std::string cert_hash(const std::string& end) {
    const auto digest = sha3(end);
    std::string result;
    const char* digits = "0123456789ABCDEF";
    for (auto it = digest.rbegin(); it != digest.rend(); ++it) {
        auto c = static_cast<unsigned char>(*it);
        result += digits[c >> 4];
        result += digits[c & 15];
    }
    return result;
}

// Every internal node and both sides of each verification equation require
// one exponentiation and multiply. Counting levels alone hides the cost of
// the last levels (2^level leaves).
struct ProofProgress {
    using Clock = std::chrono::steady_clock;
    const Options& o;
    unsigned total, done = 0;
    unsigned level = 0, level_start = 0, width = 0, resumed = 0, start_done = 0;
    const char* backend = "cpu";
    Clock::time_point start = Clock::now(), last = start;
    double folding = 0, setup = 0;
    double verify_rate = o.chain_rate;
    const FoldDevice* device = nullptr;
    unsigned capacity = 0, uploads = 0, downloads = 0, spills = 0;
    double point_seconds = 0, save_seconds = 0;

    // Only a prediction for verification. This never changes ran_chain or
    // the choice of backend, and is never used to validate a residue.
    static constexpr size_t sample_size = 32;
    std::string speed_profile() const {
        std::string id;
        ecm_stage1_binary::u32(id, std::string_view(backend)=="cuda" ? 1 :
                                  std::string_view(backend)=="opencl" ? 2 : 0);
        ecm_stage1_binary::u32(id, o.gpu.device);
        ecm_stage1_binary::u32(id, o.gpu.type);
        ecm_stage1_binary::u32(id, o.gpu.batch);
        return id;
    }
    std::string speed_sample() const {
        auto data = speed_profile();
        ecm_stage1_binary::u64(data, uint64_t(std::time(nullptr)));
        ecm_stage1_binary::u64(data, verify_rate>0 && verify_rate<1e10 ? uint64_t(verify_rate*1000) : 0);
        return data;
    }
    void restore_speed(std::string_view sample) {
        ecm_stage1_binary::Reader r(sample);
        if (verify_rate>0 || r.take(16)!=speed_profile()) return;
        const auto at = r.u64(), now = uint64_t(std::time(nullptr));
        const double rate = r.u64() / 1000.;
        if (at<=now && now-at<=7*86400 && rate>0 && rate<1e10) verify_rate=rate;
    }

    void check_stop() const {
        if (o.stopped && o.stopped()) throw Interrupted{};
    }
    void point(const Store& store, unsigned i, mpz_ptr value) {
        check_stop();
        const auto begin = Clock::now();
        if (!store.point(i, value)) throw std::runtime_error("missing proof point");
        point_seconds += std::chrono::duration<double>(Clock::now()-begin).count();
    }
    void write(unsigned slot, mpz_srcptr value) {
        device->write(slot, words(value,o.p));
        ++uploads;
    }
    void read(unsigned slot, mpz_ptr value, mpz_srcptr modulus) {
        unpack(value, device->read(slot));
        ++downloads;
        if (!mpz_sgn(value) || mpz_cmp(value,modulus)>=0)
            throw std::runtime_error("invalid GPU proof residue");
    }
    void merge(unsigned dest, unsigned left, uint64_t h, unsigned right) {
        check_stop();
        device->combine(dest,left,h,right);
        advance();
    }

    void report(const char* phase, unsigned pos, unsigned count, double elapsed, double eta, double fold_eta = -1) {
        auto* stream = o.progress ? stdout : stderr;
        ecm_ts_fprintf(stream, "prp_proof: phase=%s done=%u/%u p=%u power=%u batch=%u elapsed=%.6f ETA=%.6f "
                               "backend=%s prep=%.6f fold=%.6f at=%llu factor_bits=%u test=%.6f prep_eta=-1 chain=%d "
                               "resumed=%u level=%u/%u level_done=%u/%u fold_eta=%.6f\n",
                       phase, pos, count, o.p, o.power, o.gpu.batch, elapsed, eta, backend,
                       setup, folding, static_cast<unsigned long long>(std::time(nullptr)),
                       o.factor_bits, o.test_seconds, int(o.chain_rate>0), resumed,
                       level, o.power, level ? done-level_start : 0, width, fold_eta);
        std::fflush(stream);
    }
    void update() {
        const auto now = Clock::now();
        last = now;
        const double elapsed = std::chrono::duration<double>(now - start).count();
        const auto verify = (o.p + (1u << o.power) - 1) >> o.power;
        const auto remaining = done == total ? 0. : done == start_done ? -1. :
            elapsed * (total - done) / (done - start_done);
        // A fold-only estimate must never reach PrimeNet as a whole-task ETA.
        report("fold", done, total, elapsed, remaining >= 0 && verify_rate > 0 ?
               remaining + verify / verify_rate : -1., remaining);
    }
    void begin(unsigned current, bool imported) {
        level = current;
        width = imported ? 2 : (1u << (level-1)) + 1;
        level_start = done;
        update();
    }
    void advance() {
        if (!level) return; // Restoring the verification equation from saved middles.
        ++done;
        // Publish the last operation only after committing this level.
        if (done < level_start + width && Clock::now() - last >= std::chrono::seconds(1)) update();
    }
    void verify(unsigned step, unsigned span, bool complete = false) {
        const auto now = Clock::now();
        if (step && !complete && (step == span || (step != 4096 && now - last < std::chrono::seconds(1)))) return;
        last = now;
        const double elapsed = std::chrono::duration<double>(now - start).count();
        const double speed = step && elapsed > 0 ? step / elapsed : verify_rate;
        report(complete ? "complete" : "verify", step, span, elapsed,
               complete ? 0 : (speed > 0 ? (span - step) / speed : -1));
    }
};

static std::string level_key(unsigned power, unsigned level) {
    return "fold-" + std::to_string(power) + ".level-" + std::to_string(level);
}

static void discard_levels(const Store& store, unsigned power) {
    for (unsigned j=1; j<=power; ++j) {
        std::error_code error;
        const auto file = store.dir / level_key(power, j);
        if (fs::is_regular_file(file, error)) fs::remove(file, error);
    }
}

static void combine_cpu(ProofProgress& progress, mpz_ptr dest, mpz_srcptr a, uint64_t h, mpz_srcptr b, mpz_srcptr m) {
    progress.check_stop();
    Integer e, t;
    mpz_import(e.v, 1, 1, sizeof(h), 0, 0, &h);
    mpz_powm(t.v, a, e.v, m);
    mpz_mul(t.v, t.v, b);
    mpz_mod(dest, t.v, m);
    progress.advance();
}

// At depth d, fold the 2^d odd-indexed points from a 2^(d+1) partition.
// The oldest challenge belongs to the root of the reduction tree.
static void middle(ProofProgress& progress, const Store& store, const std::vector<unsigned>& indices,
                   const std::vector<uint64_t>& hashes, unsigned level,
                   unsigned first, unsigned last, mpz_ptr out) {
    const auto mid = (first + last)/2;
    if (level == hashes.size()) {
        progress.point(store, indices.at(mid-1), out);
        if (progress.device) progress.write(0,out);
        return;
    }
    const auto depth = unsigned(hashes.size())-level;
    if (progress.device && depth < progress.capacity) {
        // PRPLL's binary stack. A trailing one closes a pair of subtrees.
        // The root always uses the oldest challenge for this subtree.
        const unsigned leaves = 1u << depth, stride = (last-first)/(2*leaves);
        unsigned top = 0;
        for (unsigned i=0; i<leaves; ++i) {
            progress.point(store, indices.at(first + (2*i+1)*stride - 1), out);
            progress.write(top++,out);
            for (unsigned k=0; i & (1u<<k); ++k) {
                --top;
                progress.merge(top-1,top-1,hashes[hashes.size()-1-k],top);
            }
        }
        progress.read(0,out,store.modulus);
        return;
    }
    // If the device budget is tight, spill only the top of the tree.
    // Each smaller subtree can still use the full resident stack.
    Integer right;
    middle(progress, store, indices, hashes, level+1, first, mid, out);
    middle(progress, store, indices, hashes, level+1, mid, last, right.v);
    if (progress.device) {
        ++progress.spills;
        progress.write(1,out); // Right subtree is still in slot zero.
        progress.merge(0,1,hashes[level],0);
        progress.read(0,out,store.modulus);
    } else combine_cpu(progress, out, out, hashes[level], right.v, store.modulus);
}

static std::string fold(const Options& o, const Store& store, const std::string& endpoint,
                        std::string_view supplied, const Prepare& prepare = {}) {
    auto indices = points(o.p, o.power);
    ProofProgress progress{o, supplied.empty() ? (1u << o.power) - 1 + o.power : 2 * o.power};
    Integer a, b, mid;
    mpz_set_ui(a.v, 3);
    import(b.v, endpoint);
    auto span = o.p;
    auto digest = sha3(endpoint);
    std::vector<uint64_t> hashes;
    std::string body = endpoint;
    const auto reduce = [&](const FoldDevice& device, const Power3& power, const char* backend) {
        if (prepare) prepare(power, backend);
        progress.backend = backend;
        if (device.reserve) {
            progress.device = &device;
            progress.capacity = device.reserve((supplied.empty() ? o.power : 1)+2)-2;
            progress.write(progress.capacity,a.v);
            progress.write(progress.capacity+1,b.v);
        }
        const auto ready = ProofProgress::Clock::now();
        progress.setup = std::chrono::duration<double>(ready - (prepare ? o.preparation_start : progress.start)).count();
        progress.last = progress.start = ready;
        bool restoring = supplied.empty();
        for (unsigned level = 0; level < o.power; ++level) {
            if (o.stopped && o.stopped()) throw Interrupted{};
            const auto key = level_key(o.power, level+1);
            // Every file is bound to the previous digest, starting at X_p.
            // Never take the validation equation or a success flag from a partial file.
            if (restoring) {
                const auto length = digest.size()+endpoint.size();
                const auto saved = store.load(key, length + (level ? 0 : progress.sample_size));
                restoring = !saved.empty() && saved.compare(0, digest.size(), digest)==0;
                if (restoring) {
                    import(mid.v, std::string_view(saved).substr(digest.size(), endpoint.size()));
                    restoring = mpz_sgn(mid.v)>0 && mpz_cmp(mid.v, store.modulus)<0;
                    if (restoring && !level) progress.restore_speed(std::string_view(saved).substr(length));
                }
            }
            if (!restoring) {
                if (progress.resumed == level && level)
                    progress.last = progress.start = ProofProgress::Clock::now();
                progress.begin(level + 1, !supplied.empty());
            }
            if (!restoring && supplied.empty()) {
                middle(progress, store, indices, hashes, 0, 0, unsigned(indices.size()), mid.v);
            } else if (!supplied.empty()) {
                import(mid.v, supplied.substr((level+1)*endpoint.size(), endpoint.size()));
                if (!mpz_sgn(mid.v) || mpz_cmp(mid.v, store.modulus) >= 0)
                    throw std::runtime_error("noncanonical proof midpoint");
            }
            if (progress.device && (restoring || !supplied.empty())) progress.write(0,mid.v);
            const auto bytes = encode(mid.v, o.p);
            body += bytes;
            const auto previous = digest;
            digest = sha3(digest + bytes);
            const auto h = ecm_stage1_binary::Reader(digest).u64();
            hashes.push_back(h);
            // Fold the verification equation down to A^(2^span) = B.
            if (progress.device) {
                const unsigned A = progress.capacity, B = A+1;
                if (span & 1) device.square(B);
                progress.merge(B,0,h,B);
                progress.merge(A,A,h,0);
            } else {
                if (span & 1) {
                    mpz_mul(b.v, b.v, b.v);
                    mpz_mod(b.v, b.v, store.modulus);
                }
                combine_cpu(progress, b.v, mid.v, h, b.v, store.modulus);
                combine_cpu(progress, a.v, a.v, h, mid.v, store.modulus);
            }
            span = (span + 1)/2;
            if (restoring) {
                progress.resumed = level+1;
                progress.start_done = progress.done = (1u << (level+1)) - 1 + (level+1);
                if (progress.resumed == o.power) {
                    progress.level = o.power;
                    progress.width = (1u << level)+1;
                    progress.level_start = progress.done - progress.width;
                    progress.update();
                }
            } else {
                if (supplied.empty()) {
                    const auto begin = ProofProgress::Clock::now();
                    auto record = previous + bytes;
                    if (!level) record += progress.speed_sample();
                    store.save(key, record);
                    progress.save_seconds += std::chrono::duration<double>(ProofProgress::Clock::now()-begin).count();
                }
                progress.update();
                if (level+1 == o.stop_after_level) {
                    ecm_ts_fprintf(stderr, "M%u paused after proof level %u\n", o.p, level+1);
                    throw Interrupted{};
                }
            }
        }
        if (progress.device) {
            progress.read(progress.capacity,a.v,store.modulus);
            progress.read(progress.capacity+1,b.v,store.modulus);
            progress.device = nullptr;
        }
    };
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
    if (!o.cpu)
        with_gpu_fold(o.p, o.gpu, reduce);
    else
#endif
        reduce({}, {}, "cpu");
    if (o.stopped && o.stopped()) throw Interrupted{};
    if (o.gpu.timings)
        ecm_ts_fprintf(stderr,"prp_fold: p=%u backend=%s slots=%u uploads=%u downloads=%u spills=%u "
                       "point_read=%.6f level_save=%.6f resumed=%u\n",o.p,progress.backend,
                       progress.capacity,progress.uploads,progress.downloads,progress.spills,
                       progress.point_seconds,progress.save_seconds,progress.resumed);
    ecm_ts_fprintf(stderr, "verifying proof: %u squarings (M%u)\n", unsigned(span), o.p);
    const auto now = ProofProgress::Clock::now();
    progress.folding = std::chrono::duration<double>(now - progress.start).count();
    progress.start = now;
    progress.level = progress.width = 0;
    progress.verify(0, span);
    Chain check{o.p, {1, words(a.v, o.p), 0}, {}, [&](const Progress& value) {
        progress.verify(unsigned(value.k - 1), span);
        return !o.stopped || !o.stopped();
    }};
    // A single long Gerbicz block can hide nearly the whole short chain.
    // Request additional verified boundaries, never unverified status.
    const auto interval = progress.verify_rate>0 ?
        unsigned(std::clamp(1.5*progress.verify_rate, 4096., 65536.)) : 8192u;
    for (unsigned i=progress.verify_rate>0 ? interval : 4096; i+2048 < span; i+=interval)
        check.ends.push_back(i);
    check.ends.push_back(span);
    o.execute(check);
    if (o.stopped && o.stopped()) throw Interrupted{};
    unpack(mid.v, check.state.residue);
    if (check.state.k != span + 1 || mpz_cmp(mid.v, b.v)) {
        if (supplied.empty()) discard_levels(store, o.power);
        throw std::runtime_error("proof verification failed");
    }
    progress.verify(span, span, true);
    return body + encode(a.v, o.p) + encode(b.v, o.p);
}

static std::string proof_header(const Options& o) {
    std::string header = "PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER=" + std::to_string(o.power)
                       + "\nNUMBER=M" + std::to_string(o.p);
    for (const auto& f : o.factors) header += "/" + f;
    return header + "\n";
}

std::string load_proof(const Options& o, const Store& store, mpz_ptr x, bool hit) {
    const auto key = "fold-" + std::to_string(o.power);
    const size_t n = (o.p + 7)/8;
    if (o.import_proof.empty()) {
        if (!hit) return {};
        auto data = store.load(key, (o.power+3)*n);
        if (!data.empty() && data.compare(0, n, encode(x, o.p)) != 0)
            throw std::runtime_error("proof and full residue disagree");
        return data;
    }
    // Verify external proofs even when the same exponent is already cached.
    const auto header = proof_header(o);
    const auto expected = header.size() + (o.power+1)*n;
    if (fs::file_size(o.import_proof) != expected)
        throw std::invalid_argument("unexpected proof length");
    const auto file = ecm_io::read_file(o.import_proof);
    if (file.size() != expected || file.compare(0, header.size(), header))
        throw std::invalid_argument("proof header does not match the requested Type 5 test");
    const auto payload = std::string_view(file).substr(header.size());
    const auto endpoint = std::string(payload.substr(0, n));
    if (hit && encode(x, o.p) != endpoint)
        throw std::runtime_error("import conflicts with cached endpoint");
    import(x, endpoint);
    if (!mpz_sgn(x) || mpz_cmp(x, store.modulus) >= 0)
        throw std::runtime_error("noncanonical proof endpoint");
    auto data = fold(o, store, endpoint, payload);
    store.save(key, data);
    store.checkpoint({o.p+1, words(x, o.p), 0}, true, false);
    return data;
}

std::string proof(const Options& o, const Store& store, const std::string& endpoint, std::string data,
                  const Prepare& prepare) {
    const auto id = "M" + std::to_string(o.p);
    const auto n = endpoint.size();
    const auto length = (o.power+1)*n;
    const bool cached = !data.empty() && o.import_proof.empty();
    if (data.empty()) {
        data = fold(o, store, endpoint, {}, prepare);
        store.save("fold-" + std::to_string(o.power), data);
        discard_levels(store, o.power);
    }
    const auto dest = o.out / (id + ".proof");
    const auto file = proof_header(o) + data.substr(0, length);
    if (o.import_proof.empty() || !ecm_io::same_file_resource(dest, o.import_proof))
        ecm_io::write_atomic(dest, file);
    std::string result = ",\"proof\":{\"version\":2,\"power\":" + std::to_string(o.power) +
        ",\"md5\":\"" + MD5::hash(file) + "\",\"hashsize\":64,\"imported\":" + (o.import_proof.empty() ? "false" : "true") +
        ",\"cache-hit\":" + (cached ? "true" : "false") +
        "}";
    if (o.cert) {
        const auto span = ((o.p-1) >> o.power) + 1;
        ecm_io::write_atomic(o.out / (id + ".cert"), data.substr(length, n));
        result += ",\"cert\":{\"squarings\":" + std::to_string(span) +
                  ",\"sha3-hash\":\"" + cert_hash(data.substr(length+n)) + "\"}";
    }
    return result;
}
}
