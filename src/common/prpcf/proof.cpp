// SPDX-License-Identifier: GPL-3.0-only
#include "prpcf.h"
#include "../../../third_party/prpll/src/sha3.h"
#include "../../../third_party/prpll/src/MD5.h"
#include <iostream>

namespace ecm_prpcf {
std::vector<unsigned> points(unsigned p, unsigned power) {
    std::vector<unsigned> result{0};
    for (unsigned span = p, j = 0; j < power; ++j) {
        span = (span+1)/2;
        const size_t count = result.size();
        for (size_t i = 0; i < count; ++i) result.push_back(result[i] + span);
    }
    result.front() = p;
    std::sort(result.begin(), result.end());
    if (result.back() != p || std::adjacent_find(result.begin(), result.end()) != result.end())
        throw std::invalid_argument("proof points overlap");
    return result;
}

static std::string sha3(std::string_view bytes) {
    SHA3Context ctx;
    SHA3Init(&ctx, 256);
    SHA3Update(&ctx, reinterpret_cast<const unsigned char*>(bytes.data()), unsigned(bytes.size()));
    return std::string(reinterpret_cast<const char*>(SHA3Final(&ctx)), 32);
}

std::string task_key(std::string_view line) {
    const auto digest = sha3(line);
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (unsigned i=0; i<12; ++i) {
        const auto byte = static_cast<unsigned char>(digest[i]);
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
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

static void combine(mpz_ptr dest, mpz_srcptr a, uint64_t h, mpz_srcptr b, mpz_srcptr m) {
    Integer e, t;
    mpz_import(e.v, 1, 1, sizeof(h), 0, 0, &h);
    mpz_powm(t.v, a, e.v, m);
    mpz_mul(t.v, t.v, b);
    mpz_mod(dest, t.v, m);
}

// At depth d, fold the 2^d odd-indexed points from a 2^(d+1) partition.
// The oldest challenge belongs to the root of the reduction tree.
static void middle(const Options& o, const Store& store, const std::vector<unsigned>& indices,
                   const std::vector<uint64_t>& hashes, unsigned level,
                   unsigned first, unsigned last, mpz_ptr out) {
    if (o.stopped && o.stopped()) throw Interrupted{};
    const auto mid = (first + last)/2;
    if (level == hashes.size()) {
        if (!store.point(indices.at(mid-1), out))
            throw std::runtime_error("missing proof point");
        return;
    }
    Integer right;
    middle(o, store, indices, hashes, level+1, first, mid, out);
    middle(o, store, indices, hashes, level+1, mid, last, right.v);
    combine(out, out, hashes[level], right.v, store.modulus);
}

static std::string fold(const Options& o, const Store& store, const std::string& endpoint,
                        std::string_view supplied = {}) {
    auto indices = points(o.p, o.power);
    Integer a, b, mid;
    mpz_set_ui(a.v, 3);
    import(b.v, endpoint);
    auto span = o.p;
    auto digest = sha3(endpoint);
    std::vector<uint64_t> hashes;
    std::string body = endpoint;
    for (unsigned level = 0; level < o.power; ++level) {
        if (supplied.empty()) {
            middle(o, store, indices, hashes, 0, 0, unsigned(indices.size()), mid.v);
        } else {
            import(mid.v, supplied.substr((level+1)*endpoint.size(), endpoint.size()));
            if (!mpz_sgn(mid.v) || mpz_cmp(mid.v, store.modulus) >= 0)
                throw std::runtime_error("noncanonical proof midpoint");
        }
        const auto bytes = encode(mid.v, o.p);
        body += bytes;
        digest = sha3(digest + bytes);
        const auto h = ecm_stage1_binary::Reader(digest).u64();
        hashes.push_back(h);
        // Fold the verification equation down to A^(2^span) = B.
        if (span & 1) {
            mpz_mul(b.v, b.v, b.v);
            mpz_mod(b.v, b.v, store.modulus);
        }
        combine(b.v, mid.v, h, b.v, store.modulus);
        combine(a.v, a.v, h, mid.v, store.modulus);
        span = (span + 1)/2;
    }
    std::cerr << "verifying proof: " << span << " squarings\n";
    Chain check{o.p, {1, words(a.v, o.p), 0}, {span}, [&](const Progress&) { return !o.stopped || !o.stopped(); }};
    o.execute(check);
    if (o.stopped && o.stopped()) throw Interrupted{};
    unpack(mid.v, check.state.residue);
    if (check.state.k != span + 1 || mpz_cmp(mid.v, b.v))
        throw std::runtime_error("proof verification failed");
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
    store.checkpoint({o.p+1, words(x, o.p), 0}, true);
    return data;
}

std::string proof(const Options& o, const Store& store, const std::string& endpoint, std::string data) {
    const auto id = "M" + std::to_string(o.p);
    const auto n = endpoint.size();
    const auto length = (o.power+1)*n;
    const bool cached = !data.empty() && o.import_proof.empty();
    if (data.empty()) {
        data = fold(o, store, endpoint);
        store.save("fold-" + std::to_string(o.power), data);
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
