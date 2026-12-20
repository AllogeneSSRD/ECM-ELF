#pragma once
#include "count.h"
#include "io/json.h"
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>

namespace ecm_group_order::elkies {
inline bool auxiliary_prime(int n) {
    if (n < 2)
        return false;
    for (int q = 2; q * q <= n; ++q)
        if (n % q == 0)
            return false;
    return true;
}
struct Tables {
    std::filesystem::path folder;
    std::map<int, Equation> cache;
    std::map<int, std::string> small;
    explicit Tables(std::filesystem::path path) : folder(std::move(path)) {
        std::ifstream f(folder / "sea0");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty())
                continue;
            int l = std::stoi(line.substr(1));
            small.emplace(l, std::move(line));
        }
        if (small.size() != 45)
            throw std::runtime_error("missing or invalid seadata/sea0");
    }
    const Equation &get(int l) {
        if (cache.count(l))
            return cache.at(l);
        std::string line;
        if (l < 211)
            line = small.at(l);
        else {
            std::ifstream f(folder / ("sea" + std::to_string(l)));
            if (!std::getline(f, line))
                throw std::runtime_error("missing seadata/sea" + std::to_string(l));
        }
        auto row = ecm_results::json::parse(line).items;
        if (row.size() != 3 || row[0].text() != std::to_string(l) ||
            (row[1].text() != "A" && row[1].text() != "C") || int(row[2].items.size()) != l + 2)
            throw std::runtime_error("invalid modular equation");
        Equation m{l, row[1].text() == "C", {}};
        auto add = [](Poly &a, const ecm_results::json::Value &v) {
            Z t;
            if (v.type != 'd' || mpz_set_str(t.v, v.scalar.c_str(), 10))
                throw std::runtime_error("bad coefficient");
            a.push_back(std::move(t));
        };
        for (auto &entry : row[2].items) {
            Poly a;
            if (entry.type == 'a')
                for (auto &v : entry.items)
                    add(a, v);
            else
                add(a, entry);
            std::reverse(a.begin(), a.end());
            m.coeff.push_back(std::move(a));
        }
        std::reverse(m.coeff.begin(), m.coeff.end());
        return cache.emplace(l, std::move(m)).first->second;
    }
};

struct CountOptions {
    int threads = 1, limit = 499, baby = -1;
    bool verbose = false, profile = false;
};

inline int default_baby(size_t bits, int threads) {
    if (threads != 1 || bits < 122 || bits > 256)
        return 2048;
    return bits <= 128 ? 4096 : bits <= 160 ? 8192 : bits <= 192 ? 16384 : 32768;
}

struct CountResult {
    Profile profile;
    Z order;
    int baby = 0, bits = 0;
    std::vector<Residue> residues;
    std::string method = "elkies";
};
inline CountResult count_curve(const Curve &c, Tables &tables, const CountOptions &o) {
    CountResult result;
    const auto bits = mpz_sizeinbase(c.prime.v, 2);
    if (bits > 512)
        throw std::invalid_argument("Elkies requires a prime of at most 512 bits");
    const int budget = o.baby < 0 ? default_baby(bits, o.threads) : o.baby;
    if (mpz_sizeinbase(c.prime.v, 2) <= 24) {
        result.method = "small_gmp";
        auto a = analyze_curve(c);
        if (a.status == Status::Complete)
            result.order = a.group_order;
        return result;
    }
    Candidates candidates(c);
    if (zero(c.a) || zero(c.b)) {
        if ((zero(c.a) && mpz_fdiv_ui(c.prime.v, 3) == 2) || (zero(c.b) && mpz_fdiv_ui(c.prime.v, 4) == 3)) {
            // Cubing permutes Fp, or the character sums at x and -x cancel.
            result.method = "trace_zero";
            result.order = c.prime + z(1);
            if (!multiply(c, c.point, result.order).infinity)
                throw std::logic_error("trace-zero check failed");
            return result;
        }
        result.method = "cornacchia";
        result.order = cm_order(c);
        return result;
    }
    std::atomic_bool stop{false};
    std::deque<std::future<Residue>> queue;
    int next = 3;
    auto launch = [&] {
        while (next <= o.limit && !auxiliary_prime(next))
            next += 2;
        if (next > o.limit)
            return;
        const Equation *m = &tables.get(next);
        next += 2;
        Profile *timing = o.profile ? &result.profile : nullptr;
        queue.push_back(std::async(o.threads == 1 ? std::launch::deferred : std::launch::async,
                                   [&c, m, &stop, timing] { return compute(c, *m, stop, timing); }));
    };
    result.order = candidates.finish(budget, result.baby);
    if (zero(result.order))
        for (int i = 0; i < o.threads; ++i)
            launch();
    auto start = Profile::Clock::now();
    while (zero(result.order) && !queue.empty()) {
        auto r = queue.front().get();
        queue.pop_front();
        candidates.append(r);
        result.residues.push_back(r);
        if (o.verbose)
            std::cerr << "l=" << r.ell << " roots=" << r.roots << " lambda=" << r.lambda << " t=" << r.trace
                      << " crt_bits=" << candidates.bits() << " ms=" << std::chrono::duration<double, std::milli>(Profile::Clock::now() - start).count() << "\n";
        if (r.lambda)
            result.order = candidates.finish(budget, result.baby);
        if (zero(result.order))
            launch();
    }
    stop.store(true, std::memory_order_relaxed);
    result.bits = candidates.bits();
    return result;
}
} // namespace ecm_group_order::elkies
