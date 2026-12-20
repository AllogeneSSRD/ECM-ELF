#include "common/group_order/elkies/counter.h"
#include <chrono>
#include <iostream>
#include <random>

using namespace ecm_group_order;
using namespace ecm_group_order::elkies;
namespace json = ecm_results::json;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
namespace {
void arithmetic_tests() {
    std::mt19937_64 rng(0x512);
    int checks = 0, powers = 0;
    // Exercise all three digit widths for each of the 5..8 limb fields.
    for (int bits : {31, 64, 65, 122, 128, 129, 157, 192, 193, 255, 256,
                     257, 288, 320, 321, 352, 384, 385, 416, 448, 449, 480, 512}) {
        Z p = z(1);
        mpz_mul_2exp(p.v, p.v, bits);
        p = p - z(10000);
        mpz_nextprime(p.v, p.v);
        Field k{p};
        auto random_poly = [&](int d) {
            Poly a(d);
            for (auto &v : a) {
                for (int i = 0; i < bits; i += 64) {
                    mpz_mul_2exp(v.v, v.v, 64);
                    v = v + Z(rng());
                }
                v = k.mod(std::move(v));
            }
            trim(a);
            return a;
        };
        for (int d : {1, 2, 3, 7, 16, 31, 127, 256, 500}) {
            Poly f = random_poly(d);
            f.resize(d);
            f.push_back(z(1));
            Quotient ring(k, f);
            auto check = [&](const Poly &a, const Poly &b) {
                Poly t(2 * d - 1);
                for (size_t i = 0; i < a.size(); ++i)
                    for (size_t j = 0; j < b.size(); ++j)
                        mpz_addmul(t[i + j].v, a[i].v, b[j].v);
                for (auto &v : t)
                    v = k.mod(std::move(v));
                trim(t);
                if (!k.sub(ring.mul(a, b), k.rem(t, f)).empty())
                    throw std::logic_error("product mismatch");
                ++checks;
            };
            Poly dense(d, p - z(1));
            check(dense, dense);
            check(random_poly(d), random_poly(d));
            check(random_poly(d / 2), dense);
            if (d <= 31 || (d == 127 && (bits == 257 || bits == 352 || bits == 448 || bits == 512))) {
                if (!k.sub(ring.frobenius(), ring.generic_frobenius()).empty())
                    throw std::logic_error("Frobenius mismatch");
                ++powers;
                auto check_power = [&](const Poly &a, const Z &e) {
                    if (!k.sub(ring.power(a, e), ring.generic_power(a, e)).empty())
                        throw std::logic_error("window power mismatch");
                    ++powers;
                };
                check_power(dense, k.half_exp());
                check_power(random_poly(d), z(0x40210101));
                check_power({}, z(0x1000000));
                if (d == 7) {
                    check_power(dense, z(0x7fffff));
                    check_power(dense, z(0x800001));
                }
            }
        }
    }
    std::cout << "{\"polynomial_checks\":" << checks << ",\"power_checks\":" << powers << "}\n";
}
uint64_t number(std::string s) {
    if (s.empty() || s.find_first_not_of("0123456789") != s.npos)
        throw std::invalid_argument("bad unsigned integer");
    return std::stoull(s);
}
struct Options : CountOptions {
    std::string path = "third_party/pari-2.17.3/data/seadata", model = "am";
    int count = 1;
    CurveRequest request;
};
Options parse(int argc, char **argv) {
    Options o;
    o.request.sigma = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--profile") {
            o.profile = true;
            continue;
        }
        if (arg == "--verbose") {
            o.verbose = true;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("missing value");
        std::string v = argv[i];
        if (arg == "--prime")
            o.request.prime = Z(v);
        else if (arg == "--sigma")
            o.request.sigma = number(v);
        else if (arg == "--model")
            o.model = v;
        else if (arg == "--data")
            o.path = v;
        else {
            uint64_t n = number(v);
            if (arg == "--threads" && n >= 1 && n <= 64)
                o.threads = int(n);
            else if (arg == "--baby" && n <= 32768)
                o.baby = int(n);
            else if (arg == "--limit" && n >= 3 && n <= 499)
                o.limit = int(n);
            else if (arg == "--count" && n > 0 && n <= 1000000)
                o.count = int(n);
            else
                throw std::invalid_argument("unknown option or invalid range: " + arg);
        }
    }
    if (o.profile && o.threads != 1)
        throw std::invalid_argument("--profile requires --threads 1");
    if (o.model == "am") {
        o.request.family = Family::Edwards;
        o.request.parameter = -1;
    } else if (o.model.size() == 6 && o.model.substr(0, 5) == "param" && o.model[5] >= '0' &&
               o.model[5] <= '3')
        o.request.parameter = o.model[5] - '0';
    else
        throw std::invalid_argument("model must be am or param0..3");
    const auto last = o.request.sigma + uint64_t(o.count - 1);
    if (!o.request.sigma || last < o.request.sigma || (o.request.parameter > 0 && last > UINT32_MAX) ||
        (o.request.parameter == 2 && o.request.sigma < 2))
        throw std::invalid_argument("invalid sigma interval");
    if (mpz_sizeinbase(o.request.prime.v, 2) > 512 || mpz_cmp_ui(o.request.prime.v, 3) <= 0 ||
        classify_prime(o.request.prime) == Primality::Composite)
        throw std::invalid_argument("expected prime >3, at most 512 bits");
    if (o.baby < 0)
        o.baby = default_baby(mpz_sizeinbase(o.request.prime.v, 2), o.threads);
    return o;
}
void emit(const Options &o, const CountResult &r, double elapsed) {
    auto &req = o.request;
    std::cout << "{\"prime\":\"" << req.prime.str() << "\",\"model\":\"" << o.model << "\",\"sigma\":\""
              << req.sigma << "\",\"primality\":\"" << name(classify_prime(req.prime)) << "\",\"method\":\""
              << r.method << "\",\"status\":\"" << (zero(r.order) ? "insufficient" : "complete")
              << "\",\"group_order\":" << (zero(r.order) ? "null" : json::quote(r.order.str()))
              << ",\"crt_bits\":" << r.bits << ",\"baby_steps\":" << r.baby << ",\"baby_limit\":" << o.baby
              << ",\"elapsed_ms\":" << elapsed
              << ",\"residues\":[";
    bool first = true;
    for (auto &v : r.residues) {
        if (!first)
            std::cout << ',';
        first = false;
        std::cout << '[' << v.ell << ',' << v.roots << ',' << v.lambda << ',' << v.trace << ']';
    }
    std::cout << "]";
    if (o.profile) {
        const auto &t = r.profile;
        std::cout << ",\"profile_ms\":{\"specialize\":" << t.specialize_ms << ",\"frobenius\":" << t.frobenius_ms
                  << ",\"gcd_split\":" << t.gcd_split_ms << ",\"eigen\":" << t.eigen_ms << "}";
    }
    std::cout << "}" << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            arithmetic_tests();
            return 0;
        }
        Options o = parse(argc, argv);
        Tables tables(o.path);
        bool complete = true;
        for (int i = 0; i < o.count; ++i, ++o.request.sigma) {
            auto t = Clock::now();
            auto result = count_curve(construct_curve(o.request), tables, o);
            emit(o, result, ms(t));
            complete &= !zero(result.order);
        }
        return complete ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
