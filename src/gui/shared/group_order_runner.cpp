#include "ecm/platform/resources.h"
#include "group_order_job.h"
#include "group_order_runner.h"
#include "group_order_result.h"
#include "../../common/group_order/backends.h"
#include "common/group_order/elkies/counter.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>

namespace j = ecm_results::json;
namespace g = ecm_group_order;
namespace {
j::Value str(const std::string& s) { return j::Value::string(s); }
j::Value boolean(bool b) { j::Value v; v.scalar = b ? "true" : "false"; return v; }
j::Value factors(const std::vector<g::PrimePower>& values) {
    j::Value out; out.type = 'a';
    for (const auto& f : values) {
        j::Value item; item.type = 'o';
        item.set("prime", str(f.prime.str()));
        item.set("exponent", j::Value::number(std::to_string(f.exponent)));
        item.set("primality", str(g::name(f.primality)));
        out.items.push_back(item);
    }
    return out;
}
std::string local_engine(const std::string& backend) {
    return backend == "pari" || backend == "elkies" ? backend : "";
}

class ElkiesSession {
    std::filesystem::path directory;
    std::optional<g::elkies::Tables> tables;
public:
    explicit ElkiesSession(const std::filesystem::path& executable)
        : directory(ecm_resources::pari(executable.parent_path()).data / "seadata") {}

    ecm_diagnostics::GroupResult group(const g::CurveRequest& request) {
        ecm_diagnostics::GroupResult result;
        result.backend = "elkies";
        auto& a = result.value;
        a.modulus_primality = g::classify_prime(request.prime);
        try {
            if (mpz_sizeinbase(request.prime.v, 2) > 512)
                throw std::invalid_argument("Elkies requires a prime of at most 512 bits");
            const auto curve = g::construct_curve(request);
            if (!tables) tables.emplace(directory);
            const auto counted = g::elkies::count_curve(curve, *tables, {});
            if (g::elkies::zero(counted.order)) {
                a.status = g::Status::ResourceLimit;
                a.reason = "Insufficient Elkies residues to determine a unique group order";
                return result;
            }
            a = g::analyze_curve(curve, {}, &counted.order);
            a.group_order = counted.order;
            a.group_order_computed = true;
        } catch (const std::invalid_argument& e) {
            a.status = g::Status::InvalidInput;
            a.reason = e.what();
        } catch (const std::exception& e) {
            a.status = g::Status::ResourceLimit;
            a.reason = std::string("Elkies: ") + e.what();
        }
        return result;
    }
};

j::Value curve_json(const g::CurveDetails& d) {
    j::Value out; out.type = 'o';
    out.set("valid", boolean(d.valid));
    out.set("rational", boolean(d.rational));
    out.set("family", str(d.family == g::Family::Edwards ? "edwards" : "montgomery"));
    out.set("parameter", j::Value::number(std::to_string(d.parameter)));
    out.set("sigma", str(std::to_string(d.sigma)));
    if (!d.prime.empty()) out.set("prime", str(d.prime));
    if (!d.note.empty()) out.set("note", str(d.note));
    j::Value nat; nat.type = 'o';
    if (!d.native_d.empty()) nat.set("d", str(d.native_d));
    if (!d.native_A.empty()) nat.set("A", str(d.native_A));
    if (!d.native_B.empty()) nat.set("B", str(d.native_B));
    if (!d.native_a24.empty()) nat.set("a24", str(d.native_a24));
    j::Value np; np.type = 'o';
    np.set("x", str(d.native_x));
    np.set("y", str(d.native_y));
    np.set("infinity", boolean(d.native_infinity));
    nat.set("point", std::move(np));
    out.set("native", std::move(nat));
    j::Value w; w.type = 'o';
    w.set("a", str(d.w_a));
    w.set("b", str(d.w_b));
    j::Value wp; wp.type = 'o';
    wp.set("x", str(d.w_x));
    wp.set("y", str(d.w_y));
    wp.set("infinity", boolean(d.w_infinity));
    w.set("point", std::move(wp));
    out.set("weierstrass", std::move(w));
    return out;
}

j::Value analysis(const ecm_diagnostics::GroupResult& result, const g::CurveRequest* request = nullptr) {
    const auto& a = result.value;
    j::Value out; out.type = 'o';
    out.set("protocol", j::Value::number("1"));
    out.set("native_engine", str(local_engine(result.backend)));
    out.set("native_failure", str(result.pari_failure));
    out.set("status", str(g::name(a.status)));
    out.set("reason", str(a.reason));
    out.set("backend", str(result.backend));
    out.set("fallback", str(result.gp_failure));
    out.set("all_proven", boolean(a.all_proven));
    out.set("modulus_primality", str(g::name(a.modulus_primality)));
    out.set("group_computed", boolean(a.group_order_computed));
    out.set("group_order", str(a.group_order.str()));
    out.set("point_order", str(a.point_order.str()));
    out.set("point_minimality", boolean(a.point_minimality_checked));
    out.set("group_factors", factors(a.multiple_factorization.factors));
    out.set("point_factors", factors(a.point_factorization));
    out.set("cofactor", str(a.multiple_factorization.cofactor.str()));
    if (request) {
        try {
            const auto details = g::construct_curve_details(*request);
            if (details.valid) out.set("curve", curve_json(details));
        } catch (const std::exception&) {
            // Degenerate or invalid prime curve: omit curve equation object.
        }
    }
    return out;
}

void save(const std::filesystem::path& path, const j::Value& value) {
    auto next = path; next += L".next";
    std::ofstream file(next, std::ios::binary | std::ios::trunc);
    file << value.dump();
    file.close();
    if (!file || !MoveFileExW(next.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Cannot publish analysis checkpoint");
}
} // namespace

int ecmgui::run_group_order_request(const std::filesystem::path& input, const std::filesystem::path& output) {
    j::Value out; out.type = 'o'; out.set("protocol", j::Value::number("1"));
    try {
        if (std::filesystem::file_size(input) > 65536) throw std::runtime_error("Request exceeds limit");
        std::ifstream in(input, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot read request");
        std::string raw{std::istreambuf_iterator<char>(in), {}};
        auto v = j::parse(raw);
        OrderInput i{v.get("factor").text(), v.get("sigma").text(), v.get("gp").text(),
                     std::stoi(v.get("profile").text()), std::stoi(v.get("backend").text())};
        std::string error;
        if (!valid_order_input(i, error)) throw std::runtime_error(error);
        g::CurveRequest request;
        request.prime = g::Integer(i.factor);
        request.sigma = std::stoull(i.sigma);
        request.family = i.profile == 1 ? g::Family::Edwards : g::Family::Montgomery;
        request.parameter = i.profile == 1 ? -1 : i.profile == 3 ? 1 : i.profile == 5 ? 2 : i.profile == 4 ? 3 : 0;
        const bool use_elkies = i.backend == elkies_backend;
        ecm_diagnostics::Settings settings;
        if (use_elkies) settings.backend = ecm_diagnostics::Backend::Gmp;
        else if (i.backend == 1) settings.backend = ecm_diagnostics::Backend::Gp;
        else if (i.backend == 2) settings.backend = ecm_diagnostics::Backend::Native;
        settings.gp = i.gp.empty() ? "gp" : i.gp;
        settings.native_total_ms = 5000;
        wchar_t executable[32768];
        const auto length = GetModuleFileNameW(nullptr, executable, 32768);
        if (!length || length == 32768) throw std::runtime_error("Cannot locate GUI analysis executable");
        settings.pari_host = std::filesystem::path(executable).u8string();
        settings.pari_host_arguments = {"--pari-host"};
        const std::string requested = use_elkies ? "elkies" : ecm_diagnostics::name(settings.backend);
        out.set("native_engine", str(local_engine(requested)));
        out.set("status", str("resource_limit"));
        out.set("backend", str(requested));
        out.set("reason", str("analysis initialization in progress"));
        save(output, out);
        ecm_diagnostics::Session session(settings);
        ElkiesSession elkies{std::filesystem::path(executable)};
        const auto group = [&](const g::CurveRequest& field) {
            return use_elkies ? elkies.group(field) : session.group(field);
        };
        if (g::classify_prime(request.prime) != g::Primality::Composite || mpz_cmp_ui(request.prime.v, 2) < 0)
            out = analysis(group(request), &request);
        else {
            j::Value components; components.type = 'a';
            g::Factorization split; split.cofactor = request.prime;
            std::string backend = requested, pari_failure, gp_failure;
            const auto batch = [&]() {
                auto value = order_components(components, factors(split.factors), split.cofactor.str(), backend, split.all_proven);
                value.set("native_engine", str(local_engine(backend)));
                value.set("native_failure", str(pari_failure));
                value.set("fallback", str(gp_failure));
                value.set("reason", str(split.reason));
                return value;
            };
            const auto analyze_known = [&]() {
                for (auto& factor : split.factors) {
                    if (std::any_of(components.items.begin(), components.items.end(), [&](const auto& row) {
                            return row.get("prime").text() == factor.prime.str();
                        })) continue;
                    auto field = request; field.prime = factor.prime;
                    const auto result = group(field);
                    backend = result.backend; pari_failure = result.pari_failure; gp_failure = result.gp_failure;
                    if (result.value.modulus_primality == g::Primality::Proven) factor.primality = g::Primality::Proven;
                    auto row = analysis(result, &field);
                    row.set("prime", str(factor.prime.str()));
                    row.set("exponent", j::Value::number(std::to_string(factor.exponent)));
                    components.items.push_back(row);
                    save(output, batch());
                }
            };
            if (i.backend != 1) {
                g::Limits cheap; cheap.milliseconds = 50; cheap.rho_iterations = 8192;
                split = g::factor_integer(request.prime, cheap);
                analyze_known();
            }
            if (mpz_cmp_ui(split.cofactor.v, 1) > 0) {
                const auto known = split.factors;
                const auto result = session.factor(split.cofactor);
                if (!use_elkies) backend = result.backend;
                pari_failure = result.pari_failure; gp_failure = result.gp_failure;
                split = result.value;
                split.factors.insert(split.factors.end(), known.begin(), known.end());
                std::sort(split.factors.begin(), split.factors.end(),
                          [](const auto& a, const auto& b) { return mpz_cmp(a.prime.v, b.prime.v) < 0; });
            }
            analyze_known();
            split.all_proven = mpz_cmp_ui(split.cofactor.v, 1) == 0 &&
                std::all_of(split.factors.begin(), split.factors.end(),
                            [](const auto& p) { return p.primality == g::Primality::Proven; });
            out = batch();
        }
    } catch (const std::exception& e) { out.set("error", str(e.what())); }
    try { save(output, out); } catch (...) { return 3; }
    return out.has("error") ? 1 : 0;
}
