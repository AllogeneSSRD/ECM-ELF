#include "ecm/platform/resources.h"
#include "workflow.h"
#include "common/stage1/cached_scalar.h"

#include "ecm/platform/stop.h"
#include "ecm/platform/worker_process.h"
#include "../../../common/stage1/sigma.h"
#include "../../../io/stage1_checkpoint.h"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace ecm_xdna_stage1 {
using namespace ecm_stage1;

#ifdef _WIN32
namespace {
namespace fs = std::filesystem;

class Exchange {
public:
    const fs::path directory;
    const fs::path scalar;
    const fs::path endpoints;

    Exchange() : directory(create_directory()), scalar(directory / "scalar.bin"),
                 endpoints(directory / "endpoints.txt") {}

    ~Exchange() {
        std::error_code error;
        fs::remove(endpoints, error);
        fs::remove(scalar, error);
        fs::remove(directory, error);
    }

private:
    static fs::path create_directory() {
        static std::atomic<unsigned long long> sequence{0};
        const auto base = fs::temp_directory_path();
        const auto prefix = L"ecm-xdna-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                            std::to_wstring(GetTickCount64()) + L"-";
        for (unsigned attempt = 0; attempt < 8; ++attempt) {
            fs::path path = base / (prefix + std::to_wstring(sequence.fetch_add(1, std::memory_order_relaxed)));
            if (fs::create_directory(path)) return path;
        }
        throw std::runtime_error("cannot create a unique XDNA worker exchange directory");
    }
};

std::wstring quote(const std::wstring& value) {
    std::wstring quoted(1, L'"');
    size_t slashes = 0;
    for (const auto ch : value) {
        if (ch == L'\\') { ++slashes; continue; }
        quoted.append(slashes * (ch == L'"' ? 2 : 1), L'\\');
        if (ch == L'"') quoted += L'\\';
        quoted += ch;
        slashes = 0;
    }
    quoted.append(2 * slashes, L'\\');
    return quoted + L'"';
}

fs::path worker_path() {
    std::wstring exe(32768, L'\0');
    const auto count = GetModuleFileNameW(nullptr, exe.data(), DWORD(exe.size()));
    if (!count || count >= exe.size())
        throw std::runtime_error("cannot locate the ECM executable");
    exe.resize(count);
    return ecm_resources::root(fs::path(exe).parent_path()) / L"xdna" / L"stage1" / L"montgomery" / L"worker.py";
}

void write_scalar(const fs::path& path, mpz_srcptr scalar) {
    std::vector<unsigned char> bytes((mpz_sizeinbase(scalar, 2) + 7) / 8);
    size_t count = 0;
    mpz_export(bytes.data(), &count, 1, 1, 1, 0, scalar);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(count));
    file.close();
    if (!file || !count)
        throw std::runtime_error("cannot write the XDNA Stage1 scalar");
}

void read_endpoints(const fs::path& path, const Stage1Request& request, uint64_t first,
                    ComputationResult& result) {
    auto n = request.modulus;
    const size_t digits = (mpz_sizeinbase(n, 2) + 3) / 4;
    if (fs::file_size(path) > 32 + (2ull * digits + 24) * request.curves)
        throw std::runtime_error("XDNA endpoint response exceeds the requested dimensions");
    std::ifstream file(path);
    std::string header;
    if (!std::getline(file, header) || header != "ECM-XDNA-ENDPOINTS-1")
        throw std::runtime_error("invalid XDNA endpoint response header");
    ecm_edwards::Integer x, z, divisor, a24, two32;
    mpz_set_ui(two32.v, 1);
    mpz_mul_2exp(two32.v, two32.v, 32);
    if (!mpz_invert(two32.v, two32.v, n))
        throw std::runtime_error("XDNA Stage1 requires an odd modulus");
    auto residue = [&](const std::string& token, mpz_ptr value) {
        return token.size() <= digits && token.find_first_not_of("0123456789abcdef") == token.npos &&
               mpz_set_str(value, token.c_str(), 16) == 0 && mpz_cmp(value, n) < 0;
    };
    result.curves.resize(request.curves);
    for (uint32_t i = 0; i < request.curves; ++i) {
        uint64_t sigma = 0;
        std::string sx, sz;
        if (!(file >> sigma >> sx >> sz) || sigma != first + i)
            throw std::runtime_error("XDNA endpoint sigma or record count differs from the request");
        if (sx == "-" && sz == "-") {
            mpz_mul_ui(a24.v, two32.v, static_cast<unsigned long>(sigma));
            mpz_mod(a24.v, a24.v, n);
            if (mpz_cmp_ui(a24.v, 1) > 0) {
                mpz_mul_ui(a24.v, a24.v, 8);
                mpz_add_ui(a24.v, a24.v, 1);
                if (!mpz_divisible_p(a24.v, n))
                    throw std::runtime_error("nondegenerate XDNA PARAM3 seed returned without coordinates");
            }
            result.set_curve(i, CurveKind::Degenerate, nullptr, sigma);
            continue;
        }
        if (!residue(sx, x.v) || !residue(sz, z.v))
            throw std::runtime_error("noncanonical XDNA endpoint");
        mpz_gcd(divisor.v, z.v, n);
        if (mpz_cmp(divisor.v, n) == 0) {
            result.set_curve(i, CurveKind::CompletedWithoutPoint, nullptr, sigma);
        } else if (mpz_cmp_ui(divisor.v, 1) > 0) {
            result.set_curve(i, CurveKind::Factor, divisor.v, sigma);
            result.legacy_code = ECM_FACTOR_FOUND_STEP1;
        } else {
            if (!mpz_invert(z.v, z.v, n))
                throw std::runtime_error("unit XDNA denominator could not be inverted");
            mpz_mul(x.v, x.v, z.v);
            mpz_mod(x.v, x.v, n);
            result.set_curve(i, CurveKind::Stage2Point, x.v, sigma);
        }
    }
    std::string extra;
    if (file >> extra || !file.eof() || file.bad())
        throw std::runtime_error("unexpected trailing data in XDNA endpoint response");
}
}
#endif

ComputationResult run_param3(const Stage1Request& request, ExecutionOptions& options,
                             ecm_stage1_checkpoint::Context& checkpoint) {
    ComputationResult result;
#ifdef _WIN32
    auto phase = FailureSource::Preparation;
    try {
        const auto n = request.modulus;
        if (!request.curves || mpz_cmp_ui(n, 3) < 0 || mpz_even_p(n) || mpz_sizeinbase(n, 2) > max_bits)
            throw std::runtime_error("XDNA PARAM3 needs a positive batch and an odd modulus of at most 2048 bits");
        const auto* runtime = _wgetenv(L"ECM_XDNA_PYTHON");
        if (!runtime || !fs::path(runtime).is_absolute() || !fs::is_regular_file(runtime))
            throw std::runtime_error("set ECM_XDNA_PYTHON to the absolute path of the activated IRON Python executable");
        const fs::path executable(runtime);
        const auto worker = worker_path();
        if (!fs::is_regular_file(worker))
            throw std::runtime_error("missing XDNA Stage1 worker resource: " + worker.u8string());

        uint64_t previous = 0;
        checkpoint.saved_sigma(0, previous);
        const auto first = select_batch_sigma(previous, options.identity.sigma_fixed,
                                              options.identity.fixed_sigma64, request.curves, 3);
        for (uint32_t i = 0; i < request.curves; ++i) {
            if (checkpoint.sigma(i, first + i) != first + i)
                throw std::runtime_error("XDNA checkpoint contains a nonconsecutive PARAM3 sigma range");
        }
        ecm_edwards::Integer scalar;
        const unsigned torsion = options.execution.selection.scalar_construction ==
                                 ScalarConstruction::PrimePowerLcmTimes12 ? 12 : 1;
        if (!prepare_cached_scalar(scalar.v, request.b1, torsion, options.persistence.exponent_cache_dir))
            throw std::runtime_error("cannot construct the XDNA Stage1 scalar");
        if (ecm_stage1_stop_requested()) { result.stop(); return result; }

        Exchange exchange;
        write_scalar(exchange.scalar, scalar.v);
        const auto modulus_hex = ecm_edwards::hex(n);
        std::wstring command = quote(executable.native()) + L" -B -u " + quote(worker.native()) + L" " +
            std::wstring(modulus_hex.begin(), modulus_hex.end()) + L" " + std::to_wstring(first) + L" " +
            std::to_wstring(request.curves) + L" " + quote(exchange.scalar.native()) + L" " +
            quote(exchange.endpoints.native());
        phase = FailureSource::Execution;
        const int exit = ecm_platform::run_sibling_worker(executable, std::move(command), true,
                                                         ecm_stage1_stop_requested);
        if (exit == 130 || ecm_stage1_stop_requested()) { result.stop(); return result; }
        if (exit != 0)
            throw std::runtime_error("XDNA endpoint worker exited with code " + std::to_string(exit));
        result.legacy_code = ECM_NO_FACTOR_FOUND;
        read_endpoints(exchange.endpoints, request, first, result);
        result.completion = ComputationResult::Completion::Completed;
        result.validate(n);
    } catch (const std::exception& error) {
        std::cerr << "XDNA Stage1: " << error.what() << '\n';
        result.fail(phase);
    }
#else
    (void)request;
    (void)options;
    (void)checkpoint;
    std::cerr << "XDNA Stage1 currently requires Windows and an activated AMD IRON runtime\n";
    result.fail(FailureSource::Preparation);
#endif
    return result;
}
}
