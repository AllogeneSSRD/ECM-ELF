#include "ecm/io/save.h"

#include "ecm/platform/program_version.h"
#include "ecm/platform/logging.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include "io/files.h"
#include "io/expression.h"
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <utility>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#define access _access
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

constexpr unsigned long CHKSUMMOD = 4294967291UL;

std::string mpz_to_dec_string(const mpz_t v) {
    char* s = mpz_get_str(nullptr, 10, v);
    std::string out = s ? s : "";
    free(s);
    return out;
}

std::string build_who_field() {
    const char* uname = std::getenv("LOGNAME");
    if (!uname || !*uname) {
        uname = std::getenv("USERNAME");
    }
    std::string user = (uname && *uname) ? uname : "";

    std::string host;
#ifdef _WIN32
    char hbuf[MAX_COMPUTERNAME_LENGTH + 2] = {0};
    DWORD sz = MAX_COMPUTERNAME_LENGTH + 1;
    if (GetComputerNameA(hbuf, &sz) && sz > 0) {
        host.assign(hbuf, hbuf + sz);
    }
#else
    char hbuf[64] = {0};
    if (gethostname(hbuf, sizeof(hbuf) - 1) == 0) {
        host = hbuf;
    }
#endif

    if (user.empty() && host.empty()) {
        return "";
    }
    return user + "@" + host;
}

} // namespace

bool opencl_ecm_check_save_file_writable(const std::string& savefilename, bool saveappend) {
    if (savefilename.empty()) {
        return false;
    }
    if (!saveappend && access(savefilename.c_str(), 0) == 0) {
        ecm_ts_fprintf(stderr, "Save file %s already exists, will not overwrite\n",
                       savefilename.c_str());
        return false;
    }
    if (!ecm_io::ensure_parent_dir(savefilename.c_str())) {
        ecm_ts_fprintf(stderr, "Could not create parent directory for %s\n", savefilename.c_str());
        return false;
    }
    FILE* savefile = fopen(savefilename.c_str(), "a");
    if (savefile == nullptr) {
        ecm_ts_fprintf(stderr, "Could not open file %s for writing\n", savefilename.c_str());
        return false;
    }
    fclose(savefile);
    if (!saveappend) {
        struct stat st{};
        if (stat(savefilename.c_str(), &st) != 0 || st.st_size != 0) {
            ecm_ts_fprintf(stderr, "Save file %s initialization failed\n", savefilename.c_str());
            return false;
        }
        if (remove(savefilename.c_str()) != 0) {
            ecm_ts_fprintf(stderr, "Save file %s could not be cleaned up\n", savefilename.c_str());
            return false;
        }
    }
    return true;
}

std::string ecm_save_modulus_expression(const std::string& original_expr, const mpz_t N) {
    // X and CHECKSUM were computed modulo N. The published expression must
    // describe that same modulus even when this batch found a factor.
    return original_expr.empty() ? mpz_to_dec_string(N) : original_expr;
}

std::string ecm_encode_mont_save(mpz_srcptr n, double b1, int param,
                                 const std::vector<EcmSavePoint>& points,
                                 const std::string& expression) {
    std::ostringstream out;
    ecm_edwards::Integer sigma, checksum;
    const auto now = std::time(nullptr);
    char timebuf[128] = {0};
    if (const auto* local = std::localtime(&now))
        std::strftime(timebuf, sizeof(timebuf), "%a %b %d %H:%M:%S %Y", local);
    const auto who = build_who_field();
    for (const auto& point : points) {
        // unsigned long is only 32 bits on Windows; retain the full sigma.
        mpz_set_ui(sigma.v, static_cast<unsigned long>(point.sigma >> 32));
        mpz_mul_2exp(sigma.v, sigma.v, 32);
        mpz_add_ui(sigma.v, sigma.v, static_cast<unsigned long>(point.sigma & 0xffffffffull));
        mpz_set_d(checksum.v, b1);
        mpz_mul_ui(checksum.v, checksum.v, mpz_fdiv_ui(sigma.v, CHKSUMMOD));
        mpz_mul_ui(checksum.v, checksum.v, mpz_fdiv_ui(n, CHKSUMMOD));
        mpz_mul_ui(checksum.v, checksum.v, mpz_fdiv_ui(point.value, CHKSUMMOD));
        mpz_mul_ui(checksum.v, checksum.v, static_cast<unsigned long>(param + 1) % CHKSUMMOD);
        out << "METHOD=ECM";
        if (param)
            out << "; PARAM=" << param;
        out << "; SIGMA=" << mpz_to_dec_string(sigma.v) << "; B1=" << std::llround(b1)
            << "; N=" << expression << "; X=0x" << ecm_edwards::hex(point.value)
            << "; CHECKSUM=" << mpz_fdiv_ui(checksum.v, CHKSUMMOD)
            << "; PROGRAM=" << ecm_program::name << "; X0=0x0; Y0=0x0;"
            << (who.empty() ? "" : " WHO=" + who + ";") << " TIME=" << timebuf << ";\n";
    }
    return out.str();
}

bool opencl_ecm_append_save_lines(const std::string& path, const mpz_t n, double b1, uint32_t first,
                                  uint32_t count, mpz_t* values, const std::string& expression,
                                  int param) {
    std::vector<EcmSavePoint> points;
    points.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
        points.push_back({uint64_t(first) + i, values[i]});
    if (!ecm_save::publish(path, ecm_encode_mont_save(n, b1, param, points, expression), true))
        return false;
    ecm_ts_fprintf(stdout, "Saved %u curve line(s) to %s\n", count, path.c_str());
    return true;
}

bool ecm_append_save_lines_mont(const std::string& path, const mpz_t n, double b1,
                                const uint64_t* sigmas, uint32_t count, const mpz_t* values,
                                const int* hit, const std::string& expression) {
    std::vector<EcmSavePoint> points;
    points.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
        points.push_back({sigmas[i], values[i]});
    (void)hit;
    if (!ecm_save::publish(path, ecm_encode_mont_save(n, b1, 0, points, expression), true))
        return false;
    ecm_ts_fprintf(stdout, "Saved %u Montgomery curve line(s) to %s\n", count, path.c_str());
    return true;
}

// Edwards final text codec.
namespace ecm_edwards {
uint64_t save_checksum(const std::string& n, const std::string& x, uint64_t sigma, uint64_t b1,
                       bool factor, bool identity) {
    return ecm_io::fingerprint("ECM-EDWARDS-AM|1|48LCM|" + n + "|" + x + "|" +
                               std::to_string(sigma) + "|" + std::to_string(b1) + "|" +
                               (identity ? "IDENTITY" : factor ? "FACTOR" : "POINT"));
}

static uint64_t endpoint_checksum(uint64_t base, const SavedEndpoint& endpoint) {
    return ecm_io::fingerprint(std::to_string(base) + "|" + endpoint.x + "|" + endpoint.z);
}

SavedEndpoint save_endpoint(mpz_srcptr n, mpz_srcptr x, mpz_srcptr z) {
    Integer reduced_x, reduced_z;
    mpz_mod(reduced_x.v, x, n);
    mpz_mod(reduced_z.v, z, n);
    if (!mpz_sgn(reduced_x.v) && !mpz_sgn(reduced_z.v)) return {};
    return {hex(reduced_x.v), hex(reduced_z.v)};
}

std::string save_line(mpz_srcptr n, mpz_srcptr x, uint64_t sigma, uint64_t b1, bool factor,
                      const SavedEndpoint& endpoint, bool identity) {
    const auto nh = hex(n), xh = hex(x);
    const auto checksum = save_checksum(nh, xh, sigma, b1, factor, identity);
    auto line = "METHOD=ECM-EDWARDS-AM; VERSION=1; SCALAR=48LCM; SIGMA=" + std::to_string(sigma) +
           "; B1=" + std::to_string(b1) + "; N=0x" + nh + "; X=0x" + xh +
           "; STATUS=" + (identity ? "IDENTITY" : factor ? "FACTOR" : "POINT") +
           "; CHECKSUM=" + std::to_string(checksum) + ";";
    if (!endpoint.x.empty())
        line += " QX=0x" + endpoint.x + "; QZ=0x" + endpoint.z +
                "; QCHECKSUM=" + std::to_string(endpoint_checksum(checksum, endpoint)) + ";";
    return line + "\n";
}

static std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t");
    return a == s.npos ? "" : s.substr(a, b - a + 1);
}

static uint64_t decimal(const std::string& s) {
    uint64_t n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (s.empty() || r.ec != std::errc() || r.ptr != s.data() + s.size())
        throw std::runtime_error("expected unsigned decimal integer: " + s);
    return n;
}

SavedCurve parse_saved_curve(std::string text) {
    if (text.compare(0, 3, "\xef\xbb\xbf") == 0)
        text.erase(0, 3);
    if (text.find('\0') != text.npos)
        throw std::runtime_error("binary saves are unsupported");
    std::map<std::string, std::string> fields;
    size_t start = 0;
    while (start < text.size()) {
        const auto end = text.find(';', start);
        auto token = trim(text.substr(start, end == text.npos ? end : end - start));
        start = end == text.npos ? text.size() : end + 1;
        if (token.empty())
            continue;
        auto eq = token.find('=');
        if (eq == token.npos)
            throw std::runtime_error("missing '=' in save field");
        auto key = trim(token.substr(0, eq));
        if (!fields.emplace(key, trim(token.substr(eq + 1))).second)
            throw std::runtime_error("duplicate save field: " + key);
    }
    for (const auto* key :
         {"METHOD", "VERSION", "SCALAR", "SIGMA", "B1", "N", "X", "STATUS", "CHECKSUM"})
        if (!fields.count(key) || fields[key].empty())
            throw std::runtime_error(std::string("missing save field: ") + key);
    if (fields["METHOD"] != "ECM-EDWARDS-AM" || fields["VERSION"] != "1" ||
        fields["SCALAR"] != "48LCM" || fields.count("PARAM"))
        throw std::runtime_error("expected Edwards AM VERSION=1 SCALAR=48LCM, without PARAM");
    SavedCurve r;
    r.sigma = decimal(fields["SIGMA"]);
    r.b1 = decimal(fields["B1"]);
    if (!r.sigma || r.b1 < 2 || r.b1 > (1ull << 53))
        throw std::runtime_error(
            "invalid SIGMA or B1 (B1 must be exactly representable by libecm)");
    r.identity = fields["STATUS"] == "IDENTITY";
    if (fields["STATUS"] != "POINT" && fields["STATUS"] != "FACTOR" && !r.identity)
        throw std::runtime_error("invalid save STATUS");
    r.factor = fields["STATUS"] == "FACTOR";
    Integer n, x, z;
    if (mpz_set_str(n.v, fields["N"].c_str(), 0) || mpz_cmp_ui(n.v, 3) <= 0 || !mpz_odd_p(n.v))
        throw std::runtime_error("invalid odd N > 3");
    if (mpz_set_str(x.v, fields["X"].c_str(), 0) || mpz_sgn(x.v) < 0 || mpz_cmp(x.v, n.v) >= 0)
        throw std::runtime_error("X outside [0,N)");
    if (fields.count("Z") && (mpz_set_str(z.v, fields["Z"].c_str(), 0) || mpz_cmp_ui(z.v, 1)))
        throw std::runtime_error("save must be normalized (Z=1)");
    r.n = hex(n.v);
    r.x = hex(x.v);
    const auto checksum = save_checksum(r.n, r.x, r.sigma, r.b1, r.factor, r.identity);
    if (decimal(fields["CHECKSUM"]) != checksum)
        throw std::runtime_error("save CHECKSUM mismatch");
    if (r.factor && (mpz_cmp_ui(x.v, 1) <= 0 || !mpz_divisible_p(n.v, x.v)))
        throw std::runtime_error("invalid saved factor");
    if (r.identity && mpz_sgn(x.v))
        throw std::runtime_error("invalid saved identity");
    if (fields.count("QX") || fields.count("QZ") || fields.count("QCHECKSUM")) {
        Integer cofactor, qx, qz;
        if (!r.factor) throw std::runtime_error("cofactor endpoint requires STATUS=FACTOR");
        mpz_divexact(cofactor.v, n.v, x.v);
        if (mpz_set_str(qx.v, fields.at("QX").c_str(), 0) ||
            mpz_set_str(qz.v, fields.at("QZ").c_str(), 0) ||
            mpz_sgn(qx.v) < 0 || mpz_sgn(qz.v) < 0 ||
            mpz_cmp(qx.v, cofactor.v) >= 0 || mpz_cmp(qz.v, cofactor.v) >= 0)
            throw std::runtime_error("invalid cofactor endpoint coordinates");
        r.endpoint = save_endpoint(cofactor.v, qx.v, qz.v);
        if (r.endpoint.x.empty() ||
            endpoint_checksum(checksum, r.endpoint) != decimal(fields.at("QCHECKSUM")))
            throw std::runtime_error("cofactor endpoint checksum mismatch");
    }
    return r;
}

bool project_saved_curve(mpz_ptr x, const SavedCurve& curve, mpz_srcptr modulus) {
    if (curve.identity) return false;
    if (curve.factor) {
        if (curve.endpoint.x.empty()) return false;
        Integer z, inverse;
        mpz_set_str(z.v, curve.endpoint.z.c_str(), 16);
        if (!mpz_invert(inverse.v, z.v, modulus)) return false;
        mpz_set_str(x, curve.endpoint.x.c_str(), 16);
        mpz_mul(x, x, inverse.v);
    } else mpz_set_str(x, curve.x.c_str(), 16);
    mpz_mod(x, x, modulus);
    return mpz_sgn(x) != 0;
}

CofactorBatch cofactor_batch(const std::vector<std::string>& records) {
    CofactorBatch batch;
    if (records.empty()) return batch;
    std::vector<SavedCurve> curves;
    curves.reserve(records.size());
    for (const auto& line : records) curves.push_back(parse_saved_curve(line));
    Integer n, remaining, f, common, x;
    mpz_set_str(n.v, curves.front().n.c_str(), 16);
    mpz_set(remaining.v, n.v);
    for (const auto& curve : curves) {
        if (curve.n != curves.front().n || curve.b1 != curves.front().b1)
            throw std::runtime_error("cofactor batch requires a single N and B1");
        if (!curve.factor) continue;
        mpz_set_str(f.v, curve.x.c_str(), 16);
        mpz_gcd(common.v, remaining.v, f.v);
        if (mpz_cmp_ui(common.v, 1) <= 0) continue;
        const auto length = mpz_sizeinbase(common.v, 10) + 2;
        std::string decimal(length, '\0');
        mpz_get_str(decimal.data(), 10, common.v);
        decimal.resize(std::strlen(decimal.c_str()));
        batch.factors.push_back(std::move(decimal));
        mpz_divexact(remaining.v, remaining.v, common.v);
    }
    if (batch.factors.empty() || mpz_cmp_ui(remaining.v, 3) <= 0) return batch;
    if (std::any_of(curves.begin(), curves.end(), [&](const auto& curve) {
            return project_saved_curve(x.v, curve, remaining.v);
        })) batch.modulus_bits = mpz_sizeinbase(remaining.v, 2);
    return batch;
}

std::vector<SavedCurve> read_saved_curves(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open save: " + path);
    std::vector<SavedCurve> result;
    const auto end = ecm_save::committed_end(in, std::filesystem::u8path(path));
    std::string line;
    uint64_t number = 0;
    while (uint64_t(in.tellg()) < end && std::getline(in, line)) {
        ++number;
        const auto t = trim(line);
        if (t.empty() || t[0] == '#' || t[0] == ';')
            continue;
        try {
            auto r = parse_saved_curve(line);
            r.line = number;
            result.push_back(std::move(r));
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ":" + std::to_string(number) + ": " + e.what());
        }
    }
    if (in.bad())
        throw std::runtime_error("save read failed");
    if (result.empty())
        throw std::runtime_error("save contains no curves");
    return result;
}
} // namespace ecm_edwards

// Save publication and contiguous record range validation.
namespace ecm_save {
static std::filesystem::path append_journal(std::filesystem::path path) {
    path += ".append.pending";
    return path;
}

struct AppendHeader {
    uint64_t start, prefix_hash, tail_hash;
};

static AppendHeader append_header(std::istream& input) {
    std::string line, version, extra;
    std::getline(input, line);
    std::istringstream header(line);
    AppendHeader value{};
    if (!(header >> version >> value.start >> value.prefix_hash >> value.tail_hash) ||
        version != "SAVE-APPEND-1" || (header >> extra))
        throw std::runtime_error("invalid Stage1 save append journal");
    return value;
}

static std::optional<AppendHeader> pending_append(const std::filesystem::path& journal) {
    for (unsigned attempt = 0; attempt < 3; ++attempt) {
        if (!std::filesystem::exists(journal)) return std::nullopt;
        std::ifstream input(journal, std::ios::binary);
        if (input) return append_header(input);
    }
    throw std::runtime_error("cannot read Stage1 save append journal: " + journal.u8string());
}

uint64_t committed_end(std::istream& input, const std::filesystem::path& path) {
    auto size = [&] {
        input.seekg(0, std::ios::end);
        const auto end = input.tellg();
        if (end < 0) throw std::runtime_error("cannot determine save size: " + path.u8string());
        return uint64_t(end);
    };
    const auto journal = append_journal(path);
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        const auto before = size();
        const auto pending = pending_append(journal);
        const auto after = size();
        if (pending || before == after) {
            input.seekg(0);
            return pending ? (std::min)(pending->start, after) : after;
        }
    }
    throw std::runtime_error("save grew while opening committed snapshot: " + path.u8string());
}

std::string read_snapshot(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read save: " + path.u8string());
    const auto size = committed_end(input, path);
    if (size > uint64_t((std::numeric_limits<std::streamsize>::max)()) || size > std::string{}.max_size())
        throw std::runtime_error("save is too large: " + path.u8string());
    std::string bytes(size_t(size), '\0');
    if (!input.read(bytes.data(), std::streamsize(size)))
        throw std::runtime_error("incomplete save read: " + path.u8string());
    return bytes;
}

static void finish_append(const std::filesystem::path& file, const std::filesystem::path& journal,
                          std::string_view remaining) {
    ecm_io::append_durable(file, remaining);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (;;) {
        std::error_code error;
        std::filesystem::remove(journal, error);
        if (!error) break;
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("cannot clear Stage1 save append journal: " + journal.u8string() +
                                     ": " + error.message());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ecm_io::sync_publication_directory(file);
}

static void recover_append(const std::filesystem::path& file, const std::filesystem::path& journal,
                           std::string& bytes) {
    std::ifstream input(journal, std::ios::binary);
    if (!input) throw std::runtime_error("cannot recover Stage1 save append: " + journal.u8string());
    const auto header = append_header(input);
    const std::string tail{std::istreambuf_iterator<char>(input), {}};
    input.close();
    if (header.start > bytes.size() || tail.empty() || tail.back() != '\n' ||
        header.prefix_hash != ecm_io::fingerprint(bytes.substr(0, size_t(header.start))) ||
        header.tail_hash != ecm_io::fingerprint(tail))
        throw std::runtime_error("Stage1 save append journal does not match the save: " + file.u8string());
    const auto written = bytes.size() - size_t(header.start);
    if (written > tail.size() || bytes.compare(size_t(header.start), written, tail, 0, written) != 0)
        throw std::runtime_error("Stage1 save append tail conflicts with its journal: " + file.u8string());
    const auto remaining = std::string_view(tail).substr(written);
    finish_append(file, journal, remaining);
    bytes.append(remaining);
}

static std::string key(std::string line) {
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    return line.substr(0, line.find("; PROGRAM="));
}

template <class Visitor> static uint64_t visit_records(const std::string& bytes, Visitor visitor) {
    const std::string_view text(bytes);
    size_t at = 0;
    uint64_t count = 0;
    while (at < text.size()) {
        const auto newline = text.find('\n', at);
        auto line = text.substr(at, newline == text.npos ? text.size() - at : newline - at);
        at = newline == text.npos ? text.size() : newline + 1;
        if (!line.empty() && line.back() == '\r')
            line.remove_suffix(1);
        const auto first = line.find_first_not_of(" \t\r");
        if (first == line.npos || line[first] == '#' || line[first] == ';')
            continue;
        line.remove_prefix(first);
        if (line.substr(0, 7) != "METHOD=")
            throw std::runtime_error("invalid save record; expected METHOD= at record " +
                                     std::to_string(count));
        visitor(count++, line.substr(0, line.find("; PROGRAM=")));
    }
    return count;
}

static std::vector<std::string> records(const std::string& bytes) {
    std::vector<std::string> out;
    visit_records(bytes, [&](uint64_t, std::string_view record) { out.emplace_back(record); });
    return out;
}

uint64_t record_count(const std::string& path) {
    std::error_code error;
    const bool exists = std::filesystem::exists(std::filesystem::u8path(path), error);
    if (error)
        throw std::runtime_error("cannot inspect save: " + path);
    return exists ? visit_records(read_snapshot(std::filesystem::u8path(path)),
                                  [](uint64_t, std::string_view) {})
                  : 0;
}

std::string verified_snapshot(const Range& range, uint64_t* count) {
    if (!range.valid)
        throw std::runtime_error("Stage1 save range was not established by publication");
    auto bytes = read_snapshot(std::filesystem::u8path(range.path));
    const auto total = visit_records(bytes, [&](uint64_t index, std::string_view record) {
        if (index >= range.skip && index - range.skip < range.records.size() &&
            record != std::string_view(range.records[size_t(index - range.skip)]))
            throw std::runtime_error("published Stage1 save range changed: " + range.path);
    });
    if (range.skip > total || range.records.size() > total - range.skip)
        throw std::runtime_error("published Stage1 save range changed: " + range.path);
    if (count)
        *count = total;
    return bytes;
}

RangeSnapshot read_range_snapshot(const std::string& path, uint64_t skip, uint32_t count) {
    const auto file = std::filesystem::absolute(std::filesystem::u8path(path)).lexically_normal();
    RangeSnapshot snapshot;
    auto& range = snapshot.range;
    range.path = file.u8string();
    range.skip = skip;
    snapshot.bytes = read_snapshot(file);
    const auto total = visit_records(snapshot.bytes, [&](uint64_t index, std::string_view record) {
        if (index >= skip && index - skip < count)
            range.records.emplace_back(record);
    });
    if (!count || skip > total || count > total - skip)
        throw std::runtime_error("save does not contain the requested curve range: " + path);
    range.valid = true;
    return snapshot;
}

Range inspect_range(const std::string& path, uint64_t skip, uint32_t count) {
    return read_range_snapshot(path, skip, count).range;
}

Range publish_batch(const std::string& path, const std::string& lines, bool append) {
    const auto file = std::filesystem::u8path(path);
    if (!file.parent_path().empty())
        std::filesystem::create_directories(file.parent_path());
    ecm_io::FileLock lock(path);
    std::string bytes;
    const auto journal = append_journal(file);
    const bool pending = std::filesystem::exists(journal);
    if ((append || pending) && std::filesystem::exists(file))
        bytes = ecm_io::read_file(file);
    if (pending) recover_append(file, journal, bytes);
    if (!append) bytes.clear();
    auto old = records(bytes);
    std::map<std::string, uint64_t> positions;
    for (uint64_t i = 0; i < old.size(); ++i)
        positions.emplace(old[i], i);
    std::istringstream input(lines);
    std::string line;
    std::vector<std::pair<uint64_t, std::string>> batch;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        const auto at = line.find("SIGMA=");
        size_t used = 0;
        if (line.compare(0, 7, "METHOD=") != 0 || at == line.npos)
            throw std::runtime_error("invalid incoming save record");
        const auto sigma = std::stoull(line.substr(at + 6), &used);
        if (!used || at + 6 + used >= line.size() || line[at + 6 + used] != ';')
            throw std::runtime_error("invalid save sigma");
        batch.emplace_back(sigma, std::move(line));
    }
    std::stable_sort(batch.begin(), batch.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    Range published;
    published.path = std::filesystem::absolute(file).lexically_normal().u8string();
    published.skip = old.size();
    uint64_t next_position = old.size();
    std::set<std::string> incoming;
    std::string addition;
    for (const auto& record : batch) {
        const auto identity = key(record.second);
        if (!incoming.insert(identity).second)
            continue;
        auto inserted = positions.emplace(identity, next_position);
        if (inserted.second) {
            ++next_position;
            if (addition.empty() && !bytes.empty() && bytes.back() != '\n')
                addition += '\n';
            addition += record.second + '\n';
        }
        const auto index = inserted.first->second;
        if (published.records.empty())
            published.skip = index;
        if (index != published.skip + published.records.size())
            throw std::runtime_error("batch save records are not contiguous after deduplication");
        published.records.push_back(identity);
    }
    published.valid = true; // An empty Edwards publication is a valid completed batch.
    if (!append) {
        ecm_io::write_atomic(file, addition);
    } else if (!addition.empty()) {
        const auto intent = "SAVE-APPEND-1 " + std::to_string(bytes.size()) + ' ' +
            std::to_string(ecm_io::fingerprint(bytes)) + ' ' +
            std::to_string(ecm_io::fingerprint(addition)) + '\n' + addition;
        ecm_io::write_atomic(journal, intent);
        finish_append(file, journal, addition);
    } else if (!std::filesystem::exists(file)) {
        ecm_io::append_durable(file, {});
    }
    return published;
}

bool publish(const std::string& path, const std::string& lines, bool append) {
    try {
        (void)publish_batch(path, lines, append);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void validate_batch(const Range& range, mpz_srcptr expected, uint64_t expected_bound,
                    int expected_param, const std::vector<uint64_t>& expected_sigmas,
                    bool allow_missing_points) {
    const bool ed = expected_param < 0;
    const int param = ed ? 0 : expected_param;
    std::set<uint64_t> sigmas(expected_sigmas.begin(), expected_sigmas.end());
    const bool check_sigmas = !expected_sigmas.empty();
    if (check_sigmas && (sigmas.size() != expected_sigmas.size() ||
                         (ed && allow_missing_points ? range.records.size() > sigmas.size()
                                                     : range.records.size() != sigmas.size())))
        throw std::runtime_error("saved batch curve count differs");
    for (const auto& record : range.records) {
        std::map<std::string, std::string> fields;
        std::istringstream in(record);
        std::string token;
        while (std::getline(in, token, ';')) {
            const auto equals = token.find('=');
            if (equals == token.npos)
                continue;
            const auto trim = [](std::string s) {
                const auto first = s.find_first_not_of(" \t\r"), last = s.find_last_not_of(" \t\r");
                return first == s.npos ? std::string{} : s.substr(first, last - first + 1);
            };
            if (!fields.emplace(trim(token.substr(0, equals)), trim(token.substr(equals + 1)))
                     .second)
                throw std::runtime_error("duplicate saved point field");
        }
        const auto integer = [&](const char* key) {
            const auto& value = fields.at(key);
            size_t used = 0;
            const auto n = std::stoull(value, &used);
            if (used != value.size() || value.empty() || value[0] == '-')
                throw std::runtime_error(std::string("invalid save ") + key);
            return uint64_t(n);
        };
        const auto sigma = integer("SIGMA"), b1 = integer("B1");
        if ((check_sigmas && !sigmas.erase(sigma)) || b1 != expected_bound)
            throw std::runtime_error("save SIGMA/B1 differs from completed batch");
        ecm_edwards::Integer n, x;
        std::string error;
        if (!ecm_parse_expression(fields.at("N"), n.v, &error) || mpz_cmp(n.v, expected) ||
            mpz_set_str(x.v, fields.at("X").c_str(), 0) || mpz_sgn(x.v) < 0 ||
            mpz_cmp(x.v, expected) >= 0)
            throw std::runtime_error("save N/X does not match completed batch");
        uint64_t checksum = 0;
        if (ed) {
            (void)ecm_edwards::parse_saved_curve(record);
            continue;
        } else {
            const auto actual_param = fields.count("PARAM") ? integer("PARAM") : 0;
            if (fields.at("METHOD") != "ECM" || actual_param != uint64_t(param))
                throw std::runtime_error("save curve/param differs from completed batch");
            constexpr uint64_t prime = 4294967291ull;
            checksum = (b1 % prime) * (sigma % prime) % prime;
            checksum = checksum * mpz_fdiv_ui(n.v, static_cast<unsigned long>(prime)) % prime;
            checksum = checksum * mpz_fdiv_ui(x.v, static_cast<unsigned long>(prime)) % prime;
            checksum = checksum * (uint64_t(param) + 1) % prime;
        }
        const auto actual_checksum = integer("CHECKSUM");
        if (actual_checksum != checksum)
            throw std::runtime_error("save=" + range.path + " sigma=" + std::to_string(sigma) +
                                     " key=CHECKSUM value='" + std::to_string(actual_checksum) +
                                     "'; expected " + std::to_string(checksum));
    }
}

void validate_p95_batch(const Range& range, mpz_srcptr modulus) {
    if (range.records.empty())
        throw std::runtime_error("empty P95 curve range");
    const auto field = [](const std::string& line, const std::string& name,
                          const std::string& fallback) {
        const auto at = line.find(name + "=");
        if (at == line.npos)
            return fallback;
        const auto start = at + name.size() + 1, end = line.find(';', start);
        return line.substr(start, end - start);
    };
    const auto& first = range.records.front();
    if (first.compare(0, 11, "METHOD=ECM;") != 0)
        throw std::runtime_error("Prime95 requires Montgomery METHOD=ECM records");
    const int param = std::stoi(field(first, "PARAM", "0"));
    if (param != 0 && param != 3)
        throw std::runtime_error("Prime95 handoff supports PARAM0/3 only");
    const auto bound = std::stoull(field(first, "B1", ""));
    validate_batch(range, modulus, bound, param);
    std::set<uint64_t> unique;
    for (const auto& record : range.records) {
        const auto sigma = std::stoull(field(record, "SIGMA", ""));
        if (!sigma || sigma > uint64_t(INT64_MAX))
            throw std::runtime_error("INPUT[handoff] key=sigma value='" + std::to_string(sigma) +
                                     "'; Prime95 save reader requires [1,9223372036854775807]; "
                                     "disable handoff for wider sigmas");
        if (!unique.insert(sigma).second)
            throw std::runtime_error("duplicate sigma in P95 curve range");
    }
}

namespace {
std::string lower_ascii(std::string text) {
    for (auto &c : text)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return text;
}
} // namespace

std::string curve_prefix(bool edwards, int param) {
    return edwards ? "e" : "m" + std::to_string(param);
}

std::string prefixed_name(const std::string &name, const std::string &prefix) {
    const auto file = std::filesystem::path(name);
    auto leaf = file.filename().string();
    if (leaf.rfind(prefix + "_", 0) == 0)
        return name;
    const auto lower = lower_ascii(leaf);
    for (const auto *old : {"ed_", "e_", "m0_", "m2_", "m3_"})
        if (lower.rfind(old, 0) == 0) {
            leaf.erase(0, std::strlen(old));
            break;
        }
    return (file.parent_path() / (prefix + "_" + leaf)).string();
}

std::string format_name(const std::string &pattern, const mpz_t N, double B1,
                        const Naming &naming) {
    /* {n} */
    std::string n_str;
    {
        mpz_t t;
        mpz_init(t);
        mpz_add_ui(t, N, 1);
        if (mpz_popcount(t) == 1)
            n_str = std::to_string((unsigned long)mpz_scan1(t, 0));
        else
            n_str = std::to_string((unsigned long)mpz_sizeinbase(N, 2));
        mpz_clear(t);
    }
    bool mersenne = false;
    if (naming.target_kbnc) {
        n_str = std::to_string(naming.target_n);
        mersenne = naming.mersenne;
    } else {
        ecm_edwards::Integer plus;
        mpz_add_ui(plus.v, N, 1);
        mersenne = mpz_popcount(plus.v) == 1;
    }
    const auto curve = naming.curve;
    const auto target = mersenne ? "m" + n_str : "bit" + std::to_string(mpz_sizeinbase(N, 2));
    /* {b1}: mantissa + 'e' + number of trailing zeros when there are >= 3 of them */
    std::string b1_str;
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "%.0f", B1);
        std::string digits(buf);
        size_t zeros = 0;
        while (zeros < digits.size() && digits[digits.size() - 1 - zeros] == '0')
            zeros++;
        if (zeros >= 3 && zeros < digits.size())
            b1_str = digits.substr(0, digits.size() - zeros) + "e" + std::to_string(zeros);
        else
            b1_str = digits;
    }
    std::string out = pattern;
    for (size_t p = out.find("{n}"); p != std::string::npos; p = out.find("{n}", p))
        out.replace(p, 3, n_str);
    for (size_t p = out.find("{b1}"); p != std::string::npos; p = out.find("{b1}", p))
        out.replace(p, 4, b1_str);
    for (const auto &entry :
         {std::pair<std::string, std::string>{"{curve}", curve}, {"{target}", target}})
        for (size_t p = out.find(entry.first); p != std::string::npos; p = out.find(entry.first, p))
            out.replace(p, entry.first.size(), entry.second);
    if (out.find('{') != std::string::npos || out.find('}') != std::string::npos)
        throw std::runtime_error("unknown save_name_pattern token");
    // Old custom patterns still receive the mandatory curve/param prefix.
    out = prefixed_name(out, curve);
    return out;
}

void copy_history(const std::string &legacy_source, const std::string &destination, int param) {
    if (legacy_source.empty())
        return;
    const auto source = ecm_io::resolve_data_path(legacy_source.c_str());
    const auto target = ecm_io::resolve_data_path(destination.c_str());
    if (!ecm_io::ensure_parent_dir(target.c_str()))
        throw std::runtime_error("cannot create prefixed save directory");
    if ((std::filesystem::exists(target) && std::filesystem::file_size(target)) ||
        !std::filesystem::exists(source) || !std::filesystem::file_size(source))
        return;
    // Validate and publish the same owned snapshot even if a retained source
    // changes while this task is preparing its new, prefixed destination.
    const auto bytes = read_snapshot(std::filesystem::u8path(source));
    std::istringstream input(bytes);
    std::string line;
    uint64_t records = 0;
    const bool ed = param == -1;
    const auto trim = [](std::string s) {
        const auto a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t");
        return a == s.npos ? std::string{} : s.substr(a, b - a + 1);
    };
    while (std::getline(input, line)) {
        auto text = trim(line);
        if (text.compare(0, 3, "\xef\xbb\xbf") == 0)
            text.erase(0, 3);
        if (text.empty() || text[0] == '#' || text[0] == ';')
            continue;
        std::string method, kind = "0";
        size_t at = 0;
        while (at < text.size()) {
            const auto end = text.find(';', at);
            const auto field = trim(text.substr(at, end == text.npos ? end : end - at));
            at = end == text.npos ? text.size() : end + 1;
            const auto eq = field.find('=');
            if (eq == field.npos)
                continue;
            const auto key = trim(field.substr(0, eq)), value = trim(field.substr(eq + 1));
            if (key == "METHOD")
                method = value;
            else if (key == "PARAM")
                kind = value;
        }
        if ((ed && method != "ECM-EDWARDS-AM") ||
            (!ed && (method != "ECM" || kind != std::to_string(param))))
            throw std::runtime_error("legacy save belongs to another curve/parametrization; choose "
                                     "a separate curve-prefixed save name");
        ++records;
    }
    if (input.bad())
        throw std::runtime_error("cannot read complete legacy save history");
    if (!records)
        return;
    ecm_io::FileLock publication(target);
    if (std::filesystem::exists(target) && std::filesystem::file_size(target))
        return;
    ecm_io::write_atomic(std::filesystem::u8path(target), bytes);
    ecm_ts_fprintf(
        stdout,
        "Stage1 save history copied: source=%s target=%s records=%llu original_retained=1\n",
        source.c_str(), target.c_str(), static_cast<unsigned long long>(records));
}

} // namespace ecm_save
