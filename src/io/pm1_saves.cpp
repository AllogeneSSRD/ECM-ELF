#include "pm1_saves.h"
#include "files.h"
#include "stage1_binary.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/prpll_length.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>

namespace ecm_pm1 {
namespace fs = std::filesystem;
namespace binary = ecm_stage1_binary;
namespace {
constexpr uint32_t kPrime95Magic = 0x317a394bu;
constexpr uint64_t kIeee754One = 0x3ff0000000000000ULL;
constexpr size_t kMaxMoreInfoJson = 500;
constexpr uint64_t kMaxPrime95FileSize = 2ull * 1024ull * 1024ull * 1024ull; // 2 GiB safety cap (allows large pairmaps)

void check_p(unsigned p) {
    if (p < ecm_stage1::stage1_ntt_min_exponent || p > ecm_stage1::prpll_max_exponent)
        throw std::invalid_argument("unsupported P-1 save exponent");
}

bool valid_limb_range(unsigned p, const std::vector<uint32_t>& words) {
    if (words.size() != (p + 31) / 32) return false;
    const uint32_t top = UINT32_MAX >> ((32 - p % 32) % 32);
    if (words.back() > top) return false;
    return std::any_of(words.begin(), words.end(), [](uint32_t w) { return w != 0; });
}

bool canonical(unsigned p, const std::vector<uint32_t>& words) {
    if (!valid_limb_range(p, words)) return false;
    const uint32_t top = UINT32_MAX >> ((32 - p % 32) % 32);
    // Exclude M_p itself as well as numbers with nonzero high padding.
    return words.back() != top ||
           std::any_of(words.begin(), words.end() - 1, [](uint32_t w) { return w != UINT32_MAX; });
}

size_t trimmed_words(const std::vector<uint32_t>& words) {
    size_t used = words.size();
    while (used > 0 && words[used - 1] == 0) --used;
    return used;
}

uint64_t double_to_bits(double v) {
    uint64_t bits = 0;
    static_assert(sizeof(double) == sizeof(uint64_t));
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

double bits_to_double(uint64_t bits) {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// OWL uses the zlib/IEEE CRC-32 of the little-endian word bytes.
uint32_t owl_crc(std::string_view bytes) {
    static const auto table = [] {
        std::array<uint32_t, 256> entries{};
        for (unsigned i = 0; i < entries.size(); ++i) {
            uint32_t v = i;
            for (unsigned j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0);
            entries[i] = v;
        }
        return entries;
    }();
    uint32_t crc = UINT32_MAX;
    for (uint8_t byte : bytes) crc = table[(crc ^ byte) & 255] ^ (crc >> 8);
    return ~crc;
}

std::string padded(uint64_t n, size_t width) {
    const auto s = std::to_string(n);
    return std::string(width > s.size() ? width - s.size() : 0, '0') + s;
}

template<typename T>
bool integer(std::string_view field, T& number) {
    if (field.empty()) return false;
    const char* end = field.data() + field.size();
    const auto r = std::from_chars(field.data(), end, number);
    return r.ec == std::errc{} && r.ptr == end;
}

bool consume(std::string_view& text, std::string_view prefix) {
    if (text.substr(0, prefix.size()) != prefix) return false;
    text.remove_prefix(prefix.size());
    return true;
}

template<typename T>
bool number_field(std::string_view& text, std::string_view label, T& number) {
    if (!consume(text, label)) return false;
    const size_t space = text.find(' ');
    if (space == text.npos || !integer(text.substr(0, space), number)) return false;
    text.remove_prefix(space + 1);
    return true;
}

std::optional<OwlSave> read_owl(const fs::path& path, unsigned p, uint64_t b1,
                                uint64_t bits, uint64_t file_k) {
    const size_t nwords = (p + 31) / 32;
    const size_t body_size = 4 + 4 * nwords;
    // Bound the read before allocating, even for a malformed header with no newline.
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return {};
    const auto end = input.tellg();
    if (end <= std::streamoff(body_size) || end > std::streamoff(body_size + 1024)) return {};
    std::string bytes(static_cast<size_t>(end), '\0');
    input.seekg(0);
    if (!input.read(bytes.data(), std::streamsize(bytes.size()))) return {};

    const size_t header_size = bytes.size() - body_size;
    if (bytes[header_size - 1] != '\n') return {};
    std::string_view header(bytes.data(), header_size - 1);
    if (!header.empty() && header.back() == '\r') header.remove_suffix(1);
    const bool v2 = consume(header, "OWL P1 2 ");
    if (!v2 && !consume(header, "OWL P1 1 ")) return {};
    const std::string modulus = "N=1*2^" + std::to_string(p) + "-1 ";
    uint64_t saved_b1, saved_bits;
    OwlSave state;
    if (!consume(header, modulus) || !number_field(header, "B1=", saved_b1) || saved_b1 != b1 ||
        (v2 && !number_field(header, "B2=", state.b2)) || !number_field(header, "k=", state.k) ||
        state.k != file_k || state.k < 1 || !number_field(header, "bits=", saved_bits) ||
        state.k > saved_bits || (bits && saved_bits != bits) || !number_field(header, "err=", state.errors) ||
        !consume(header, "time="))
        return {};
    state.bits = saved_bits;
    std::istringstream seconds{std::string(header)};
    seconds.imbue(std::locale::classic());
    if (!(seconds >> state.seconds) || !seconds.eof() || !std::isfinite(state.seconds) || state.seconds < 0)
        return {};

    binary::Reader body(std::string_view(bytes).substr(header_size));
    const uint32_t saved_crc = body.u32();
    if (saved_crc != owl_crc(body.data.substr(body.at))) return {};
    state.residue.reserve(nwords);
    for (size_t i = 0; i < nwords; ++i) state.residue.push_back(body.u32());
    if (!canonical(p, state.residue)) return {};
    return state;
}

std::vector<std::pair<uint64_t, fs::path>> owl_files(const fs::path& dir, unsigned p, uint64_t max_k) {
    const auto prefix = std::to_string(p) + "-";
    std::vector<std::pair<uint64_t, fs::path>> candidates;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto path = entry.path();
        if (path.extension() != ".p1" || !fs::is_regular_file(entry.symlink_status())) continue;
        const auto stem = path.stem().u8string();
        std::string_view id(stem);
        uint64_t k;
        if (consume(id, prefix) && integer(id, k) && k > 0 && k <= max_k)
            candidates.emplace_back(k, path);
    }
    std::sort(candidates.rbegin(), candidates.rend());
    return candidates;
}

struct Prime95SumWriter {
    std::string body;
    uint32_t sum = 0;

    void u32(uint32_t v) {
        binary::u32(body, v);
        sum += v;
    }
    void i32(int32_t v) {
        u32(static_cast<uint32_t>(v));
    }
    void u64(uint64_t v) {
        binary::u64(body, v);
        sum += static_cast<uint32_t>((v >> 32) + v);
    }
    void giant(const std::vector<uint32_t>& words) {
        const size_t used = trimmed_words(words);
        if (!used || used > UINT32_MAX)
            throw std::invalid_argument("invalid Prime95 giant value");
        const auto len = static_cast<uint32_t>(used);
        u32(len);
        // Prime95 write_giant adds len once in write_long and once explicitly.
        sum += len;
        for (size_t i = 0; i < used; ++i) u32(words[i]);
    }
};

std::string serialize_prime95_v8(unsigned p, const Prime95Save& save) {
    check_p(p);
    if (save.state != Prime95State::Midstage && save.state != Prime95State::Stage2 &&
        save.state != Prime95State::Gcd && save.state != Prime95State::Done)
        throw std::invalid_argument("unsupported Prime95 P-1 write state");
    if (save.b1 < 2 || save.b1 > ecm_stage1::max_b1)
        throw std::invalid_argument("invalid Prime95 P-1 B1");
    if (!save.more_info_json.empty() && save.more_info_json.size() > kMaxMoreInfoJson)
        throw std::invalid_argument("Prime95 MOREINFOJSONDATA exceeds 500 bytes");
    if (save.state == Prime95State::Stage2 && save.stage2_type != Prime95Stage2Type::Polymult)
        throw std::invalid_argument("ECM-ELF only writes polymult Prime95 Stage2 checkpoints");

    const uint64_t c_done = save.c_done ? save.c_done : save.b1;
    Prime95SumWriter w;
    w.u32(static_cast<uint32_t>(save.state));

    if (save.state == Prime95State::Midstage || save.state == Prime95State::Gcd ||
        save.state == Prime95State::Done) {
        w.u64(save.b1);
        w.u64(c_done);
    } else if (save.state == Prime95State::Stage2) {
        if (save.d <= 0 || save.numrels <= 0 || save.num_d_sections == 0 ||
            save.d_section > save.num_d_sections || save.interim_c < save.b1)
            throw std::invalid_argument("invalid Prime95 Stage2 checkpoint geometry");
        w.u64(save.b1);
        w.u64(c_done);
        w.u64(save.interim_c);
        w.u32(static_cast<uint32_t>(Prime95Stage2Type::Polymult));
        w.i32(save.d);
        w.i32(save.numrels);
        w.u64(save.b2_start);
        w.u64(save.num_d_sections);
        w.u64(save.d_section);
        w.u64(save.first_relocatable);
        w.u64(save.last_relocatable);
        w.i32(save.required_missing);
    }

    const bool have_x = !save.residue.empty();
    if (!have_x)
        throw std::invalid_argument("Prime95 P-1 save requires Stage1 residue x");
    if (!canonical(p, save.residue))
        throw std::invalid_argument("invalid Prime95 P-1 residue x");
    w.u32(1u);
    w.giant(save.residue);

    if (save.state == Prime95State::Midstage || save.state == Prime95State::Stage2) {
        if (!canonical(p, save.invx))
            throw std::invalid_argument("Prime95 MIDSTAGE/STAGE2 save requires valid invx");
        w.giant(save.invx);
    }

    if (save.state == Prime95State::Midstage || save.state == Prime95State::Stage2 ||
        save.state == Prime95State::Gcd) {
        const bool have_gg = !save.gg.empty();
        w.u32(have_gg ? 1u : 0u);
        if (have_gg) {
            if (!canonical(p, save.gg))
                throw std::invalid_argument("invalid Prime95 P-1 accumulator gg");
            w.giant(save.gg);
        }
    }

    std::string stage = save.stage_label;
    if (stage.empty())
        stage = save.state == Prime95State::Done ? "S5" : "S2";
    if (stage.size() > 9) stage.resize(9);
    double pct = save.pct_complete;
    if (!std::isfinite(pct) || pct < 0.0) pct = 0.0;
    if (pct > 1.0) pct = 1.0;

    std::string bytes;
    bytes.reserve(52 + w.body.size() + (save.more_info_json.empty() ? 0 : 28 + save.more_info_json.size()));
    binary::u32(bytes, kPrime95Magic);
    binary::u32(bytes, 8u);
    binary::u64(bytes, kIeee754One); // K = 1.0
    binary::u32(bytes, 2u);          // B = 2
    binary::u32(bytes, p);           // N = p
    binary::u32(bytes, UINT32_MAX);  // C = -1
    bytes.append(stage.data(), stage.size());
    bytes.append(12 - stage.size(), '\0'); // stage[10] + 2 pad bytes
    binary::u64(bytes, save.state == Prime95State::Done ? kIeee754One : double_to_bits(pct));
    binary::u32(bytes, w.sum);
    bytes += w.body;
    if (!save.more_info_json.empty()) {
        bytes.append("MOREINFOJSONDATA", 16);
        binary::u32(bytes, static_cast<uint32_t>(save.more_info_json.size() + 8));
        binary::u32(bytes, 1u);
        binary::u32(bytes, 0u);
        bytes += save.more_info_json;
    }
    return bytes;
}

std::optional<Prime95Save> parse_prime95_file(const fs::path& path, unsigned p) {
    check_p(p);
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return {};
    const size_t limbs = (p + 31) / 32;
    const auto fsize = fs::file_size(path, ec);
    if (ec || fsize < 56 || fsize > kMaxPrime95FileSize)
        throw std::runtime_error("incompatible or oversized Prime95 save: " + path.u8string());

    const auto bytes = ecm_io::read_file(path);
    binary::Reader r(bytes);
    const auto invalid = [&] {
        return std::runtime_error("incompatible or damaged Prime95 P-1 save: " + path.u8string());
    };
    if (r.u32() != kPrime95Magic) throw invalid();
    const auto version = r.u32();
    if ((version != 7 && version != 8) || r.u64() != kIeee754One || r.u32() != 2 ||
        r.u32() != p || r.u32() != UINT32_MAX)
        throw invalid();

    const auto stage_raw = r.take(10);
    r.take(2); // 2 pad bytes
    const double pct = bits_to_double(r.u64());
    const auto checksum = r.u32();

    uint32_t sum = 0;
    const auto u32_sum = [&] {
        const uint32_t v = r.u32();
        sum += v;
        return v;
    };
    const auto i32_sum = [&] {
        return static_cast<int32_t>(u32_sum());
    };
    const auto u64_sum = [&] {
        const uint64_t v = r.u64();
        sum += static_cast<uint32_t>((v >> 32) + v);
        return v;
    };
    const auto array_sum = [&](size_t len) -> std::string_view {
        const auto slice = r.take(len);
        for (unsigned char c : slice) sum += static_cast<uint32_t>(c);
        return slice;
    };
    const auto giant_sum = [&](bool must_canonical) {
        const auto used = u32_sum();
        if (!used || used > limbs) throw invalid();
        sum += used; // Prime95 read_giant counts length twice.
        std::vector<uint32_t> words(limbs, 0);
        for (uint32_t i = 0; i < used; ++i) words[i] = u32_sum();
        if (!words[used - 1]) throw invalid();
        if (must_canonical ? !canonical(p, words) : !valid_limb_range(p, words)) throw invalid();
        return words;
    };

    const auto state_raw = u32_sum();
    if (state_raw > static_cast<uint32_t>(Prime95State::Done)) throw invalid();

    Prime95Save result;
    result.version = version;
    result.state = static_cast<Prime95State>(state_raw);
    result.done = result.state == Prime95State::Done;
    result.fingerprint = ecm_io::fingerprint(bytes);
    result.pct_complete = (std::isfinite(pct) && pct >= 0.0 && pct <= 1.0) ? pct : 0.0;
    const size_t nul = stage_raw.find('\0');
    result.stage_label = std::string(stage_raw.substr(0, nul == std::string_view::npos ? stage_raw.size() : nul));

    switch (result.state) {
    case Prime95State::Stage0: {
        result.interim_b = u64_sum();
        (void)u64_sum(); // max_stage0_prime
        (void)u64_sum(); // stage0_bitnum
        break;
    }
    case Prime95State::Stage1: {
        result.b1 = u64_sum();
        result.interim_b = u64_sum();
        (void)u64_sum(); // stage1_prime
        if (result.interim_b < result.b1) {
            // Early Prime95 30.8 quirk mirrored from ecm.cpp:pm1_restore.
            result.state = Prime95State::Done;
            result.done = true;
            result.c_done = result.b1;
        }
        break;
    }
    case Prime95State::Midstage:
    case Prime95State::Gcd:
    case Prime95State::Done: {
        result.b1 = u64_sum();
        result.c_done = u64_sum();
        if (result.b1 < 2 || result.b1 > ecm_stage1::max_b1) throw invalid();
        break;
    }
    case Prime95State::Stage2: {
        result.b1 = u64_sum();
        result.c_done = u64_sum();
        result.interim_c = u64_sum();
        const auto s2_type = u32_sum();
        if (s2_type > 1) throw invalid();
        result.stage2_type = static_cast<Prime95Stage2Type>(s2_type);
        result.d = i32_sum();
        result.numrels = i32_sum();
        result.b2_start = u64_sum();
        result.num_d_sections = u64_sum();
        result.d_section = u64_sum();
        result.first_relocatable = u64_sum();
        result.last_relocatable = u64_sum();
        if (result.b1 < 2 || result.b1 > ecm_stage1::max_b1 || result.d <= 0 || result.numrels <= 0 ||
            result.d_section > result.num_d_sections)
            throw invalid();
        if (result.stage2_type == Prime95Stage2Type::Pairing) {
            (void)i32_sum(); // stage2_numvals
            (void)i32_sum(); // totrels
            (void)u64_sum(); // max_pairmap_Dsections
            (void)i32_sum(); // relp
            const auto relp_bytes = array_sum(32 * sizeof(int16_t));
            int16_t relp_sets[32]{};
            std::memcpy(relp_sets, relp_bytes.data(), sizeof(relp_sets));
            const int16_t num_perm = relp_sets[0];
            if (num_perm < 1 || num_perm > 29) throw invalid();
            int16_t max_set = relp_sets[3];
            for (int16_t i = 1; i < num_perm; ++i)
                if (relp_sets[3 + i] > max_set) max_set = relp_sets[3 + i];
            result.pairing_max_relp_set = max_set;
            const auto pairmap_size = u64_sum();
            if (pairmap_size > r.left()) throw invalid();
            (void)array_sum(static_cast<size_t>(pairmap_size));
        } else {
            if (version >= 8)
                result.required_missing = i32_sum();
            else
                result.required_missing = 0; // v7 omitted this field; caller derives from poly_D_data.
        }
        break;
    }
    }

    const auto have_x = u32_sum();
    if (have_x > 1) throw invalid();
    if (!have_x && (result.state <= Prime95State::Midstage || result.state == Prime95State::Done))
        throw invalid();
    if (have_x) result.residue = giant_sum(true);

    if (result.state >= Prime95State::Midstage && result.state <= Prime95State::Stage2)
        result.invx = giant_sum(true);

    if (result.state >= Prime95State::Midstage && result.state <= Prime95State::Gcd) {
        const auto have_gg = u32_sum();
        if (have_gg > 1) throw invalid();
        if (have_gg) result.gg = giant_sum(false);
    }

    if (sum != checksum) throw invalid();

    if (r.left()) {
        if (r.take(16) != "MOREINFOJSONDATA") throw invalid();
        const auto chunk_size = r.u32();
        if (chunk_size != r.left() || chunk_size < 8 || chunk_size - 8 > kMaxMoreInfoJson)
            throw invalid();
        const auto footer_ver = r.u32();
        (void)r.u32(); // crc32 (Prime95 writes 0 and ignores on read)
        if (footer_ver != 1) throw invalid();
        result.more_info_json = std::string(r.take(chunk_size - 8));
    }
    return result;
}
} // namespace

std::optional<OwlSave> load_owl(const fs::path& root, unsigned p, uint64_t b1, uint64_t bits) {
    check_p(p);
    const auto dir = root / ("p1-" + std::to_string(p));
    if (!fs::exists(dir)) return {};
    for (const auto& candidate : owl_files(dir, p, bits ? bits : UINT64_MAX)) {
        if (auto s = read_owl(candidate.second, p, b1, bits, candidate.first)) return s;
        std::fprintf(stderr, "P-1: skipped incompatible or damaged checkpoint %s\n",
                     candidate.second.u8string().c_str());
    }
    return {};
}

void write_owl(const fs::path& root, unsigned p, uint64_t b1, uint64_t b2,
               uint64_t bits, const OwlSave& save, unsigned backups) {
    check_p(p);
    if (b1 < 2 || save.k < 1 || save.k > bits || !std::isfinite(save.seconds) ||
        save.seconds < 0 || !canonical(p, save.residue))
        throw std::invalid_argument("invalid OWL P-1 checkpoint state");
    std::ostringstream header;
    header.imbue(std::locale::classic());
    header << "OWL P1 2 N=1*2^" << p << "-1 B1=" << b1 << " B2=" << b2 << " k=" << save.k
           << " bits=" << bits << " err=" << save.errors << " time=" << std::fixed
           << std::setprecision(6) << save.seconds << '\n';
    std::string words;
    words.reserve(save.residue.size() * 4);
    for (uint32_t w : save.residue) binary::u32(words, w);
    auto bytes = header.str();
    binary::u32(bytes, owl_crc(words));
    bytes += words;
    const auto dir = root / ("p1-" + std::to_string(p));
    fs::create_directories(dir);
    const auto path = dir / (std::to_string(p) + "-" + padded(save.k, 9) + ".p1");
    ecm_io::FileLock lock((dir / "checkpoints").u8string());
    ecm_io::write_atomic(path, bytes);
    // Keep only matching, verified older states in the rotation. Imported states
    // for a different assignment and damaged files are left available for inspection.
    const auto older = owl_files(dir, p, save.k - 1);
    if (older.size() <= backups) return;
    unsigned retained = 0;
    for (const auto& [k, prior] : older) {
        if (read_owl(prior, p, b1, bits, k) && retained++ >= backups) fs::remove(prior);
    }
}

std::string prime95_name(unsigned p) {
    check_p(p);
    // Prime95 commonc.c: tempFileName moves the encoded letter one
    // position at 35M and again at 61M, then uses decimal from 80M.
    if (p >= 80000000) return "m" + std::to_string(p);
    if (p < 10000000) return "m" + padded(p, 7);
    const auto digits = padded(p % 1000000, 6);
    const unsigned pos = p >= 61000000 ? 2 : p >= 35000000 ? 1 : 0;
    const char letter = char('A' + p / 1000000 - 10 - 25 * pos);
    return "m" + digits.substr(0, pos) + letter + digits.substr(pos);
}

std::optional<Prime95Save> load_prime95_full(const fs::path& path, unsigned p, bool try_backups) {
    check_p(p);
    std::vector<fs::path> candidates{path};
    if (try_backups) {
        candidates.push_back(fs::u8path(path.u8string() + ".bu"));
        candidates.push_back(fs::u8path(path.u8string() + ".bu2"));
    }
    std::exception_ptr first_error;
    bool any_found = false;
    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (!fs::exists(candidate, ec)) continue;
        any_found = true;
        try {
            if (auto loaded = parse_prime95_file(candidate, p)) return loaded;
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
            if (!try_backups) throw;
        }
    }
    if (any_found && first_error) std::rethrow_exception(first_error);
    return {};
}

std::optional<Prime95Save> load_prime95(const fs::path& path, unsigned p) {
    auto loaded = load_prime95_full(path, p, false);
    if (!loaded) return {};
    if (!loaded->stage2_ready())
        throw std::runtime_error("incompatible or unfinished Prime95 P-1 Stage1 save: " + path.u8string());
    return loaded;
}

fs::path write_prime95_state(const fs::path& path, unsigned p, const Prime95Save& save,
                             bool keep_backup, uint64_t* fingerprint) {
    const std::string bytes = serialize_prime95_v8(p, save);
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    ecm_io::FileLock lock(path.u8string());
    std::error_code ec;
    if (keep_backup && fs::is_regular_file(path, ec)) {
        const auto prior = ecm_io::read_file(path);
        if (prior == bytes) {
            if (fingerprint) *fingerprint = ecm_io::fingerprint(bytes);
            return path;
        }
        const auto bu = fs::u8path(path.u8string() + ".bu");
        const auto bu2 = fs::u8path(path.u8string() + ".bu2");
        if (fs::is_regular_file(bu, ec)) {
            ecm_io::write_atomic(bu2, ecm_io::read_file(bu));
        }
        ecm_io::write_atomic(bu, prior);
    }
    ecm_io::write_atomic(path, bytes);
    if (fingerprint) *fingerprint = ecm_io::fingerprint(bytes);
    return path;
}

std::optional<DiscoveredPrime95Save> discover_prime95_stage2_save(
    const fs::path& root, unsigned p,
    const fs::path& saves_dir,
    const fs::path& sync_dir,
    std::vector<std::string>* searched_notes) {
    check_p(p);
    const std::string primary = prime95_name(p);
    const std::string legacy = "m" + std::to_string(p);
    std::vector<std::string> names{primary};
    if (legacy != primary) names.push_back(legacy);

    auto try_dir = [&](const fs::path& dir, bool from_subdir) -> std::optional<DiscoveredPrime95Save> {
        if (dir.empty()) return {};
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return {};
        for (const auto& name : names) {
            const auto candidate = dir / name;
            const auto bu = fs::u8path(candidate.u8string() + ".bu");
            const auto bu2 = fs::u8path(candidate.u8string() + ".bu2");
            if (!fs::exists(candidate, ec) && !fs::exists(bu, ec) && !fs::exists(bu2, ec))
                continue;
            try {
                auto loaded = load_prime95_full(candidate, p, true);
                if (loaded && loaded->stage2_ready())
                    return DiscoveredPrime95Save{candidate, std::move(*loaded), from_subdir};
                if (searched_notes)
                    searched_notes->push_back(candidate.u8string() + " (unfinished Stage1 state)");
            } catch (const std::exception& e) {
                if (searched_notes)
                    searched_notes->push_back(candidate.u8string() + " (" + e.what() + ")");
            }
        }
        return {};
    };

    // Priority 1: <root>/pm1/M{p}-B1-{*} ordered by largest B1 first.
    const fs::path pm1_dir = root / "pm1";
    std::error_code ec;
    if (fs::is_directory(pm1_dir, ec)) {
        std::map<uint64_t, fs::path, std::greater<uint64_t>> by_b1;
        const std::string prefix = "M" + std::to_string(p) + "-B1-";
        for (const auto& entry : fs::directory_iterator(pm1_dir, ec)) {
            if (!fs::is_directory(entry.symlink_status())) continue;
            const auto fname = entry.path().filename().u8string();
            if (fname.compare(0, prefix.size(), prefix) != 0) continue;
            uint64_t bound = 0;
            if (integer(std::string_view(fname).substr(prefix.size()), bound) && bound >= 2)
                by_b1.emplace(bound, entry.path());
        }
        for (const auto& [bound, dir] : by_b1) {
            (void)bound;
            if (auto found = try_dir(dir, true)) return found;
        }
    }

    // Priority 2: root directory, saves_dir, <root>/pm1/, and optional sync_dir.
    std::vector<fs::path> fallbacks{root};
    if (!saves_dir.empty()) fallbacks.push_back(saves_dir);
    fallbacks.push_back(pm1_dir);
    if (!sync_dir.empty()) fallbacks.push_back(sync_dir);

    std::vector<fs::path> visited;
    for (const auto& dir : fallbacks) {
        if (dir.empty()) continue;
        bool seen = false;
        for (const auto& prev : visited)
            if (ecm_io::same_file_resource(prev, dir)) { seen = true; break; }
        if (seen) continue;
        visited.push_back(dir);
        if (auto found = try_dir(dir, false)) return found;
    }
    return {};
}

std::optional<ExtensionSave> load_extension(const fs::path& root, unsigned p, uint64_t b1) {
    check_p(p);
    const auto path = root / "extension.pm1";
    if (!fs::exists(path))
        return {};
    const size_t limbs = (p + 31) / 32;
    const auto invalid = [&] {
        return std::runtime_error("invalid P-1 extension checkpoint: " + path.u8string());
    };
    if (fs::file_size(path) != 52 + 8 * limbs)
        throw invalid();
    const auto bytes = ecm_io::read_file(path);
    binary::Reader r(bytes);
    if (r.take(8) != "ECMP1EX1" || r.u32() != p || r.u64() != b1)
        throw invalid();
    ExtensionSave s;
    s.from = r.u64();
    s.bits = r.u64();
    s.k = r.u64();
    s.errors = r.u32();
    if (s.from < 2 || s.from >= b1 || !s.k || s.k > s.bits)
        throw invalid();
    for (auto* value : {&s.base, &s.residue}) {
        value->resize(limbs);
        for (auto& word : *value)
            word = r.u32();
        if (!canonical(p, *value))
            throw invalid();
    }
    if (r.u32() != binary::crc32c(std::string_view(bytes).substr(0, bytes.size() - 4)))
        throw invalid();
    return s;
}

void write_extension(const fs::path& root, unsigned p, uint64_t b1, const ExtensionSave& s) {
    std::string bytes = "ECMP1EX1";
    binary::u32(bytes, p);
    binary::u64(bytes, b1);
    binary::u64(bytes, s.from);
    binary::u64(bytes, s.bits);
    binary::u64(bytes, s.k);
    binary::u32(bytes, s.errors);
    for (const auto* words : {&s.base, &s.residue})
        for (auto word : *words)
            binary::u32(bytes, word);
    binary::u32(bytes, binary::crc32c(bytes));
    ecm_io::write_atomic(root / "extension.pm1", bytes);
}

std::optional<ExtensionProgress> load_extension_progress(const fs::path& root, unsigned p, uint64_t b1) {
    const auto path = root / "extension.progress";
    std::error_code error;
    if (fs::file_size(path, error) != 40) return {};
    const auto bytes = ecm_io::read_file(path);
    if (bytes.size() != 40) return {};
    binary::Reader r(bytes);
    if (r.take(8) != "ECMP1PR1" || r.u32() != p || r.u64() != b1) return {};
    const ExtensionProgress progress{r.u64(), r.u64()};
    if (progress.from < 2 || progress.from >= b1 || !progress.old_iterations ||
        r.u32() != binary::crc32c(std::string_view(bytes).substr(0, bytes.size() - 4))) return {};
    return progress;
}

void write_extension_progress(const fs::path& root, unsigned p, uint64_t b1,
                              const ExtensionProgress& progress) {
    std::string bytes = "ECMP1PR1";
    binary::u32(bytes, p);
    binary::u64(bytes, b1);
    binary::u64(bytes, progress.from);
    binary::u64(bytes, progress.old_iterations);
    binary::u32(bytes, binary::crc32c(bytes));
    ecm_io::write_atomic(root / "extension.progress", bytes);
}

fs::path write_prime95(const fs::path& dir, unsigned p, uint64_t b1,
                       const std::vector<uint32_t>& residue, uint64_t* fingerprint,
                       const Prime95Save* previous, const fs::path& archive_dir) {
    const auto path = dir / prime95_name(p);
    if (b1 < 2 || !canonical(p, residue))
        throw std::invalid_argument("invalid Prime95 P-1 completion state");
    Prime95Save state;
    state.state = Prime95State::Done;
    state.done = true;
    state.b1 = b1;
    state.c_done = b1;
    state.residue = residue;
    state.stage_label = "S5";
    state.pct_complete = 1.0;
    std::string bytes = serialize_prime95_v8(p, state);
    if (!dir.empty())
        fs::create_directories(dir);
    ecm_io::FileLock lock(path.u8string());
    bool replace = true;
    if (fs::exists(path)) {
        if (fs::file_size(path) > 12ull * residue.size() + (1u << 20) + 128)
            throw std::runtime_error("different Prime95 save already occupies " + path.u8string());
        auto original = ecm_io::read_file(path);
        if (original == bytes) replace = false;
        else {
            if (!previous || previous->b1 > b1 ||
                (previous->b1 == b1 && previous->residue != residue) ||
                ecm_io::fingerprint(original) != previous->fingerprint)
                throw std::runtime_error("different Prime95 save already occupies " + path.u8string());
            if (previous->done && previous->b1 == b1) {
                bytes = std::move(original);
                replace = false;
            }
        }
    } else if (previous) {
        throw std::runtime_error("Prime95 save disappeared during extension: " + path.u8string());
    }
    if (!archive_dir.empty()) {
        const auto archive = archive_dir / path.filename();
        if (!ecm_io::same_file_resource(path, archive)) {
            fs::create_directories(archive_dir);
            ecm_io::FileLock archive_lock(archive.u8string());
            const auto saved = load_prime95(archive, p);
            if (saved && (saved->b1 > b1 || (saved->b1 == b1 && saved->residue != residue)))
                throw std::runtime_error("different Prime95 save already occupies " + archive.u8string());
            if (!saved || ecm_io::read_file(archive) != bytes) ecm_io::write_atomic(archive, bytes);
        }
    }
    if (replace) ecm_io::write_atomic(path, bytes);
    if (fingerprint) *fingerprint = ecm_io::fingerprint(bytes);
    return path;
}

void remove_pm1_checkpoints(const fs::path& root, unsigned p) {
    const auto dir = root / ("p1-" + std::to_string(p));
    if (fs::is_directory(fs::symlink_status(dir))) fs::remove_all(dir);
    for (const auto* file : {"extension.pm1", "extension.progress",
                             "extension.pm1.publish.tmp", "extension.progress.publish.tmp"})
        fs::remove(root / file);
}
} // namespace ecm_pm1
