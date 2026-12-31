#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ecm_pm1 {
struct OwlSave {
    uint64_t k = 0;   // Number of exponent bits consumed, including the leading one.
    uint32_t errors = 0;
    double seconds = 0;
    std::vector<uint32_t> residue;   // Exactly ceil(p/32) words, low word first.
    uint64_t bits = 0;              // Declared exponent length on import.
    uint64_t b2 = 0;
};

std::optional<OwlSave> load_owl(const std::filesystem::path& root, unsigned p,
                                uint64_t b1, uint64_t bits);
void write_owl(const std::filesystem::path& root, unsigned p, uint64_t b1,
               uint64_t b2, uint64_t bits, const OwlSave& save, unsigned backups = 3);
std::string prime95_name(unsigned p);

enum class Prime95State : uint32_t {
    Stage0 = 0,
    Stage1 = 1,
    Midstage = 2,
    Stage2 = 3,
    Gcd = 4,
    Done = 5,
};

enum class Prime95Stage2Type : uint32_t {
    Pairing = 0,
    Polymult = 1,
};

struct Prime95Save {
    uint64_t b1 = 0;
    uint64_t fingerprint = 0;
    std::vector<uint32_t> residue;
    bool done = false;

    uint32_t version = 8;
    Prime95State state = Prime95State::Done;
    uint64_t interim_b = 0;
    uint64_t c_done = 0;
    uint64_t interim_c = 0;
    Prime95Stage2Type stage2_type = Prime95Stage2Type::Polymult;
    int32_t d = 0;
    int32_t numrels = 0;
    uint64_t b2_start = 0;
    uint64_t num_d_sections = 0;
    uint64_t d_section = 0;
    uint64_t first_relocatable = 0;
    uint64_t last_relocatable = 0;
    int32_t required_missing = 0;
    int32_t pairing_max_relp_set = 0;
    double pct_complete = 1.0;
    std::string stage_label;
    std::vector<uint32_t> invx;
    std::vector<uint32_t> gg;
    std::string more_info_json;

    bool stage2_ready() const {
        return state == Prime95State::Midstage || state == Prime95State::Stage2 ||
               state == Prime95State::Gcd || state == Prime95State::Done;
    }
};

// Existing Stage1-compatible loader: accepts MIDSTAGE, STAGE2, GCD and DONE.
std::optional<Prime95Save> load_prime95(const std::filesystem::path& path, unsigned p);
// Full v7/v8 loader including Stage0/Stage1 detection and optional .bu/.bu2 fallback.
std::optional<Prime95Save> load_prime95_full(const std::filesystem::path& path, unsigned p,
                                             bool try_backups = false);
// Atomic v8 writer for MIDSTAGE, STAGE2(polymult), GCD and DONE states.
std::filesystem::path write_prime95_state(const std::filesystem::path& path, unsigned p,
                                          const Prime95Save& save, bool keep_backup = true,
                                          uint64_t* fingerprint = nullptr);

struct DiscoveredPrime95Save {
    std::filesystem::path path;
    Prime95Save save;
    bool from_pm1_subdir = false;
};

// Discover a Stage2-ready Prime95 save for M_p:
// 1) <root>/pm1/M<p>-B1-<*> sorted by largest B1 first;
// 2) <root>, optional saves_dir, <root>/pm1/, and optional sync_dir.
std::optional<DiscoveredPrime95Save> discover_prime95_stage2_save(
    const std::filesystem::path& root, unsigned p,
    const std::filesystem::path& saves_dir = {},
    const std::filesystem::path& sync_dir = {},
    std::vector<std::string>* searched_notes = nullptr);

struct ExtensionSave {
    uint64_t from = 0, bits = 0, k = 1;
    uint32_t errors = 0;
    std::vector<uint32_t> base, residue;
};
std::optional<ExtensionSave> load_extension(const std::filesystem::path& root, unsigned p, uint64_t b1);
void write_extension(const std::filesystem::path& root, unsigned p, uint64_t b1, const ExtensionSave& save);
struct ExtensionProgress {
    uint64_t from, old_iterations;
};
std::optional<ExtensionProgress> load_extension_progress(const std::filesystem::path& root, unsigned p, uint64_t b1);
void write_extension_progress(const std::filesystem::path& root, unsigned p, uint64_t b1,
                              const ExtensionProgress& progress);
std::filesystem::path write_prime95(const std::filesystem::path& dir, unsigned p,
                                    uint64_t b1, const std::vector<uint32_t>& residue,
                                    uint64_t* fingerprint = nullptr, const Prime95Save* previous = nullptr,
                                    const std::filesystem::path& archive_dir = {});
void remove_pm1_checkpoints(const std::filesystem::path& root, unsigned p);
} // namespace ecm_pm1
