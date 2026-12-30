#include "tune.h"
#include "common/stage1/ntt/adaptive_tune.h"
#include "ecm/platform/logging.h"
#include "tune_device.h"
#include "pm1.h"
#include "point.h"
#include "point_tile.h"
#include "common/stage1/ntt/pm1_replay.h"
#include "common/tune/sections.h"
#include "common/tune/tune_matrix_text.h"
#include "common/stage1/ntt/dictionary.h"
#include "common/stage1/ntt/naf_tune.h"
#include "ecm/platform/stop.h"
#include "ecm/stage1/edwards_crt_sizes.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/scalar.h"
#include "io/tune_file.h"
#include "opencl/ntt/native.h"
#include "opencl/ntt/prpll.h"
#include "opencl/runtime/cgbn_opencl.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace ecm_opencl_stage1 {
namespace {
using namespace ecm_stage1;
using namespace ecm_opencl::ntt;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using ecm_stage2::tune::has_tune_header;
using ecm_stage2::tune::is_tune_section;
using ecm_stage2::tune::opencl_stage1_section;
using ecm_stage2::tune::read_matrix_row;
using ecm_stage2::tune::write_aligned_matrix;

struct Work {
    unsigned exponent, entries;
    NttChain chain;
    uint64_t b1;
};

struct Sample {
    unsigned repeats = 0, group_ms = 0;
    Word bytes = 0;
    double rate = 0;
    unsigned block_steps = 0, block_additions = 0, blocks_per_group = 0;
    double actual_ms = 0;
    bool device_timed = false;
    double relative_sd = -1, run_spread = -1;
    NttTiming timing() const { return {repeats,relative_sd,run_spread}; }

    // One coarse outlier must not displace a repeated measurement on replay.
    bool better_than(const Sample& old) const {
        return std::pair{repeats > 1,rate} > std::pair{old.repeats > 1,old.rate};
    }
};
using Samples = std::map<std::string, Sample>;

std::string_view trim(std::string_view line) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == line.npos) return {};
    return line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
}

struct TuneSection {
    Samples samples;
    std::string remaining;
};

constexpr std::array<std::string_view, 29> matrix_columns{
    "device_key", "reference_bits", "b1", "chain", "naf_window", "batch",
    "ntt_type", "length", "bpw", "tile", "work_group", "split_multiply", "radix4",
    "tight_weighted_bound", "fused_pack", "fused_carry", "fused_product", "grouped_global",
    "fused_edwards", "fused_edwards_point", "crt_double_shared", "point_tile",
    "radix5_pfa", "prpll_double_group", "plan_variant",
    "repeats", "sample_target_ms", "ntt_memory_bytes", "iter_per_s",
};
constexpr std::size_t key_columns = matrix_columns.size() - 4;
constexpr std::array<std::string_view, 4> chain_names{
    "montgomery_ladder", "edwards_naf", "edwards_naf_2xy", "pm1",
};
using ColumnOrder = std::array<std::size_t, matrix_columns.size()>;

std::string toml_string(std::string_view value) {
    return '"' + std::string(value) + '"';
}

std::string_view string_cell(std::string_view cell) {
    if (cell.size() < 2 || cell.front() != '"' || cell.back() != '"')
        throw std::runtime_error("expected a quoted OpenCL tune cell");
    return cell.substr(1, cell.size() - 2);
}

ColumnOrder matrix_order(const std::vector<std::string>& header) {
    if (header.size() != matrix_columns.size())
        throw std::runtime_error("invalid OpenCL tune matrix header");
    ColumnOrder order;
    order.fill(header.size());
    for (std::size_t i = 0; i < header.size(); ++i) {
        const auto name = string_cell(header[i]);
        const auto column = std::find(matrix_columns.begin(), matrix_columns.end(), name);
        if (column == matrix_columns.end() || order[column - matrix_columns.begin()] != header.size())
            throw std::runtime_error("unknown or duplicate OpenCL tune column");
        order[column - matrix_columns.begin()] = i;
    }
    return order;
}

Word unsigned_cell(std::string_view cell) {
    Word number = 0;
    const auto result = std::from_chars(cell.data(), cell.data() + cell.size(), number);
    if (result.ec != std::errc{} || result.ptr != cell.data() + cell.size() ||
        (cell.size() > 1 && cell.front() == '0'))
        throw std::runtime_error("invalid OpenCL tune integer");
    return number;
}

void read_sample(const std::vector<std::string>& cells, const ColumnOrder& order, Samples& samples) {
    if (cells.size() != order.size()) throw std::runtime_error("invalid OpenCL tune matrix row width");
    const auto cell = [&](std::size_t col) -> const std::string& { return cells[order[col]]; };
    const auto device = string_cell(cell(0));
    const auto chain = string_cell(cell(3));
    const auto variant = string_cell(cell(key_columns - 1));
    if (device.empty() || device.size() > 16 || device.find_first_not_of("0123456789abcdef") != device.npos ||
        std::find(chain_names.begin(), chain_names.end(), chain) == chain_names.end() ||
        variant.find_first_not_of("_0123456789abcdef") != variant.npos)
        throw std::runtime_error("invalid OpenCL tune sample identity");
    std::string key;
    for (std::size_t col = 0; col < key_columns; ++col) {
        if (col != 0 && col != 3 && col != key_columns - 1) unsigned_cell(cell(col));
        if (col) key += '/';
        key += cell(col);
    }

    const auto repeats = unsigned_cell(cell(key_columns));
    const auto target_ms = unsigned_cell(cell(key_columns + 1));
    Sample sample;
    sample.bytes = unsigned_cell(cell(key_columns + 2));
    const auto& rate = cell(key_columns + 3);
    std::istringstream number(rate);
    number.imbue(std::locale::classic());
    if (!repeats || repeats > ntt_max_repeats || !target_ms || target_ms > UINT32_MAX || !sample.bytes ||
        rate.find_first_not_of("0123456789.eE+-") != rate.npos ||
        !(number >> sample.rate) || !number.eof() || !std::isfinite(sample.rate) || sample.rate <= 0)
        throw std::runtime_error("invalid OpenCL tune measurement");
    sample.repeats = unsigned(repeats);
    sample.group_ms = unsigned(target_ms);
    if (!samples.emplace(std::move(key), sample).second)
        throw std::runtime_error("duplicate OpenCL tune sample");
}

TuneSection read_section(const std::string& bytes) {
    TuneSection out;
    std::istringstream input(bytes);
    bool active = false, seen = false, format = false, rows = false, closed = false;
    std::optional<ColumnOrder> order;
    for (std::string line; std::getline(input, line);) {
        auto content = trim(line);
        if (content.substr(0, 3) == "\xef\xbb\xbf") content = trim(content.substr(3));
        if (is_tune_section(content)) {
            active = has_tune_header(content, opencl_stage1_section);
            if (active) {
                if (seen) throw std::runtime_error("duplicate [ntt.opencl] tune section");
                seen = true;
                continue;
            }
        }
        if (!active) {
            out.remaining += line + '\n';
            continue;
        }
        if (content.empty() || content.front() == '#') continue;
        if (content == "format = 1" && !format) {
            format = true;
            continue;
        }
        if (format && !rows && !closed && content == "matrix = [") {
            rows = true;
            continue;
        }
        if (!rows) throw std::runtime_error("expected an OpenCL tune matrix");
        if (content == "]") {
            rows = false;
            closed = true;
            continue;
        }
        if (content.back() == ',') content.remove_suffix(1);
        auto cells = read_matrix_row(content);
        if (order) read_sample(cells, *order, out.samples);
        else order = matrix_order(cells);
    }
    if (seen && (!closed || !order)) throw std::runtime_error("incomplete OpenCL tune matrix");
    return out;
}

void persist(const std::string& path, const Samples& measured) {
    if (path.empty() || measured.empty()) return;
    ecm_io::TuneFileWriter writer(fs::u8path(path));
    auto profile = read_section(writer.read().value_or(""));
    for (const auto& [key, sample] : measured) {
        auto& current = profile.samples[key];
        if (std::pair{current.repeats, current.group_ms} <= std::pair{sample.repeats, sample.group_ms})
            current = sample;
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << profile.remaining << '\n' << opencl_stage1_section << "\nformat = 1\n";
    std::vector<std::vector<std::string>> matrix(1);
    matrix.reserve(profile.samples.size() + 1);
    for (const auto column : matrix_columns) matrix.front().push_back(toml_string(column));
    for (const auto& [key, sample] : profile.samples) {
        std::istringstream fields(key);
        std::vector<std::string> row;
        row.reserve(matrix_columns.size());
        for (std::string value; std::getline(fields, value, '/');) row.push_back(std::move(value));
        if (row.size() != key_columns) throw std::logic_error("incomplete OpenCL tune sample key");
        std::ostringstream rate;
        rate.imbue(std::locale::classic());
        rate << std::setprecision(17) << sample.rate;
        row.push_back(std::to_string(sample.repeats));
        row.push_back(std::to_string(sample.group_ms));
        row.push_back(std::to_string(sample.bytes));
        row.push_back(rate.str());
        matrix.push_back(std::move(row));
    }
    write_aligned_matrix(out, matrix);
    writer.write(out.str());
}

Samples load(const std::string& path) {
    return path.empty() ? Samples{} : read_section(ecm_io::read_tune_file(fs::u8path(path)).value_or("")).samples;
}

std::string scope_key(const std::string& device, const Work& work, unsigned batch) {
    unsigned window = work.entries ? 2 : 0;
    for (auto entries = work.entries; entries > 1; entries >>= 1) ++window;
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << toml_string(device) << '/' << work.exponent << '/' << work.b1 << '/'
        << toml_string(chain_names[unsigned(work.chain)]) << '/' << window << '/' << batch << '/';
    return key.str();
}

std::string sample_key(const std::string& device, const Work& work, const MersenneOptions& plan) {
    const auto& t = plan.transform;
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << scope_key(device, work, unsigned(plan.batch)) << plan.type << '/' << plan.length
        << '/' << plan.digit_bits << '/' << t.tile_bits << '/' << t.work_group << '/'
        << t.split_multiply << '/' << t.radix4 << '/' << plan.tight_weighted_bound << '/'
        << plan.fused_pack << '/' << plan.fused_carry << '/' << plan.fused_product << '/' << plan.grouped_global
        << '/' << plan.fused_edwards << '/' << plan.fused_edwards_point << '/'
        << plan.crt_double_shared << '/' << plan.point_tile << '/' << plan.radix5_pfa
        << '/' << plan.prpll_edwards_double_group << "/\"";
    if (!plan.prpll_fft.empty())
        key << '_' << std::hex << tune_identity_hash(plan.prpll_fft + '\n' + plan.prpll_uses);
    if (plan.type == 74 && plan.point_tile && plan.batch == 1 && work.chain == NttChain::EdwardsNaf2XY)
        key << "_7"; // Resident Type 74 plans can batch transforms, tail operations and carry.
    if (plan.type == 71 && plan.prpll_edwards_double_group)
        key << "_5"; // Fused doubling and subsequent addition share batched spectra.
    if (work.chain == NttChain::Pm1 && plan.batch == 1)
        key << "_1"; // Explicit single-task P-1 samples use device markers.
    if (plan.type == 12)
        key << "_2"; // Packed M61 transforms have half the original width.
    key << '"';
    return key.str();
}

std::vector<unsigned> types(const Stage1NttOptions& options, NttChain chain, const NttTuneGrid& grid) {
    if (chain == NttChain::Pm1) {
        if (grid.prpll_type) return {grid.prpll_type};
        return options.opencl_pm1_auto ? std::vector<unsigned>{1, 0, 12, 71, 74}
                                      : std::vector<unsigned>{options.type_pm1};
    }
    if (!grid.types.empty()) return grid.types;
    if (options.convolution == NttConvolution::Linear) return {0};
    if (options.convolution == NttConvolution::Weighted) return {1};
    if (const auto type = options.edwards_crt_type()) return {type};
    if (const auto type = options.edwards_prpll_type()) return {type};
    return chain == NttChain::Ladder ? std::vector<unsigned>{1, 0}
                                    : std::vector<unsigned>{1, 0, 20, 13, 21, 71};
}

std::vector<unsigned> lengths(unsigned type, bool pm1 = false) {
    if (type == 13) return {std::begin(crt_edwards_linear_lengths), std::end(crt_edwards_linear_lengths)};
    if (type == 20 || type == 21)
        return {std::begin(crt_edwards_weighted_lengths), std::end(crt_edwards_weighted_lengths)};
    if (is_prpll_type(type)) {
        std::vector<unsigned> out;
        for (auto units : prpll_units) out.push_back(units * prpll_min_length);
        return out;
    }
    if (type == 12) {
        std::vector<unsigned> out;
        for (unsigned length = 4; length <= pm1_ntt_max_length; length *= 2) {
            out.push_back(length);
            const auto cubic = length + length / 2;
            if (stage1_ntt_radix3(cubic)) out.push_back(cubic);
        }
        return out;
    }
    std::vector<unsigned> out;
    for (const auto& size : ntt_sizes)
        if (size.length <= (pm1 ? pm1_ntt_max_length : stage1_ntt_max_length) &&
            ntt_max_exp(size.length, type != 0, true, pm1))
            out.push_back(size.length);
    return out;
}

unsigned capacity(unsigned type, unsigned length, unsigned bpw, bool pm1 = false) {
    if (edwards_crt_modulus(type)) return edwards_crt_max_exp(type, length, bpw);
    if (is_prpll_type(type)) return prpll_bounds(type, length, bpw).max;
    if (type == 12) {
        const auto bits = (122 - stage1_ntt_length_log(length - 1)) / 2;
        return std::min(pm1_ntt_max_exponent, length * (bpw ? std::min(bpw, bits) : bits));
    }
    const auto cap = ntt_max_exp(length, type != 0, true, pm1);
    if (!bpw) return cap;
    return std::min(cap, (type != 0 ? length : (length + 1) / 2) * bpw);
}

std::vector<MersenneOptions> plans(const Runtime& runtime, const Stage1NttOptions& base,
        const Work& work, unsigned batch, unsigned type, unsigned length, bool layouts) {
    if (work.chain == NttChain::Ladder && type != 0 && type != 1) return {};
    if (!length && base.length) length = base.length;
    MersenneOptions option;
    option.exponent = work.exponent;
    option.length = length;
    option.digit_bits = base.bpw;
    option.type = type;
    option.batch = batch;
    option.tight_weighted_bound = base.tight_weighted_bound;
    option.fused_carry = base.uses.value_or(NttUse::BlockCarry, 1) != 0;
    option.fused_edwards = base.uses.value_or(NttUse::SharedInverse, 1) != 0;
    option.crt_double_shared = base.uses.value_or(NttUse::CrtDoubleShared, 1) != 0;
    option.pm1 = work.chain == NttChain::Pm1;
    option.prpll_fft = base.prpll_fft;
    option.prpll_uses = base.prpll_uses;
    MersenneShape shape;
    std::vector<MersenneShape> prpll;
    try {
        if (is_prpll_type(type)) {
            prpll = prpll_shapes(option);
            shape = prpll.front();
        } else shape = mersenne_shape(option);
    } catch (const std::invalid_argument&) {
        return {};
    }
    option.length = shape.length;
    option.digit_bits = shape.digit_bits;
    option.radix5_pfa = shape.radix == 5 &&
        (base.mixed_layout == Stage1NttOptions::MixedLayout::Pfa ||
         base.mixed_layout == Stage1NttOptions::MixedLayout::Coalesced);
    const auto log = stage1_ntt_length_log(shape.length / shape.radix);
    auto& transform = option.transform;
    const bool crt = edwards_crt_modulus(type) != 0;
    const bool nvidia = runtime.device().vendor.find("NVIDIA") != std::string::npos;
    const bool qualcomm = runtime.device().vendor.find("QUALCOMM") != std::string::npos;
    // Adreno's 64-bit mul_hi can miscompile Goldilocks arithmetic.
    transform.split_multiply = qualcomm;
    const bool short_mixed = type == 1 && shape.radix == 5 &&
        Word(2) * shape.length * sizeof(Word) + 256 * sizeof(cl_uint) <= runtime.device().local_bytes;
    const bool short_linear = type == 0 && shape.length <= 512 &&
        Word(2) * shape.length * sizeof(Word) + 256 * sizeof(cl_uint) <= runtime.device().local_bytes;
    unsigned preferred_tile = base.profile == 1 ? 12 : base.profile == 2 ? 8 :
        (short_mixed || short_linear) ? log : crt ? 11 : log >= 10 ? 10 : 8;
    if (type == 12 && nvidia && !base.profile && shape.radix == 1) {
        // Use the measured Goldilocks and packed M61 tile pair at these widths.
        const unsigned measured_tile = log == 14 ? 12 : log == 17 ? 11 : preferred_tile;
        if ((Word(8) << measured_tile) <= runtime.device().local_bytes) preferred_tile = measured_tile;
    }
    transform.tile_bits = base.tile ? base.tile : std::min(log, preferred_tile);
    if (short_mixed && transform.tile_bits == log &&
        base.mixed_layout == Stage1NttOptions::MixedLayout::Automatic)
        option.radix5_pfa = true;
    if (transform.tile_bits > log || (Word(8) << transform.tile_bits) > runtime.device().local_bytes)
        return {};
    const auto max_group = std::min<std::size_t>(256, runtime.device().max_work_group);
    const bool wide_pfa_tile = nvidia && short_mixed && shape.length == 2560 && transform.tile_bits == log;
    transform.work_group = std::min<std::size_t>(
        (crt && shape.length >= 512) || wide_pfa_tile ? 256 : 128, max_group);
    while (transform.work_group & (transform.work_group - 1)) --transform.work_group;
    // The resident 192-point CRT kernel distributes its three radix-2
    // planes across four NVIDIA warps. Larger shapes keep their usual limit.
    const std::size_t group_floor = nvidia && crt && shape.length == 192 ? 128 : 32;
    transform.work_group = std::min(transform.work_group,
        std::max(group_floor, std::size_t(1) << (transform.tile_bits - 1)));
    transform.radix4 = base.outer_max != 1;
    // The complete doubling keeps five spectra in local memory. For the
    // larger shapes, start with the four-output layer and tune the full point too.
    option.fused_edwards_point = shape.length <= 768;
    if (base.opencl_layout) {
        transform.work_group = base.opencl_layout->work_group;
        transform.split_multiply = qualcomm || base.opencl_layout->split_multiply;
        transform.radix4 = base.opencl_layout->radix4;
        option.fused_pack = base.opencl_layout->fused_pack;
        option.fused_carry = base.opencl_layout->fused_carry;
        option.fused_product = base.opencl_layout->fused_product;
    }
    if (qualcomm && prpll.empty()) {
        option.fused_pack = false;
        option.fused_carry = false;
        option.fused_product = false;
        option.fused_edwards = false;
        option.grouped_global = false;
        option.point_tile = false;
        transform.radix4 = false;
    }
    if (!prpll.empty()) {
        std::vector<MersenneOptions> out;
        if (qualcomm) option.point_tile = false;
        const bool grouped_double = !qualcomm && type == 71 && batch == 1 && work.chain == NttChain::EdwardsNaf2XY;
        for (const auto& recipe : prpll) {
            option.length = recipe.length;
            option.digit_bits = recipe.digit_bits;
            option.prpll_fft = recipe.prpll_fft;
            if (!layouts) {
                if (grouped_double && nvidia) option.prpll_edwards_double_group = 8;
                out.push_back(option);
                break;
            }
            out.push_back(option);
            if (grouped_double) {
                for (unsigned group : {4u, 8u}) {
                    auto fused = option;
                    fused.prpll_edwards_double_group = group;
                    out.push_back(fused);
                }
                if (option.prpll_uses.empty()) {
                    auto tuned = option;
                    tuned.prpll_edwards_double_group = 8;
                    if (runtime.device().max_work_group >= 256) {
                        tuned.prpll_uses = "TILE64=16";
                        out.push_back(tuned);
                    }
                    if (nvidia) {
                        tuned.prpll_uses = "ECM_STAGE1_QUEUE_COMMANDS=2000";
                        out.push_back(tuned);
                    }
                }
                auto canonical = option;
                canonical.point_tile = false;
                out.push_back(canonical);
            }
            if (type == 74 && batch == 1 && work.chain == NttChain::EdwardsNaf2XY &&
                option.prpll_uses.empty() && nvidia) {
                auto tuned = option;
                if (runtime.device().max_work_group >= 256) {
                    tuned.prpll_uses = "TILE64=16";
                    out.push_back(tuned);
                }
                tuned.prpll_uses = "ECM_STAGE1_QUEUE_COMMANDS=2000";
                out.push_back(tuned);
            }
            if (type == 74 && option.point_tile && batch == 1 && work.chain == NttChain::EdwardsNaf2XY) {
                auto canonical = option;
                canonical.point_tile = false;
                out.push_back(canonical);
            }
        }
        return out;
    }
    std::vector<MersenneOptions> out{option};
    if (!layouts || base.opencl_layout) return out;
    if (short_linear && transform.tile_bits == log && !base.bpw && option.fused_edwards &&
        work.chain == NttChain::EdwardsNaf2XY &&
        Word(5) * shape.length * sizeof(Word) + transform.work_group * sizeof(cl_uint) <=
            runtime.device().local_bytes) {
        // Keep the same transform length while reserving coefficient headroom
        // for the four-output frequency-domain doubling.
        const unsigned max_digits = (shape.length - 1) / 2;
        const unsigned digits_bits = std::max(24u, (work.exponent + max_digits - 1) / max_digits);
        if (digits_bits < shape.digit_bits) {
            auto narrower = option;
            narrower.length = shape.length;
            narrower.digit_bits = digits_bits;
            if (mersenne_shape(narrower).coefficient_bound <= (modulus - 1) / 4)
                out.push_back(std::move(narrower));
        }
    }
    std::set<std::tuple<unsigned, std::size_t, bool, bool>> seen{
        {transform.tile_bits, transform.work_group, transform.split_multiply, transform.radix4}};
    auto add = [&](unsigned tile, std::size_t group, bool split, bool radix4) {
        split = qualcomm || split;
        if (tile > log || (Word(8) << tile) > runtime.device().local_bytes || group > max_group ||
            (base.outer_max == 1 && radix4) || !seen.emplace(tile, group, split, radix4).second) return;
        auto candidate = option;
        candidate.transform.tile_bits = tile;
        candidate.transform.work_group = group;
        candidate.transform.split_multiply = split;
        candidate.transform.radix4 = radix4;
        out.push_back(candidate);
    };
    add(transform.tile_bits, 64, false, transform.radix4);
    add(transform.tile_bits, 128, false, transform.radix4);
    if (crt && shape.radix == 3 && shape.length <= 384)
        add(transform.tile_bits, 32, false, transform.radix4);
    add(transform.tile_bits, 256, false, transform.radix4);
    add(transform.tile_bits, transform.work_group, true, transform.radix4);
    add(transform.tile_bits, transform.work_group, false, false);
    if (!base.tile && !base.profile) {
        if (type == 12)
            for (const unsigned tile : {9, 11}) add(tile, transform.work_group, false, transform.radix4);
        for (const unsigned tile : {6, 8, 10, 12}) add(tile, transform.work_group, false, transform.radix4);
        if (short_mixed) add(log, transform.work_group, false, transform.radix4);
    }
    if (type != 12) {
        if (shape.radix == 1 || (type == 1 && shape.radix == 3)) {
            auto separate_pack = option;
            separate_pack.fused_pack = false;
            out.push_back(separate_pack);
        }
        if (shape.length > 64 && base.uses[NttUse::BlockCarry] == NttUses::automatic) {
            auto separate_carry = option;
            separate_carry.fused_carry = false;
            out.push_back(separate_carry);
        }
    }
    if (shape.radix == 5 && base.mixed_layout == Stage1NttOptions::MixedLayout::Automatic) {
        auto other_layout = option;
        other_layout.radix5_pfa = !option.radix5_pfa;
        out.push_back(other_layout);
    }
    const bool complete_product = type != 12 && transform.tile_bits == log &&
        Word(2) * shape.length * sizeof(Word) + transform.work_group * sizeof(cl_uint) <= runtime.device().local_bytes;
    if (complete_product) {
        auto separate_product = option;
        separate_product.fused_product = false;
        separate_product.point_tile = false;
        out.push_back(separate_product);
    } else if (type != 12 && batch > 1) {
        auto separate_group = option;
        separate_group.grouped_global = false;
        out.push_back(separate_group);
    }
    if ((work.chain == NttChain::EdwardsNaf2XY || work.chain == NttChain::Ladder) &&
        PointTile::supports(shape)) {
        auto separate_points = option;
        separate_points.point_tile = false;
        out.push_back(separate_points);
    }
    if (work.chain == NttChain::EdwardsNaf2XY && complete_product &&
        (shape.radix == 1 || (crt && shape.radix == 3)) &&
        Word(5) * shape.length * sizeof(Word) + transform.work_group * sizeof(cl_uint) <= runtime.device().local_bytes) {
        auto separate_edwards = option;
        separate_edwards.point_tile = false;
        separate_edwards.fused_edwards_point = !option.fused_edwards_point;
        out.push_back(separate_edwards);
    }
    return out;
}

std::vector<Word> calibration_state(const MersenneOptions& options, const Work& work) {
    const bool ladder = work.chain == NttChain::Ladder;
    const size_t limbs = (work.exponent + 31) / 32;
    const size_t span = options.batch * limbs;
    std::vector<Word> data((ladder ? 6 : 3 + size_t(work.entries) * 4) * span);
    if (!ladder && is_prpll_type(options.type)) {
        ecm_edwards::Integer modulus, value, gcd;
        mpz_setbit(modulus.v, work.exponent);
        mpz_sub_ui(modulus.v, modulus.v, 1);
        std::mt19937 random(0x1f83d9abu);
        std::vector<uint32_t> unit(limbs), dictionary(size_t(work.entries) * 4 * limbs);
        do {
            std::generate(unit.begin(), unit.end(), [&] { return random(); });
            if (work.exponent % 32) unit.back() &= (1u << (work.exponent % 32)) - 1;
            mpz_import(value.v, limbs, -1, sizeof(uint32_t), 0, 0, unit.data());
            mpz_gcd(gcd.v, value.v, modulus.v);
        } while (mpz_cmp_ui(gcd.v, 1) != 0);
        ecm_edwards::ntt::order_four_calibration_dictionary(dictionary, unsigned(limbs), modulus.v);
        for (size_t lane = 0; lane < options.batch; ++lane) {
            for (unsigned slot : {1u, 2u})
                std::copy(unit.begin(), unit.end(), data.begin() + slot * span + lane * limbs);
            for (size_t slot = 0; slot < size_t(work.entries) * 4; ++slot)
                std::copy_n(dictionary.begin() + slot * limbs, limbs, data.begin() + (3 + slot) * span + lane * limbs);
        }
        return data;
    }
    std::mt19937 random(20260922);
    const Word mask = (Word(1) << ((work.exponent - 1) % 32 + 1)) - 1;
    for (size_t i = 0; i < data.size(); i += limbs) {
        for (size_t j = 0; j < limbs; ++j) data[i + j] = uint32_t(random());
        data[i + limbs - 1] &= mask;
    }
    return data;
}

struct TuneColumns {
    std::vector<int16_t> digits;
    unsigned total = 0;

    std::vector<int16_t> short_naf() const {
        const auto nonzero = unsigned(std::count_if(digits.begin(), digits.end(), [](int digit) { return digit != 0; }));
        const auto blocks = ntt_tune::naf_blocks(digits, total, nonzero);
        const auto& block = ntt_tune::prpll_block(blocks);
        return block.digits.empty() ? digits : block.digits;
    }
};

TuneColumns sample_columns(const std::vector<int16_t>& columns) {
    const auto count = unsigned(columns.size());
    return {ntt_tune::sample_naf(count, [&](unsigned i) { return columns[i]; }), count};
}

TuneColumns make_columns(uint64_t b1, unsigned naf_window, unsigned pm1_exponent = 0) {
    mpz_t exponent;
    mpz_init(exponent);
    struct Clear { mpz_ptr n; ~Clear() { mpz_clear(n); } } clear{exponent};
    if (!ecm_build_lcm_exponent(exponent, b1, naf_window ? 48 : 1))
        throw std::runtime_error("cannot build OpenCL Stage1 tune scalar");
    if (pm1_exponent) mpz_mul_ui(exponent, exponent, 2UL * pm1_exponent);
    if (naf_window) {
        EcmEdwardsNaf naf(exponent, naf_window);
        return {ntt_tune::sample_naf(naf.bits, [&](unsigned i) { return naf.digit(naf.bits - 1 - i); }), naf.bits};
    }
    const size_t bits = mpz_sizeinbase(exponent, 2);
    const size_t count = std::min(size_t(naf_tune_span), bits);
    std::vector<int16_t> columns(count);
    for (size_t i = 0; i < count; ++i)
        columns[i] = int16_t(mpz_tstbit(exponent, bits - 1 - i * bits / count));
    return {std::move(columns)};
}

template<class Run, class Reset, class Finish, class Validate, class Bytes>
Sample time_steps(size_t batch, unsigned repeats, unsigned group_ms, const std::vector<int16_t>& columns,
                  cl_command_queue queue,
                  Run run, Reset reset, Finish finish, Validate validate, Bytes bytes) {
    struct ReleaseEvent { void operator()(cl_event event) const { clReleaseEvent(event); } };
    using Event = std::unique_ptr<std::remove_pointer_t<cl_event>, ReleaseEvent>;
    const auto marker = [&] {
        cl_event event = nullptr;
        if (queue && clEnqueueMarkerWithWaitList(queue, 0, nullptr, &event) != CL_SUCCESS)
            throw std::runtime_error("cannot enqueue OpenCL tune timing marker");
        return Event(event);
    };
    const auto timestamp = [](const Event& event) {
        cl_ulong ns = 0;
        if (clGetEventProfilingInfo(event.get(), CL_PROFILING_COMMAND_END, sizeof(ns), &ns, nullptr) != CL_SUCCESS)
            throw std::runtime_error("cannot read OpenCL tune timing marker");
        return ns;
    };
    const size_t block = columns.size();
    reset();
    run(block);
    finish();
    validate();
    const auto elapsed = [&](size_t blocks) {
        reset();
        const auto start = marker();
        const auto begin = Clock::now();
        run(block * blocks);
        const auto end = marker();
        finish();
        double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        if (queue) {
            const auto first = timestamp(start), last = timestamp(end);
            if (last <= first) throw std::runtime_error("invalid OpenCL tune device timestamps");
            seconds = double(last - first) * 1e-9;
        }
        validate();
        if (!(seconds > 0)) throw std::runtime_error("invalid OpenCL tune timing interval");
        return seconds;
    };
    double pilot = elapsed(1);
    if (queue && repeats > 1) {
        std::array<double, 3> probes{pilot, elapsed(1), elapsed(1)};
        std::sort(probes.begin(), probes.end());
        pilot = probes[1];
    }
    const auto blocks = size_t(std::clamp(std::round(.001 * group_ms / std::max(pilot, 1e-9)), 1., 1024.));
    std::vector<double> times;
    times.reserve(repeats);
    for (unsigned repeat = 0; repeat < repeats; ++repeat) {
        times.push_back(elapsed(blocks));
    }
    std::sort(times.begin(), times.end());
    const auto middle = times.size() / 2;
    const auto seconds = times.size() % 2 ? times[middle] : (times[middle] + times[middle - 1]) / 2;
    double mean = 0, m2 = 0;
    unsigned count = 0;
    for (const auto t : times) {
        const double delta = t - mean;
        mean += delta / ++count;
        m2 += delta * (t - mean);
    }
    const double relative_sd = count > 1 ? std::sqrt(std::max(0.,m2/(count-1))) / seconds : -1;
    return {repeats, group_ms, bytes(), batch * block * blocks / seconds, unsigned(block),
            unsigned(std::count_if(columns.begin(), columns.end(), [](int digit) { return digit != 0; })),
            unsigned(blocks), seconds * 1000, queue != nullptr, relative_sd};
}

cl_command_queue profiling_queue(Runtime& runtime) {
    const auto queue = NativeAccess::queue(runtime);
    cl_command_queue_properties properties = 0;
    if (clGetCommandQueueInfo(queue, CL_QUEUE_PROPERTIES, sizeof(properties), &properties, nullptr) != CL_SUCCESS)
        throw std::runtime_error("cannot query OpenCL tune queue properties");
    return properties & CL_QUEUE_PROFILING_ENABLE ? queue : nullptr;
}

Sample measure(Runtime& runtime, const MersenneOptions& option, const Work& work,
               const std::vector<int16_t>& columns, unsigned repeats, unsigned group_ms, int power_window) {
    if (work.chain == NttChain::Pm1) {
        using namespace ecm_mersenne_ntt::pm1_detail;
        auto lane_plan = option;
        lane_plan.batch = 1;
        NttPm1 first(runtime, lane_plan);
        const Word lane_bytes = runtime.memory().live_bytes;
        if (lane_bytes > runtime.memory().budget_bytes / option.batch)
            throw std::runtime_error("OpenCL P-1 parallel plans exceed the device budget");
        std::vector<std::unique_ptr<Runtime>> contexts;
        std::vector<std::unique_ptr<NttPm1>> engines;
        std::vector<NttPm1*> lanes{&first};
        Options lane_options;
        lane_options.budget_bytes = runtime.memory().budget_bytes / option.batch;
        lane_options.device = runtime.device().index;
        lane_options.resource_root = NativeAccess::resource_root(runtime);
        lane_options.profiling = false;
        for (size_t lane = 1; lane < option.batch; ++lane) {
            contexts.push_back(std::make_unique<Runtime>(lane_options));
            engines.push_back(std::make_unique<NttPm1>(*contexts.back(), lane_plan));
            lanes.push_back(engines.back().get());
        }
        std::vector<uint32_t> base(first.shape().limbs);
        base.front() = 3;
        unsigned window = power_window < 0 ? ecm_mersenne_ntt::pm1_max_graph_bits : unsigned(std::max(1, power_window));
        for (auto* lane : lanes) {
            lane->write(PowerBase, base);
            lane->begin_guard();
            window = std::min(window, lane->prepare_powers(window));
            lane->check_guard();
        }
        const auto owned = [&] {
            Word total = runtime.memory().live_bytes;
            for (const auto& context : contexts) total += context->memory().live_bytes;
            return total;
        };
        if (owned() > runtime.memory().budget_bytes)
            throw std::runtime_error("OpenCL P-1 cached powers exceed the device budget");
        const auto queue = lanes.size() == 1 ? profiling_queue(runtime) : nullptr;
        return time_steps(option.batch, repeats, group_ms, columns, queue,
            [&](size_t n) {
                for (size_t i = 0; i < n;) {
                    const unsigned width = unsigned(std::min(n - i, size_t(window)));
                    unsigned pattern = 0;
                    for (unsigned j = 0; j < width; ++j)
                        pattern = (pattern << 1) | unsigned(columns[(i + j) % columns.size()]);
                    for (auto* lane : lanes) lane->step(pattern, width);
                    i += width;
                }
            },
            [&] {
                for (auto* lane : lanes) {
                    lane->write(Current, base);
                    if (option.type == 74) lane->begin_guard();
                }
                runtime.finish();
                for (auto& context : contexts) context->finish();
            },
            [&] {
                runtime.finish();
                for (auto& context : contexts) context->finish();
            },
            [&] { if (option.type == 74) for (auto* lane : lanes) lane->check_guard(); },
            owned);
    }
    NttPoints points(runtime, option, work.chain, work.entries);
    const auto initial = calibration_state(option, work);
    points.initialize(initial);
    const std::vector<Word> state(initial.begin(), initial.begin() + points.state_slots() * points.plane_words());
    const bool tiled = points.prepare_columns(columns);
    if (option.prpll_edwards_double_group && !points.fuses_prpll_doubling())
        throw std::invalid_argument("OpenCL PRPLL fused doubling is unavailable for this plan");
    if (option.type == 74 && option.point_tile && option.batch == 1 && work.chain == NttChain::EdwardsNaf2XY &&
        !points.uses_prpll_point())
        throw std::invalid_argument("OpenCL PRPLL resident coordinates are unavailable for this plan");
    return time_steps(option.batch, repeats, group_ms, columns, profiling_queue(runtime), [&](size_t n) {
        for (size_t i = 0; i < n;) {
            const auto cursor = i % columns.size();
            if (tiled || work.chain != NttChain::Ladder) {
                const auto slice = std::min({n - i, columns.size() - cursor, size_t(64)});
                if (tiled) points.submit_slice(unsigned(cursor), unsigned(slice));
                else points.edwards(columns, unsigned(cursor), unsigned(slice));
                i += slice;
            } else {
                points.ladder(columns[cursor] != 0);
                ++i;
            }
        }
    }, [&] {
        points.restore(state);
        if (option.type == 74) points.begin_arithmetic_guard();
        runtime.finish();
    }, [&] { runtime.finish(); },
    [&] { if (option.type == 74) points.check_arithmetic_guard(); },
    [&] { return runtime.memory().live_bytes; });
}

void print_sample(const Work& work, const MersenneOptions& plan, const Sample& s, const char* source) {
    std::cout << "stage1_opencl_ntt: p=" << work.exponent << " type=" << plan.type
              << " length=" << plan.length << " bpw=" << plan.digit_bits
              << " batch=" << plan.batch << " tile=" << plan.transform.tile_bits
              << " wg=" << plan.transform.work_group << " radix4=" << plan.transform.radix4
              << " split=" << plan.transform.split_multiply << " fused_pack=" << plan.fused_pack
              << " fused_carry=" << plan.fused_carry
              << " fused_product=" << plan.fused_product << " grouped_global=" << plan.grouped_global
              << " point_tile=" << plan.point_tile
              << " prpll_quad=" << (plan.prpll_edwards_double_group != 0)
              << " prpll_double_group=" << plan.prpll_edwards_double_group
              << " fused_edwards=" << plan.fused_edwards << " fused_edwards_point=" << plan.fused_edwards_point
              << " crt_double_shared=" << plan.crt_double_shared
              << " pfa5=" << plan.radix5_pfa
              << " iterations_per_s=" << s.rate
              << " bytes=" << s.bytes << " source=" << source;
    if (!plan.prpll_fft.empty()) std::cout << " fft=" << plan.prpll_fft;
    if (!plan.prpll_uses.empty()) std::cout << " uses=\"" << plan.prpll_uses << '"';
    if (s.block_steps)
        std::cout << " sampled_columns=" << s.block_steps << " sampled_additions=" << s.block_additions
                  << " blocks_per_group=" << s.blocks_per_group << " actual_ms=" << s.actual_ms << " target_ms=" << s.group_ms
                  << " timing=" << (s.device_timed ? "device" : "host");
    std::cout << '\n';
}

struct Choice {
    MersenneOptions plan;
    Sample sample;
};

Choice best_cached(const Runtime& runtime, const Stage1NttOptions& base, const Work& work,
        const std::string& device, const Samples& samples, unsigned batch) {
    Choice best;
    const auto prefix = scope_key(device, work, batch);
    const auto first = samples.lower_bound(prefix);
    if (first == samples.end() || first->first.compare(0, prefix.size(), prefix)) return best;
    for (const auto type : types(base, work.chain, {})) {
        const auto pm1 = work.chain == NttChain::Pm1;
        const auto sizes = base.length ? std::vector<unsigned>{base.length} : lengths(type, pm1);
        for (const auto length : sizes) {
            if (work.exponent > capacity(type, length, base.bpw, pm1)) continue;
            for (const auto& plan : plans(runtime, base, work, batch, type, length, true)) {
                const auto it = samples.find(sample_key(device, work, plan));
                if (it != samples.end() && it->second.bytes <= runtime.memory().budget_bytes &&
                    it->second.better_than(best.sample))
                    best = {plan, it->second};
            }
        }
    }
    return best;
}
} // namespace

std::optional<MersenneOptions> cached_prp_plan(const Runtime& runtime, const Stage1NttOptions& options,
        unsigned exponent, unsigned type, unsigned limit) try {
    if (options.tune_file.empty()) return {};
    const auto device = tune_device_key(runtime.device());
    const Work work{exponent, 0, NttChain::Pm1, 0};
    // A PRP square has no B1. Normalize only this field in validated keys,
    // retaining the exact device, exponent, chain, batch and variant.
    const auto prefix = toml_string(device) + '/' + std::to_string(exponent) + '/';
    Samples matches;
    for (const auto& [key, sample] : load(options.tune_file)) {
        if (key.compare(0, prefix.size(), prefix)) continue;
        const auto suffix = key.find('/', prefix.size());
        constexpr std::string_view pm1 = "/\"pm1\"/0/";
        if (key.compare(suffix, pm1.size(), pm1)) continue;
        auto& prior = matches[prefix + '0' + key.substr(suffix)];
        if (sample.better_than(prior)) prior = sample;
    }
    if (matches.empty()) return {};
    auto base = options;
    base.opencl_pm1_auto = false;
    std::map<unsigned, Choice> choices;
    NttBatchRates rates;
    for (unsigned batch = 1; batch <= limit; ++batch) {
        Choice best;
        for (unsigned candidate : {71u, 74u}) {
            if (type && type != candidate) continue;
            base.type_pm1 = candidate;
            const auto choice = best_cached(runtime, base, work, device, matches, batch);
            if (choice.sample.better_than(best.sample)) best = choice;
        }
        if (best.sample.rate > 0) {
            rates.add(batch, best.sample.rate, best.sample.timing());
            choices.emplace(batch, std::move(best));
        }
    }
    const auto choice = choose_ntt_batch(rates, base, limit);
    if (choices.count(choice.batch)) return choices.at(choice.batch).plan;
    return {};
} catch (const std::exception& e) {
    std::cerr << "OpenCL PRP tune read: " << e.what() << '\n';
    return {};
}

std::size_t count_ntt_tune_rows(const std::string& profile) {
    return read_section(profile).samples.size();
}

ecm_opencl::ntt::Options ntt_runtime_options(const Stage1Options& opts) {
    const auto& exec = opts.execution;
    const auto devices = ecm_opencl::ntt::devices();
    if (exec.device_index < 0 || size_t(exec.device_index) >= devices.size())
        throw std::invalid_argument("OpenCL Stage1 device index unavailable");
    const auto index = size_t(exec.device_index);
    const Word limit = devices[index].global_bytes / 2;
    Options result;
    result.device = index;
    result.budget_bytes = exec.ntt.memory_mib ? std::min(limit, Word(exec.ntt.memory_mib) << 20) : limit;
    result.profiling = false;
    result.resource_root = (fs::u8path(cgbn::opencl::stage1_resource_root()) / "ntt").u8string();
    return result;
}

MersenneOptions select_ntt_plan(Runtime& runtime, const Stage1Options& opts, unsigned exponent,
        unsigned curves, NttChain chain, unsigned entries, double b1, const std::vector<int16_t>& naf) {
    const auto& base = opts.execution.ntt;
    const Work work{exponent, entries, chain, uint64_t(b1)};
    const auto device = tune_device_key(runtime.device());
    const auto report = [&](const MersenneOptions& plan, const char* source) {
        if (!opts.execution.ntt_report_selection) return;
        std::cout << "OpenCL NTT plan: p=" << exponent << " type=" << plan.type
                  << " length=" << plan.length << " batch=" << plan.batch
                  << " source=" << source << '\n';
    };
    try {
        auto best = best_cached(runtime, base, work, device, load(base.tune_file), curves);
        if (best.sample.rate > 0) {
            if (opts.execution.ntt_diagnostics) print_sample(work, best.plan, best.sample, "cache");
            report(best.plan, "cache");
            return best.plan;
        }
    } catch (const std::exception& error) {
        std::cerr << "OpenCL Stage1 tune read: " << error.what() << '\n';
    }
    std::vector<MersenneOptions> candidates;
    for (const auto type : types(base, chain, {})) {
        if (base.automatic() && type == 71 && exponent <= stage1_ntt_max_exponent && !candidates.empty()) continue;
        if (base.automatic() && type == 21) continue;
        const auto options = plans(runtime, base, work, curves, type, 0, false);
        candidates.insert(candidates.end(), options.begin(), options.end());
    }
    if (candidates.empty()) throw std::invalid_argument("no OpenCL Stage1 NTT shape fits the configured exponent and plan");
    if (chain == NttChain::Pm1 || !base.runtime_enabled || candidates.size() == 1) {
        report(candidates.front(), "default");
        return candidates.front();
    }

    Samples sampled;
    Choice best{candidates.front(), {}};
    const auto schedule = naf.empty() ? make_columns(work.b1, 0).digits : sample_columns(naf).short_naf();
    for (const auto& candidate : candidates) {
        if (ecm_stage1_stop_requested()) break;
        try {
            const auto sample = measure(runtime, candidate, work, schedule, 1, 8, base.window);
            sampled.emplace(sample_key(device, work, candidate), sample);
            if (sample.rate > best.sample.rate) best = {candidate, sample};
        } catch (const std::exception& error) {
            if (opts.execution.ntt_diagnostics) std::cerr << "OpenCL Stage1 tune candidate: " << error.what() << '\n';
        }
    }
    if (best.sample.rate > 0 && opts.execution.ntt_diagnostics)
        print_sample(work, best.plan, best.sample, "runtime");
    try {
        persist(base.tune_file, sampled);
    } catch (const std::exception& error) {
        std::cerr << "OpenCL Stage1 tune write: " << error.what() << '\n';
    }
    report(best.plan, best.sample.rate > 0 ? "runtime" : "default");
    return best.plan;
}

unsigned select_ntt_batch(Runtime& runtime, const Stage1Options& opts, unsigned exponent,
        unsigned available, NttChain chain, unsigned entries, double b1, std::string* selection) {
    const auto& base = opts.execution.ntt;
    const bool pm1 = chain == NttChain::Pm1;
    const unsigned limit = std::min(pm1 ? base.pm1_batch_limit() : base.max_batch, available);
    const unsigned fallback = pm1 ? std::min(limit, 1u) : limit;
    if (!limit) return 0;
    NttBatchRates rates;
    if ((limit > 1 || !base.batch_policy.legacy()) && !base.tune_file.empty()) try {
        const Work work{exponent, entries, chain, uint64_t(b1)};
        const auto device = tune_device_key(runtime.device());
        const auto samples = load(base.tune_file);
        if (!samples.empty())
            for (unsigned batch = 1; batch <= limit; ++batch) {
                const auto sample = best_cached(runtime,base,work,device,samples,batch).sample;
                rates.add(batch,sample.rate,sample.timing());
            }
    } catch (const std::exception& error) {
        std::cerr << "OpenCL Stage1 batch tune read: " << error.what() << '\n';
    }
    const auto choice = choose_ntt_batch(rates,base,limit);
    const auto batch = choice.batch ? choice.batch : fallback;
    const auto details = choice.details(base) + rates.evidence(batch);
    if (selection) *selection = details;
    else ecm_ts_fprintf(stdout,"stage1_ntt_batch_selection: source=%s p=%u remaining=%u batch=%u capacity=%u%s\n",
        choice.rate ? "tune" : "default",exponent,available,batch,limit,details.c_str());
    return batch;
}

unsigned select_ntt_window(Runtime& runtime, const Stage1Options& opts, unsigned p, unsigned available, double b1) {
    const auto& exec = opts.execution;
    if (exec.naf_w > 0) return unsigned(exec.naf_w);
    const auto& ntt = exec.ntt;
    const auto fallback = ntt.edwards_crt_type() || ntt.edwards_prpll_type() ? 6u : 0u;
    try {
        const auto samples = load(ntt.tune_file);
        if (samples.empty()) return fallback;
        const auto device = tune_device_key(runtime.device());
        const auto chain = exec.edwards_doubling.value_or(1) ? NttChain::EdwardsNaf2XY : NttChain::EdwardsNaf;
        const auto limit = std::min(available, ntt.max_batch);
        NttBatchRates rates;
        std::map<unsigned,unsigned> windows;
        double peak = 0;
        unsigned chosen = fallback;
        for (unsigned window = 2; window <= 12; ++window) {
            if (exec.naf_memory_mb && Word((p + 31) / 32) * 8 * 4 * (1u << (window - 2)) >
                Word(exec.naf_memory_mb) * 1000000) continue;
            const Work work{p, 1u << (window - 2), chain, uint64_t(b1)};
            for (unsigned batch = 1; batch <= limit; ++batch) {
                const auto candidate = best_cached(runtime, ntt, work, device, samples, batch);
                if (candidate.sample.rate > 0 && (!rates.rows.count(batch) || candidate.sample.rate > rates.rows.at(batch))) {
                    rates.add(batch,candidate.sample.rate);
                    windows[batch] = window;
                }
                if (candidate.sample.rate <= peak) continue;
                peak = candidate.sample.rate;
                chosen = window;
            }
        }
        if (!ntt.batch_policy.legacy()) {
            const auto choice = choose_ntt_batch(rates,ntt,limit);
            if (choice.rate) return windows.at(choice.batch);
        }
        return chosen;
    } catch (const std::exception& error) {
        std::cerr << "OpenCL Stage1 NAF tune read: " << error.what() << '\n';
        return fallback;
    }
}

int tune_ntt(const Stage1Options& opts, double b1, const NttTuneGrid& grid, bool exhaustive, unsigned seconds,
        void (*compact_progress)(const std::string&)) {
    try {
        if (grid.reselect) throw std::invalid_argument("ntt,reselect requires CUDA");
        if (!std::isfinite(b1) || b1 < 2 || b1 > double(ecm_stage1::max_b1))
            throw std::invalid_argument("OpenCL Stage1 tune B1 must be in 2..2^53");
        const bool edwards = !grid.pm1 && opts.execution.selection.curve == CurveModel::Edwards;
        if (!edwards && (grid.naf.first || (!grid.pm1 && opts.execution.selection.gpu_param != 0)))
            throw std::invalid_argument("OpenCL NTT tune requires Edwards or Montgomery PARAM0");
        auto runtime_options = ntt_runtime_options(opts);
        runtime_options.profiling = true;
        Runtime runtime(runtime_options);
        const auto& base = opts.execution.ntt;
        const auto device = tune_device_key(runtime.device());
        const auto cached = grid.force ? Samples{} : load(base.tune_file);
        Samples measured;
        auto windows = edwards ? std::vector<unsigned>{6, 8, 10, 12} : std::vector<unsigned>{0};
        if (edwards && grid.naf.first) {
            windows.clear();
            for (unsigned w = grid.naf.first; w <= grid.naf.last; ++w) windows.push_back(w);
        } else if (edwards && opts.execution.naf_w > 0) windows = {unsigned(opts.execution.naf_w)};
        const unsigned limit = std::min(grid.batch.last, grid.pm1 ? base.pm1_batch_limit() : base.max_batch);
        if (grid.batch.first > limit) throw std::invalid_argument("OpenCL tune batch exceeds ntt_max_batch");
        std::vector<unsigned> batches;
        if (grid.batch_explicit || exhaustive) {
            for (unsigned batch = grid.batch.first; batch <= limit; ++batch) batches.push_back(batch);
        } else {
            for (unsigned batch = grid.batch.first; batch < limit; batch *= 2) batches.push_back(batch);
            batches.push_back(limit);
        }
        const auto deadline = seconds ? Clock::now() + std::chrono::seconds(seconds) : Clock::time_point::max();
        const auto stopped = [&]() { return ecm_stage1_stop_requested() || Clock::now() >= deadline; };
        unsigned successful = 0;
        std::string last_candidate_error;
        for (const auto window : windows) {
            const auto chain = grid.pm1 ? NttChain::Pm1 : !window ? NttChain::Ladder :
                opts.execution.edwards_doubling.value_or(1) ? NttChain::EdwardsNaf2XY : NttChain::EdwardsNaf;
            const auto entries = window ? 1u << (window - 2) : 0;
            const auto columns = make_columns(uint64_t(b1), window);
            const auto prpll_columns = window ? columns.short_naf() : std::vector<int16_t>{};
            std::set<std::tuple<unsigned, unsigned, unsigned>> tasks;
            for (const auto type : types(base, chain, grid)) {
                if (grid.exp.first && grid.exp.first == grid.exp.last && !base.length && !grid.length.first)
                    tasks.emplace(grid.exp.first, type, 0);
                else for (const auto length : lengths(type, grid.pm1)) {
                    if ((base.length && base.length != length) || !grid.length.contains(length)) continue;
                    const auto cap = capacity(type, length, base.bpw, grid.pm1);
                    const bool prpll = is_prpll_type(type);
                    const auto sample = prpll ? std::min(cap, prpll_sample(length)) : cap;
                    const auto width = grid.exp.first ? std::min(grid.exp.last, cap) : sample;
                    if (width >= stage1_ntt_min_exponent && grid.exp.contains(width))
                        tasks.emplace(width, type, length);
                }
            }
            for (const auto& [exponent, type, length] : tasks) {
                if (stopped()) break;
                const Work work{exponent, entries, chain, uint64_t(b1)};
                const auto pm1_columns = grid.pm1 ? make_columns(uint64_t(b1), 0, exponent).digits : std::vector<int16_t>{};
                const auto& schedule = grid.pm1 ? pm1_columns :
                    (window && is_prpll_type(type)) ? prpll_columns : columns.digits;
                std::map<unsigned, Choice> winners;
                auto settings = base;
                if (grid.find_percent) settings.batch_target_percent = grid.find_percent;
                NttBatchRates rates;
                NttBatchSearch search;
                // A policy change can move the boundary past a previously tested
                // island. Keep its fine samples even if this run never probes it.
                if (!settings.batch_policy.legacy() && !grid.batch_explicit && !exhaustive && !cached.empty()) {
                    for (unsigned b = grid.batch.first; b <= limit && !stopped(); ++b) {
                        if (std::binary_search(batches.begin(),batches.end(),b)) continue;
                        const auto prefix = scope_key(device,work,b);
                        const auto first = cached.lower_bound(prefix);
                        if (first == cached.end() || first->first.compare(0,prefix.size(),prefix)) continue;
                        Choice best;
                        for (const auto& plan : plans(runtime,base,work,b,type,length,true)) {
                            const auto old = cached.find(sample_key(device,work,plan));
                            if (old == cached.end()) continue;
                            const auto& sample = old->second;
                            if (sample.repeats >= grid.fine_repeats && sample.group_ms >= grid.group_ms &&
                                sample.bytes <= runtime.memory().budget_bytes && sample.better_than(best.sample))
                                best = {plan,sample};
                        }
                        if (best.sample.rate > 0) {
                            rates.add(b,best.sample.rate,best.sample.timing());
                            winners.emplace(b,std::move(best));
                        }
                    }
                }
                const auto verify = [&](Choice& best) {
                    const auto batch = best.plan.batch;
                    double spread = 0;
                    const auto extra = stabilize_ntt_sample(best.sample,batch,settings.batch_policy,
                        best.sample.timing(),[&] {
                            return measure(runtime,best.plan,work,schedule,best.sample.repeats,grid.group_ms,base.window);
                        },[](const Sample& s) { return s.rate; },stopped,&spread);
                    if (extra == 2) {
                        best.sample.run_spread = spread;
                        measured[sample_key(device,work,best.plan)] = best.sample;
                        std::cout << "stage1_opencl_ntt_stability: batch=" << batch << " extra_runs=2 run_spread_pct="
                                  << 100*spread << " iter_per_s=" << best.sample.rate << '\n';
                    }
                };
                std::optional<Choice> baseline_alternative;
                std::size_t anchor = 0;
                while (!stopped()) {
                    const bool refining = anchor == batches.size();
                    // Compare the cold baseline with two post-sweep runs before using it
                    // as the denominator. Short OpenCL probes can precede the clock ramp.
                    if (refining && baseline_alternative) {
                        auto& single = winners.at(1);
                        verify(single);
                        if (baseline_alternative->sample.better_than(single.sample)) single = *baseline_alternative;
                        rates.rows.erase(1);
                        rates.add(1,single.sample.rate,single.sample.timing());
                        baseline_alternative.reset();
                        if (stopped()) break;
                    }
                    if (refining && (grid.batch_explicit || exhaustive)) break;
                    const auto batch = refining ? search.next(rates,settings) : batches[anchor++];
                    if (!batch) break;
                    if (refining)
                        std::cout << "stage1_opencl_ntt_adaptive: p=" << exponent << " naf=" << window
                                  << " batch=" << batch << '\n';
                    auto candidates = plans(runtime, base, work, batch, type, length, true);
                    if (opts.execution.ntt_diagnostics) {
                        std::cout << "stage1_opencl_ntt_batch: p=" << exponent << " type=" << type
                                  << " length=" << (candidates.empty() ? length : candidates.front().length)
                                  << " naf=" << window << " batch=" << batch
                                  << " plans=" << candidates.size() << '\n';
                    }
                    Choice best, runner_up;
                    bool best_reused = false;
                    auto last_update = Clock::time_point::min();
                    const auto report_progress = [&](const MersenneOptions& plan, const char* phase, size_t index, size_t count) {
                        std::ostringstream progress;
                        progress << "p=" << work.exponent << " type=" << plan.type << " length=" << plan.length
                                 << " naf=" << window << " batch=" << plan.batch << "  " << phase << ' ' << index << '/' << count;
                        compact_progress(progress.str());
                    };
                    size_t index = 0;
                    for (const auto& candidate : candidates) {
                        if (stopped()) break;
                        if (compact_progress) {
                            const auto now = Clock::now();
                            if (++index == 1 || now >= last_update + std::chrono::milliseconds(250)) {
                                report_progress(candidate, exhaustive ? "fine" : "coarse", index, candidates.size());
                                last_update = now;
                            }
                        }
                        const auto repeats = exhaustive ? grid.fine_repeats : grid.coarse_repeats;
                        const auto key = sample_key(device, work, candidate);
                        try {
                            const auto old = cached.find(key);
                            const bool reused = old != cached.end() && old->second.repeats >= repeats &&
                                old->second.group_ms >= grid.group_ms && old->second.bytes <= runtime.memory().budget_bytes;
                            const auto sample = reused ? old->second :
                                measure(runtime, candidate, work, schedule, repeats, grid.group_ms, base.window);
                            if (!reused) {
                                measured[key] = sample;
                                if (opts.execution.ntt_diagnostics) print_sample(work, candidate, sample, "candidate");
                            }
                            if (sample.better_than(best.sample)) {
                                runner_up = best;
                                best = {candidate, sample};
                                best_reused = reused;
                            } else if (sample.better_than(runner_up.sample)) runner_up = {candidate,sample};
                        } catch (const std::exception& error) {
                            if (opts.execution.ntt_diagnostics)
                                std::cerr << "OpenCL Stage1 tune candidate: " << error.what() << '\n';
                            if (compact_progress) last_candidate_error = error.what();
                        }
                    }
                    if (best.sample.rate <= 0) continue;
                    if (!stopped() && grid.fine_repeats > best.sample.repeats) {
                        const auto key = sample_key(device, work, best.plan);
                        const auto old = cached.find(key);
                        if (old != cached.end() && old->second.repeats >= grid.fine_repeats &&
                            old->second.group_ms >= grid.group_ms && old->second.bytes <= runtime.memory().budget_bytes) {
                            best.sample = old->second;
                            best_reused = true;
                        } else {
                            if (compact_progress) report_progress(best.plan, "fine", 1, 1);
                            best.sample = measure(runtime, best.plan, work, schedule, grid.fine_repeats, grid.group_ms,
                                                  base.window);
                            best_reused = false;
                            measured[key] = best.sample;
                        }
                    }
                    // A fine measurement may be slower than its pilot. Re-rank the
                    // stored rates just like the production reader.
                    if (!best_reused && best.sample.repeats >= grid.fine_repeats &&
                        best.sample.repeats > 1 && !settings.batch_policy.legacy()) {
                        if (batch == 1) baseline_alternative = runner_up;
                        else verify(best);
                    }
                    if (!(batch == 1 && baseline_alternative) && runner_up.sample.better_than(best.sample))
                        best = runner_up;
                    rates.add(batch,best.sample.rate,best.sample.timing());
                    if (compact_progress) {
                        std::ostringstream result;
                        result << "p=" << exponent << " type=" << type << " length=" << best.plan.length
                               << " naf=" << window << " batch=" << batch << " bpw=" << best.plan.digit_bits
                               << " tile=" << best.plan.transform.tile_bits << " wg=" << best.plan.transform.work_group
                               << "  " << std::fixed << std::setprecision(1) << best.sample.rate << " iter/s\n";
                        std::cout << result.str();
                    } else {
                        print_sample(work, best.plan, best.sample, grid.force ? "force" : "tune");
                    }
                    winners.emplace(batch, best);
                    ++successful;
                }
                if (winners.empty()) continue;
                const auto best = std::max_element(winners.begin(), winners.end(),
                    [](const auto& a, const auto& b) { return a.second.sample.rate < b.second.sample.rate; });
                const unsigned percent = grid.find_percent ? grid.find_percent : base.batch_target_percent;
                const auto selected = std::find_if(winners.begin(), winners.end(), [&](const auto& item) {
                    return item.second.sample.rate >= best->second.sample.rate * percent / 100;
                });
                const auto choice = choose_ntt_batch(rates,settings);
                std::ostringstream summary;
                summary << (compact_progress ? "" : "stage1_opencl_ntt_best: ")
                        << "p=" << exponent << " type=" << type
                        << " length=" << best->second.plan.length << " naf=" << window
                        << " best_batch=" << best->first;
                if (compact_progress)
                    summary << "  " << std::fixed << std::setprecision(1) << best->second.sample.rate << " iter/s";
                summary << " target_percent=" << percent << " target_batch=" << selected->first
                        << " selected_batch=" << choice.batch << choice.details(settings) << rates.evidence(choice.batch) << '\n';
                std::cout << summary.str();
                persist(base.tune_file, measured);
                measured.clear();
            }
        }
        if (ecm_stage1_stop_requested()) return 1;
        if (!successful) throw std::runtime_error(last_candidate_error.empty() ? "no OpenCL Stage1 NTT candidate completed" :
            "no OpenCL Stage1 NTT candidate completed: " + last_candidate_error);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "OpenCL Stage1 NTT tune: " << error.what() << '\n';
        return 1;
    }
}

} // namespace ecm_opencl_stage1
