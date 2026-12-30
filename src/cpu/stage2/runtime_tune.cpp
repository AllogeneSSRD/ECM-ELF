#include "runtime_tune.h"
#include "gwpoly.h"

#include "../../common/tune/sections.h"
#include "../../common/tune/tune_comments.h"
#include "../../common/tune/tune_matrix_text.h"
#include "ecm/integer.h"
#include "ecm/io/results.h"
#include "ecm/platform/program_version.h"
#include "io/config_format.h"
#include "io/tune_file.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace ecm_cpu_tune {
CpuIdentity cpu_identity(std::string_view description) {
    constexpr std::string_view marker = " supported:";
    const auto at = description.find(marker);
    if (at == description.npos) return {std::string(description), {}};
    return {std::string(description.substr(0, at)),
            ecm_config::trim(std::string(description.substr(at + marker.size())))};
}

namespace {
namespace fs = std::filesystem;
namespace json = ecm_results::json;
using namespace ecm_stage2::tune;
constexpr std::size_t max_row_bytes = 16 * 1024;
constexpr uint64_t max_repeats = 1000;
constexpr unsigned row_cpu_format = 2;
constexpr unsigned legacy_host_format = 3;
constexpr unsigned v4_format = 4;
constexpr unsigned format = 5;
constexpr const char* v4_columns[] = {
    "threads", "fft_length", "max_exponent", "backend",
    "b1", "b2", "d", "p", "eds_length", "eds_lanes", "planned_mib", "best_seconds", "version",
    "fft_impl", "eds_cache", "updated_at", "f_tree_splits", "gw_version", "modulus_mode", "polymult_isa",
    "tested_min", "tested_max",
    "mean_seconds", "repeats", "stddev_seconds",
};
constexpr const char* columns[] = {
    "threads", "fft_length", "max_exponent", "backend",
    "b1", "b2", "d", "p", "eds_length", "eds_lanes", "planned_mib", "best_seconds",
    "curve_workers", "slot_seconds",
    "version", "fft_impl", "eds_cache", "updated_at", "f_tree_splits", "gw_version", "modulus_mode", "polymult_isa",
    "tested_min", "tested_max",
    "mean_seconds", "repeats", "stddev_seconds",
};
constexpr const char* v5_trailing_columns[] = {
    "threads", "fft_length", "max_exponent", "backend",
    "b1", "b2", "d", "p", "eds_length", "eds_lanes", "planned_mib", "best_seconds", "version",
    "fft_impl", "eds_cache", "updated_at", "f_tree_splits", "gw_version", "modulus_mode", "polymult_isa",
    "tested_min", "tested_max",
    "mean_seconds", "repeats", "stddev_seconds",
    "curve_workers", "slot_seconds",
};
constexpr const char* legacy_columns[] = {
    "threads", "gw_version", "modulus_mode", "polymult_isa", "fft_length",
    "max_exponent", "b1", "b2", "d", "p", "f_tree_splits", "planned_mib",
    "repeats", "mean_seconds", "stddev_seconds", "tested_min", "tested_max", "version", "updated_at",
};

struct Row {
    Key key;
    Candidate plan;
    uint64_t repeats = 0, tested_min = 0, tested_max = 0;
    double best_seconds = 0, mean_seconds = 0, stddev_seconds = 0, slot_seconds = 0;
    std::string version, updated_at;
};

auto cpu_scope(const CpuIdentity& cpu) {
    return std::tie(cpu.name, cpu.supported);
}

auto scope(const Key& key, const Candidate& plan) {
    return std::tuple_cat(cpu_scope(key.cpu), std::tie(plan.fft_length, key.layout.threads, key.layout.smt_extra,
                    key.curve_workers, key.gw_version, key.mersenne, plan.isa, key.b1, key.b2, plan.d,
                    plan.poly_size, plan.f_tree_splits, plan.backend, plan.eds_length,
                    plan.eds_lanes, plan.eds_cache),std::make_tuple(fft_identity(plan.fft_layout)));
}

// The exact plan has already passed current budget and arithmetic checks.
// A larger workspace may imply a different layout. Do not borrow its timing.
bool fits_recorded_workspace(double current, double recorded) {
    return current>0 && std::isfinite(current) && current <= recorded + current * 1e-11;
}

bool matches(const Row& row, const Key& key, const Candidate& plan) {
    return scope(row.key,row.plan)==scope(key,plan) &&
           fits_recorded_workspace(plan.planned_mib,row.plan.planned_mib);
}

bool has_tested_range(const Row& row) {
    return row.tested_min >= 2 && row.tested_min <= row.tested_max;
}

void include_tested_range(Row& row, const Row& sample) {
    if (!has_tested_range(sample)) return;
    const bool known = has_tested_range(row);
    row.tested_min = known ? std::min(row.tested_min, sample.tested_min) : sample.tested_min;
    row.tested_max = known ? std::max(row.tested_max, sample.tested_max) : sample.tested_max;
}

bool valid(const Row& row) {
    const auto& key = row.key;
    const auto& plan = row.plan;
    const auto& threads = key.layout.threads;
    const auto& extra = key.layout.smt_extra;
    return !key.cpu.name.empty() && !key.gw_version.empty() && !plan.isa.empty() &&
           (threads[0] || threads[1]) && threads[0] <= 1024 && threads[1] <= 1024 &&
           key.curve_workers >= 1 && key.curve_workers <= 1024 &&
           (threads[0] ? extra[0] < threads[0] : !extra[0]) &&
           (threads[1] ? extra[1] < threads[1] : !extra[1]) &&
           key.b1 && key.b2 > key.b1 && plan.d >= 6 && plan.d % 2 == 0 &&
           plan.poly_size && plan.fft_length &&
           (plan.backend==Backend::gwpoly ? plan.d<=20000000 && plan.f_tree_splits<64 && !plan.eds_length &&
                                            !plan.eds_lanes && !plan.eds_cache :
              plan.d<=INT32_MAX && plan.d%4==2 && !plan.f_tree_splits && plan.eds_length>=4 &&
              plan.eds_length<=ecm_gwpoly::eds_max_length && ecm_gwpoly::valid_eds_lanes(plan.eds_lanes) &&
              plan.eds_cache<=1) &&
           std::isfinite(plan.planned_mib) && plan.planned_mib > 0 &&
           std::isfinite(row.best_seconds) && row.best_seconds > 0 &&
           std::isfinite(row.slot_seconds) && row.slot_seconds > 0 &&
           row.repeats && row.repeats <= max_repeats && std::isfinite(row.mean_seconds) &&
           row.mean_seconds > 0 && std::isfinite(row.stddev_seconds) && row.stddev_seconds >= 0;
}

template<class Number>
Number number(const json::Value& cell) {
    Number value{};
    const auto begin = cell.scalar.data();
    const auto end = begin + cell.scalar.size();
    if (cell.type != 'd') throw std::runtime_error("invalid CPU Stage2 tune number");
    const auto result = std::from_chars(begin, end, value);
    if (result.ec != std::errc() || result.ptr != end)
        throw std::runtime_error("invalid CPU Stage2 tune number");
    return value;
}

uint64_t tested_width(const json::Value& cell) {
    uint64_t width = 0;
    if (cell.type != 'd') return 0;
    const auto end = cell.scalar.data() + cell.scalar.size();
    const auto parsed = std::from_chars(cell.scalar.data(), end, width);
    return parsed.ec == std::errc{} && parsed.ptr == end ? width : 0;
}

std::string string(const json::Value& cell) {
    if (cell.type != 's') throw std::runtime_error("invalid CPU Stage2 tune string");
    return cell.scalar;
}

ThreadCounts counts(const json::Value& cell) {
    if (cell.type != 'a' || cell.items.size() != 2)
        throw std::runtime_error("invalid CPU Stage2 thread pair");
    return {number<unsigned>(cell.items[0]), number<unsigned>(cell.items[1])};
}

std::vector<std::string_view> column_names(bool cpu_in_row) {
    if (!cpu_in_row) return {std::begin(legacy_columns), std::end(legacy_columns)};
    std::vector<std::string_view> names{"cpu", "threads", "gw_version", "modulus_mode", "fft_length",
                                       "fft_layout", "polymult_isa"};
    names.insert(names.end(), std::begin(legacy_columns) + 5, std::end(legacy_columns));
    return names;
}

Row decode_legacy(const std::vector<json::Value>& cells, bool with_smt, bool with_fft, bool with_backend, bool with_lane_plan,
           bool cpu_in_row, const CpuIdentity& cpu) {
    if (cells.size() != std::size(legacy_columns) + with_smt + with_fft + (with_backend?4:0) + with_lane_plan + (cpu_in_row ? 2 : 0))
        throw std::runtime_error("invalid CPU Stage2 tune row size");
    Row row;
    std::size_t i = 0;
    const auto u = [&] { return number<uint64_t>(cells[i++]); };
    const auto s = [&] { return string(cells[i++]); };
    const auto real = [&] { return number<double>(cells[i++]); };
    row.key.cpu = cpu_in_row ? cpu_identity(s()) : cpu;
    row.key.layout.threads = counts(cells[i++]);
    row.key.gw_version = s();
    const auto mode = s();
    if (mode != "mersenne" && mode != "general") throw std::runtime_error("invalid CPU Stage2 modulus mode");
    row.key.mersenne = mode == "mersenne";
    if (cpu_in_row) {
        row.plan.fft_length = u();
        (void)s();  // V2 stored the human-readable coefficient FFT description.
        row.plan.isa = s();
    } else {
        row.plan.isa = s();
        row.plan.fft_length = u();
    }
    row.plan.max_exponent = u();
    row.key.b1 = u();
    row.key.b2 = u();
    row.plan.d = u();
    row.plan.poly_size = u();
    row.plan.f_tree_splits = number<unsigned>(cells[i++]);
    row.plan.planned_mib = real();
    row.repeats = u();
    row.mean_seconds = real();
    row.best_seconds = row.mean_seconds;
    row.stddev_seconds = real();
    row.tested_min = tested_width(cells[i++]);
    row.tested_max = tested_width(cells[i++]);
    row.version = s();
    row.updated_at = s();
    if (with_smt) row.key.layout.smt_extra = counts(cells[i++]);
    if (with_fft) {
        const auto implementation=s();
        if (!implementation.empty()) row.plan.fft_layout=", tune_impl="+implementation;
    }
    if(with_backend) {
        const auto backend=s();
        if(backend=="eds-gw")row.plan.backend=Backend::eds_gw;
        else if(backend!="gwpoly")throw std::runtime_error("invalid CPU Stage2 backend");
        row.plan.eds_length=u();
        row.plan.eds_lanes=number<unsigned>(cells[i++]);
        row.plan.eds_cache=number<unsigned>(cells[i++]);
    }
    row.key.curve_workers = 1;
    row.slot_seconds = row.best_seconds;
    return row;
}

enum class RowLayout { v4, v5, v5_trailing };

Row decode(const std::vector<json::Value>& cells,bool with_smt,RowLayout layout,const CpuIdentity& cpu) {
    const std::size_t base_size = layout == RowLayout::v4 ? std::size(v4_columns) : std::size(columns);
    if(cells.size()!=base_size+with_smt)throw std::runtime_error("invalid CPU Stage2 tune row size");
    Row row;
    std::size_t i=0;
    const auto u=[&] {return number<uint64_t>(cells[i++]);};
    const auto s=[&] {return string(cells[i++]);};
    const auto real=[&] {return number<double>(cells[i++]);};
    row.key.cpu=cpu;
    row.key.layout.threads=counts(cells[i++]);
    auto& plan=row.plan;
    plan.fft_length=u();
    plan.max_exponent=u();
    const auto backend=s();
    if(backend=="eds-gw")plan.backend=Backend::eds_gw;
    else if(backend!="gwpoly")throw std::runtime_error("invalid CPU Stage2 backend");
    row.key.b1=u();
    row.key.b2=u();
    plan.d=u();
    plan.poly_size=u();
    plan.eds_length=u();
    plan.eds_lanes=number<unsigned>(cells[i++]);
    plan.planned_mib=real();
    row.best_seconds=real();
    if(layout==RowLayout::v5) {
        row.key.curve_workers=number<unsigned>(cells[i++]);
        row.slot_seconds=real();
    }
    row.version=s();
    const auto implementation=s();
    if(!implementation.empty())plan.fft_layout=", tune_impl="+implementation;
    plan.eds_cache=number<unsigned>(cells[i++]);
    row.updated_at=s();
    plan.f_tree_splits=number<unsigned>(cells[i++]);
    row.key.gw_version=s();
    const auto mode=s();
    if(mode!="mersenne" && mode!="general")throw std::runtime_error("invalid CPU Stage2 modulus mode");
    row.key.mersenne=mode=="mersenne";
    plan.isa=s();
    row.tested_min=tested_width(cells[i++]);
    row.tested_max=tested_width(cells[i++]);
    row.mean_seconds=real();
    row.repeats=u();
    row.stddev_seconds=real();
    if(layout==RowLayout::v5_trailing) {
        row.key.curve_workers=number<unsigned>(cells[i++]);
        row.slot_seconds=real();
    } else if(layout==RowLayout::v4) {
        row.key.curve_workers=1;
        row.slot_seconds=row.best_seconds;
    }
    if(with_smt)row.key.layout.smt_extra=counts(cells[i++]);
    return row;
}

struct Profile {
    struct Range { std::size_t begin, end; };
    std::vector<Range> sections;
    std::vector<Row> rows;
    unsigned source_format = 0;
    bool legacy_v5_order = false;
};

Profile parse_profile(const std::string& bytes, bool strict = false) {
    Profile result;
    bool cpu_root = false, cpu = false, legacy = false, matrix = false, header = false, closed = false;
    bool with_smt = false, with_fft = false, with_backend = false, with_lane_plan = false;
    RowLayout row_layout = RowLayout::v5;
    CpuIdentity cpu_model;
    const auto check_end = [&] {
        if (strict && cpu && (!matrix || !header || !closed))
            throw std::runtime_error("incomplete CPU Stage2 tune matrix");
    };
    const auto add_row = [&](Row row) {
        if (valid(row)) result.rows.push_back(std::move(row));
        else if (strict) throw std::runtime_error("invalid CPU Stage2 tune row");
    };
    for (std::size_t at = bytes.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0; at < bytes.size();) {
        const auto newline = bytes.find('\n', at);
        const auto end = newline == bytes.npos ? bytes.size() : newline + 1;
        auto line = bytes.substr(at, end - at);
        line = ecm_config::trim(line.substr(0, ecm_config::toml_comment_offset(line)));
        if (is_tune_section(line)) {
            check_end();
            cpu_root = has_tune_header(line, cpu_section);
            cpu = cpu_root || is_cpu_host_section(line);
            legacy = !strict && has_tune_header(line, legacy_cpu_section);
            if (cpu || legacy) result.sections.push_back({at, end});
            matrix = header = closed = with_smt = with_fft = with_backend = with_lane_plan = false;
            cpu_model = {};
        } else if (!line.empty() && (cpu || legacy)) {
            auto& section = result.sections.back();
            section.end = end;
            if (cpu && !closed) {
                const auto equals = line.find('=');
                const auto key = ecm_config::trim(line.substr(0, equals));
                const auto value = equals == line.npos ? std::string{} : ecm_config::trim(line.substr(equals + 1));
                if (!matrix && cpu_root && key == "format") {
                    result.source_format = number<unsigned>(json::parse(value));
                    if (result.source_format != format && result.source_format != v4_format &&
                        result.source_format != legacy_host_format &&
                        result.source_format != row_cpu_format)
                        throw std::runtime_error("unsupported CPU Stage2 tune matrix format");
                } else if (!matrix && key == "cpu") {
                    cpu_model.name = string(json::parse(value));
                } else if (!matrix && key == "supported") {
                    cpu_model.supported = string(json::parse(value));
                } else if (!matrix && key == "matrix") {
                    if (!result.source_format || (result.source_format != row_cpu_format && cpu_model.name.empty()) ||
                        (result.source_format == row_cpu_format && !cpu_root) || value != "[")
                        throw std::runtime_error("invalid CPU Stage2 tune table");
                    matrix = true;
                } else if (matrix && line == "]") {
                    closed = true;
                } else if (matrix && line.size() <= max_row_bytes) {
                    if (line.back() == ',') line.pop_back();
                    try {
                        const auto values = json::parse(line);
                        if (values.type != 'a') throw std::runtime_error("invalid CPU Stage2 tune array");
                        if(result.source_format==format || result.source_format==v4_format) {
                            if(!header) {
                                const auto matches_cols=[&](const char* const* expected,std::size_t size) {
                                    const bool smt=values.items.size()==size+1 && string(values.items.back())=="smt_extra";
                                    if(values.items.size()!=size+smt)return false;
                                    for(std::size_t i=0;i<size;++i)
                                        if(string(values.items[i])!=expected[i])return false;
                                    with_smt=smt;
                                    return true;
                                };
                                if(result.source_format==v4_format) {
                                    if(!matches_cols(v4_columns,std::size(v4_columns)))throw std::runtime_error("invalid tune columns");
                                    row_layout=RowLayout::v4;
                                } else if(matches_cols(columns,std::size(columns))) {
                                    row_layout=RowLayout::v5;
                                } else if(matches_cols(v5_trailing_columns,std::size(v5_trailing_columns))) {
                                    row_layout=RowLayout::v5_trailing;
                                    result.legacy_v5_order=true;
                                } else {
                                    throw std::runtime_error("invalid tune columns");
                                }
                                header=true;
                            } else {
                                add_row(decode(values.items,with_smt,row_layout,cpu_model));
                            }
                            at=end;
                            continue;
                        }
                        const bool cpu_in_row = result.source_format == row_cpu_format;
                        if (!header) {
                            const auto names = column_names(cpu_in_row);
                            auto end=names.size();
                            with_smt = values.items.size()>end && string(values.items[end]) == "smt_extra";
                            end+=with_smt;
                            with_fft = !cpu_in_row && values.items.size()>end && string(values.items[end]) == "fft_impl";
                            end+=with_fft;
                            with_backend=!cpu_in_row && values.items.size()>=end+4 &&
                                string(values.items[end])=="backend" && string(values.items[end+1])=="eds_length" &&
                                string(values.items[end+2])=="eds_lanes" && string(values.items[end+3])=="eds_cache";
                            end+=with_backend?4:0;
                            with_lane_plan=with_backend && values.items.size()==end+1 && string(values.items[end])=="eds_lane_plan";
                            if (values.items.size() != end + with_lane_plan)
                                throw std::runtime_error("invalid tune columns");
                            for (std::size_t i = 0; i < names.size(); ++i)
                                if (string(values.items[i]) != names[i])
                                    throw std::runtime_error("invalid tune columns");
                            header = true;
                        } else {
                            add_row(decode_legacy(values.items, with_smt, with_fft, with_backend, with_lane_plan, cpu_in_row, cpu_model));
                        }
                    } catch (const std::runtime_error&) {
                        if (!header || strict) throw;
                        // A malformed observation does not invalidate the other rows.
                    }
                } else if (strict) throw std::runtime_error("unrecognized CPU Stage2 tune matrix entry");
            } else if (strict) throw std::runtime_error("unexpected content after CPU Stage2 tune matrix");
        }
        at = end;
    }
    check_end();
    return result;
}

std::string real_literal(double value) {
    char buffer[64];
    const auto result = std::to_chars(std::begin(buffer), std::end(buffer), value, std::chars_format::general, 12);
    if (result.ec != std::errc()) throw std::runtime_error("cannot format CPU Stage2 tune number");
    return {buffer, result.ptr};
}

std::string thread_pair(const ThreadCounts& count) {
    return "[" + std::to_string(count[0]) + ", " + std::to_string(count[1]) + "]";
}

void encode_host(std::ostream& out, std::vector<Row>::const_iterator first, std::vector<Row>::const_iterator last) {
    const bool with_smt = std::any_of(first, last, [](const Row& row) {
        return row.key.layout.smt_extra != ThreadCounts{};
    });
    out << "cpu = " << json::quote(first->key.cpu.name) << '\n'
        << "supported = " << json::quote(first->key.cpu.supported) << '\n';
    std::vector<std::vector<std::string>> matrix(1);
    matrix.reserve(static_cast<std::size_t>(last - first) + 1);
    for (const auto* column : columns) matrix.front().push_back(json::quote(column));
    if (with_smt) matrix.front().push_back("\"smt_extra\"");
    for (auto it = first; it != last; ++it) {
        const auto& row = *it;
        const auto& k = row.key;
        const auto& p = row.plan;
        using std::to_string;
        std::vector<std::string> cells{
            thread_pair(k.layout.threads), to_string(p.fft_length), to_string(p.max_exponent),
            json::quote(p.backend==Backend::eds_gw?"eds-gw":"gwpoly"), to_string(k.b1), to_string(k.b2),
            to_string(p.d), to_string(p.poly_size), to_string(p.eds_length), to_string(p.eds_lanes),
            real_literal(p.planned_mib), real_literal(row.best_seconds),
            to_string(k.curve_workers), real_literal(row.slot_seconds),
            json::quote(row.version),
            json::quote(std::string(fft_identity(p.fft_layout))), to_string(p.eds_cache), json::quote(row.updated_at),
            to_string(p.f_tree_splits), json::quote(k.gw_version), json::quote(k.mersenne ? "mersenne" : "general"),
            json::quote(p.isa), to_string(row.tested_min), to_string(row.tested_max),
            real_literal(row.mean_seconds), to_string(row.repeats), real_literal(row.stddev_seconds)
        };
        if (with_smt) cells.push_back(thread_pair(k.layout.smt_extra));
        matrix.push_back(std::move(cells));
    }
    write_aligned_matrix(out, matrix);
}

std::string encode(const std::vector<Row>& rows) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << cpu_section << "\nformat = " << format << '\n';
    std::size_t host = 0;
    for (auto first = rows.begin(); first != rows.end();) {
        const auto last = std::find_if(first, rows.end(), [&](const Row& row) {
            return cpu_scope(row.key.cpu) != cpu_scope(first->key.cpu);
        });
        if (host) out << '\n' << cpu_host_prefix << host << "]\n";
        encode_host(out, first, last);
        first = last;
        ++host;
    }
    return out.str();
}

void write_profile(const ecm_io::TuneFileWriter& writer, std::string bytes, Profile& profile) {
    std::stable_sort(profile.rows.begin(), profile.rows.end(), [](const Row& a, const Row& b) {
        return scope(a.key, a.plan) < scope(b.key, b.plan);
    });
    const auto insertion = profile.sections.empty() ? bytes.size() : profile.sections.front().begin;
    TuneComments comments;
    for (const auto& section : profile.sections)
        comments.capture(std::string_view(bytes).substr(section.begin,section.end-section.begin));
    for (auto it = profile.sections.rbegin(); it != profile.sections.rend(); ++it)
        bytes.erase(it->begin, it->end - it->begin);
    auto matrix = comments.restore(encode(profile.rows));
    if (insertion && !(insertion == 3 && bytes.compare(0, 3, "\xef\xbb\xbf") == 0)) {
        if (bytes[insertion - 1] != '\n') matrix.insert(matrix.begin(), '\n');
        if (insertion < 2 || bytes[insertion - 2] != '\n') matrix.insert(matrix.begin(), '\n');
    }
    bytes.insert(insertion, matrix);
    writer.write(bytes);
}

// Versions of the same observation can overlap. Never sum their counts.
void merge_snapshot(Row& kept, Row& row) {
    const auto memory=std::min(kept.plan.planned_mib,row.plan.planned_mib);
    const auto best = std::min(kept.best_seconds, row.best_seconds);
    const auto best_slot = std::min(kept.slot_seconds, row.slot_seconds);
    const auto ceiling = std::max(kept.plan.max_exponent, row.plan.max_exponent);
    include_tested_range(kept, row);
    // The repeat counts can describe overlapping snapshots of the same observations.
    if (std::tie(row.repeats, row.updated_at) > std::tie(kept.repeats, kept.updated_at)) {
        kept.repeats = row.repeats;
        kept.mean_seconds = row.mean_seconds;
        kept.stddev_seconds = row.stddev_seconds;
        kept.version = std::move(row.version);
        kept.updated_at = std::move(row.updated_at);
    }
    kept.best_seconds = best;
    kept.slot_seconds = best_slot;
    kept.plan.max_exponent = ceiling;
    kept.plan.planned_mib=memory;
}

struct VerifiedPlan { uint64_t ceiling; double mib; };

std::optional<VerifiedPlan> refresh_plan(const Row& row, uint64_t memory_mib, int (*stop)()) {
    const auto& saved = row.plan;
    const bool eds = saved.backend == Backend::eds_gw;
    const auto total_threads = row.key.layout.threads[0] + row.key.layout.threads[1];
    const auto cw = std::max(1u, row.key.curve_workers);
    const auto threads = std::max(1u, total_threads / cw);
    const auto slot_memory_mib = std::max<uint64_t>(1, memory_mib / cw);
    if (row.tested_max > 1000000000 || total_threads > 1024 ||
        (eds ? !ecm_gwpoly::eds_lane_plans_available() : ecm_gwpoly::stage2_abi() < 4))
        return {};

    ecm_gwpoly::Options options;
    options.d = saved.d;
    options.threads = threads;
    options.stop = stop;
    options.tune_candidate_limit = 1;
    options.eds_length = saved.eds_length;
    options.eds_lanes = static_cast<int>(saved.eds_lanes);
    if (!eds && ecm_gwpoly::stage2_abi() >= 5) options.f_tree_splits = saved.f_tree_splits;

    const auto identity = fft_identity(saved.fft_layout);
    const auto* api = identity.empty() ? nullptr : ecm_gwpoly::fft_api();
    unsigned ordinal = 0;
    if (!identity.empty()) {
        const auto slash = identity.rfind('/');
        if (!api || slash == identity.npos || identity.substr(0, slash) != api->build) return {};
        const auto end = identity.data() + identity.size();
        const auto parsed = std::from_chars(identity.data() + slash + 1, end, ordinal);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !ordinal || ordinal > 256) return {};
    }

    const auto replay = [&](uint64_t exponent, uint64_t budget) -> std::optional<VerifiedPlan> {
        options.exponent = exponent;
        options.memory_mib = budget;
        if (api) {
            const ecm_gw_fft_request request{saved.fft_length, exponent, ordinal, threads, 0, 0, stop};
            ecm_gw_fft_sample sample{};
            char error[256]{};
            if (api->measure(&request, &sample, error, sizeof(error)) != 1) return {};
            options.fft_layouts = {sample.layout};
        }
        ecm_edwards::Integer n;
        mpz_setbit(n.v, static_cast<mp_bitcnt_t>(exponent));
        mpz_sub_ui(n.v, n.v, 1);
        const auto same = [&](const ecm_gw_stage2_tune_plan& plan) {
            return plan.d == saved.d && plan.poly_size == saved.poly_size &&
                   plan.fft_length == saved.fft_length && plan.f_tree_splits == saved.f_tree_splits &&
                   fits_recorded_workspace(plan.planned_mib,saved.planned_mib) && plan.planned_mib<=budget &&
                   saved.isa == plan.polymult_isa && fft_identity(plan.fft_layout) == identity &&
                   plan.max_exponent >= row.tested_max;
        };
        try {
            if (eds) {
                for (const auto& plan : ecm_gwpoly::eds_tune_candidates(n.v, row.key.b1, row.key.b2, options)) {
                    if (plan.length == saved.eds_length && plan.lanes == saved.eds_lanes &&
                        plan.cache == saved.eds_cache && same(plan.base)) return VerifiedPlan{plan.base.max_exponent,plan.base.planned_mib};
                }
            } else {
                for (const auto& plan : ecm_gwpoly::tune_candidates(n.v, row.key.b1, row.key.b2, options))
                    if (same(plan)) return VerifiedPlan{plan.max_exponent,plan.planned_mib};
            }
        } catch (const std::runtime_error&) {
            if (stop && stop()) throw;
        } catch (const std::invalid_argument&) {
            // Some historical bounds or layouts are outside the current planner's domain.
        }
        return {};
    };
    const auto check_budget = [&](uint64_t budget) -> std::optional<VerifiedPlan> {
        const auto upper = replay(row.tested_max, budget);
        if (!upper || row.tested_min == row.tested_max) return upper;
        const auto lower = replay(row.tested_min, budget);
        if (!lower) return {};
        return VerifiedPlan{std::min(lower->ceiling,upper->ceiling),std::max(lower->mib,upper->mib)};
    };
    if (const auto upper = check_budget(slot_memory_mib)) return upper;
    // Historical rows record the estimated allocation, not the original budget.
    if(saved.planned_mib>=slot_memory_mib)return {};
    const auto minimum = static_cast<uint64_t>(std::ceil(saved.planned_mib));
    return minimum < slot_memory_mib ? check_budget(minimum) : std::nullopt;
}
} // namespace

namespace {
double rank_seconds(const Row& r) {
    // Use the robust mean when multiple observations exist so a single
    // unloaded dip (outlier best_seconds) cannot bias Auto B2 or topology ranking.
    return r.repeats >= 2 ? r.mean_seconds : r.best_seconds;
}

const Row* matching_observation(const Profile& profile, Key key, const Candidate& candidate, uint64_t minimum) {
    key.b2 = candidate.actual_b2;
    const Row* best = nullptr;
    const auto rank=[minimum](const Row& r) {
        return std::pair{r.repeats<minimum,rank_seconds(r)};
    };
    for (const auto& row : profile.rows)
        if (candidate.fft_exponent <= row.plan.max_exponent && matches(row, key, candidate) &&
            (!best || rank(row)<rank(*best)))
            best = &row;
    return best;
}

MeasuredTiming measured_timing(const Row& row) {
    auto plan=row.plan;
    plan.actual_b2=row.key.b2;
    return {std::move(plan),rank_seconds(row),row.repeats};
}
}

bool MeasuredTiming::operator==(const MeasuredTiming& other) const {
    const auto fields=[](const MeasuredTiming& sample) {
        const auto& p=sample.plan;
        return std::tie(p.backend,p.actual_b2,p.d,p.poly_size,p.fft_length,p.max_exponent,p.f_tree_splits,
                        p.planned_mib,p.fft_layout,p.isa,p.eds_length,p.eds_lanes,p.eds_cache,sample.seconds,sample.repeats);
    };
    return fields(*this)==fields(other);
}

AutoTimingProfile auto_timings(const fs::path& path,uint64_t repeat_min) {
    return parse_auto_timings(ecm_io::read_tune_file(path).value_or(""),repeat_min);
}

AutoTimingProfile parse_auto_timings(const std::string& bytes,uint64_t repeat_min) {
    const auto profile=std::make_shared<const Profile>(parse_profile(bytes));
    if(profile->rows.empty())return {};
    AutoTimingProfile timings;
    timings.lookup=[profile,repeat_min](const Key& key,const Candidate& candidate,double budget_mib) {
        AutoTimings result;
        if(candidate.planned_mib>budget_mib)return result;
        const auto* exact=matching_observation(*profile,key,candidate,repeat_min);
        if(exact) {
            result.exact=rank_seconds(*exact);
            result.repeats=exact->repeats;
        }
        if(result.repeats>=repeat_min || candidate.backend!=Backend::eds_gw)return result;

        const auto hardware=[](const Key& k,const Candidate& p) {
            return std::tuple_cat(cpu_scope(k.cpu),std::tie(k.layout.threads,k.layout.smt_extra,
                k.gw_version,k.mersenne,k.b1,p.backend,p.isa,p.fft_length,p.eds_lanes,p.eds_cache),
                std::make_tuple(fft_identity(p.fft_layout)));
        };
        const auto identity=hardware(key,candidate);
        const auto delta=[](uint64_t a,uint64_t b){return std::abs(std::log2(double(a)/b));};
        for(const auto& row:profile->rows) {
            const auto& p=row.plan;
            if(row.repeats<repeat_min || p.max_exponent<candidate.fft_exponent ||
               hardware(row.key,p)!=identity)continue;
            const auto b2_distance=delta(row.key.b2,candidate.actual_b2);
            const auto wheel_distance=delta(p.d,candidate.d);
            const auto degree_distance=delta(p.poly_size,candidate.poly_size);
            const auto length_distance=delta(p.eds_length,candidate.eds_length);
            if(std::max({b2_distance,wheel_distance,degree_distance,length_distance})>1.)continue;
            const double distance=b2_distance+wheel_distance+degree_distance+length_distance;
            auto& side=result.nearby[row.key.b2>candidate.actual_b2];
            side.push_back({p,rank_seconds(row),distance});
            side.back().plan.actual_b2=row.key.b2;
        }
        for(auto& side:result.nearby)
            std::stable_sort(side.begin(),side.end(),[](const auto& a,const auto& b) {
                return std::tie(a.distance,a.seconds)<std::tie(b.distance,b.seconds);
            });
        return result;
    };
    timings.endpoints=[profile](const Key& key,Backend backend,uint64_t minimum,uint64_t maximum) {
        const auto host=[](const Key& k) {
            return std::tuple_cat(cpu_scope(k.cpu),std::tie(k.layout.threads,k.layout.smt_extra,
                                  k.gw_version,k.mersenne,k.b1));
        };
        std::vector<MeasuredTiming> endpoints;
        for(const auto& row:profile->rows) {
            if(row.plan.backend!=backend || row.key.b2<minimum || row.key.b2>maximum ||
               key.width>row.plan.max_exponent ||
               host(row.key)!=host(key))continue;
            endpoints.push_back(measured_timing(row));
        }
        return endpoints;
    };
    return timings;
}

bool SamplingPolicy::close(double a,double b)const {
    return a>0 && b>0 && std::abs(a-b)<time_gap*std::min(a,b);
}

std::optional<std::size_t> select(const fs::path& path, const Key& key, const std::vector<Candidate>& candidates,
                                  const SamplingPolicy& policy, bool explore, double* measured_seconds) {
    if (measured_seconds) *measured_seconds = 0;
    if (candidates.empty()) return {};
    const auto profile = path.empty()?Profile{}:parse_profile(ecm_io::read_tune_file(path).value_or(""));
    std::vector<const Row*> measured;
    measured.reserve(candidates.size());
    double fastest = std::numeric_limits<double>::infinity();
    std::optional<std::size_t> winner, trial;
    auto fewest=policy.repeat_min;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto* row=matching_observation(profile,key,candidates[i],policy.repeat_min);
        measured.push_back(row);
        const auto repeats=row?row->repeats:0;
        if(explore && repeats<fewest) {
            fewest=repeats;
            trial=i;
        }
        if(repeats>=policy.repeat_min && rank_seconds(*row)<fastest) {
            fastest=rank_seconds(*row);
            winner = i;
        }
    }
    if(trial)return trial;
    if(explore && winner) {
        fewest=policy.repeat_max;
        bool competitive=false;
        for(std::size_t i=0;i<measured.size();++i) {
            if(i==*winner || !measured[i] || !policy.close(fastest,rank_seconds(*measured[i])))continue;
            competitive=true;
            if(measured[i]->repeats<fewest) {
                fewest=measured[i]->repeats;
                trial=i;
            }
        }
        if(competitive && measured[*winner]->repeats<policy.repeat_max && measured[*winner]->repeats<=fewest)
            return winner;
        if(trial)return trial;
    }
    if (measured_seconds && winner) *measured_seconds = fastest;
    return winner;
}

void observe(const fs::path& path, const Key& key, const Candidate& plan, double seconds,
             uint64_t sample_limit, double slot_seconds) {
    if (path.empty()) return;
    const double actual_slot = slot_seconds > 0 ? slot_seconds : seconds * std::max(1u, key.curve_workers);
    Row update{key, plan, 1, key.width, key.width, seconds, seconds, 0, actual_slot, ecm_program::version,
               ecm_results::utc_timestamp() + " UTC"};
    if (!valid(update) || plan.fft_exponent > plan.max_exponent || sample_limit < 1 || sample_limit > max_repeats)
        throw std::runtime_error("invalid CPU Stage2 tune sample");
    ecm_io::TuneFileWriter writer(path);
    auto bytes = writer.read().value_or("");
    auto profile = parse_profile(bytes);
    auto found=profile.rows.end();
    bool merged=false;
    for(auto it=profile.rows.begin();it!=profile.rows.end();) {
        if(!matches(*it,key,plan)) { ++it;continue; }
        if(found==profile.rows.end()) { found=it++;continue; }
        merge_snapshot(*found,*it);
        it=profile.rows.erase(it);
        merged=true;
    }
    if (found == profile.rows.end()) {
        profile.rows.push_back(std::move(update));
    } else if (found->repeats < sample_limit) {
        auto& old = *found;
        update.best_seconds = std::min(old.best_seconds, seconds);
        update.slot_seconds = std::min(old.slot_seconds, actual_slot);
        update.repeats = old.repeats + 1;
        const double delta = seconds - old.mean_seconds;
        update.mean_seconds = old.mean_seconds + delta / update.repeats;
        const double m2 = old.stddev_seconds * old.stddev_seconds * (old.repeats - 1) +
                          delta * (seconds - update.mean_seconds);
        update.stddev_seconds = std::sqrt(std::max(0.0, m2) / old.repeats);
        include_tested_range(update, old);
        update.plan.max_exponent = std::max(old.plan.max_exponent, plan.max_exponent);
        old = std::move(update);
    } else {
        // After reaching sample_limit, keep tracking production load drift via
        // outlier-clamped EMA (alpha=0.2) so Auto B2 and topology selection can
        // re-evaluate when host contention changes instead of freezing forever.
        const double old_mean = found->mean_seconds;
        const double clamped = std::clamp(seconds, old_mean * 0.4, old_mean * 2.5);
        constexpr double alpha = 0.2;
        const double new_mean = (1.0 - alpha) * old_mean + alpha * clamped;
        const double diff = clamped - old_mean;
        const double new_var = (1.0 - alpha) * (found->stddev_seconds * found->stddev_seconds) +
                               alpha * diff * (clamped - new_mean);
        const bool mean_shifted = std::abs(new_mean - old_mean) > old_mean * 0.005;
        const bool faster = real_literal(seconds) != real_literal(found->best_seconds) && seconds < found->best_seconds;
        const bool changed = real_literal(found->plan.planned_mib) != real_literal(plan.planned_mib);
        const auto ceiling = std::max(found->plan.max_exponent,plan.max_exponent);
        const bool refresh_ceiling = ceiling>found->plan.max_exponent;
        const auto tested = std::pair{found->tested_min, found->tested_max};
        include_tested_range(*found, update);
        const bool range_changed = tested != std::pair{found->tested_min, found->tested_max};
        found->plan.planned_mib = plan.planned_mib;
        found->plan.max_exponent=ceiling;
        if(mean_shifted) {
            found->mean_seconds = new_mean;
            found->stddev_seconds = std::sqrt(std::max(0.0, new_var));
            found->version = update.version;
            found->updated_at = update.updated_at;
        }
        if(faster) {
            found->best_seconds=seconds;
            found->slot_seconds=std::min(found->slot_seconds, actual_slot);
            found->version=std::move(update.version);
            found->updated_at=std::move(update.updated_at);
        }
        if (!merged && !faster && !mean_shifted && !changed && !refresh_ceiling && !range_changed &&
            profile.source_format == format && !profile.legacy_v5_order) return;
    }
    write_profile(writer, std::move(bytes), profile);
}

std::vector<TopologyTiming> query_topologies(const fs::path& path, const Key& key,
                                             const std::vector<TopologyQuery>& queries,
                                             uint64_t repeat_min, bool exact_plan_only) {
    if (path.empty() || queries.empty()) return {};
    const auto bytes = ecm_io::read_tune_file(path);
    if (!bytes) return {};
    const auto profile = parse_profile(*bytes);
    const auto host = [](const Key& k) {
        return std::tuple_cat(cpu_scope(k.cpu), std::tie(k.layout.threads, k.layout.smt_extra,
                              k.gw_version, k.mersenne, k.b1));
    };
    const auto target_host = host(key);
    std::vector<TopologyTiming> result;
    result.reserve(queries.size());
    for (const auto& q : queries) {
        Key qkey = key;
        qkey.curve_workers = std::max(1u, q.curve_workers);
        qkey.b2 = q.plan.actual_b2 ? q.plan.actual_b2 : key.b2;
        uint64_t max_any_repeats = 0;
        const Row* best_fitting = nullptr;
        const auto rank = [repeat_min](const Row& r) {
            return std::pair{r.repeats < repeat_min, rank_seconds(r)};
        };
        for (const auto& row : profile.rows) {
            if (row.key.curve_workers != qkey.curve_workers ||
                row.plan.backend != q.plan.backend || row.key.b2 != qkey.b2 ||
                key.width > row.plan.max_exponent || host(row.key) != target_host)
                continue;
            if (q.budget_mib > 0 && row.plan.planned_mib > q.budget_mib) continue;
            if (row.repeats > max_any_repeats) max_any_repeats = row.repeats;
            if (!best_fitting || rank(row) < rank(*best_fitting)) best_fitting = &row;
        }
        if (const auto* exact = matching_observation(profile, qkey, q.plan, repeat_min)) {
            result.push_back({qkey.curve_workers, rank_seconds(*exact), exact->slot_seconds,
                              exact->repeats, std::max(max_any_repeats, exact->repeats)});
            continue;
        }
        if (exact_plan_only) {
            if (max_any_repeats > 0) {
                result.push_back({qkey.curve_workers, 0, 0, 0, max_any_repeats});
            }
            continue;
        }
        if (best_fitting) {
            result.push_back({qkey.curve_workers, rank_seconds(*best_fitting), best_fitting->slot_seconds,
                              best_fitting->repeats, max_any_repeats});
        }
    }
    return result;
}

RefreshResult refresh(const std::filesystem::path& path, uint64_t memory_mib, int (*stop)()) {
    if (path.empty()) throw std::runtime_error("CPU Stage2 tune refresh requires a tune file");
    auto bytes = ecm_io::read_tune_file(path);
    if (!bytes) throw std::runtime_error("CPU Stage2 tune file does not exist: " + path.u8string());
    auto profile = parse_profile(*bytes, true);
    RefreshResult result;
    result.scanned = profile.rows.size();
    if (profile.rows.empty()) return result;
    if (const auto error = ecm_gwpoly::load_error()) throw std::runtime_error(error);

    const auto collapse_snapshots=[&] {
        std::stable_sort(profile.rows.begin(), profile.rows.end(), [](const Row& a, const Row& b) {
            return std::tuple{scope(a.key, a.plan), a.plan.planned_mib} <
                   std::tuple{scope(b.key, b.plan), b.plan.planned_mib};
        });
        std::vector<Row> unique;
        for (auto& row : profile.rows) {
            if (unique.empty() || !matches(unique.back(), row.key, row.plan) ||
                !fits_recorded_workspace(unique.back().plan.planned_mib,row.plan.planned_mib)) {
                unique.push_back(std::move(row));
                continue;
            }
            merge_snapshot(unique.back(),row);
            ++result.merged;
        }
        profile.rows = std::move(unique);
    };
    collapse_snapshots();

    const auto cpu = cpu_identity(ecm_gwpoly::cpu());
    const std::string_view version = ecm_gwpoly::version();
    for (auto& row : profile.rows) {
        if (stop && stop()) throw std::runtime_error("CPU Stage2 tune refresh interrupted");
        if (!row.key.mersenne || !has_tested_range(row) ||
            cpu_scope(row.key.cpu) != cpu_scope(cpu) || row.key.gw_version != version) {
            ++result.missing_inputs;
            continue;
        }
        const auto verified = refresh_plan(row, memory_mib, stop);
        if (!verified) {
            ++result.unmatched_plans;
            continue;
        }
        ++result.verified;
        if (real_literal(verified->mib)!=real_literal(row.plan.planned_mib)) {
            row.plan.planned_mib=verified->mib;
            ++result.memory_updated;
        }
        if (verified->ceiling != row.plan.max_exponent) {
            row.plan.max_exponent = verified->ceiling;
            ++result.updated;
        }
    }
    if (stop && stop()) throw std::runtime_error("CPU Stage2 tune refresh interrupted");
    // Formerly distinct estimates may now describe the same verified plan.
    if (result.memory_updated) collapse_snapshots();
    if (result.merged || result.updated || result.memory_updated) {
        ecm_io::TuneFileWriter writer(path);
        if (writer.read() != bytes)
            throw std::runtime_error("CPU Stage2 tune file changed during refresh; run refresh again");
        write_profile(writer, std::move(*bytes), profile);
    }
    return result;
}
} // namespace ecm_cpu_tune
