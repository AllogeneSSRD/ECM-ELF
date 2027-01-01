#pragma once

#include <algorithm>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_tune {
inline constexpr std::string_view cpu_section = "[cpu_stage2]";
inline constexpr std::string_view cpu_host_prefix = "[cpu_stage2.host.";
inline constexpr std::string_view legacy_cpu_section = "[[cpu_stage2]]";
inline constexpr std::string_view cpu_stage1_section = "[cpu_stage1]";
inline constexpr std::string_view cpu_stage1_runtime_section = "[cpu_stage1_runtime]";
inline constexpr std::string_view cpu_stage1_runtime_host_prefix = "[cpu_stage1_runtime.host.";
inline constexpr std::string_view polymult_section = "[cpu_polymult]";
inline constexpr std::string_view gwnum_fft_section = "[cpu_gwnum_fft]";
inline constexpr std::string_view opencl_param3_section = "[param3.opencl]";
inline constexpr std::string_view opencl_stage1_section = "[ntt.opencl]";

inline bool has_tune_header(std::string_view line, std::string_view header) {
    if (line.substr(0, header.size()) != header)
        return false;
    const auto tail = line.find_first_not_of(" \t\r", header.size());
    return tail == line.npos || line[tail] == '#';
}

inline bool is_host_section(std::string_view line, std::string_view prefix) {
    if (line.substr(0, prefix.size()) != prefix)
        return false;
    const auto end = line.find(']', prefix.size());
    if (end == line.npos)
        return false;
    const auto id = line.substr(prefix.size(), end - prefix.size());
    return !id.empty() && id.find_first_not_of("0123456789") == id.npos &&
           has_tune_header(line, line.substr(0, end + 1));
}

inline bool is_cpu_stage1_runtime_section(std::string_view line) {
    return has_tune_header(line, cpu_stage1_runtime_section) ||
           is_host_section(line, cpu_stage1_runtime_host_prefix);
}

inline bool is_cpu_tune_section(std::string_view line) {
    return has_tune_header(line, cpu_section) || is_host_section(line, cpu_host_prefix) ||
           has_tune_header(line, legacy_cpu_section);
}

inline bool is_tune_section(std::string_view line) {
    // Portable tune table names are bare words. Matrix lines begin with
    // quoted headers, numeric cells or nested arrays.
    if (line.size() < 3 || line.front() != '[')
        return false;
    if (line[1] == '[')
        line.remove_prefix(1);
    const char first = line[1];
    return (first >= 'a' && first <= 'z') || (first >= 'A' && first <= 'Z') || first == '_';
}

// Split a single matrix row into TOML literals. The table schema validates
// each literal's type and value.
inline std::vector<std::string> read_matrix_row(std::string_view line) {
    const auto trim = [](std::string_view value) {
        const auto first = value.find_first_not_of(" \t\r\n");
        return first == value.npos
                   ? std::string_view{}
                   : value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
    };
    line = trim(line);
    if (line.size() < 2 || line.front() != '[' || line.back() != ']')
        throw std::runtime_error("invalid tune cell array");
    line = line.substr(1, line.size() - 2);
    std::vector<std::string> cells;
    while (!(line = trim(line)).empty()) {
        std::size_t end = 0;
        if (line.front() == '"') {
            bool closed = false;
            for (end = 1; end < line.size(); ++end) {
                if (line[end] == '\\') {
                    ++end;
                } else if (line[end] == '"') {
                    ++end;
                    closed = true;
                    break;
                }
            }
            if (!closed)
                throw std::runtime_error("unterminated tune cell");
        } else {
            end = (std::min)(line.find(','), line.size());
        }
        const auto cell = trim(line.substr(0, end));
        if (cell.empty() || cell.front() == '[')
            throw std::runtime_error("nested/empty tune cell");
        cells.emplace_back(cell);
        line = trim(line.substr(end));
        if (line.empty())
            break;
        if (line.front() != ',')
            throw std::runtime_error("invalid tune cell separator");
        line.remove_prefix(1);
    }
    return cells;
}

// The first row contains column names. Every cell is already a TOML literal.
inline void write_aligned_matrix(std::ostream& out,
                                 const std::vector<std::vector<std::string>>& matrix) {
    std::vector<std::size_t> widths(matrix.front().size());
    for (const auto& row : matrix)
        for (std::size_t i = 0; i < row.size(); ++i)
            widths[i] = (std::max)(widths[i], row[i].size());

    out << "matrix = [\n";
    for (const auto& row : matrix) {
        out << "    [";
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i)
                out << ", ";
            out << std::setw(static_cast<int>(widths[i])) << row[i];
        }
        out << "],\n";
    }
    out << "]\n";
}
} // namespace ecm_tune
