#pragma once

#include <algorithm>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_stage2::tune {
// Split a single matrix row into TOML literals. The table schema validates
// each literal's type and value.
inline std::vector<std::string> read_matrix_row(std::string_view line) {
    const auto trim = [](std::string_view value) {
        const auto first = value.find_first_not_of(" \t\r\n");
        return first == value.npos ? std::string_view{} :
            value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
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
            if (!closed) throw std::runtime_error("unterminated tune cell");
        } else {
            end = (std::min)(line.find(','), line.size());
        }
        const auto cell = trim(line.substr(0, end));
        if (cell.empty() || cell.front() == '[')
            throw std::runtime_error("nested/empty tune cell");
        cells.emplace_back(cell);
        line = trim(line.substr(end));
        if (line.empty()) break;
        if (line.front() != ',') throw std::runtime_error("invalid tune cell separator");
        line.remove_prefix(1);
    }
    return cells;
}

// The first row contains column names. Every cell is already a TOML literal.
inline void write_aligned_matrix(std::ostream& out, const std::vector<std::vector<std::string>>& matrix,
                                 std::size_t aligned_columns = std::size_t(-1)) {
    std::vector<std::size_t> widths(matrix.front().size());
    for (const auto& row : matrix)
        for (std::size_t i = 0; i < row.size() && i < aligned_columns; ++i)
            widths[i] = (std::max)(widths[i], row[i].size());

    out << "matrix = [\n";
    for (const auto& row : matrix) {
        out << "    [";
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i) out << ", ";
            out << std::setw(static_cast<int>(widths[i])) << row[i];
        }
        out << "],\n";
    }
    out << "]\n";
}
} // namespace ecm_stage2::tune
