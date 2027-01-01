#pragma once

#include "table_text.h"
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_tune {

class TuneComments {
    struct Entry {
        std::string section, line;
        std::size_t offset;
    };

    std::vector<Entry> entries_;
    std::string section_;
    std::size_t offset_ = 0;

    static std::string_view trim(std::string_view line) {
        const auto start = line.find_first_not_of(" \t\r");
        return start == line.npos ? std::string_view{}
                                  : line.substr(start, line.find_last_not_of(" \t\r") - start + 1);
    }

    static std::string_view section(std::string_view line) {
        return trim(line.substr(0, line.find('#')));
    }

    template <class F> static void each_line(std::string_view file, F visit) {
        while (!file.empty()) {
            const auto end = file.find('\n');
            visit(file.substr(0, end));
            if (end == file.npos)
                break;
            file.remove_prefix(end + 1);
        }
    }

public:
    bool empty() const {
        return entries_.empty();
    }

    void observe(std::string_view line) {
        const auto content = trim(line);
        if (content.empty())
            return;
        if (content.front() == '#') {
            if (line.back() == '\r')
                line.remove_suffix(1);
            entries_.push_back({section_, std::string(line), offset_});
        } else if (is_tune_section(content)) {
            section_ = section(content);
            offset_ = 0;
        } else
            ++offset_;
    }

    void capture(std::string_view contents) {
        each_line(contents, [&](auto line) { observe(line); });
    }

    void rename_section(std::string_view from, std::string_view to) {
        if (from == to)
            return;
        for (auto& comment : entries_)
            if (comment.section == from)
                comment.section = to;
    }

    std::string restore(std::string contents) const {
        if (empty())
            return contents;
        std::map<std::string_view, std::vector<std::size_t>> sections;
        for (std::size_t i = 0; i < entries_.size(); ++i)
            sections[entries_[i].section].push_back(i);
        std::vector<bool> written(entries_.size());
        std::string result;
        auto current = sections.find("");
        std::size_t cursor = 0, offset = 0;
        const auto append = [&](std::size_t index) {
            result += entries_[index].line;
            result += '\n';
            written[index] = true;
        };
        const auto flush = [&](bool all) {
            if (current == sections.end())
                return;
            const auto& list = current->second;
            while (cursor < list.size() && (all || entries_[list[cursor]].offset <= offset)) {
                if (!written[list[cursor]])
                    append(list[cursor]);
                ++cursor;
            }
        };
        each_line(contents, [&](std::string_view line) {
            const auto content = trim(line);
            if (is_tune_section(content)) {
                flush(true);
                current = sections.find(section(content));
                cursor = offset = 0;
            } else if (!content.empty() && content.front() != '#') {
                flush(false);
                ++offset;
            }
            result.append(line);
            result += '\n';
        });
        flush(true);
        // Keep notes from compacted legacy sections in the output.
        for (std::size_t i = 0; i < entries_.size(); ++i)
            if (!written[i])
                append(i);
        return result;
    }
};

} // namespace ecm_tune
