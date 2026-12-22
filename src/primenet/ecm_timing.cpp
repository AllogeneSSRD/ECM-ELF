#include "client.h"
#include "ecm/platform/calendar_time.h"
#include "ecm/platform/log_scan.h"
#include "ecm/stage1/ntt_length.h"
#include <algorithm>
#include <array>
#include <ctime>

namespace primenet {
namespace {
using View = std::string_view;

std::string local_stamp(std::time_t value) {
    std::tm local{};
    char stamp[24]{};
    if (!ecm_platform::local_time(value, local) ||
        !std::strftime(stamp, sizeof(stamp), "[%Y-%m-%d %H:%M:%S]", &local))
        return {};
    return stamp;
}

View field_value(View line, View name) {
    const auto pos = line.find(name);
    return pos == View::npos ? View{} : ecm_log::token(line.substr(pos + name.size()));
}

// A single slow curve should not multiply a transient stall across the whole queue.
struct Recent {
    std::array<double, 5> values{};
    size_t next = 0, size = 0;

    double add(double seconds) {
        values[next] = seconds;
        next = (next + 1) % values.size();
        size = std::min(size + 1, values.size());
        auto ordered = values;
        std::sort(ordered.begin(), ordered.begin() + size);
        return (ordered[(size - 1) / 2] + ordered[size / 2]) / 2;
    }
};

struct Window {
    unsigned batch = 0;
    Recent first, second;
    bool cadence = false;
};

void observe(View line, Window &window, CurveTiming &sample) {
    const auto kind = ecm_log::token(line);
    auto &batch = window.batch;
    double seconds = 0;
    if (kind == "START:" || kind == "ECM-ELF") {
        // Keep the last estimate until the new task has a valid reading.
        window = {};
    } else if (kind == "stage1_ntt_batch_complete:") {
        batch = 0;
    } else if (kind == "stage1_ntt_batch:" || kind == "stage1_ntt_plan:" ||
               line.substr(0, 17) == "Stage1 execution:") {
        // Older NTT progress rows depend on the preceding batch header.
        batch = 0;
        ecm_log::number(field_value(line, kind == "Stage1" ? " ntt_batch=" : " curves="), batch);
    } else if (kind == "stage1_ntt_progress:") {
        unsigned done = 0, total = 0;
        double rate = 0;
        if (line.find(" curves=") != View::npos) {
            batch = 0;
            ecm_log::number(field_value(line, " curves="), batch);
        }
        const auto units = field_value(line, line.find(" columns=") != View::npos ? " columns=" : " bits=");
        if (!batch || batch > ecm_stage1::stage1_ntt_max_curves ||
            !ecm_log::pair(units, done, total) || !total || done > total ||
            !ecm_log::number(field_value(line, " iter_per_s="), rate) || rate <= 0)
            return;
        // The rate measures the whole batch. Elapsed time may start at a checkpoint.
        seconds = total / rate / batch;
    } else if (kind == "GPU:" || kind == "stage1:") {
        const auto start = line.find(" (~");
        const auto end = line.find(" s/curve)");
        if (start == View::npos || end == View::npos || end <= start + 3 ||
            line.find("%") > start || !ecm_log::number(line.substr(start + 3, end - start - 3), seconds))
            return;
    } else if (kind == "curve_done:") {
        // Parallel workers report the queue cadence separately from each curve's latency.
        const bool cadence = line.find(" queue_s_per_curve=") != View::npos;
        const auto key = cadence ? " queue_s_per_curve=" : " wall=";
        unsigned long long ordinal = 0, total = 0;
        if (!ecm_log::pair(field_value(line, "curve_done: "), ordinal, total) || !ordinal || ordinal > total ||
            !ecm_log::number(field_value(line, key), seconds) || seconds <= 0 || seconds > 31536000)
            return;
        if (cadence != window.cadence) window.second = {};
        window.cadence = cadence;
        sample.stage2 = window.second.add(seconds);
        return;
    }
    if (seconds > 0 && seconds <= 31536000) sample.stage1 = window.first.add(seconds);
}
} // namespace

CurveTiming Config::curve_timing(const Worker &w) const {
    auto [it, created] = curve_timings.try_emplace(w.log);
    auto &samples = it->second;
    if (created) {
        // Scan each shared tail once per sync. A busy worker can keep the file
        // fresh long after another worker's last sample has expired.
        std::string_view data = log_tail(w);
        const auto now = std::time(nullptr);
        const auto oldest = local_stamp(now - 7200), newest = local_stamp(now + 60);
        std::map<int, Window> windows;
        while (!data.empty()) {
            const auto end = data.find('\n');
            if (end == View::npos) break;
            auto line = data.substr(0, end);
            data.remove_prefix(end + 1);
            if (!ecm_log::single_line(line)) continue;
            int n = 1;
            if (line.substr(0, 9) == "[Worker #") {
                const auto close = line.find("] ");
                if (close == View::npos || close <= 9 || !ecm_log::number(line.substr(9, close - 9), n) ||
                    n < 1 || size_t(n) > workers.size())
                    continue;
                line.remove_prefix(close + 2);
            }
            if (!line.empty() && line.front() == '[') {
                const auto stamp = line.substr(0, 21);
                if (line.size() < 22 || line.substr(20, 2) != "] " || stamp < oldest || stamp > newest ||
                    stamp.substr(1, 19).find_first_not_of("0123456789-: ") != View::npos)
                    continue;
                line.remove_prefix(22);
            }
            observe(line, windows[n], samples[n]);
        }
    }
    return samples[w.number];
}
} // namespace primenet
