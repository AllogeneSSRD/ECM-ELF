#pragma once

#include <future>
#include <utility>

namespace ecm_edwards {

// A preparation is owned by its task. Dropping it waits for the worker before
// task inputs are destroyed. If a thread cannot start, the same job runs on get.
template<class Work>
auto background_preparation(bool enabled, Work work) {
    if (enabled) {
        try {
            return std::async(std::launch::async, work);
        } catch (const std::system_error&) {
        }
    }
    return std::async(std::launch::deferred, std::move(work));
}

} // namespace ecm_edwards
