// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "io/exclusive_lease.h"
#include "prpcf.h"

namespace ecm_prpcf {

// Writers and maintenance must derive the same owner from the output
// directory, even with different cache roots or a trailing separator.
class TaskOwnership {
    ecm_io::ExclusiveLease chain_, output_;

  public:
    void acquire(const fs::path& cache, const fs::path& out, unsigned p) {
        chain_.acquire(cache / "chain");
        auto actual = fs::canonical(out);
        if (actual != actual.root_path() && actual.filename().empty())
            actual = actual.parent_path();
        const auto leaf = actual.filename().u8string();
        const auto name = directory(p);
        const bool dedicated = !ecm_io::file_identity_less(leaf, name) &&
                               !ecm_io::file_identity_less(name, leaf);
        // A dedicated result directory uses its chain lease for the
        // entire write, including the proof, result and cleanup.
        if (dedicated && fs::equivalent(cache, actual)) return;
        output_.acquire(actual / (dedicated ? "chain" : "M" + std::to_string(p)));
    }
};
} // namespace ecm_prpcf
