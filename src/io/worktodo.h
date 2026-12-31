#pragma once

// Worktodo parsing + small file helpers used by the queue manager.
//
// ECMSTAGE1 takes k,b,n,c,save,B2,skip,count and extracts B1 from the filename.
// ECMSTAGE2 takes k,b,n,c,save; ECMSTAGE2N takes save alone. Both take optional
// B2, skip, count and quoted known factors. Stage2 reads B1 from the save.
// ECM= / ECM2= (equivalent native Prime95 Stage1 assignments):
//      ECM=[<AID>,|N/A,|<nul>][FFT2=<fftl>,|<nul>]<k>,<b>,<n>,<c>,<B1>[,<B2>][,<curves_to_run>][,<specificsigma>][,"comma-separated-list-of-known-factors"]
//    B2 defaults to 0, curves_to_run defaults to 100 (matching Prime95).

#include <cstdint>
#include <cstddef>
#include <string>
#include <map>
#include <vector>

#include <gmp.h>
#include "worker_list.h"

#include "io/worktodo_selection.h"

// Caller holds QueueEdit and the task reservation. Commit only against the
// exact snapshot used for admission. All unrelated bytes stay unchanged.
bool ecm_worktodo_move_stage2_locked(const std::string& path, const std::string& snapshot,
                                    int from, int to, const std::string& task);

struct EcmStage2Task {
    std::string raw_line;  // original queue identity/error text; delivery may rename save
    std::string aid;       // optional assignment id (empty if none)
    std::string fft_hint;  // verbatim Prime95 field, never used for local execution
    std::string k;         // integer string
    std::string b;         // integer string
    std::string c;         // signed integer string
    unsigned long n = 0;   // exponent
    std::string save_name; // save file name (contains B1)
    std::string b2_text = "0";
    uint64_t skip_curves = 0;
    bool has_b2 = false, has_skip = false;
    bool modulus_from_save = false;  // ECMSTAGE2N
    uint32_t curves_to_run = 0;       // Stage2: 0 selects all remaining records
    std::vector<std::string> factors; // known factors (optional)
    std::string handoff_group;
    bool partial = false, project_cofactor = false;
};

// Prime95 ECM2= task (k*b^n+c, explicit B1/B2, optional 64-bit sigma + factors).
struct Ecm2Task {
    std::string raw_line; // full original line
    std::string aid;      // "" | "N/A" | real assignment id
    std::string fft2, fft_hint; // legacy value and verbatim Prime95 field
    std::string k;        // integer string
    std::string b;        // integer string
    std::string c;        // signed integer string
    unsigned long n = 0;  // exponent
    double B1 = 0.0;
    double B2 = 0.0;
    std::string b2_text = "0"; // original valid token for exact Stage2 handoff
    uint32_t curves_to_run = 0;
    bool has_b2 = false, has_curves = false, has_sigma_field = false;
    bool has_sigma = false;
    uint64_t sigma = 0;               // optional specific sigma (64-bit)
    std::vector<std::string> factors; // known factors (optional)
};

struct Pm1Task {
    std::string raw_line, aid;
    uint32_t p = 0;
    uint64_t b1 = 0, b2 = 0, b2_start = 0;
    std::vector<std::string> factors;
    // Only this token is replaced when the receiver needs a derived B2.
    size_t b2_begin = 0, b2_end = 0;
};

// Queue only a proper remaining Mersenne cofactor. Local tests never inherit the source AID.
bool ecm_queue_prpcf(const std::string& path, const std::string& finished, int worker,
                     uint64_t p, const std::vector<std::string>& known,
                     const std::vector<std::string>& found, std::string& error);

bool ecm_is_pm1_line(const std::string& line);
bool ecm_parse_pm1_line(const std::string& line, Pm1Task& task, std::string& err);
uint64_t pm1_effective_b2(const Pm1Task& task, uint64_t ratio);
std::string pm1_handoff_line(const Pm1Task& task, uint64_t resolved_b2);
bool ecm_compute_pm1_target(const Pm1Task& task, mpz_t target, std::string& err);

// Both save-based stages use the same CSV fields; the prefix selects the engine.
bool ecm_parse_stage1_line(const std::string& line, EcmStage2Task& task, std::string& err);
// Parse ECMSTAGE2 or ECMSTAGE2N. Returns false and fills `err` on failure.
bool ecm_parse_stage2_line(const std::string& line, EcmStage2Task& task, std::string& err);
std::string ecm_stage2_part_line(const std::string& line);
// Replace only the save-name CSV token; AID, bounds, counts and factors keep
// their original spelling. Used when Stage1 adds its curve/param prefix.
bool ecm_rewrite_stage2_save(const std::string& line, const std::string& save,
                             std::string& rewritten, std::string& err);
bool ecm_rewrite_stage2_range(const std::string& line, uint64_t skip, uint32_t count,
                              std::string& rewritten, std::string& err);
std::string ecm_stage2_cofactor_line(const EcmStage2Task& task, const std::string& save,
                                    uint64_t skip, uint32_t curves, const std::vector<std::string>& factors);
// Snapshot of current-worker Stage1 save assignments. Completion still matches
// the first identical row in a freshly read file, never a stale line number.
bool ecm_worktodo_stage1_lines(const std::string& path, int worker, std::vector<std::string>& lines,
                               std::string& err);

// Parse one Prime95 ECM2= line into `task`. Returns false and fills `err` on failure.
bool ecm_parse_ecm2_line(const std::string& line, Ecm2Task& task, std::string& err);

// Extract B1 from `save_name` (the token between the last '_' and the trailing
// ".save"). The token is parsed with strtod, so "110e6", "1e7" and "1000000" all
// work. Returns false and fills `err` when the name has no usable B1 token.
bool ecm_extract_b1_from_save_name(const std::string& save_name, double* b1_out, std::string& err);

// Compute N = (k*b^n + c) / (f1 * f2 * ...) using exact integer arithmetic.
// Returns false and fills `err` when a field is malformed or a known factor does
// not divide (k*b^n + c) exactly.
bool ecm_compute_stage2_n(const EcmStage2Task& task, mpz_t N, std::string& err);

// Compute N = (k*b^n + c) / (f1 * f2 * ...) for a Prime95 ECM2= task.
bool ecm_compute_ecm2_n(const Ecm2Task& task, mpz_t N, std::string& err);

// Read the first task for one worker. Empty is distinct from an unreadable or
// missing file; on Error, `err` explains the I/O failure. `line` and `err` are
// cleared before reading. Worker <= 0 ignores sections.
WorktodoStage ecm_worktodo_stage(const std::string& line);
WorktodoReadResult ecm_worktodo_read_next_line(const std::string& path, int worker,
                                               WorktodoSelection selection, WorktodoStage consumer,
                                               std::string& line, std::string& err,
                                               size_t* source_line = nullptr,
                                               bool allow_pm1_stage2 = false);
WorktodoReadResult ecm_worktodo_read_first_line(const std::string& path, int worker,
                                                std::string& line, std::string& err);

// Legacy bool form: false means either empty or unreadable. New queue consumers
// should use ecm_worktodo_read_first_line so I/O failure cannot mean "done".
bool ecm_worktodo_first_line(const std::string& path, std::string& line);

// Advance worktodo past the first task line: on success the line is removed; on
// error it is replaced in place by "# ERROR <line>" (kept as a comment so the
// user can inspect it). `first_line` must match the current first task line.
// Returns true if the file was rewritten.
enum class WorktodoAction { Remove, MarkError, Replace, AppendToWorker };
bool ecm_worktodo_advance(const std::string& path, const std::string& first_line,
                          WorktodoAction action);

// ---------------------------------------------------------------------------
// Sections (2026-10, D2 in docs/usage/STAGE1.md + docs/usage/GUI.md)
//
// One worktodo file can serve several workers, Prime95 style:
//
//     ECMSTAGE2=...                 <- before any header: belongs to worker 1
//     [Worker #2]
//     ECMSTAGE2=...                 <- belongs to worker 2 only
//
// Rules:
//   * a worker consumes and advances ONLY its own section;
//   * advancing a task preserves headers, comments, blanks and foreign sections;
//   * repeated headers remain readable; routed additions reuse existing worker
//     segments and remove redundant labels within an unchanged worker segment;
//   * `worker <= 0` keeps the legacy behaviour: no section filter, i.e. the whole
//     file is one queue (existing single-worker setups are unaffected).
// ---------------------------------------------------------------------------

// Shared section-header syntax: "[Worker #N]" (case- and space-insensitive).
// Returns N (> 0) for a worker header, otherwise 0. When `is_bracket_line` is not
// null it reports whether the line was some other "[...]" line.
int ecm_worktodo_parse_worker_header(const std::string& line, bool* is_bracket_line);

// Section-aware variants of the two functions above.
bool ecm_worktodo_first_line(const std::string& path, int worker, std::string& line);
bool ecm_worktodo_advance(const std::string& path, int worker, const std::string& first_line,
                          WorktodoAction action, const std::string& replacement = {},
                          const std::string& receipt = {}, const std::string& receipt_payload = {});

// Distinct worker indices that own at least one task line (worker 1 when the file
// has no headers), ascending. The GUI uses this to flag sections that have no
// matching worker in ecm.toml. Returns false when the file cannot be opened.
bool ecm_worktodo_list_workers(const std::string& path, std::vector<uint32_t>& workers,
                               std::string& err);

// Active assignment counts, including empty declared worker sections. A missing
// destination is an empty queue; unreadable destinations are reported as errors.
bool ecm_worktodo_worker_loads(const std::string& path, std::map<int, size_t>& loads,
                               std::string& err);

// Append one line (with trailing newline) to `path`, creating parent dirs.
bool ecm_append_text_line(const std::string& path, const std::string& line);
bool ecm_append_text_line_unique(const std::string& path, const std::string& line);

struct CompletedWorktodo {
    std::string ticket, record, replacement, finished, checkpoint;
    bool append_replacement = false;
    std::string pm1_add_file, pm1_line, pm1_save_path;
    uint64_t pm1_save_hash = 0;
    bool pm1_superseded = false; // Transient result of rechecking the live queue.
    bool queue_advance_started = false; // Keep queue edits serialized until this receipt is acknowledged.
    std::string prp_submission, prp_json; // One immutable JSON line, including the original timestamp.
    bool pm1_removed = false;
    std::string pm1_notice; // Reconciliation details for the worker log.
};

// Durable completion responsibility. Leave the receipt until checkpoint cleanup
// is acknowledged. Recovery verifies the exact before/after queue versions;
// ambiguous external edits stop recovery instead of consuming another task.
bool ecm_worktodo_store_completion(const std::string& receipt, const CompletedWorktodo&,
                                   std::string& err);
bool ecm_worktodo_commit_completion(const std::string& receipt, const std::string& queue,
                                    int worker, CompletedWorktodo& completed, std::string& err,
                                    bool record_only = false, uint64_t pm1_ratio = 0);
bool ecm_worktodo_receipt_has_advance(const std::string& receipt);

// Atomically add one Stage2 assignment to a worker section. The queue edit is
// serialized with ecm_worktodo_advance; an active or finished identical line
// counts as already delivered, which makes pending-file replay idempotent.
// Reuse the worker's last segment (including implicit worker 1); create a header
// only if absent. Redundant headers are compacted without changing task order.
bool ecm_worktodo_append_unique(const std::string& path, const std::string& finished, int worker,
                                const std::string& line, std::string& err);
