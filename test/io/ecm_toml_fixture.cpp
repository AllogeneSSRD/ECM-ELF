#include "../../src/io/toml_file.h"
#include "../../src/io/config.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using ecm_config::TomlReadMode;

static void expect(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
static void write(const fs::path& path, const std::string& body) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << body;
    expect(bool(out), "cannot write fixture");
}
static void rejected(const fs::path& path, const std::string& body,
                     TomlReadMode mode = TomlReadMode::Strict) {
    write(path, body);
    std::vector<ecm_config::TomlLine> lines;
    try {
        if (!ecm_config::read_toml(path.string(), lines, mode, nullptr, nullptr, 2)) return;
        const auto entries = ecm_config::cli_entries(lines, 2);
        if (mode != TomlReadMode::Stage2) (void)ecm_config::read_stage1(entries);
        if (mode != TomlReadMode::Stage1) (void)ecm_config::read_stage2(entries);
    } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid TOML was accepted: " + body);
}

static void versions_and_addresses(const fs::path& path) {
    for (const auto* invalid : {
            "", "[shared]\nworktodo_file='queue.txt'\n",
            "config_version=1\n", "config_version=2\n", "config_version=3\n",
            "config_version=5\n", "config_version='4'\n", "config_version=4.0\n",
            "config_version=4\nconfig_version=4\n", "[stage1]\nconfig_version=4\n",
            "config_version=4\n[stage1]\nhandoff.mode='off'\n",
            "config_version=4\n[stage1.handoff]\nmode='off'\n",
            "config_version=4\n[worker.2]\nstage2.device='cpu'\n",
            "config_version=4\n[worker.2]\n'stage2.device'='cpu'\n",
            "config_version=4\n[worker.2.stage2]\ndevice='cpu'\n",
            "config_version=4\n[workers.2]\nautostart=true\n",
            "config_version=4\n[worker.0]\nautostart=true\n",
            "config_version=4\n[worker.1000001]\nautostart=true\n",
            "config_version=4\n[shared]\ncpu_isa='unknown'\n",
            "config_version=4\n[worker.2]\ncpu_isa='avx2=maybe'\n",
            "config_version=4\n[worker.2]\nworker_count=2\n",
            "config_version=4\n[worker.2]\nlog_file='override.log'\n",
            "config_version=4\n[stage1]\ntune_file='wrong.toml'\n",
            "config_version=4\n[stage1]\nstage2_gpu_device=1\n",
            "config_version=4\n[worker.2]\ndevice='cpu'\ndevice='gpu'\n"})
        rejected(path, invalid);
}

static void schema_addresses() {
    std::set<std::string> keys;
    for (const auto& option : ecm_config::toml_options) {
        const std::string key = option.toml_key;
        const std::string owner = option.toml_table;
        expect(key.find('.') == key.npos && keys.insert(key).second,
               "public TOML key is dotted or repeated");
        if (owner != "worker.1")
            expect(ecm_config::toml_address(owner, ecm_config::toml_public_key(option, false)).option == &option,
                   "option missing from global owner");
        if (owner != "gui" && !option.global_only) {
            const auto address = ecm_config::toml_address("worker.2", key);
            expect(address.option == &option && address.worker_scope == 2 && address.key == option.key,
                   "same key does not resolve under a worker");
        }
    }
}

static void stage1_hardware(const fs::path& path) {
    write(path, "config_version=4\n[worker.2]\nhardware='cpu'\n"
                "[worker.3]\nstage2_hardware='gpu'\nhardware='cpu'\n"
                "[worker.4]\nhardware='gpu'\nstage1_hardware='cpu'\n"
                "[worker.5]\ntarget='gpu'\nstage1_hardware='cpu'\nhardware='gpu'\nstage2_hardware='auto'\n");
    for (auto mode : {ecm_config::TomlReadMode::Strict, ecm_config::TomlReadMode::Gui,
                      ecm_config::TomlReadMode::Computation}) {
        std::vector<ecm_config::TomlLine> lines;
        expect(ecm_config::read_toml(path.string(), lines, mode), "combined hardware TOML");
        const auto check = [&](int id, const char* first, const char* second) {
            const auto entries = ecm_config::preview_entries(lines, id);
            expect(ecm_config::read_stage1(entries).execution_target == first &&
                   ecm_config::read_stage2(entries).execution_device == second, "worker hardware precedence");
        };
        check(1, "gpu", "cpu");
        check(2, "cpu", "cpu");
        check(3, "cpu", "gpu");
        check(4, "cpu", "gpu");
        check(5, "cpu", "auto");
    }
    rejected(path, "config_version=4\n[worker.2]\nhardware='invalid'\n");
    for (const auto* keys : {"hardware='cpu'\n", "target='cpu'\n",
                             "target='gpu'\nhardware='cpu'\n", "hardware='cpu'\ntarget='gpu'\n"}) {
        write(path, std::string("config_version=4\n[stage1]\n") + keys +
                    "[stage2]\nhardware='gpu'\n[worker.2]\ntarget='npu'\nhardware='cpu'\n");
        std::vector<ecm_config::TomlLine> lines;
        expect(ecm_config::read_toml(path.string(), lines), "hardware TOML");
        auto global = ecm_config::cli_entries(lines, 1);
        auto worker = ecm_config::cli_entries(lines, 2);
        expect(ecm_config::read_stage1(global).execution_target == "cpu" &&
               ecm_config::read_stage2(global).execution_device == "gpu", "hardware table isolation");
        expect(ecm_config::read_stage1(worker).execution_target == "npu" &&
               ecm_config::read_stage2(worker).execution_device == "cpu", "hardware worker isolation");
    }
    rejected(path, "config_version=4\n[stage1]\nhardware='gpu'\nhardware='cpu'\n");
}

static void stage2_renames(const fs::path& path) {
    write(path,
        "config_version=4\n[stage1]\ntarget='npu'\n"
        "[stage2]\nhardware='gpu'\ndevice='cpu'\nstage2_gpu_memory_mib=512\n"
        "tune_min_repeats=2\ncpu_tune_repeat_min=4\ncpu_tune_repeat_max=8\n"
        "[worker.2]\n'device'='cpu'\narena_mib=256\ntune_min_repeats=1\ntune_runtime_sample_limit=6\n"
        "[worker.3]\ndevice='gpu'\nhardware='cpu'\ngpu_workspace_mib=384\ntune_runtime_sample_limit=1\ncpu_tune_repeat_max=5\n");
    std::vector<ecm_config::TomlLine> lines;
    expect(ecm_config::read_toml(path.string(), lines), "renamed Stage2 keys not read");
    const auto base = ecm_config::read_stage2(ecm_config::cli_entries(lines, 1));
    const auto worker = ecm_config::read_stage2(ecm_config::cli_entries(lines, 2));
    const auto mixed = ecm_config::read_stage2(ecm_config::cli_entries(lines, 3));
    expect(base.execution_device == "gpu" && base.arena == 512 &&
           base.cpu_tune_repeat_min == 4 && base.cpu_tune_repeat_max == 8,
           "canonical Stage2 keys did not win in the same table");
    expect(worker.execution_device == "cpu" && worker.arena == 256 &&
           worker.cpu_tune_repeat_min == 1 && worker.cpu_tune_repeat_max == 6,
           "legacy worker keys did not override canonical global keys");
    expect(mixed.execution_device == "cpu" && mixed.arena == 384 && mixed.cpu_tune_repeat_max == 5,
           "canonical worker spelling or legacy gpu_workspace_mib did not resolve");
    expect(ecm_config::read_stage1(ecm_config::cli_entries(lines, 2)).execution_target == "npu",
           "Stage2 hardware setting leaked into Stage1");
}

static void unified_memory_and_conflicts(const fs::path& path) {
    // Canonical unified memory & Stage2 concurrency keys across global and worker tables.
    write(path,
        "config_version=4\n"
        "[stage1]\nstage1_cpu_memory_mib=768\nstage1_cpu_curve_memory_mib=4.5\nstage1_gpu_memory_mib=2048\n"
        "[stage2]\nstage2_cpu_memory_mib=8192\nstage2_cpu_curve_workers=3\n"
        "stage2_gpu_memory_mib=4096\nstage2_gpu_curve_workers='auto'\n"
        "[worker.2]\nstage1_cpu_memory_mib=0\nstage1_cpu_curve_memory_mib=1.25\nstage1_gpu_memory_mib=1024\n"
        "stage2_cpu_memory_mib=2048\nstage2_cpu_curve_workers='auto'\n"
        "stage2_gpu_memory_mib=0\nstage2_gpu_curve_workers='dual'\n");
    std::vector<ecm_config::TomlLine> lines;
    expect(ecm_config::read_toml(path.string(), lines), "unified memory TOML failed to parse");
    const auto s1_global = ecm_config::read_stage1(ecm_config::cli_entries(lines, 1));
    const auto s1_worker = ecm_config::read_stage1(ecm_config::cli_entries(lines, 2));
    const auto s2_global = ecm_config::read_stage2(ecm_config::cli_entries(lines, 1));
    const auto s2_worker = ecm_config::read_stage2(ecm_config::cli_entries(lines, 2));
    expect(s1_global.stage1_cpu_memory_mib == 768 && s1_global.stage1_cpu_curve_memory_mib == 4.5 &&
           s1_global.ntt_memory_mib == 2048, "Stage1 unified global memory keys lost");
    expect(s1_worker.stage1_cpu_memory_mib == 0 && s1_worker.stage1_cpu_curve_memory_mib == 1.25 &&
           s1_worker.ntt_memory_mib == 1024, "Stage1 unified worker memory keys lost");
    expect(s2_global.cpu_memory_mib == 8192 && s2_global.cpu_curve_workers == 3 &&
           s2_global.arena == 4096 && s2_global.parallel == 0,
           "Stage2 unified global memory/concurrency keys lost");
    expect(s2_worker.cpu_memory_mib == 2048 && s2_worker.cpu_curve_workers == 0 &&
           s2_worker.arena == 0 && s2_worker.parallel == 2,
           "Stage2 unified worker memory/concurrency keys lost");

    // Legacy aliases still work when specified alone in a table.
    write(path,
        "config_version=4\n"
        "[stage1]\nntt_memory_mib=1536\n"
        "[stage2]\ncpu_memory_mib=3072\ngpu_workspace_mib=2560\ncurve_concurrency='serial'\n"
        "[worker.2]\nnaf_memory_mb=256\narena_mib=1280\n");
    expect(ecm_config::read_toml(path.string(), lines), "standalone legacy memory aliases rejected");
    expect(ecm_config::read_stage1(ecm_config::cli_entries(lines, 1)).ntt_memory_mib == 1536,
           "legacy ntt_memory_mib lost");
    const auto converted = ecm_config::read_stage1(ecm_config::cli_entries(lines, 2));
    expect(converted.stage1_cpu_memory_mib == 244 && converted.ntt_memory_mib == 244 &&
           converted.naf_memory_mb == 0, "legacy worker budget not converted from decimal MB");
    const auto s2_legacy_g = ecm_config::read_stage2(ecm_config::cli_entries(lines, 1));
    const auto s2_legacy_w = ecm_config::read_stage2(ecm_config::cli_entries(lines, 2));
    expect(s2_legacy_g.cpu_memory_mib == 3072 && s2_legacy_g.arena == 2560 && s2_legacy_g.parallel == 1,
           "legacy Stage2 aliases lost");
    expect(s2_legacy_w.arena == 1280, "legacy worker arena_mib lost");

    // An explicit total wins even when the legacy budget follows it.
    write(path, "config_version=4\n[stage1]\nstage1_gpu_memory_mib=1024\nnaf_memory_mb=64\n");
    expect(ecm_config::read_toml(path.string(), lines), "mixed Stage1 budgets rejected");
    {
        const auto s1_ntt = ecm_config::read_stage1(ecm_config::cli_entries(lines, 1));
        expect(s1_ntt.ntt_memory_mib == 1024 && s1_ntt.stage1_cpu_memory_mib == 61 && s1_ntt.naf_memory_mb == 0, "explicit GPU budget lost");
    }

    {
        const std::string prefix = "config_version=4\r\n[stage1]\r\n";
        const std::string budgets = "stage1_cpu_memory_mib=1024\r\nstage1_gpu_memory_mib=8000\r\n";
        write(path, prefix + "naf_memory_mb=7500 # keep\r\n" + budgets +
                    "[worker.3]\r\nnaf_memory_mb=1\r\nntt_memory_mib=0\r\n[worker.4]\r\nnaf_memory_mb=0\r\n");
        const auto expected = prefix + "# keep\r\n" + budgets +
            "[worker.3]\r\nstage1_cpu_memory_mib = 1\r\nstage1_gpu_memory_mib=0\r\n[worker.4]\r\n\r\n";
        for (int pass=0;pass<2;++pass) {
            expect(ecm_config::read_toml(path.string(), lines), "legacy memory upgrade failed");
            const auto a = ecm_config::read_stage1(ecm_config::cli_entries(lines, 3));
            const auto b = ecm_config::read_stage1(ecm_config::cli_entries(lines, 4));
            expect(a.stage1_cpu_memory_mib == 1 && a.ntt_memory_mib == 0 &&
                   b.stage1_cpu_memory_mib == 1024 && b.ntt_memory_mib == 8000, "worker budget precedence");
            std::ifstream in(path, std::ios::binary);
            expect(std::string(std::istreambuf_iterator<char>(in), {}) == expected, "memory upgrade round trip");
        }
        rejected(path, prefix + "naf_memory_mb=1048577\n");
        rejected(path, prefix + "naf_memory_mb=-1\n");
    }

    // Coexistence of new and legacy renamed keys in the same table must be rejected with an error.
    for (const auto* conflict : {
            "config_version=4\n[stage1]\nstage1_gpu_memory_mib=1024\nntt_memory_mib=512\n",
            "config_version=4\n[worker.2]\nstage1_gpu_memory_mib=1024\nntt_memory_mib=512\n",
            "config_version=4\n[stage2]\nstage2_cpu_memory_mib=4096\ncpu_memory_mib=2048\n",
            "config_version=4\n[stage2]\nstage2_gpu_memory_mib=1024\ngpu_workspace_mib=512\n",
            "config_version=4\n[stage2]\nstage2_gpu_memory_mib=1024\narena_mib=512\n",
            "config_version=4\n[stage2]\ngpu_workspace_mib=512\narena_mib=768\n",
            "config_version=4\n[stage2]\nstage2_gpu_curve_workers='auto'\ncurve_concurrency='serial'\n",
            "config_version=4\n[worker.2]\nstage2_cpu_memory_mib=4096\ncpu_memory_mib=2048\n",
            "config_version=4\n[worker.2]\ngpu_workspace_mib=512\narena_mib=768\n",
            "config_version=4\n[worker.2]\nstage2_gpu_curve_workers='auto'\ncurve_concurrency='serial'\n",
            // Removed internal GPU tuning keys must be rejected in formal TOML.
            "config_version=4\n[stage2]\ns4_batch_mib=64\n",
            "config_version=4\n[stage2]\nfold_resident_mib=640\n",
            "config_version=4\n[worker.2]\ns4_batch_mib=64\n",
            "config_version=4\n[worker.2]\nfold_resident_mib=640\n",
            // Invalid domains for new memory/concurrency keys.
            "config_version=4\n[stage1]\nstage1_cpu_memory_mib=-1\n",
            "config_version=4\n[stage1]\nstage1_cpu_curve_memory_mib=-0.5\n",
            "config_version=4\n[stage2]\nstage2_cpu_curve_workers=0\n",
            "config_version=4\n[stage2]\nstage2_cpu_curve_workers='invalid'\n",
            "config_version=4\n[stage2]\nstage2_gpu_curve_workers=4\n"}) {
        rejected(path, conflict);
    }
    // Negative stage1_gpu_memory_mib rejected by Stage1 config validation.
    write(path, "config_version=4\n[stage1]\nstage1_gpu_memory_mib=-1\n");
    ParsedConfig neg_gpu;
    expect(!read_config(path.string(), neg_gpu), "Stage1 accepted negative stage1_gpu_memory_mib");
}

static std::string read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    expect(bool(in), "cannot read fixture bytes");
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static void in_place_legacy_key_upgrade(const fs::path& path) {
    // Preserve UTF-8 BOM, CRLF endings, indentation, spacing around '=', values, and comments.
    const std::string original =
        "\xef\xbb\xbf# top comment\r\n"
        "config_version = 4 # version note\r\n"
        "\r\n"
        "[stage1]\r\n"
        "  ntt_memory_mib  = 1536  # GPU Stage1 cap\r\n"
        "target = \"cpu\" # keep stage1 hardware\r\n"
        "\r\n"
        "[stage2]\r\n"
        "cpu_memory_mib=3072 # CPU Stage2 budget\r\n"
        "  gpu_workspace_mib = 2048  # GPU Stage2 cap\r\n"
        "\tcurve_concurrency = \"dual\" # two curves\r\n"
        "\r\n"
        "[worker.2]\r\n"
        "  arena_mib = 1024 # worker legacy arena\r\n"
        "  'device' = 'gpu' # worker legacy device\r\n";
    const std::string expected =
        "\xef\xbb\xbf# top comment\r\n"
        "config_version = 4 # version note\r\n"
        "\r\n"
        "[stage1]\r\n"
        "  stage1_gpu_memory_mib  = 1536  # GPU Stage1 cap\r\n"
        "hardware = \"cpu\" # keep stage1 hardware\r\n"
        "\r\n"
        "[stage2]\r\n"
        "stage2_cpu_memory_mib=3072 # CPU Stage2 budget\r\n"
        "  stage2_gpu_memory_mib = 2048  # GPU Stage2 cap\r\n"
        "\tstage2_gpu_curve_workers = \"dual\" # two curves\r\n"
        "\r\n"
        "[worker.2]\r\n"
        "  stage2_gpu_memory_mib = 1024 # worker legacy arena\r\n"
        "  stage2_hardware = 'gpu' # worker legacy device\r\n";
    write(path, original);
    std::vector<ecm_config::TomlLine> lines;
    expect(ecm_config::read_toml(path.string(), lines), "in-place upgrade read failed");
    expect(read_bytes(path) == expected, "in-place upgrade altered formatting/comments or missed a legacy key");
    // Second read must be idempotent and keep exact bytes and parsed values.
    std::vector<ecm_config::TomlLine> second;
    expect(ecm_config::read_toml(path.string(), second), "re-reading upgraded TOML failed");
    expect(read_bytes(path) == expected, "second read unexpectedly modified upgraded TOML");
    const auto s1 = ecm_config::read_stage1(ecm_config::cli_entries(second, 1));
    const auto s2 = ecm_config::read_stage2(ecm_config::cli_entries(second, 1));
    const auto s2_w2 = ecm_config::read_stage2(ecm_config::cli_entries(second, 2));
    expect(s1.ntt_memory_mib == 1536 && s1.execution_target == "cpu", "Stage1 values changed after upgrade");
    expect(s2.cpu_memory_mib == 3072 && s2.arena == 2048 && s2.parallel == 2,
           "Stage2 global values changed after upgrade");
    expect(s2_w2.arena == 1024 && s2_w2.execution_device == "gpu",
           "Stage2 worker values changed after upgrade");

    // Conflicting legacy+canonical file must NOT be modified on disk.
    const std::string conflicting =
        "config_version = 4\n[stage2]\nstage2_cpu_memory_mib = 4096\ncpu_memory_mib = 2048 # conflict\n";
    write(path, conflicting);
    bool threw = false;
    try { (void)ecm_config::read_toml(path.string(), lines); } catch (const std::exception&) { threw = true; }
    expect(threw, "conflicting keys were not rejected");
    expect(read_bytes(path) == conflicting, "conflicting TOML was modified on disk");

    // read_config (Stage1 entry) also upgrades legacy keys in place while preserving comments.
    const std::string s1_legacy =
        "config_version = 4\n[stage1]\n  ntt_memory_mib = 512 # keep me\n";
    const std::string s1_upgraded =
        "config_version = 4\n[stage1]\n  stage1_gpu_memory_mib = 512 # keep me\n";
    write(path, s1_legacy);
    ParsedConfig parsed;
    expect(read_config(path.string(), parsed), "Stage1 read_config failed on legacy key");
    expect(read_bytes(path) == s1_upgraded, "Stage1 read_config did not upgrade legacy key in place");
}

static void projection(const fs::path& path) {
    write(path,
        "config_version=4\n[shared]\nworker_count=3\nworktodo_file='queue#1.txt' # preserved\n"
        "cpu_isa='avx2,-avx512'\n"
        "log_file='common.log'\nfinished_file='done.txt'\nlog_file_max_kb=1000\ntune_file='shared.toml'\n"
        "[stage1]\nparam='m0'\nstage1_gpu_device=0\nhandoff_mode='off'\n"
        "cpu_implementation='simd[:6144], scalar[:4096], gwnum[4096:], auto[]'\n"
        "cuda_slice_depth=2\ncuda_low_cpu=1\nedwards_doubling=0\ncpu_prac_search=50\n"
        "[stage2]\ndevice='gpu'\nstage2_gpu_device=1\ncurve_concurrency='auto'\nb2_ratio=20\n"
        "ecm_stage2_time_ratio_max=48.78\necm_stage2_adjust=0\necm_stage2_adjust_ratio=1.5\n"
        "[gui]\nstage2_exe='ecm_stage2.exe'\n"
        "[worker.2]\ncpu_isa='avx2=off'\nautostart=true\nparam='e'\nstage1_gpu_device=2\nntt_length=1024\n"
        "cpu_implementation=''\ncuda_slice_depth=8\ncuda_low_cpu=0\nedwards_doubling=1\ncpu_prac_search=1\n"
        "cuda_prac_search=12\ntune_file='worker.toml'\ndevice='cPu'\nstage2_gpu_device=3\nb2_ratio=30\n"
        "ecm_stage2_time_ratio_max=0.0\necm_stage2_adjust=true\n"
        "[worker.3]\ntune_file=''\n");
    std::vector<ecm_config::TomlLine> lines;
    int version = 0;
    expect(ecm_config::read_toml(path.string(), lines, TomlReadMode::Strict, nullptr, &version) &&
           version == 4, "wrong TOML version");
    const auto stage2_base = ecm_config::read_stage2(ecm_config::cli_entries(lines, 1));
    const auto stage2_worker = ecm_config::read_stage2(ecm_config::cli_entries(lines, 2));
    expect(!stage2_base.adjust_enabled && stage2_worker.adjust_enabled &&
           stage2_base.ratio_adjust == 1.5 && stage2_worker.ratio_adjust == 1.5,
           "Stage2 time adjustment did not respect worker override");
    expect(stage2_base.device == 1 && stage2_base.execution_device == "gpu" &&
           stage2_worker.device == 3 && stage2_worker.execution_device == "cpu",
           "Stage2 switch/index or worker override lost");
    expect(stage2_base.auto_ratio_max == 48.78 && stage2_worker.auto_ratio_max == 0.0,
           "fractional ratio or zero disable lost");
    expect(stage2_base.parallel == 0 && stage2_worker.b2_ratio == 30 &&
           stage2_worker.worktodo == "queue#1.txt", "Stage2 values lost");
    expect(ecm_config::read_worker(ecm_config::section_entries(lines, "workers.2")).autostart == 1,
           "worker launch flag lost");
    expect(ecm_config::configured_workflow_worker_count(lines, path.string()) == 3,
           "shared worker count lost");

    ParsedConfig parsed;
    expect(read_config(path.string(), parsed), "Stage1 did not read v4 config");
    EcmQueueConfig stage1;
    project_stage1_config(parsed, 1, stage1);
    expect(stage1.shared_cpu_isa == "avx2,-avx512" && stage2_base.shared_cpu_isa == stage1.shared_cpu_isa,
           "shared CPU ISA settings differ across stages");
    expect(stage1.device == 0 && stage1.param == "m0" && stage1.handoff_mode == "off" &&
           stage1.shared_log_file == "common.log" && stage1.shared_finished_file == "done.txt" &&
           stage1.log_file_max_kb == 1000 && stage1.ntt_tune_file == "shared.toml",
           "Stage1 global values lost");
    expect(stage1.selection.cpu_implementation_rules.size() == 4 &&
           stage1.selection.cpu_implementation_rules.front().end_bit == 6144 &&
           stage1.cuda_slice_depth == 2 && stage1.cuda_low_cpu &&
           stage1.edwards_doubling == 0 && stage1.cpu_prac_search == 50,
           "Stage1 host/GPU fields lost");
    project_stage1_config(parsed, 2, stage1);
    expect(stage1.shared_cpu_isa == "avx2=off" && stage2_worker.shared_cpu_isa == stage1.shared_cpu_isa,
           "worker CPU ISA override lost across stages");
    expect(stage1.device == 2 && stage1.param == "e" && stage1.ntt_length == 1024 &&
           stage1.cuda_slice_depth == 8 && !stage1.cuda_low_cpu && stage1.edwards_doubling == 1 &&
           stage1.cpu_prac_search == 1 && stage1.cuda_prac_search == 12 &&
           stage1.selection.cpu_implementation_rules.empty(),
           "Stage1 worker override lost");
    expect(stage1.ntt_tune_file == stage2_worker.shared_tune_file &&
           stage1.ntt_tune_file == "worker.toml", "Stage1 and Stage2 resolved different tune files");
    project_stage1_config(parsed, 3, stage1);
    expect(stage1.ntt_tune_file.empty() &&
           ecm_config::read_stage2(ecm_config::cli_entries(lines, 3)).shared_tune_file.empty(),
           "empty worker tune path lost");
}

static void consumer_isolation(const fs::path& path) {
    write(path, "config_version=4\n[shared]\nworktodo_file='queue.txt'\n"
                "[stage1]\nstage1_gpu_device=0\n"
                "[stage2]\ngiant_backend=42\n"
                "[gui]\ngpu_clock_ranges=''\n"
                "[worker.2]\nstage1_gpu_device=1\ngiant_backend='coop16'\n"
                "[worker.3]\nstage2_gpu_device='invalid'\n");
    std::vector<ecm_config::TomlLine> lines;
    expect(ecm_config::read_toml(path.string(), lines, TomlReadMode::Gui),
           "GUI eagerly validated computation");
    expect(ecm_config::read_toml(path.string(), lines, TomlReadMode::Stage1, nullptr, nullptr, 2),
           "active Stage1 override did not isolate foreign/overridden values");
    const auto inherited = ecm_config::selected_entries(lines, 2, {"device"}, path.string());
    expect(ecm_config::read_stage1(inherited).device == 1,
           "selected Stage1 inheritance ignored worker override");
    write(path, "config_version=4\n[stage1]\nstage1_gpu_device='invalid'\n"
                "[stage2]\ngiant_backend='auto'\n"
                "[worker.2]\ngiant_backend='coop16'\n"
                "[worker.3]\nstage2_gpu_device='invalid'\n");
    expect(ecm_config::read_toml(path.string(), lines, TomlReadMode::Stage2, nullptr, nullptr, 2),
           "active Stage2 override did not isolate foreign/inactive values");
    expect(ecm_config::read_stage2(ecm_config::cli_entries(lines, 2)).giant_backend == "coop16",
           "selected worker backend lost");
}

static void domains_and_editor(const fs::path& path) {
    for (const auto& [key, values] : std::vector<std::pair<std::string, std::vector<const char*>>>{
            {"cuda_slice_depth", {"0", "4", "9", "'3'", "3.0"}},
            {"cuda_low_cpu", {"2", "'1'"}},
            {"edwards_doubling", {"-1", "2", "'1'", "1.0", "true"}},
            {"cpu_prac_search", {"0", "51", "7.0", "'7'", "true"}},
            {"progress_average_seconds", {"-0.01", "60.01", "nan", "inf", "'5'"}}}) {
        for (const auto* value : values)
            rejected(path, "config_version=4\n[stage1]\n" + key + "=" + value + "\n");
    }
    write(path, "config_version=4\n[stage1]\ncpu_implementation='simd[3:2]'\n");
    ParsedConfig parsed;
    expect(!read_config(path.string(), parsed), "Stage1 accepted invalid CPU slice");
    for (const auto& [key, values] : std::vector<std::pair<std::string, std::vector<const char*>>>{
            {"groot_balanced", {"2", "1.0", "'invalid'"}},
            {"pack_zero", {"2", "'1'"}},
            {"baby_backend", {"'coop16'", "'wrong'", "32"}},
            {"giant_backend", {"'coop8'", "'wrong'", "32"}},
            {"ecm_stage2_time_ratio_max", {"-0.01", "nan", "inf", "1e309", "'48.78'"}},
            {"ecm_stage2_adjust", {"2", "-1", "'true'"}},
            {"ecm_stage2_adjust_ratio", {"0", "-1", "inf", "'1.5'"}}}) {
        for (const auto* value : values)
            rejected(path, "config_version=4\n[stage2]\n" + key + "=" + value + "\n");
    }

    write(path, "# retain this comment\nconfig_version=4\n[stage2]\n"
                "groot_balanced='auto'\ngiant_tail_balance = 1 # enabled\n"
                "[worker.2]\ngroot_balanced=0\n");
    ecm_config::TomlFile editor;
    std::string error;
    expect(editor.load(path.string(), error), "GUI editor rejected v4");
    expect(editor.get("stage2", "stage2_giant_tail_balance") == "true",
           "GUI loaded 1 as false");
    editor.set("stage1", "target", "npu");
    editor.set("workers.2.stage1", "target", "cpu");
    for (const auto* value : {"true", "false", "1", "0", "auto"}) {
        editor.set("stage2", "stage2_groot_balanced", value);
        editor.set("workers.2.stage2", "stage2_device", "3");
        const auto canonical = ecm_config::automatic_boolean_text(value, "groot fixture");
        expect(editor.save(error), "GUI editor failed to save v4");
        std::vector<ecm_config::TomlLine> lines;
        expect(ecm_config::read_toml(path.string(), lines), "GUI wrote invalid v4");
        expect(lines.front().raw == "# retain this comment", "GUI changed an unrelated source line");
        bool wrote_hardware = false, wrote_target = false;
        for (const auto& line : lines) {
            if (line.source_section == "stage1" && line.source_key == "hardware") wrote_hardware = true;
            if (line.source_section == "worker.2" && line.source_key == "stage1_hardware") wrote_target = true;
        }
        expect(wrote_hardware && wrote_target, "editor confused global and worker hardware keys");
        const auto stage2_global = ecm_config::read_stage2(ecm_config::cli_entries(lines, 1));
        const auto stage2_worker = ecm_config::read_stage2(ecm_config::cli_entries(lines, 2));
        expect(stage2_global.groot_balanced == canonical && stage2_worker.groot_balanced == "false" &&
               stage2_worker.device == 3, "GUI roundtrip changed worker or global values");
    }
    ecm_config::TomlFile concurrent;
    expect(concurrent.load(path.string(),error), "second editor failed to load v4");
    concurrent.set_double("workers.2.stage2","stage2_ratio_adjust",0.625);
    expect(concurrent.save(error), "second editor failed to save its worker adjustment");
    editor.set_int("stage2","stage2_device",1);
    expect(editor.save(error), "stale GUI editor could not merge an unrelated edit");
    expect(editor.get_double("workers.2.stage2","stage2_ratio_adjust",0)==0.625,
           "stale GUI save lost the worker adjustment");
}

int main(int argc, char** argv) {
    try {
        expect(argc == 3, "usage: fixture DEFAULT_TOML TEMP_TOML");
        std::vector<ecm_config::TomlLine> lines;
        expect(ecm_config::read_toml(argv[1], lines), "default TOML unavailable");
        const auto stage1 = ecm_config::read_stage1(ecm_config::cli_entries(lines, 1));
        const auto stage2 = ecm_config::read_stage2(ecm_config::cli_entries(lines, 1));
        expect(stage1.progress_average_seconds == 0 && stage1.edwards_doubling == 1 &&
               stage1.cuda_slice_depth == 3 && !stage1.cuda_low_cpu &&
               stage1.stage1_cpu_memory_mib == 512 && stage1.stage1_cpu_curve_memory_mib == 0 &&
               stage1.ntt_memory_mib == 0,
               "unexpected default Stage1 tuning/memory policy");
        expect(stage2.execution_device == "cpu" && stage2.device == -1 &&
               stage2.groot_balanced == "auto" && stage2.cpu_tune_repeat_min == 3 &&
               stage2.cpu_tune_repeat_max == 10 && stage2.cpu_memory_mib == 4096 &&
               stage2.cpu_curve_workers == 0 && stage2.arena == 0 && stage2.parallel == 1,
               "unexpected default Stage2 selection/memory policy");
        for (const char* name : {"ecm.readme.toml", "ecm.toml.example"}) {
            const auto path = fs::path(argv[1]).parent_path() / name;
            std::vector<ecm_config::TomlLine> reference;
            expect(ecm_config::read_toml(path.string(), reference), name);
            const auto entries = ecm_config::cli_entries(reference, 1);
            (void)ecm_config::read_stage1(entries);
            (void)ecm_config::read_stage2(entries);
        }
        for (const std::string hardware : {"cpu", "gpu"}) {
            for (const std::string suffix : {".toml", ".default"}) {
                const auto preset = fs::path(argv[1]).parent_path() / ("ecm." + hardware + suffix);
                std::vector<ecm_config::TomlLine> workflow;
                expect(ecm_config::read_toml(preset.string(), workflow), "missing workflow preset");
                expect(ecm_config::configured_workflow_worker_count(workflow, preset.string()) == 1,
                       "preset must configure one worker");
                const auto entries = ecm_config::cli_entries(workflow, 1);
                expect(ecm_config::read_stage1(entries).execution_target == hardware &&
                       ecm_config::read_stage2(entries).execution_device == hardware,
                       "workflow preset selects inconsistent hardware");
            }
        }
        const fs::path temp = argv[2];
        versions_and_addresses(temp);
        schema_addresses();
        stage1_hardware(temp);
        stage2_renames(temp);
        unified_memory_and_conflicts(temp);
        in_place_legacy_key_upgrade(temp);
        projection(temp);
        consumer_isolation(temp);
        domains_and_editor(temp);
        fs::remove(temp);
        fs::remove(temp.string() + ".bak");
        std::cout << "TOML v4 parser, worker projections, GUI editor and generated defaults: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
