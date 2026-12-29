#include "io/config.h"
#include "io/generated/ecm_toml_template.h"
#include "ecm/stage1/selection.h"
#include "ecm/stage1/ntt_length.h"
#include "ecm/stage1/prpll_length.h"
#include <fstream>

std::optional<ecm_stage1::NttConvolution> parse_ntt_convolution(std::string_view value) {
    using ecm_stage1::NttConvolution;
    const auto name = ecm_stage1::lower_ascii(value);
    if (name == "auto") return NttConvolution::Automatic;
    if (name == "linear") return NttConvolution::Linear;
    if (name == "weighted") return NttConvolution::Weighted;
    if (name == "13") return NttConvolution::Crt13;
    if (name == "20") return NttConvolution::Crt20;
    if (name == "21") return NttConvolution::Crt21;
    if (name == "prpll-3161" || name == "71") return NttConvolution::Prpll3161;
    if (name == "prpll-323161" || name == "74") return NttConvolution::Prpll323161;
    return {};
}

static bool read_config_impl(std::istream& input, const std::string& path, ParsedConfig& parsed,
                             int active_worker,
                             std::vector<ecm_config::TomlKeyRenameEdit>* pending_upgrades) {
    try {
        parsed = ParsedConfig{};
        parsed.path = path;
        if (!ecm_config::read_toml(input, path, parsed.lines, ecm_config::TomlReadMode::Stage1,
                                  nullptr, &parsed.config_version, active_worker, pending_upgrades))
            return false;
        for (const auto& line : parsed.lines)
            if (line.kind == ecm_config::TomlLine::Kind::KeyValue && line.recognized && !line.deferred) {
                const auto* meta = ecm_config::toml_option(line.section, line.key);
                try {
                    ecm_config::Stage1Values scratch;
                    ecm_config::apply(scratch, {{line.key, line.value}},
                                      ecm_config::stage1_bindings);
                    ecm_stage1::Selection s;
                    std::vector<unsigned> affinity;
                    bool valid = true;
                    const auto &key = line.key, &v = line.value;
                    if (key == "curve")
                        valid = v.empty() || ecm_stage1::parse_curve_model(v, s.curve);
                    else if (key == "target")
                        valid = ecm_stage1::parse_execution_target(v, s.target);
                    else if (key == "impl")
                        valid = parsed.config_version >= 3
                                    ? ecm_stage1::parse_cpu_implementation_policy(v, s)
                                    : ecm_stage1::parse_cpu_implementation(v, s.cpu_implementation);
                    else if (key == "reduction")
                        valid = ecm_stage1::parse_simd_reduction(v, s.simd_reduction);
                    else if (key == "cpu_mont_chain")
                        valid = ecm_stage1::parse_cpu_montgomery_chain(v, s.cpu_montgomery_chain);
                    else if (key == "lcm")
                        valid = ecm_stage1::parse_scalar_construction(v, s.scalar_construction);
                    else if (key == "gpu_algorithm")
                        valid = ecm_stage1::parse_gpu_algorithm_policy(v, s);
                    else if (key == "ntt_max_batch")
                        valid = scratch.ntt_max_batch >= ecm_config::limits::stage1_ntt_max_batch_minimum &&
                                scratch.ntt_max_batch <= ecm_config::limits::stage1_ntt_max_batch_maximum;
                    else if (key == "ntt_batch_target_percent")
                        valid = scratch.ntt_batch_target_percent >= ecm_config::limits::stage1_ntt_batch_target_percent_minimum &&
                                scratch.ntt_batch_target_percent <= ecm_config::limits::stage1_ntt_batch_target_percent_maximum;
                    else if (key == "ntt_type_pm1")
                        valid = scratch.ntt_type_pm1 == 0 || scratch.ntt_type_pm1 == 1 || scratch.ntt_type_pm1 == 12 ||
                                scratch.ntt_type_pm1 == 20 || scratch.ntt_type_pm1 == 21 ||
                                scratch.ntt_type_pm1 == 71 || scratch.ntt_type_pm1 == 74;
                    else if (key == "ntt_pad_batch")
                        valid = scratch.ntt_pad_batch == 0 || scratch.ntt_pad_batch == 1;
                    else if (key == "ntt_warp_tail")
                        valid = v == "auto" || v == "true" || v == "false" || v == "0" || v == "1";
                    else if (key == "ntt_convolution")
                        valid = parse_ntt_convolution(v).has_value();
                    else if (key == "ntt_curve_init") {
                        ecm_stage1::Stage1NttOptions options;
                        valid = ecm_stage1::parse_ntt_curve_init_policy(v, options);
                    }
                    else if (key == "ntt_length")
                        valid = scratch.ntt_length == 0 || (scratch.ntt_length >= 2 &&
                            (ecm_stage1::stage1_ntt_power_of_two(unsigned(scratch.ntt_length)) ||
                             scratch.ntt_length == 192 || scratch.ntt_length == 384 ||
                             ecm_stage1::stage1_ntt_radix3(unsigned(scratch.ntt_length)) ||
                             ecm_stage1::stage1_ntt_supported_radix5(unsigned(scratch.ntt_length)) ||
                             ecm_stage1::prpll_supported_length(unsigned(scratch.ntt_length))));
                    else if (key == "ntt_bpw")
                        valid = scratch.ntt_bpw == 0 || scratch.ntt_bpw >= 16;
                    else if (key == "gpu_param")
                        valid = v == "0" || v == "2" || v == "3";
                    else if (key == "device")
                        valid = scratch.device >= 0;
                    else if (key == "naf_w")
                        valid = scratch.naf_w == 0 || (scratch.naf_w >= 2 && scratch.naf_w <= 12);
                    else if (key == "naf_memory_mb")
                        valid = scratch.naf_memory_mb >= ecm_config::limits::stage1_naf_memory_mb_minimum &&
                                scratch.naf_memory_mb <= ecm_config::limits::stage1_naf_memory_mb_maximum;
                    else if (key == "ntt_memory_mib")
                        valid = scratch.ntt_memory_mib >= 0;
                    else if (key == "tpi")
                        valid = scratch.tpi >= 1 && scratch.tpi <= 32 &&
                                !(scratch.tpi & (scratch.tpi - 1));
                    else if (key == "wg_size")
                        valid = scratch.wg_size >= 0;
                    else if (key == "sync_mode")
                        valid = v == "incremental" || v == "full";
                    else if (key == "affinity")
                        affinity = ecm_config::affinity_indices(v);
                    if (!valid)
                        throw std::runtime_error("value is outside the supported domain");
                    const bool global = line.section == "shared" || line.section == "stage1" ||
                                        line.section == "stage2";
                    const bool worker =
                        line.worker_scope > 0 &&
                        line.section != "workers." + std::to_string(line.worker_scope);
                    if (global || worker)
                        for (const auto& binding : ecm_config::stage1_bindings)
                            if (line.key == binding.key) {
                                auto& scope = parsed.stage1[global ? 0 : line.worker_scope];
                                binding.copy(scope.values, scratch);
                                if (key == "curve")
                                    scope.selection.curve = s.curve;
                                else if (key == "target")
                                    scope.selection.target = s.target;
                                else if (key == "impl") {
                                    scope.selection.cpu_implementation = s.cpu_implementation;
                                    scope.selection.cpu_implementation_rules = std::move(s.cpu_implementation_rules);
                                }
                                else if (key == "reduction")
                                    scope.selection.simd_reduction = s.simd_reduction;
                                else if (key == "cpu_mont_chain")
                                    scope.selection.cpu_montgomery_chain = s.cpu_montgomery_chain;
                                else if (key == "lcm")
                                    scope.selection.scalar_construction = s.scalar_construction;
                                else if (key == "affinity")
                                    scope.affinity_cpus = std::move(affinity);
                                if (std::find(scope.bindings.begin(), scope.bindings.end(),
                                              &binding) == scope.bindings.end())
                                    scope.bindings.push_back(&binding);
                                break;
                            }
                } catch (const std::exception& e) {
                    throw std::runtime_error(ecm_config::config_diagnostic(
                        path, line.line_number, line.worker_scope, line.source_key,
                        ecm_config::toml_source_rhs(line), e.what(),
                        meta ? std::string(meta->type) + " " + meta->domain : "documented scalar"));
                }
            }
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return false;
    }
}

bool read_config(const std::string& path, ParsedConfig& parsed, int active_worker) {
    std::vector<ecm_config::TomlKeyRenameEdit> pending_upgrades;
    bool ok = false;
    {
        std::ifstream input(std::filesystem::u8path(path), std::ios::binary);
        ok = read_config_impl(input, path, parsed, active_worker, &pending_upgrades);
    }
    if (ok && !pending_upgrades.empty())
        ecm_config::upgrade_renamed_keys_in_place(path, pending_upgrades, parsed.lines);
    return ok;
}

bool read_config(std::istream& input, const std::string& path, ParsedConfig& parsed, int active_worker) {
    return read_config_impl(input, path, parsed, active_worker, nullptr);
}

void project_stage1_config(const ParsedConfig& parsed, int worker, EcmQueueConfig& cfg) {
    cfg = EcmQueueConfig{};
    cfg.config_version = parsed.config_version;
    ecm_config::Stage2Values tuning;
    ecm_config::apply(tuning, ecm_config::selected_entries(parsed.lines, worker, {"stage2_tune_runtime"}, parsed.path),
                      ecm_config::stage2_bindings);
    cfg.ntt_tune_runtime = tuning.tune_runtime;
    // Defaults are supplied at projection time, never inferred from absent keys.
    ecm_stage1::parse_curve_model(cfg.curve_model, cfg.selection.curve);
    ecm_stage1::parse_execution_target(cfg.execution_target, cfg.selection.target);
    ecm_stage1::parse_cpu_implementation(cfg.cpu_implementation, cfg.selection.cpu_implementation);
    ecm_stage1::parse_simd_reduction(cfg.simd_reduction, cfg.selection.simd_reduction);
    ecm_stage1::parse_cpu_montgomery_chain(cfg.cpu_mont_chain, cfg.selection.cpu_montgomery_chain);
    ecm_stage1::parse_scalar_construction(cfg.scalar_construction,
                                          cfg.selection.scalar_construction);
    cfg.affinity_cpus = ecm_config::affinity_indices(cfg.affinity);
    for (const int scope : {0, worker}) {
        const auto found = parsed.stage1.find(scope);
        if (found == parsed.stage1.end())
            continue;
        bool legacy_threads = false, cpu_threads = false, gpu_threads = false;
        for (const auto* binding : found->second.bindings) {
            binding->copy(cfg, found->second.values);
            cfg.config_keys.insert(binding->key);
            const std::string key = binding->key;
            legacy_threads |= key == "stage1_threads";
            cpu_threads |= key == "stage1_cpu_compute_threads";
            gpu_threads |= key == "stage1_gpu_init_threads";
            const auto& selected = found->second;
            if (key == "curve")
                cfg.selection.curve = selected.selection.curve;
            else if (key == "target")
                cfg.selection.target = selected.selection.target;
            else if (key == "impl") {
                cfg.selection.cpu_implementation = selected.selection.cpu_implementation;
                cfg.selection.cpu_implementation_rules = selected.selection.cpu_implementation_rules;
            }
            else if (key == "reduction")
                cfg.selection.simd_reduction = selected.selection.simd_reduction;
            else if (key == "cpu_mont_chain")
                cfg.selection.cpu_montgomery_chain = selected.selection.cpu_montgomery_chain;
            else if (key == "lcm")
                cfg.selection.scalar_construction = selected.selection.scalar_construction;
            else if (key == "affinity")
                cfg.affinity_cpus = selected.affinity_cpus;
        }
        const auto& values = found->second.values;
        if (cpu_threads || legacy_threads)
            cfg.cpu_compute_threads = cpu_threads ? values.cpu_compute_threads : values.stage1_threads;
        if (legacy_threads && !gpu_threads)
            cfg.gpu_init_threads = values.stage1_threads;
        if (worker <= 0)
            break;
    }
    if (const auto hardware = ecm_config::worker_hardware(parsed.lines, worker, "target"); !hardware.empty()) {
        cfg.execution_target = hardware;
        ecm_stage1::parse_execution_target(hardware, cfg.selection.target);
        cfg.config_keys.insert("target");
    }
    if (cfg.config_keys.count("shared_cpu_affinity")) cfg.affinity_cpus.clear();
    ecm_stage1::parse_gpu_algorithm_policy(cfg.gpu_algorithm, cfg.selection);
    cfg.selection.gpu_param = cfg.gpu_param;
    if (cfg.config_version < 3) cfg.handoff_mode.clear();
    else cfg.ntt_tune_file = cfg.shared_tune_file;
}

// Stage2 compatibility projection; Stage1 uses parsed sources + io/normalize.
bool ecm_queue_config_load(const std::string& path, EcmQueueConfig& cfg) {
    return ecm_queue_config_load(path, 1, cfg);
}

bool ecm_queue_config_load(const std::string& path, int worker, EcmQueueConfig& cfg,
                           const std::vector<const char*>& inherited_fields) {
    try {
        std::vector<ecm_config::TomlLine> lines;
        if(!ecm_config::read_toml(path,lines,ecm_config::TomlReadMode::Stage2,nullptr,nullptr,worker))return false;
        ecm_queue_config_project(lines,path,worker,cfg,inherited_fields);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return false;
    }
}

void ecm_queue_config_project(const std::vector<ecm_config::TomlLine>& lines, const std::string& path,
                             int worker, EcmQueueConfig& cfg,
                             const std::vector<const char*>& inherited_fields) {
    // Stage2 inherits only the legacy settings it actually uses.
    std::vector<const char*> fields={"b2_ratio","priority","skip","worktodo"};
    fields.insert(fields.end(),inherited_fields.begin(),inherited_fields.end());
    const auto entries=ecm_config::selected_entries(lines,worker,fields,path);
    cfg=EcmQueueConfig{};
    static_cast<ecm_config::Stage1Values&>(cfg)=ecm_config::read_stage1(entries);
    cfg.config_version = ecm_config::toml_document_version(lines);
    const auto inherited_error = [&](const char* key, const std::string& value,
                                     const char* reason, const char* expected) {
        const auto source = std::find_if(lines.rbegin(), lines.rend(), [&](const auto& line) {
            return line.kind == ecm_config::TomlLine::Kind::KeyValue && line.recognized &&
                   line.key == key && line.section == "workers." + std::to_string(worker) + ".stage1";
        });
        auto effective = source;
        if (effective == lines.rend())
            effective = std::find_if(lines.rbegin(), lines.rend(), [&](const auto& line) {
                return line.kind == ecm_config::TomlLine::Kind::KeyValue && line.recognized &&
                       line.key == key && line.section == "stage1";
            });
        return std::runtime_error(effective == lines.rend() ?
            ecm_config::config_diagnostic(path,0,worker,key,value,reason,expected) :
            ecm_config::config_diagnostic(path,effective->line_number,effective->worker_scope,
                effective->source_key,ecm_config::toml_source_rhs(*effective),reason,expected));
    };
    if(cfg.device<0)
        throw inherited_error("device",std::to_string(cfg.device),"invalid inherited Stage1 device","integer >= 0");
    if(!ecm_stage1::parse_scalar_construction(cfg.scalar_construction,cfg.selection.scalar_construction))
        throw inherited_error("lcm",cfg.scalar_construction,"invalid inherited Stage1 scalar convention","1|12");
}

bool ecm_queue_config_write_default(const std::string& path) {
    std::ofstream out(path, std::ios::trunc);
    if (!out)
        return false;
    out << ecm_config::default_toml;
    out.close();
    return !out.fail();
}
