#pragma once

// Defaults and input bindings are generated from config/ecm_options.json.
// Worker override rules are shared with Stage2/GUI.
#include "ecm/application/configuration/generated/ecm_config_generated.h"
#include "ecm/stage1/ntt_options.h"
#include "ecm/stage1/selection.h"
#include <iosfwd>
#include <map>
#include <optional>

std::optional<ecm_stage1::NttConvolution> parse_ntt_convolution(std::string_view value);

struct EcmQueueConfig : ecm_config::Stage1Values {
    bool ntt_tune_runtime = true;
    int config_version = ecm_config::business_config_version;
    // Presence only; raw values/locations remain in ParsedConfig. This keeps
    // explicit configuration distinct from mode-specific omitted-value policy.
    std::set<std::string> config_keys;
    ecm_stage1::Selection selection;
    std::vector<unsigned> affinity_cpus;
};

struct ParsedConfig {
    struct Stage1Scope {
        // Only keys in bindings are present. Other fields are never projected.
        ecm_config::Stage1Values values;
        ecm_stage1::Selection selection;
        std::vector<unsigned> affinity_cpus;
        std::vector<const ecm_config::Binding<ecm_config::Stage1Values>*> bindings;
    };
    std::string path;
    int config_version = ecm_config::business_config_version;
    std::vector<ecm_config::TomlLine> lines;
    std::map<int, Stage1Scope> stage1;
};

// Defaults followed by global values, then the selected worker's explicit
// values. Uses typed values retained by read_config; no source text is
// reparsed.
void project_stage1_config(const ParsedConfig&, int worker, EcmQueueConfig&);

// Stage1 validates its own/shared fields for the active worker. Foreign values
// remain in the snapshot for explicit receiver projections.
bool read_config(const std::string& path, ParsedConfig& parsed, int active_worker = 0);
bool read_config(std::istream&, const std::string& path, ParsedConfig& parsed, int active_worker);

// Stage2 validates its own/shared fields, plus only the legacy Stage1 defaults
// requested by the caller. Omit overridden defaults from inherited_fields.
bool ecm_queue_config_load(const std::string& path, EcmQueueConfig& cfg);
bool ecm_queue_config_load(const std::string& path, int worker, EcmQueueConfig& cfg,
                          const std::vector<const char*>& inherited_fields =
                              {"device","tmp_dir","verbose","lcm","finished"});
void ecm_queue_config_project(const std::vector<ecm_config::TomlLine>& lines, const std::string& path,
                             int worker, EcmQueueConfig& cfg,
                             const std::vector<const char*>& inherited_fields);
bool ecm_queue_config_write_default(const std::string& path);
