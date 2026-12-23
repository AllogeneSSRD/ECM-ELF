#pragma once
#include <string>

#if defined(ECM_STAGE1_MODULE_WORKER)
#include "ecm/stage1/module_abi.h"
#endif

struct ParsedConfig;
namespace ecm_stage1 {
struct TaskDependencies;
struct Stage1Options;
}

namespace ecm_stage1_app {
struct ParsedCli;
struct Stage1Settings;
struct InputPaths;

#if defined(ECM_STAGE1_MODULE_WORKER)
int run(int argc, char** argv, const ecm_stage1_module_request& request);
#else
int run(int argc, char** argv, bool explicit_stage1);
#endif

ecm_stage1::TaskDependencies stage1_tasks(const ecm_stage1::Stage1Options& options);
int run_worktodo(const ParsedCli& input, Stage1Settings& settings,
                 const ParsedConfig& parsed_config, const InputPaths& input_paths,
                 const std::string& ini);
} // namespace ecm_stage1_app
