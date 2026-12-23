#pragma once
#include <string_view>

struct ParsedConfig;

namespace ecm_stage1_module {
int run(std::string_view backend, int device, int argc, char** argv, const ParsedConfig* config);
}

namespace ecm_stage2_module {
int run(int argc, char** argv);
}
