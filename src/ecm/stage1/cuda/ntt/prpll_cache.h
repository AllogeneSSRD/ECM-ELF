#pragma once
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_stage1 { struct Stage1NttOptions; }

namespace ecm_mersenne_ntt {
struct PrpllRecipe {
    std::string fft, uses;
};

bool prpll_exporter_available();
unsigned prpll_recipe_length(std::string_view fft);
std::vector<PrpllRecipe> prpll_recipes(unsigned p, unsigned length = 0);
std::filesystem::path cache_prpll_recipe(int device, unsigned p, const PrpllRecipe&,
    const ecm_stage1::Stage1NttOptions&, const std::filesystem::path& import = {});
}
