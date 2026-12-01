#pragma once
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ecm_stage1 { struct Stage1NttOptions; }

namespace ecm_mersenne_ntt {
struct PrpllRecipe {
    std::string fft, uses;
};

unsigned prpll_recipe_length(std::string_view fft);
std::vector<PrpllRecipe> prpll_recipes(unsigned type, unsigned p, unsigned length = 0, unsigned bpw = 0);
bool prpll_recipe_accepts(unsigned type, unsigned p, const std::string& fft, unsigned bpw);
using PrpllUseAxis = std::pair<std::string_view, std::vector<int>>;
std::vector<PrpllUseAxis> prpll_use_axes(unsigned type, bool edwards);
std::string prpll_set_use(std::string_view uses, std::string_view key, int value);
std::filesystem::path cache_prpll_recipe(int device, unsigned p, const PrpllRecipe&,
    const ecm_stage1::Stage1NttOptions&);
}
