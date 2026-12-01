#pragma once
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ecm_stage1 { struct Stage1NttOptions; }

namespace ecm_mersenne_ntt {
enum class PrpllPlanKind { Pm1, Edwards };

struct PrpllRecipe {
    std::string fft, uses;
};

unsigned prpll_recipe_length(std::string_view fft);
std::vector<PrpllRecipe> prpll_recipes(unsigned type, unsigned p, unsigned length = 0, unsigned bpw = 0);
bool prpll_recipe_accepts(unsigned type, unsigned p, const std::string& fft, unsigned bpw);
struct PrpllUseAxis {
    const char* key;
    const char* label;
    int digit_place; // Zero replaces the entire setting. Otherwise replace one decimal digit.
    std::vector<int> values;
};
std::vector<PrpllUseAxis> prpll_use_axes(unsigned type, bool edwards);
std::optional<int> prpll_use_value(std::string_view uses, std::string_view key);
std::string prpll_set_use(std::string_view uses, std::string_view key, int value);
std::filesystem::path cache_prpll_recipe(int device, unsigned p, const PrpllRecipe&,
    const ecm_stage1::Stage1NttOptions&, PrpllPlanKind kind = PrpllPlanKind::Pm1);
}
