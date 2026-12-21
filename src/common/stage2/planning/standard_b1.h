#pragma once
#include <cstdint>

// PrimeNet ECM progress report, 25..75 digits in steps of five.
inline constexpr std::uint64_t ecm_standard_b1[] = {
    50000,     250000,    1000000,   3000000,       11000000,      44000000,
    110000000, 260000000, 800000000, 2400000000ull, 7200000000ull,
};
