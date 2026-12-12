#pragma once

#include <cstddef>

namespace ecm_mersenne_ntt {

// Per curve. One entry of the final table must cover the three input
// coordinates it replaces. The five 2P spectra and the final d spectrum
// stay live during generation. Export-only producers have no table here.
struct DictionaryLayout {
    size_t entries, words, length, fields;

    size_t spectra() const { return entries * fields * length * 8; }
    size_t scratch() const { return entries * 4 * words * 4; }
    bool overlays() const {
        return entries && fields * length * 8 >= 3 * words * 4 &&
               spectra() >= 6 * length * 8 + scratch();
    }
    size_t extra() const { return overlays() ? 0 : scratch(); }
};

} // namespace ecm_mersenne_ntt
