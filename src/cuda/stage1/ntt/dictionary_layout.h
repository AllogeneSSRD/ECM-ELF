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

// Host fallback keeps the table and all status factors live while each worker builds one lane.
inline size_t host_dictionary_capacity(size_t limit_words, size_t entries, size_t words, size_t curves) {
    const size_t reserved = (4 * entries + 1) * curves * words;
    const size_t scratch = 8 * entries * words;
    return limit_words > reserved && scratch ? (limit_words - reserved) / scratch : 0;
}

} // namespace ecm_mersenne_ntt
