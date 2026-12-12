#ifndef ECM_STAGE1_GWNUM_ABI_H
#define ECM_STAGE1_GWNUM_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECM_GWNUM_ABI_VERSION 1u
#define ECM_GWNUM_PLUGIN_FILENAME L"gwnum.dll"
#define ECM_GWNUM_GET_API_SYMBOL "ecm_gwnum_get_api"
#define ECM_GWNUM_EDWARDS_ABI_VERSION 1u
#define ECM_GWNUM_EDWARDS_GET_API_SYMBOL "ecm_gwnum_edwards_get_api"

/* All integers use exactly words little-endian 32-bit limbs in caller-owned
 * buffers. Modulus and coordinates must be unsigned, with residues below the
 * modulus. A zero exponent requests a general modulus plan. A nonzero exponent
 * is the exact p in 2^p-1. To start a new ladder, omit both X1 and Z1; to resume,
 * supply both. The other pointers must be present. */
typedef struct ecm_gwnum_api {
    uint32_t abi_version;
    uint32_t struct_size;
    const char* gwnum_version;
    void* (*create)(const uint32_t* modulus, uint32_t words, uint32_t mersenne_exponent,
                    const uint32_t* a24, const uint32_t* xdiff, const uint32_t* x0,
                    const uint32_t* z0, const uint32_t* x1, const uint32_t* z1,
                    char* error, uint32_t error_size);
    /* One byte per scalar bit, in execution order. Zero denotes success. */
    int (*advance)(void* context, const uint8_t* bits, size_t count,
                   char* error, uint32_t error_size);
    /* Read the current pair or omit both X1 and Z1 to read only the first point.
     * A nonzero return leaves all output buffers unspecified. */
    int (*read)(void* context, uint32_t* x0, uint32_t* z0, uint32_t* x1, uint32_t* z1,
                char* error, uint32_t error_size);
    void (*destroy)(void* context);
} ecm_gwnum_api;

/* The getter returns NULL for unsupported ABI versions. The table and version
 * string belong to the DLL and remain valid while the DLL is loaded. */
typedef const ecm_gwnum_api* (*ecm_gwnum_get_api_fn)(uint32_t abi_version);

/* A worker-local arithmetic plan for [sigma](12,40) on the Atkin–Morain
 * auxiliary curve. Nonzero exponent selects the full Mersenne carrier.
 * Point coordinates are Jacobian and use the caller's binary limb width. */
typedef struct ecm_gwnum_edwards_api {
    uint32_t struct_size;
    void* (*create)(const uint32_t* modulus, uint32_t words, uint32_t mersenne_exponent);
    int (*auxiliary_point)(void* context, uint64_t sigma, uint32_t* x, uint32_t* y, uint32_t* z);
    void (*destroy)(void* context);
    int (*multiply)(void* context, const uint32_t* left, const uint32_t* right, uint32_t* out);
} ecm_gwnum_edwards_api;

typedef const ecm_gwnum_edwards_api* (*ecm_gwnum_edwards_get_api_fn)(uint32_t abi_version);

/* Optional Edwards NAF engine. One handle per worker and modulus. Reset
 * imports plain XYZ and a table of 2..1024 odd multiples (x,y,dxy,x+y),
 * each component occupying words limbs. Advance consumes signed MSB-first
 * digits (zero or odd, absolute value < 2*entries). Older plugins may
 * reject non-power-of-two sizes at create. A failed operation invalidates the handle. */
#define ECM_GWNUM_NAF_ABI_VERSION 1u
#define ECM_GWNUM_NAF_GET_API_SYMBOL "ecm_gwnum_naf_get_api"
typedef struct ecm_gwnum_naf_api {
    uint32_t struct_size;
    void* (*create)(const uint32_t* modulus, uint32_t words, uint32_t exponent, uint32_t entries,
                    char* error, uint32_t size);
    int (*reset)(void*, const uint32_t* xyz, const uint32_t* table, char* error, uint32_t size);
    int (*advance)(void*, const int16_t* digits, size_t count, char* error, uint32_t size);
    int (*read)(void*, uint32_t* xyz, char* error, uint32_t size);
    void (*destroy)(void*);
    /* Optional tail, check struct_size before use. For a Mersenne carrier,
     * build odd multiples from contiguous (x,y,d) and export the product
     * of their Z coordinates. The host inverts it modulo the real target.
     * Call reset_prepared with that inverse, or reset to abandon the table. */
    int (*prepare_dictionary)(void*, const uint32_t* xyd, uint32_t* product, char* error, uint32_t size);
    int (*reset_prepared)(void*, const uint32_t* xyz, const uint32_t* inverse, char* error, uint32_t size);
} ecm_gwnum_naf_api;

typedef const ecm_gwnum_naf_api* (*ecm_gwnum_naf_get_api_fn)(uint32_t abi_version);

#ifdef __cplusplus
}
#endif

#endif
