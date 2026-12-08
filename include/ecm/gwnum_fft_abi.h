#pragma once
#include <stdint.h>

/* A layout is identified within one build of the GWNUM FFT library. */
typedef struct {
    uint64_t length;
    uint32_t ordinal, type, arch, pass1, pass2, clm;
} ecm_gw_fft_layout;

typedef struct {
    uint64_t length, exponent;
    uint32_t ordinal, threads, concurrent;
    double seconds;
    int (*stop)(void);
} ecm_gw_fft_request;

typedef struct {
    ecm_gw_fft_layout layout;
    double transforms_per_second, max_roundoff;
} ecm_gw_fft_sample;

typedef struct {
    uint32_t abi, size;
    const char *build, *cpu;
    /* 1: measured, 0: no such exact-length implementation, -1: error.
       A zero sampling duration enumerates a layout without timing it. */
    int (*measure)(const ecm_gw_fft_request*, ecm_gw_fft_sample*, char*, uint32_t);
} ecm_gw_fft_api;

typedef struct {
    ecm_gw_fft_api base;
    /* First native cyclic benchmark length at or above minimum_length,
       or zero when the library cannot admit the exponent. */
    uint64_t (*next_length)(uint64_t exponent, uint64_t minimum_length);
} ecm_gw_fft_api_v2;

typedef const ecm_gw_fft_api* (*ecm_gw_fft_get_api_fn)(uint32_t);
