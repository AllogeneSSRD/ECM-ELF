#pragma once
#include "stage2_gw_abi.h"

// Optional sidecar. No change to the Stage2 v1-v6 tables or requests.
namespace ecm_pm {
enum Kind : uint32_t { raw, prepared, monic, low, fold };
enum Policy : uint32_t { standard, toggle_writes, shared_fft };
struct Request {
    uint32_t bits, mersenne, threads, repeats, memory_mib;
    Kind kind;
    uint32_t size, source; // EDS circular length and phi, or tree operand degree twice
    const ecm_gw_fft_layout* layouts;
    uint32_t layout_count;
};
struct Shape {
    uint32_t bits, mersenne, threads;
    Kind kind;
    uint32_t size, source;
    char layout[256], isa[16];
};
struct Sample {
    Shape shape;
    uint32_t fft_length, planned_mib;
    Policy policy;
    double seconds, prepare, min_seconds, max_seconds, roundoff;
    double baseline; // Paired default price for model terms that cannot replay the winner.
};
struct Rules { const Sample* rows; uint32_t count; uint64_t* applied; };
// Optional automatic planning entry. A null output sample buffer performs
// preflight only. Measurement reconstructs the same coefficient FFT context.
struct Bounds {
    uint64_t b1,b2,d;
    const char* known; // colon-separated decimal factors, or null
};
struct Geometry {
    uint64_t d,degree,length,terms;
    uint32_t fft_length,lanes,cache;
    double planned_mib;
    char layout[256],isa[16];
};
using Automatic = int (*)(const Request*,const Bounds*,Geometry*,Sample*,uint32_t,char*,uint32_t);
using Exchange = Rules (*)(Rules);
using Measure = int (*)(const Request*, Sample*, uint32_t, char*, uint32_t);
}
