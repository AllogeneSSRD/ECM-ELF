#pragma once

#include "context.h"

unsigned long long gcd_u64(unsigned long long a, unsigned long long b);

unsigned long long phi_u64(unsigned long long n);

unsigned long long real_shape_words(unsigned long long P, int S, bool* ok);

bool real_run_geometry(unsigned long long p, int bits, ecm_stage2::Geometry& g);

bool real_run_words(unsigned long long P, int S, unsigned long long* out_words, unsigned long long* n_fold,
                    unsigned long long* n_tree);

// Host-only planning result; no curve execution or device ownership.
struct Stage2PlanRuntime {
    size_t freeb = 0, totalb = 0, reserve = 0, cap = 0;
    unsigned long long D = 0, P_baby = 0;
    bool s4_on = false, baby_wheel_device = false;
};

int prepare_stage2_plan(ecm_stage2::ModulusContext& L, size_t nw, unsigned long long sigma, unsigned long long B1,
                        unsigned long long B2, unsigned long long D_in, bool choose_d, int curves,
                        bool d_plan_only, ecm_stage2::Plan* plan_result, Stage2PlanRuntime& runtime,
                        uint64_t b2_min = 0);
