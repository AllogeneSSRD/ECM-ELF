#pragma once

#include <cstdint>
#include <optional>
#include <string>

struct EcmAndroidRunRequest {
    std::string n_expr;
    double b1 = 2000.0;
    double b2 = 0.0;
    uint32_t gpu_curves = 64;
    int device_index = 0;
    bool verbose = false;
    double gpu_ckpt_sec = 600.0;
    bool sigma_fixed = false;
    uint64_t sigma = 0;
    bool edwards_ntt = false;
    int ntt_type = -1; // Automatic
    std::string batch_options;
    std::string worktodo;
    std::string mul_path;
    std::string sqr_path;
    std::string add_path;
    std::string sub_path;
    std::string special_mult_path;
    std::string save_file;
    bool save_append = false;
};

struct EcmAndroidTuneRequest {
    std::string spec;
    double b1;
    int device_index;
};

std::string run_ecm_android(const EcmAndroidRunRequest& req);
std::string run_edwards_ntt_android(const EcmAndroidRunRequest& req);
std::string run_edwards_tune_android(const EcmAndroidTuneRequest& req);
// A source imports a validated snapshot. An empty source inspects the active profile.
std::optional<std::size_t> android_tune_profile(const std::string& source);
