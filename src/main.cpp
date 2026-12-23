#include "application/stage1/driver.h"
#include "application/stage1/arguments.h"
#include "application/stage1/normalize.h"
#include "application/worker_dispatch.h"
#if defined(ECM_STAGE1_DLL_PILOT)
#include "application/backend_module.h"
#endif
#include "common/prpcf/prpcf.h"
#include "cpu/gwnum/gwnum_fft_tune.h"
#include "ecm/platform/cuda_loading.h"
#include "ecm/platform/stop.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#ifndef ECM_HAS_CUDA_STAGE1
#define ECM_HAS_CUDA_STAGE1 0
#endif

using ecm_stage1_app::get_exe_dir_local;

#if defined(_WIN32) && !defined(ECM_STAGE1_MODULE_WORKER)
extern "C" __declspec(dllexport) void ecm_stage_cli_worker() {}
#if defined(ECM_STAGE1_DLL_PILOT)
extern "C" __declspec(dllexport) void ecm_combined_stage2_worker() {}
#endif
#endif

#if defined(ECM_STAGE1_MODULE_WORKER)
int ecm_stage1_worker(int argc, char** argv, const ecm_stage1_module_request& request) {
#else
int main(int argc, char** argv) {
#ifdef ECM_PRIMENET
    if (argc > 1 && std::string_view(argv[1]) == "primenet") {
        extern int ecm_primenet_main(int, char**, const std::string&);
        return ecm_primenet_main(argc, argv, get_exe_dir_local());
    }
#endif
    ecm_gw_fft_tune::CommandLine tune_arguments(argc, argv);
    const std::string_view stage = argc > 1 ? argv[1] : "";
    const bool refresh = argc > 2 && (stage == "-tune" || stage == "--tune") &&
                         std::string_view(argv[2]) == "refresh";
    if (stage == "stage2" || refresh) {
        try {
#if defined(ECM_STAGE1_DLL_PILOT)
            if (refresh) return ecm_stage2_module::run(argc, argv);
            argv[1] = argv[0];
            return ecm_stage2_module::run(argc - 1, argv + 1);
#else
            return ecm_cli::run_stage2(argc, argv);
#endif
        } catch (const std::exception& failure) {
            std::cerr << "ecm stage2: " << failure.what() << '\n';
            return 1;
        }
    }
    const bool explicit_stage1 = stage == "stage1";
    if (explicit_stage1) {
        argv[1] = argv[0];
        ++argv;
        --argc;
    }
#endif
#if ECM_HAS_CUDA_STAGE1
    ecm_cuda_default_module_loading();
#endif
    if (argc > 1 && std::string_view(argv[1]) == "prpcf") try {
        const std::string_view mode = argc > 2 ? argv[2] : "";
        const auto root = std::filesystem::u8path(get_exe_dir_local()) / "prpcf";
        if (mode == "--cleanup") return ecm_prpcf::cleanup_command(argc-3, argv+3, root);
        if (mode == "--help" || mode == "-h") {
            std::cout << "ecm prpcf p factor [factor ...] [--cache dir] [--out dir] [--power auto|0..10|+N|-N] [--cert]\n"
                         "           [--gpu-backend cuda|opencl|auto] [--device n] [--type auto|71|74] [--tune-file path] [--tune] [--timings]\n"
                         "           [--stop-after n] [--stop-after-level n] [--import-proof file] [--keep-points]\n"
                         "ecm prpcf --cleanup [--cache root] [--out root] [--exponent p]... [--apply]\n"
                         "           Preview completed proof points. Use --apply to remove them.\n"
                         "ecm prpcf --check [worktodo.txt] [--power auto|0..10|+N|-N]  Validate rows (default stdin).\n"
                         "Default: automatic proof power, no Cert export. Use --power 0 to disable proof.\n";
            return 0;
        }
        if (mode == "--check") {
            std::string_view power = "auto";
            if (argc >= 5 && std::string_view(argv[argc-2]) == "--power") {
                power = argv[argc-1];
                argc -= 2;
            }
            if (argc == 3) return ecm_prpcf::check_assignments(std::cin, power);
            if (argc != 4 || std::string_view(argv[3]).substr(0,2) == "--")
                throw std::invalid_argument("--check accepts one worktodo path and optional --power");
            std::ifstream rows(std::filesystem::u8path(argv[3]));
            if (!rows) throw std::runtime_error("cannot open PRP worktodo file");
            return ecm_prpcf::check_assignments(rows, power);
        }
        auto job = ecm_prpcf::parse(argc-1,argv+1);
        if (job.cache.empty()) job.cache = root;
        if (job.out.empty()) job.out = root / ecm_prpcf::directory(job.p);
#if defined(ECM_STAGE1_DLL_PILOT)
        if (!job.cpu)
            return ecm_stage1_module::run(job.backend,static_cast<int>(job.gpu.device),argc,argv,nullptr);
#elif !defined(ECM_STAGE1_MODULE_WORKER)
#ifndef _WIN32
        if (!job.cpu) ecm_cli::route_stage1(ECM_HAS_CUDA_STAGE1 != 0,job.backend,argc,argv);
#else
        if (!job.cpu && job.backend != "auto" && (job.backend=="cuda") != (ECM_HAS_CUDA_STAGE1 != 0))
            throw std::invalid_argument("requested PRP backend unavailable in this worker");
#endif
#endif
        ecm_stage1_install_stop_handler();
        job.stopped = ecm_stage1_stop_requested;
        return ecm_prpcf::run(job);
    } catch (const std::exception& e) {
        std::cerr << "PRP-CF: " << e.what() << '\n';
        return 1;
    } catch (const char* e) {
        std::cerr << "PRP-CF: " << e << '\n';
        return 1;
    }
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--gui-queue-protocol") {
            std::puts("ECM_QUEUE_OWNER=1");
            return 0;
        }
    if (ecm_stage1_app::wants_usage(argc, argv)) {
        ecm_stage1_app::print_usage(argv[0]);
        std::cout << "\nStage commands: ecm stage1 [options] | ecm stage2 [options] | ecm prpcf --help\n";
#ifdef ECM_PRIMENET
        std::cout << "PrimeNet: ecm primenet --help\n";
#endif
        return 0;
    }

#if defined(ECM_STAGE1_MODULE_WORKER)
    return ecm_stage1_app::run(argc, argv, request);
#else
    return ecm_stage1_app::run(argc, argv, explicit_stage1);
#endif
}
