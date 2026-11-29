// Synthetic Stage1 ladder states let the production selector run at exact
// exponent boundaries where small factors can change the number of live curves.
#include "../../src/ecm/stage1/cuda/ntt/ladder.h"
#include "../../src/ecm/stage1/cuda/ntt/tune.h"
#include "../../src/io/files.h"
#include "ecm/integer.h"
#include "ecm/platform/program_version.h"
#include "ecm/stage1/ntt_length.h"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <random>
#include <string_view>

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::printf("ECM-ELF %s\n", ecm_program::version);
        return 0;
    }
    const bool experiment = argc >= 3 && std::string_view(argv[argc-2]) == "--dataflow";
    const int flags = argc - (experiment ? 2 : 0);
    const bool square = flags > 1 && std::string_view(argv[flags-1]) == "--square";
    const int plan_argc = flags - int(square);
    if (plan_argc != 6 && plan_argc != 13) {
        std::fprintf(stderr, "stage1_ntt_auto_probe device p batch steps tune.toml "
                             "[weighted length bpw tile outer window warp] [--square] [--dataflow auto|MASK]\n");
        return 2;
    }
    try {
        const int device = std::stoi(argv[1]);
        const unsigned p = std::stoul(argv[2]), batch = std::stoul(argv[3]), steps = std::stoul(argv[4]);
        if (p < ecm_stage1::stage1_ntt_min_exponent || p > ecm_stage1::stage1_ntt_max_exponent ||
            !batch || batch > ecm_stage1::stage1_ntt_max_curves ||
            !steps || steps > 1000000)
            throw std::invalid_argument("invalid benchmark width, batch or step count");
        ecm_stage1::Stage1Options task;
        task.execution.device_index = device;
        task.execution.selection.gpu_param = 0;
        task.execution.selection.gpu_algorithm = ecm_stage1::GpuAlgorithm::Ntt;
        auto& options = task.execution.ntt;
        options.tune_file = argv[5];
        if (plan_argc == 13) {
            options.convolution = std::stoi(argv[6]) != 0 ? ecm_stage1::NttConvolution::Weighted : ecm_stage1::NttConvolution::Linear;
            options.length = std::stoul(argv[7]);
            options.bpw = std::stoul(argv[8]);
            options.tile = std::stoul(argv[9]);
            options.outer_max = std::stoul(argv[10]);
            options.window = std::stoi(argv[11]);
            options.warp_tail = std::stoi(argv[12]);
        }
        ecm_edwards::Integer modulus;
        mpz_setbit(modulus.v, p);
        mpz_sub_ui(modulus.v, modulus.v, 1);
        // Match standalone -tune's default B1 for plan lookup and sample metadata.
        // The measured ladder below still uses the requested synthetic scalar length.
        constexpr double tune_b1 = 128;
        const std::string empty;
        const ecm_stage1::Stage1Request request{modulus.v, tune_b1, tune_b1, batch, empty, false, empty, task};
        ecm_mersenne_ntt::BatchMemory memory;
        const auto selected = ecm_mersenne_ntt::select_tuned_plan(request, p, batch, options, 0, true, memory);
        const unsigned words = (p + 31) / 32;
        std::mt19937 random(0x67ae128bu);
        std::vector<uint32_t> scalar((steps + 31) / 32), initial(size_t(6) * batch * words);
        for (auto& word : scalar) word = random();
        for (size_t i = 0; i < initial.size(); i += words) {
            for (unsigned j = 0; j < words; ++j) initial[i + j] = random();
            if (p % 32) initial[i + words - 1] &= (1u << (p % 32)) - 1;
            initial[i] &= 0xfffffffeu;
        }
        ecm_mersenne_ntt::Control control;
        control.modular_square_probe = square;
        if (experiment || square) control.warmup_iterations = std::min(100u, steps);
        if (experiment) {
            const std::string_view mode = argv[argc-1];
            if (mode != "auto") {
                unsigned requested = 0;
                const auto end = mode.data() + mode.size();
                const auto parsed = std::from_chars(mode.data(), end, requested);
                if (parsed.ec != std::errc{} || parsed.ptr != end || requested > ecm_mersenne_ntt::experimental_dataflow_limit)
                    throw std::invalid_argument("invalid experimental dataflow");
                control.experimental_dataflow = requested;
            }
        }
        control.describe = [&](const ecm_mersenne_ntt::Plan& plan) {
            std::printf("stage1_ntt_plan: device=%d p=%u curves=%u length=%u bpw=%u "
                        "tile_layers=%u outer_max_layers=%u graph_bits=%u warp_tail=%u "
                        "tile_threads=%u tile_smem_bytes=%u "
                        "inverse_tile_threads=%u inverse_tile_smem_bytes=%u "
                        "forward_passes=%u forward_layers=%s inverse_layers=%s convolution=%s\n",
                        device, p, batch, plan.length, plan.bpw, plan.tile, plan.outer_max,
                        plan.window, unsigned(plan.warp_tail), plan.tile_threads, plan.tile_smem_bytes, plan.inverse_tile_threads,
                        plan.inverse_tile_smem_bytes, plan.passes, plan.forward.c_str(),
                        plan.inverse.c_str(), plan.weighted ? "weighted" : "linear");
        };
        const auto run = ecm_mersenne_ntt::ladder(device, p, batch, initial, scalar, steps, selected, control);
        if (experiment) {
            const bool compare = control.experimental_dataflow != 0u;
            if (compare) {
                ecm_mersenne_ntt::Control baseline;
                baseline.experimental_dataflow = 0;
                baseline.modular_square_probe = square;
                const auto reference = ecm_mersenne_ntt::ladder(device, p, batch, initial, scalar, steps, selected, baseline);
                if (reference.points != run.points) throw std::runtime_error("experimental ladder endpoint differs");
            }
            std::printf("stage1_ntt_dataflow: requested=%s actual=%u verified_words=%zu warmup=%u\n",
                        argv[argc-1],run.dataflow,compare ? run.points.size() : 0,control.warmup_iterations);
        }
        const std::string bytes(reinterpret_cast<const char*>(run.points.data()),
                                run.points.size() * sizeof(uint32_t));
        std::printf("stage1_ntt_timing: bits=%u device_ms=%.6f wall_ms=%.6f\nstage1_ntt_state: hash=%016llx\n",
                    run.completed_bits, run.device_ms.front(), run.wall_ms.front(),
                    static_cast<unsigned long long>(ecm_io::fingerprint(bytes)));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "stage1_ntt_auto_probe: %s\n", e.what());
        return 1;
    }
}
