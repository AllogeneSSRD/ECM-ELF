#include "point_tile.h"

#include "ecm/stage1/ntt_length.h"
#include "opencl/ntt/field.h"
#include "opencl/ntt/native.h"

#include <CL/cl_ext.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace ecm_opencl_stage1 {
namespace {
using namespace ecm_opencl::ntt;

void checked(cl_int result, const char* action) {
    if (result != CL_SUCCESS)
        throw std::runtime_error(std::string(action) + ": OpenCL error " + std::to_string(result));
}

template<class... T>
void bind(cl_kernel kernel, unsigned index, const T&... values) {
    (checked(clSetKernelArg(kernel, index++, sizeof(values), &values), "Stage1 point tile argument"), ...);
}

std::string read(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read OpenCL Stage1 point tile source " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

bool warp32(cl_device_id device) {
    cl_uint major = 0, width = 0;
    return clGetDeviceInfo(device, CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV, sizeof(major), &major, nullptr) == CL_SUCCESS &&
           clGetDeviceInfo(device, CL_DEVICE_WARP_SIZE_NV, sizeof(width), &width, nullptr) == CL_SUCCESS &&
           major >= 7 && width == 32;
}
} // namespace

struct PointTile::State {
    Runtime& runtime;
    MersenneTileTables tables;
    Buffer columns;
    cl_kernel kernel = nullptr;
    size_t batch, group, length = 0;
    bool montgomery = false, warp = false;

    State(Runtime& device, const MersennePlan& field, const MersenneOptions& options)
        : runtime(device), tables(field.tile_tables()), batch(options.batch),
          group(std::min<size_t>(field.shape().length / field.shape().radix * 2, options.transform.work_group)) {}

    ~State() { if (kernel) clReleaseKernel(kernel); }
};

PointTile::PointTile(std::unique_ptr<State> state) : state_(std::move(state)) {}
PointTile::~PointTile() = default;

bool PointTile::supports(const MersenneShape& shape) {
    return shape.length <= 384 && shape.exponent >= 12 * shape.length &&
        ((shape.type == 1 && shape.radix == 1) || shape.type == 20 || shape.type == 21);
}

std::unique_ptr<PointTile> PointTile::create(Runtime& runtime, const MersennePlan& field,
        const MersenneOptions& options, bool montgomery) {
    const auto& shape = field.shape();
    if (!options.point_tile || !supports(shape)) return {};
    auto state = std::make_unique<State>(runtime, field, options);
    state->montgomery = montgomery;
    if (!state->tables.transform || state->group > runtime.device().max_work_group)
        return {};
    const auto root = std::filesystem::u8path(NativeAccess::resource_root(runtime));
    auto source = read(root / "goldilocks.clh") + "\n" + read(root / "transform.cl") +
                        "\n#line 1 \"point_tile.cl\"\n" + read(root / "point_tile.cl");
    const Word field_modulus = shape.type == 1 ? modulus : ecm_stage1::edwards_crt_modulus(shape.type);
    const bool fuse_double = options.fused_edwards && shape.coefficient_bound <= (field_modulus - 1) / 4;
    const auto flags = "-cl-std=CL1.2 -DECM_NTT_HELPERS_ONLY=1 -DECM_POINT_BITS=" +
        std::to_string(shape.exponent) + " -DECM_NTT_TILE_BITS=" +
        std::to_string(ecm_stage1::stage1_ntt_length_log(shape.length / shape.radix)) +
        " -DECM_POINT_RADIX=" + std::to_string(shape.radix) +
        " -DECM_POINT_FUSE_DOUBLE=" + std::to_string(fuse_double) +
        " -DECM_POINT_COEFFICIENT_BITS=" + std::to_string(std::min(64u, shape.coefficient_bits + 2 * unsigned(fuse_double))) +
        " -DECM_NTT_SPLIT_MUL=" + std::to_string(options.transform.split_multiply) +
        " -DECM_NTT_RADIX4=" + std::to_string(options.transform.radix4) +
        TransformField(shape.type).build_options();
    const auto make = [&](const std::string& text, const std::string& definitions, const char* kernel) {
        cl_int error = 0;
        const auto program = NativeAccess::program(runtime, text, flags + definitions);
        auto result = clCreateKernel(program, kernel, &error);
        clReleaseProgram(program);
        checked(error, "Stage1 point tile kernel");
        return result;
    };
    const auto device = NativeAccess::device(runtime);
    if (shape.type == 1 && shape.length == 32 && warp32(device)) {
        try {
            auto warp_source = source + "\n#line 1 \"point_warp.clh\"\n" + read(root / "point_warp.clh");
            if (montgomery)
                warp_source += "\n#line 1 \"point_warp_mont.clh\"\n" + read(root / "point_warp_mont.clh");
            state->kernel = make(warp_source, " -DECM_POINT_WARP_ONLY=1" +
                std::string(montgomery ? " -DECM_POINT_MONTGOMERY=1" : ""),
                montgomery ? "ecm_montgomery_warp" : "ecm_edwards_warp");
            state->group = 32;
            state->warp = true;
        } catch (const std::runtime_error&) {
            // A driver may expose warp queries without accepting inline PTX.
            // Keep the same canonical field layout in the portable tile.
        }
    }
    if (!state->kernel) {
        if (montgomery)
            source += "\n#line 1 \"point_tile_mont.clh\"\n" + read(root / "point_tile_mont.clh");
        state->kernel = make(source, montgomery ? " -DECM_POINT_MONTGOMERY=1" : "",
                             montgomery ? "ecm_montgomery_tile" : "ecm_edwards_tile");
    }
    size_t max_group = 0;
    cl_ulong local = 0;
    checked(clGetKernelWorkGroupInfo(state->kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                    sizeof(max_group), &max_group, nullptr), "Stage1 point tile work-group");
    checked(clGetKernelWorkGroupInfo(state->kernel, device, CL_KERNEL_LOCAL_MEM_SIZE,
                                    sizeof(local), &local, nullptr), "Stage1 point tile local memory");
    if (state->group > max_group || local > runtime.device().local_bytes) return {};
    const auto transform = state->tables.transform;
    bind(state->kernel, 6, NativeAccess::memory(state->tables.weights),
         NativeAccess::memory(state->tables.inverse_weights),
         NativeAccess::memory(shape.radix == 3 ? state->tables.outer_roots : state->tables.weights));
    NativeAccess::bind_roots(*transform, state->kernel, 9);
    bind(state->kernel, 14, NativeAccess::inverse_scale(*transform));
    return std::unique_ptr<PointTile>(new PointTile(std::move(state)));
}

bool PointTile::uses_warp() const { return state_->warp; }

void PointTile::set_columns(const std::vector<int16_t>& digits) {
    auto& p = *state_;
    if (p.montgomery || digits.empty()) throw std::invalid_argument("invalid Edwards tile scalar");
    std::vector<Word> packed((digits.size() + 3) / 4);
    for (size_t i = 0; i < digits.size(); ++i)
        packed[i / 4] |= Word(uint16_t(digits[i])) << (16 * (i % 4));
    p.columns = p.runtime.allocate(packed.size());
    p.runtime.upload(p.columns, packed.data(), packed.size());
    p.length = digits.size();
}

void PointTile::set_bits(const std::vector<Word>& words, unsigned bit_count) {
    auto& p = *state_;
    if (!p.montgomery || !bit_count || words.size() != (size_t(bit_count) + 63) / 64)
        throw std::invalid_argument("invalid Montgomery tile scalar");
    p.columns = p.runtime.allocate(words.size());
    p.runtime.upload(p.columns, words.data(), words.size());
    p.length = bit_count;
}

void PointTile::submit(const Buffer& state, unsigned bank, unsigned first, unsigned count) {
    auto& p = *state_;
    if (!count || first > p.length || count > p.length - first)
        throw std::out_of_range("Stage1 point tile scalar slice");
    bind(p.kernel, 0, NativeAccess::memory(state), Word(bank), Word(p.batch),
         NativeAccess::memory(p.columns), cl_uint(first), cl_uint(count));
    if (p.montgomery) bind(p.kernel, 15, cl_uint(p.length));
    const size_t global = p.group * p.batch;
    checked(clEnqueueNDRangeKernel(NativeAccess::queue(p.runtime), p.kernel, 1, nullptr,
                                   &global, &p.group, 0, nullptr, nullptr), "Stage1 point tile launch");
}

} // namespace ecm_opencl_stage1
