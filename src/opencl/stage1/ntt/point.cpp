#include "point.h"
#include "point_prpll.h"
#include "point_tile.h"
#include "opencl/ntt/native.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <type_traits>
#include <stdexcept>

namespace ecm_opencl_stage1 {
using namespace ecm_opencl::ntt;

namespace {
void checked(cl_int status, const char* task) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(task) + " (OpenCL " + std::to_string(status) + ")");
}

template<class... T>
void enqueue(cl_command_queue queue, cl_kernel kernel, size_t global, size_t group, const T&... values) {
    cl_uint index = 0;
    (checked(clSetKernelArg(kernel, index++, sizeof(T), &values), "set OpenCL Stage1 point arguments"), ...);
    checked(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &group, 0, nullptr, nullptr),
            "enqueue OpenCL Stage1 point kernel");
}

size_t storage_words(size_t plane, unsigned slots) {
    if (plane > std::numeric_limits<size_t>::max() / slots)
        throw std::length_error("OpenCL NTT point storage exceeds address range");
    return plane * slots;
}

MersennePlan point_field(Runtime& runtime, const MersenneOptions& options, NttChain chain,
                         unsigned entries, bool& grouped) {
    const auto shape = mersenne_shape(options);
    const size_t planes = chain == NttChain::Ladder ? 2 : 3;
    if (shape.type != 71 && shape.type != 74 && shape.length <= 65536 && options.batch <= 512) {
        const auto memory = runtime.memory();
        const Word available = memory.budget_bytes - memory.live_bytes;
        const auto slots = chain == NttChain::Ladder ? 20 : 16 + 4 * entries;
        const auto coordinates = Word(shape.limbs) * options.batch * slots * sizeof(Word);
        const auto workspace = Word(shape.length) * options.batch * planes * sizeof(Word) * 4;
        if (coordinates <= available && workspace <= (available - coordinates) / 8) {
            auto widened = options;
            widened.batch *= planes;
            try {
                MersennePlan field(runtime, widened);
                grouped = true;
                return field;
            } catch (const BudgetError&) {
                // Keep the ordinary arithmetic workspace on constrained devices.
            }
        }
    }
    return MersennePlan(runtime, options);
}
}

struct NttPoints::LinearPlan {
    struct Kernel {
        cl_kernel value = nullptr;
        ~Kernel() { if (value) clReleaseKernel(value); }
        void create(cl_program program, const char* name) {
            cl_int status = CL_SUCCESS;
            value = clCreateKernel(program, name, &status);
            checked(status, name);
        }
    } evaluate, finish;
    Buffer headers;
    size_t group = 1;
    cl_uint words, tail, curves, lanes = 1, segments;

    LinearPlan(Runtime& runtime, unsigned exponent, unsigned limbs, unsigned batch)
        : words(limbs), tail((exponent - 1) % 32 + 1), curves(batch) {
        const auto limit = std::min(size_t(128), runtime.device().max_work_group);
        while (group <= limit / 2) group *= 2;
        while (lanes < words && lanes < group) lanes *= 2;
        segments = (words + lanes - 1) / lanes;
        if (segments > 1) headers = runtime.allocate(4ull * curves * segments);

        const auto path = std::filesystem::u8path(NativeAccess::resource_root(runtime)) / "point.cl";
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("missing OpenCL Stage1 point resource " + path.string());
        const std::string source{std::istreambuf_iterator<char>(file), {}};
        const std::unique_ptr<std::remove_pointer_t<cl_program>, decltype(&clReleaseProgram)> program(
            NativeAccess::program(runtime, source, "-cl-std=CL1.2 -DECM_POINT_GROUP=" + std::to_string(group)),
            clReleaseProgram);
        evaluate.create(program.get(), "ecm_ntt_point_linear");
        finish.create(program.get(), "ecm_ntt_point_linear_finish");
    }
};

NttPoints::NttPoints(Runtime& runtime, const MersenneOptions& options,
                     NttChain chain, unsigned entries)
    : runtime_(runtime), field_(point_field(runtime, options, chain, entries, grouped_squares_)), options_(options),
      chain_(chain), entries_(entries),
      batch_(options.batch), plane_(shape().limbs * batch_) {
    if (chain_ == NttChain::Pm1 || (chain_ == NttChain::Ladder && entries_) ||
        (chain_ != NttChain::Ladder && (!entries_ || entries_ > 1024)))
        throw std::invalid_argument("invalid OpenCL NTT dictionary size");
    state_ = runtime_.allocate(storage_words(plane_, input_slots() + state_slots() + 10));
}

NttPoints::~NttPoints() = default;

const MersenneShape& NttPoints::shape() const { return field_.shape(); }
unsigned NttPoints::state_slots() const { return chain_ == NttChain::Ladder ? 4 : 3; }
unsigned NttPoints::input_slots() const { return chain_ == NttChain::Ladder ? 6 : 3 + 4 * entries_; }
size_t NttPoints::plane_words() const { return plane_; }

void NttPoints::initialize(const std::vector<uint64_t>& input) {
    prpll_point_.reset();
    if (input.size() != plane_ * input_slots())
        throw std::invalid_argument("invalid OpenCL NTT initial point size");
    runtime_.upload(state_, input.data(), input.size());
    prepared_.clear();
    cache_spectra_ = field_.supports_prepared();
    if (cache_spectra_) prepared_.resize(input_slots());
    bank_ = 0;
}

std::vector<uint64_t> NttPoints::download() {
    if (prpll_point_) prpll_point_->export_point(state_);
    std::vector<uint64_t> output(plane_ * state_slots());
    runtime_.download(state_, output.data(), output.size(), bank_ * plane_);
    return output;
}

void NttPoints::restore(const std::vector<uint64_t>& input) {
    if (input.size() != plane_ * state_slots())
        throw std::invalid_argument("invalid OpenCL NTT restored point size");
    runtime_.upload(state_, input.data(), input.size(), bank_ * plane_);
    if (prpll_point_) prpll_point_->restore(state_);
}

bool NttPoints::prepare_columns(const std::vector<int16_t>& columns) {
    if (chain_ == NttChain::Ladder) {
        if (!options_.point_tile || columns.empty() || !PointTile::supports(shape())) return false;
        std::vector<uint64_t> words((columns.size() + 63) / 64);
        for (size_t i = 0; i < columns.size(); ++i) {
            if (columns[i] != 0 && columns[i] != 1)
                throw std::invalid_argument("invalid OpenCL NTT Montgomery tile bit");
            const size_t bit = columns.size() - 1 - i;
            words[bit / 64] |= uint64_t(columns[i]) << (bit % 64);
        }
        return prepare_bits(words, static_cast<unsigned>(columns.size()));
    }
    if (chain_ != NttChain::EdwardsNaf2XY || !options_.point_tile || columns.empty()) return false;
    for (int digit : columns) {
        const unsigned magnitude = digit < 0 ? unsigned(-digit) : unsigned(digit);
        if (magnitude && (!(magnitude & 1) || magnitude / 2 >= entries_))
            throw std::invalid_argument("OpenCL NTT tile digit exceeds the dictionary");
    }
    try {
        if ((shape().type == 71 || shape().type == 74) && batch_ == 1) {
            prpll_point_ = PrpllEdwardsPoint::create(runtime_, field_, state_, entries_, columns,
                                                     options_.prpll_edwards_double_group);
            return bool(prpll_point_);
        }
        if (!point_tile_) point_tile_ = PointTile::create(runtime_, field_, options_);
        if (!point_tile_) return false;
        point_tile_->set_columns(columns);
        return true;
    } catch (const BudgetError&) {
        point_tile_.reset();
        prpll_point_.reset();
        return false;
    }
}

bool NttPoints::prepare_bits(const std::vector<uint64_t>& words, unsigned count) {
    if (chain_ != NttChain::Ladder || !options_.point_tile || !count) return false;
    try {
        if (!point_tile_) point_tile_ = PointTile::create(runtime_, field_, options_, true);
        if (!point_tile_) return false;
        point_tile_->set_bits(words, count);
        return true;
    } catch (const BudgetError&) {
        point_tile_.reset();
        return false;
    }
}

bool NttPoints::tile_uses_warp() const { return point_tile_ && point_tile_->uses_warp(); }
bool NttPoints::uses_prpll_point() const { return bool(prpll_point_); }
bool NttPoints::reuses_prpll_edwards_products() const { return prpll_point_ && prpll_point_->reuses_edwards_products(); }
bool NttPoints::batches_prpll_middle() const { return prpll_point_ && prpll_point_->batches_middle(); }
bool NttPoints::batches_prpll_width() const { return prpll_point_ && prpll_point_->batches_width(); }
bool NttPoints::batches_prpll_tail() const { return prpll_point_ && prpll_point_->batches_tail(); }
bool NttPoints::batches_prpll_carry() const { return prpll_point_ && prpll_point_->batches_carry(); }
bool NttPoints::fuses_prpll_doubling() const { return prpll_point_ && prpll_point_->fuses_doubling(); }

void NttPoints::submit_slice(unsigned first, unsigned count) {
    if (prpll_point_) {
        prpll_point_->submit(first, count);
        return;
    }
    if (!point_tile_) throw std::logic_error("OpenCL NTT point tile is unavailable");
    point_tile_->submit(state_, bank_, first, count);
}

void NttPoints::begin_arithmetic_guard() { field_.begin_guard(); }
void NttPoints::check_arithmetic_guard() { field_.check_guard(); }

void NttPoints::begin_verified_slice() {
    if (prpll_point_) {
        prpll_point_->save_verified_point();
        begin_arithmetic_guard();
        return;
    }
    const size_t words = plane_ * state_slots();
    if (!verified_state_.words() && !verified_on_host_) {
        try {
            verified_state_ = runtime_.allocate(words);
        } catch (const BudgetError&) {
            verified_on_host_ = true;
            verified_host_.resize(words);
        }
    }
    const size_t offset = bank_ * plane_;
    if (verified_on_host_) {
        runtime_.download(state_, verified_host_.data(), words, offset);
    } else {
        checked(clEnqueueCopyBuffer(NativeAccess::queue(runtime_), NativeAccess::memory(state_),
            NativeAccess::memory(verified_state_), offset * sizeof(Word), 0, words * sizeof(Word), 0, nullptr, nullptr),
            "save OpenCL Stage1 verified device state");
    }
    begin_arithmetic_guard();
}

std::vector<uint64_t> NttPoints::rejected_slice_state() {
    if (prpll_point_) {
        prpll_point_->export_verified_point(state_);
        std::vector<uint64_t> points(plane_ * state_slots());
        runtime_.download(state_, points.data(), points.size(), bank_ * plane_);
        return points;
    }
    if (verified_on_host_) return std::move(verified_host_);
    std::vector<uint64_t> points(plane_ * state_slots());
    runtime_.download(verified_state_, points.data(), points.size());
    return points;
}

MersenneView NttPoints::view(unsigned slot) const {
    return {state_, slot * plane_, shape().limbs};
}

MersenneProduct NttPoints::product(unsigned out, unsigned a, unsigned b) const {
    return {view(out), view(a), view(b)};
}

void NttPoints::add(unsigned out, unsigned a, unsigned b) {
    field_.add(view(out), view(a), view(b), batch_);
}

void NttPoints::sub(unsigned out, unsigned a, unsigned b) {
    field_.subtract(view(out), view(a), view(b), batch_);
}

bool NttPoints::linear(std::initializer_list<LinearOp> operations) {
    if (linear_unavailable_) return false;
    if (!linear_) {
        try {
            linear_ = std::make_unique<LinearPlan>(runtime_, shape().exponent, shape().limbs, unsigned(batch_));
        } catch (const BudgetError&) {
            linear_unavailable_ = true;
            return false;
        }
    }
    std::array<cl_uint4, 4> descriptors{};
    size_t operation = 0;
    for (const auto& op : operations) {
        std::copy(op.begin(), op.end(), descriptors[operation].s);
        ++operation;
    }
    const auto& plan = *linear_;
    const auto queue = NativeAccess::queue(runtime_);
    const auto state = NativeAccess::memory(state_);
    const auto headers = plan.segments > 1 ? NativeAccess::memory(plan.headers) : state;
    const size_t work = operation * batch_ * plan.segments * plan.lanes;
    const size_t global = ((work + plan.group - 1) / plan.group) * plan.group;
    enqueue(queue, plan.evaluate.value, global, plan.group, state, headers, plan.words, plan.tail,
            plan.curves, cl_uint(operation), plan.lanes, plan.segments,
            descriptors[0], descriptors[1], descriptors[2], descriptors[3]);
    if (plan.segments > 1)
        enqueue(queue, plan.finish.value, global, plan.group, state, headers, plan.words, plan.tail,
                plan.curves, plan.segments, descriptors[0], descriptors[1], descriptors[2], descriptors[3]);
    return true;
}

void NttPoints::mul(unsigned out, unsigned a, unsigned b) {
    field_.multiply(view(out), view(a), view(b), batch_);
}

void NttPoints::mul_fixed(unsigned out, unsigned a, unsigned fixed) {
    if (!prepared_.empty()) {
        auto& spectrum = prepared_[fixed];
        if (cache_spectra_ && !spectrum) {
            try {
                spectrum = field_.prepare(view(fixed), batch_);
            } catch (const BudgetError&) {
                cache_spectra_ = false;
            }
        }
        if (spectrum) {
            field_.multiply(view(out), view(a), spectrum, batch_);
            return;
        }
    }
    mul(out, a, fixed);
}

void NttPoints::square(unsigned out, unsigned a) {
    field_.square(view(out), view(a), batch_);
}

void NttPoints::copy(unsigned out, unsigned in, size_t first, size_t count) {
    const auto buffer = NativeAccess::memory(state_);
    const auto slot_bytes = plane_ * sizeof(uint64_t);
    const auto lane_bytes = shape().limbs * sizeof(uint64_t);
    const auto offset = first * lane_bytes;
    const auto status = clEnqueueCopyBuffer(NativeAccess::queue(runtime_), buffer, buffer,
        in * slot_bytes + offset, out * slot_bytes + offset, count * lane_bytes, 0, nullptr, nullptr);
    if (status != CL_SUCCESS)
        throw std::runtime_error("copy OpenCL NTT point (OpenCL " + std::to_string(status) + ")");
}

void NttPoints::auxiliary_double(unsigned in, unsigned out) {
    const unsigned x = in, y = in + 1, z = in + 2;
    const unsigned nx = out, ny = out + 1, nz = out + 2;
    constexpr unsigned a = 9, b = 10, c = 11, s = 12, z4 = 13, m = 14, t = 15;
    square(a, x);
    square(b, y);
    square(c, b);
    mul(s, x, b);
    add(s, s, s);
    add(s, s, s);
    square(z4, z);
    square(z4, z4);
    for (unsigned i = 0; i < 3; ++i) add(z4, z4, z4);
    add(m, a, a);
    add(m, m, a);
    sub(m, m, z4);
    square(nx, m);
    sub(nx, nx, s);
    sub(nx, nx, s);
    sub(t, s, nx);
    mul(ny, m, t);
    for (unsigned i = 0; i < 3; ++i) add(c, c, c);
    sub(ny, ny, c);
    mul(nz, y, z);
    add(nz, nz, nz);
}

void NttPoints::auxiliary_add(unsigned in, unsigned out) {
    const unsigned x = in, y = in + 1, z = in + 2;
    const unsigned nx = out, ny = out + 1, nz = out + 2;
    constexpr unsigned qx = 6, qy = 7;
    constexpr unsigned z2 = 9, z3 = 10, h = 11, j = 12, a = 13, b = 14, k = 15, t = 16;
    square(z2, z);
    mul(z3, z2, z);
    mul(h, qx, z2);
    mul(j, qy, z3);
    sub(h, h, x);
    sub(j, j, y);
    square(a, h);
    mul(b, a, h);
    mul(k, a, x);
    square(nx, j);
    sub(nx, nx, b);
    sub(nx, nx, k);
    sub(nx, nx, k);
    sub(t, k, nx);
    mul(ny, j, t);
    mul(t, b, y);
    sub(ny, ny, t);
    mul(nz, h, z);
}

std::vector<uint64_t> NttPoints::auxiliary_points(const std::vector<uint64_t>& sigmas,
                                                const std::function<void()>& poll) {
    if (sigmas.size() != batch_ || std::any_of(sigmas.begin(), sigmas.end(), [](uint64_t sigma) { return !sigma; }))
        throw std::invalid_argument("invalid OpenCL NTT auxiliary sigmas");
    std::vector<uint64_t> coordinates(9 * plane_);
    const unsigned words = shape().limbs;
    for (size_t i = 0; i < batch_; ++i) {
        coordinates[6 * plane_ + i * words] = 12;
        coordinates[7 * plane_ + i * words] = 40;
        coordinates[8 * plane_ + i * words] = 1;
    }
    runtime_.upload(state_, coordinates.data(), coordinates.size());
    unsigned current = 0, candidate = 3;
    std::vector<unsigned char> actions(batch_);
    bool started = false;
    for (unsigned bit = 64; bit-- > 0;) {
        if (!(bit % 4)) {
            runtime_.finish();
            poll();
        }
        if (started) {
            auxiliary_double(current, candidate);
            std::swap(current, candidate);
        }
        bool add_any = false;
        for (size_t i = 0; i < batch_; ++i) {
            const auto high = sigmas[i] >> bit;
            // 0 leaves the doubled point; 1 uses Q; 2 uses the mixed sum.
            actions[i] = high == 1 ? 1 : (high & 1) ? 2 : 0;
            add_any |= actions[i] == 2;
        }
        if (add_any) auxiliary_add(current, candidate);
        for (size_t i = 0; i < batch_;) {
            const unsigned action = actions[i];
            const size_t first = i++;
            while (i < batch_ && actions[i] == action) ++i;
            if (!action) continue;
            started = true;
            const unsigned source = action == 1 ? 6 : candidate;
            for (unsigned k = 0; k < 3; ++k) copy(current + k, source + k, first, i - first);
        }
    }
    coordinates.resize(3 * plane_);
    runtime_.download(state_, coordinates.data(), coordinates.size(), current * plane_);
    return coordinates;
}

std::vector<uint64_t> NttPoints::projective_dictionary(const std::vector<uint64_t>& seeds,
                                                     const std::function<void()>& poll) {
    if (chain_ == NttChain::Ladder || seeds.size() != 3 * plane_)
        throw std::invalid_argument("invalid OpenCL NTT device dictionary seeds");
    begin_arithmetic_guard();
    runtime_.upload(state_, seeds.data(), seeds.size());
    const unsigned first = input_slots();
    const unsigned tx = first, ty = first + 1, tz = first + 2, tdt = first + 3, tsum = first + 4;
    const unsigned a = first + 5, b = first + 6, c = first + 7, e = first + 8;
    const unsigned f = first + 9, g = first + 10, h = first + 11, one = first + 12;
    std::vector<uint64_t> constants(plane_);
    for (size_t i = 0; i < batch_; ++i) constants[i * shape().limbs] = 1;
    runtime_.upload(state_, constants.data(), constants.size(), one * plane_);
    constexpr unsigned x = 0, y = 1, d = 2;
    unsigned entry = 3;
    copy(entry, x);
    copy(entry + 1, y);
    copy(entry + 2, one);
    mul(entry + 3, x, y);

    if (entries_ > 1) {
        square(a, x);
        square(b, y);
        add(e, entry + 3, entry + 3);
        add(g, a, b);
        add(c, one, one);
        sub(f, g, c);
        sub(h, a, b);
        mul(tx, e, f);
        mul(ty, g, h);
        mul(tz, f, g);
        mul(tdt, e, h);
        mul(tdt, tdt, d);
        add(tsum, tx, ty);
    }
    for (unsigned i = 1; i < entries_; ++i) {
        // Bound outstanding queue work and let a task stop during a large dictionary.
        if (!(i % 8)) {
            runtime_.finish();
            poll();
        }
        add(e, entry, entry + 1);
        if (!field_.multiply_group({product(a, entry, tx), product(b, entry + 1, ty),
                                    product(c, entry + 3, tdt), product(one, e, tsum)}, batch_)) {
            mul(a, entry, tx);
            mul(b, entry + 1, ty);
            mul(c, entry + 3, tdt);
            mul(one, e, tsum);
        }
        mul(x, entry + 2, tz);
        if (!linear({{e, term(one), term(a, -1), term(b, -1)},
                     {f, term(x), term(c, -1)}, {g, term(x), term(c)}, {h, term(b), term(a, -1)}})) {
            sub(e, one, a);
            sub(e, e, b);
            sub(f, x, c);
            add(g, x, c);
            sub(h, b, a);
        }
        entry += 4;
        if (!field_.multiply_group({product(entry, e, f), product(entry + 1, g, h),
                                    product(entry + 2, f, g), product(entry + 3, e, h)}, batch_)) {
            mul(entry, e, f);
            mul(entry + 1, g, h);
            mul(entry + 2, f, g);
            mul(entry + 3, e, h);
        }
    }
    std::vector<uint64_t> table(4ull * entries_ * plane_);
    check_arithmetic_guard();
    runtime_.download(state_, table.data(), table.size(), 3 * plane_);
    return table;
}

void NttPoints::ladder(bool bit) {
    if (chain_ != NttChain::Ladder)
        throw std::logic_error("OpenCL NTT ladder requires Montgomery coordinates");
    const unsigned next = bank_ ? 0 : 6;
    const unsigned p = bank_ + (bit ? 2 : 0), q = bank_ + (bit ? 0 : 2);
    const unsigned doubled = next + (bit ? 2 : 0), advanced = next + (bit ? 0 : 2);
    constexpr unsigned a = 10, b = 11, c = 12, d = 13, aa = 14, bb = 15, da = 16, cb = 17;
    const unsigned e = a, a24e = b, sum = c, diff = d;

    if (!linear({{a, term(p), term(p + 1)}, {b, term(p), term(p + 1, -1)},
                 {c, term(q), term(q + 1)}, {d, term(q), term(q + 1, -1)}})) {
        add(a, p, p + 1);
        sub(b, p, p + 1);
        add(c, q, q + 1);
        sub(d, q, q + 1);
    }
    if (!field_.multiply_group({product(aa, a, a), product(bb, b, b),
                                product(da, d, a), product(cb, c, b)}, batch_)) {
        if (grouped_squares_) field_.square(view(aa), view(a), 2 * batch_);
        else {
            square(aa, a);
            square(bb, b);
        }
        mul(da, d, a);
        mul(cb, c, b);
    }

    if (!linear({{e, term(aa), term(bb, -1)}, {sum, term(da), term(cb)},
                 {diff, term(da), term(cb, -1)}})) {
        sub(e, aa, bb);
        add(sum, da, cb);
        sub(diff, da, cb);
    }
    mul_fixed(a24e, e, 4);
    add(a24e, bb, a24e);
    if (!field_.multiply_group({product(doubled, aa, bb), product(advanced, sum, sum),
                                product(diff, diff, diff), product(doubled + 1, e, a24e)}, batch_)) {
        mul(doubled, aa, bb);
        square(advanced, sum);
        square(diff, diff);
        mul(doubled + 1, e, a24e);
    }
    mul_fixed(advanced + 1, diff, 5);
    bank_ = next;
}

void NttPoints::edwards_doubling(unsigned in, unsigned out, unsigned first, bool extended) {
    const unsigned a = first, b = first + 1, c = first + 2, e = first + 3;
    const unsigned f = first + 4, g = first + 5, h = first + 6, t = first + 7;
    const unsigned cross = first + 8;
    const unsigned x = in, y = in + 1, z = in + 2;
    const unsigned x2 = out, y2 = out + 1, z2 = out + 2;

    const bool two_xy = chain_ == NttChain::EdwardsNaf2XY;
    if (two_xy && field_.edwards_point_double({view(x2), view(y2), view(z2), view(t)},
                                              {view(x), view(y), view(z)}, batch_, extended)) return;
    if (!two_xy || !field_.edwards_double({view(e), view(g), view(h), view(f)}, {view(x), view(y), view(z)}, batch_)) {
        if (!two_xy) add(cross, x, y);
        const auto cross_product = two_xy ? product(cross, x, y) : product(cross, cross, cross);
        if (!field_.multiply_group({product(a, x, x), product(b, y, y), product(c, z, z), cross_product}, batch_)) {
            if (grouped_squares_) field_.square(view(a), view(x), 3 * batch_);
            else {
                square(a, x);
                square(b, y);
                square(c, z);
            }
            if (two_xy) mul(cross, x, y);
            else square(cross, cross);
        }
        const LinearOp product = two_xy ? LinearOp{e, term(cross, 2)}
                                        : LinearOp{e, term(cross), term(a, -1), term(b, -1)};
        if (!linear({product, {g, term(a), term(b)}, {h, term(a), term(b, -1)},
                     {f, term(a), term(b), term(c, -2)}})) {
            if (two_xy) add(e, cross, cross);
            else {
                sub(e, cross, a);
                sub(e, e, b);
            }
            add(g, a, b);
            sub(h, a, b);
            add(c, c, c);
            sub(f, g, c);
        }
    }
    const auto xx = product(x2, e, f), yy = product(y2, g, h), zz = product(z2, f, g);
    const bool multiplied = extended ? field_.multiply_group({xx, yy, zz, product(t, e, h)}, batch_)
                                     : field_.multiply_group({xx, yy, zz}, batch_);
    if (!multiplied) {
        mul(x2, e, f);
        mul(y2, g, h);
        mul(z2, f, g);
        if (extended) mul(t, e, h);
    }
}

void NttPoints::edwards(const std::vector<int16_t>& columns, unsigned first, unsigned count) {
    if (first > columns.size() || count > columns.size() - first)
        throw std::out_of_range("OpenCL NTT NAF slice exceeds the scalar");
    auto current = columns.begin() + first;
    const auto last = current + count;
    if (chain_ != NttChain::EdwardsNaf2XY || !field_.groups_edwards_doubling()) {
        for (; current != last; ++current) edwards(*current);
        return;
    }
    while (current != last) {
        const auto nonzero = std::find_if(current, last, [](int digit) { return digit != 0; });
        const auto zeros = unsigned(nonzero - current);
        if (zeros) {
            const unsigned alternate = bank_ ? 0 : input_slots();
            if (zeros > 1 && field_.edwards_point_double(
                    {view(alternate), view(alternate + 1), view(alternate + 2), view(alternate)},
                    {view(bank_), view(bank_ + 1), view(bank_ + 2)}, batch_, false, zeros)) {
                bank_ = alternate;
            } else {
                for (unsigned i = 0; i < zeros; ++i) edwards(0);
            }
        }
        current = nonzero;
        if (current != last) edwards(*current++);
    }
}

void NttPoints::edwards(int digit) {
    if (chain_ == NttChain::Ladder)
        throw std::logic_error("OpenCL NTT NAF requires Edwards coordinates");
    const unsigned magnitude = digit < 0 ? unsigned(-int64_t(digit)) : unsigned(digit);
    if (digit && (!(magnitude & 1) || magnitude / 2 >= entries_))
        throw std::invalid_argument("OpenCL NTT NAF digit exceeds the dictionary");
    const unsigned alternate = bank_ ? 0 : input_slots();
    const unsigned first = input_slots() + 3;
    edwards_doubling(bank_, alternate, first, digit != 0);
    if (!digit) {
        bank_ = alternate;
        return;
    }
    const unsigned a = first, b = first + 1, c = first + 2, e = first + 3;
    const unsigned f = first + 4, g = first + 5, h = first + 6, t = first + 7;
    const unsigned cross = first + 8;
    const unsigned x = bank_, y = bank_ + 1, z = bank_ + 2;
    const unsigned x2 = alternate, y2 = alternate + 1, z2 = alternate + 2;

    // The dictionary contains x, y, d*x*y and x+y. Swapping the sign of x
    // changes both d*t and the sign of the x term in the cross product.
    const unsigned entry = 3 + 4 * (magnitude / 2);
    if (digit < 0) sub(e, y2, x2);
    else add(e, x2, y2);
    if (!field_.multiply_group({product(a, x2, entry), product(b, y2, entry + 1),
                                product(c, t, entry + 2), product(cross, e, entry + 3)}, batch_)) {
        mul_fixed(a, x2, entry);
        mul_fixed(b, y2, entry + 1);
        mul_fixed(c, t, entry + 2);
        mul_fixed(cross, e, entry + 3);
    }
    const bool negative = digit < 0;
    const LinearOp mixed = negative ? LinearOp{e, term(b), term(cross, -1), term(a, -1)}
                                    : LinearOp{e, term(cross), term(a, -1), term(b, -1)};
    if (!linear({mixed, {f, term(z2), term(c, negative ? 1 : -1)},
                 {g, term(z2), term(c, negative ? -1 : 1)}, {h, term(b), term(a, negative ? 1 : -1)}})) {
        if (negative) {
            sub(e, b, cross);
            add(f, z2, c);
            sub(g, z2, c);
            add(h, b, a);
        } else {
            sub(e, cross, b);
            sub(f, z2, c);
            add(g, z2, c);
            sub(h, b, a);
        }
        sub(e, e, a);
    }
    if (!field_.multiply_group({product(x, e, f), product(y, g, h), product(z, f, g)}, batch_)) {
        mul(x, e, f);
        mul(y, g, h);
        mul(z, f, g);
    }
}

} // namespace ecm_opencl_stage1
