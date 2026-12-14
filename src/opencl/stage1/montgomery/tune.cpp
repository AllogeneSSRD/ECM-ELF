#include "tune.h"
#include "tune_profile.h"
#include "engine.h"
#include "program.h"
#include "opencl/runtime/device.h"
#include "opencl/stage1/ntt/tune_device.h"
#include "common/stage1/libecm_compat.h"
#include "io/stage1_checkpoint.h"
#include "ecm/application/configuration/runtime.h"
#include "ecm/integer.h"
#include "ecm/platform/program_version.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>

namespace ecm_opencl_stage1::param3 {
namespace {
using profile::Row;
using profile::Rows;
using std::string;
using std::to_string;
using ecm_stage1::Stage1Options;

struct Grid {
    std::vector<unsigned> bits, batches{1024}, groups{0,64};
    unsigned repeats = 3;
    bool force = false;
};

Grid parse_grid(const string& spec, unsigned bits) {
    Grid grid;
    std::set<string> seen;
    if (bits) {
        grid.bits = {bits};
        seen.insert("bits");
    }
    const auto list = [](const string& s, unsigned lo, unsigned hi) {
        std::vector<unsigned> values;
        if (s.empty() || s.back() == ':') throw std::invalid_argument("empty grid value");
        std::istringstream stream(s);
        for (string item; std::getline(stream,item,':');) {
            auto n = unsigned(profile::number(item,lo,hi));
            if (std::find(values.begin(),values.end(),n) != values.end())
                throw std::invalid_argument("duplicate grid value");
            values.push_back(n);
        }
        return values;
    };
    if (spec.empty() || spec.back() == ',') throw std::invalid_argument("empty grid option");
    std::istringstream stream(spec);
    string part;
    std::getline(stream,part,',');
    while (std::getline(stream,part,',')) {
        auto eq = part.find('=');
        auto key = part.substr(0,eq);
        if (!seen.insert(key).second) throw std::invalid_argument("duplicate " + key);
        if (part == "force") { grid.force = true; continue; }
        if (eq == string::npos) throw std::invalid_argument("expected key=value");
        const auto value = part.substr(eq+1);
        if (key == "bits") grid.bits = list(value,32,1018);
        else if (key == "batch") grid.batches = list(value,1,UINT32_MAX);
        else if (key == "wg") grid.groups = list(value,0,1024);
        else if (key == "repeat") grid.repeats = unsigned(profile::number(value,1,21));
        else throw std::invalid_argument("unknown PARAM3 option " + key);
    }
    if (!(grid.repeats & 1)) throw std::invalid_argument("repeat must be odd");
    if (grid.bits.empty()) grid.bits = {127,224,378,506,521,1018};
    if (bits && (bits < 32 || bits > 1018)) throw std::invalid_argument("expected 32..1018 modulus bits");
    return grid;
}

string hash_id(const string& text) {
    std::ostringstream out;
    out << std::hex << tune_identity_hash(text);
    return out.str();
}

struct Identity { string device, driver; };
Identity identify(cl_device_id device) {
    const auto query = [&](cl_device_info field) {
        char s[1024]{};
        if (clGetDeviceInfo(device,field,sizeof(s),s,nullptr)) throw std::runtime_error("device identity");
        return string(s);
    };
    cl_uint units = 0;
    if (clGetDeviceInfo(device,CL_DEVICE_MAX_COMPUTE_UNITS,sizeof(units),&units,nullptr))
        throw std::runtime_error("compute unit count");
    return {hash_id(query(CL_DEVICE_VENDOR)+'\n'+query(CL_DEVICE_NAME)+'\n'+to_string(units)),
            hash_id(query(CL_DRIVER_VERSION)+'\n'+query(CL_DEVICE_VERSION))};
}

// Never treat a row as source code or as a command. Rebuild its plan from the
// registry, then match the exact assembled source and compiler options.
string kernel_key(const Plan& p) {
    const auto source = opencl_ecm_stage1_assemble_kernel_source(p.build, [](const char* path) {
        return cgbn::opencl::load_ecm_stage1_kernel_file(path);
    });
    if (source.empty()) throw std::runtime_error("missing PARAM3 kernel source");
    return hash_id(string(ecm_program::version)+'\n'+opencl_ecm_stage1_generate_build_options(p.build)+'\n'+source);
}

bool candidate(Program& program, size_t bits, const char* mul, const char* sqr,
               unsigned wg, bool wide, Plan& p) {
    const auto& cfg = ecm_runtime_config();
    Request r{bits,{mul,sqr},ecm_path_host_os_mask(),program.vendor(),cfg.tpi,false,
              int(wg),wide ? -1 : 0,cfg.add_mod_fused_unroll};
    string error;
    if (!resolve(r,p,error)) return false;
    const auto& b = p.build;
    return b.mul->canonical_from_2n && b.sqr->canonical_from_2n && b.wide_inputs == wide &&
        (opencl_ecm_path_is_auto(mul) || std::string_view(mul) == b.mul->id) &&
        (opencl_ecm_path_is_auto(sqr) || std::string_view(sqr) == b.sqr->id);
}

bool automatic(Operators ops) {
    for (const char* op : {ops.mul,ops.sqr,ops.add,ops.sub,ops.short_mul})
        if (!opencl_ecm_path_is_auto(op)) return false;
    const auto& cfg = ecm_runtime_config();
    return !cfg.gpu_local && !cfg.wg_size && cfg.stage1_force_normalize < 0;
}

unsigned scalar_multiplier(const Stage1Options& options) {
    return options.execution.selection.scalar_construction ==
           ecm_stage1::ScalarConstruction::PrimePowerLcmTimes12 ? 12u : 1u;
}

std::string timing(const Row& row) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(10) << " scalar_multiplier=" << row.multiplier
        << " steps=" << row.scalar_bits - 1 << " active_ns=" << row.active_ns
        << " iter_per_s=" << iterations_per_second(row.batch,row.scalar_bits-1,row.active_ns)
        << " repeats=" << row.repeats;
    if (row.repeats > 1) out << " spread_pct=" << 100.0 * row.spread_ns / row.active_ns;
    return out.str();
}

bool choose(Program& program, const Rows& rows, size_t bits, unsigned batch,
            double b1, unsigned multiplier, int verbose, Plan& plan) {
    if (rows.empty()) return false;
    const auto id = identify(program.context().device);
    std::vector<const Row*> ranked;
    for (const auto& [key,r] : rows)
        if (r.device == id.device && r.driver == id.driver && r.batch == batch &&
            r.active_ns && r.multiplier == multiplier && r.width == plan.build.limbs*32) ranked.push_back(&r);
    auto rank = [b1](const Row* r) {
        return std::make_pair(std::abs(std::log(double(r->b1)/b1)), double(r->active_ns)/(r->scalar_bits-1));
    };
    std::stable_sort(ranked.begin(),ranked.end(),[&](auto a,auto b){ return rank(a)<rank(b); });
    for (auto r : ranked) {
        Plan p;
        if (!candidate(program,bits,r->mul.c_str(),r->sqr.c_str(),r->wg,r->wide,p) ||
            p.build.limbs != plan.build.limbs || kernel_key(p) != r->kernel) continue;
        if (!program.prepare(p,verbose)) continue;
        // A noisy or single measurement cannot safely size the first dispatch.
        if (r->repeats >= 3 && r->spread_ns <= 0.1 * r->active_ns)
            p.ns_per_step = double(r->active_ns) / double(r->scalar_bits - 1);
        plan = p;
        std::cout << "PARAM3 tune hit: container=" << r->width << " batch=" << batch
                  << " B1=" << r->b1 << " mul=" << r->mul << " sqr=" << r->sqr
                  << " wg=" << r->wg << " wide_inputs=" << r->wide << " loop_ns=" << r->loop_ns << timing(*r) << '\n';
        return true;
    }
    return false;
}
} // namespace

bool prepare(const Stage1Options& options, size_t bits, unsigned batch, double b1, Operators ops, Plan& plan) {
    const auto& exec = options.execution;
    auto& program = worker_program();
    if (!configureOpenclDeviceIndex(exec.device_index,true) ||
        !program.select(exec.device_index,bits,ops,plan)) return false;
    if (automatic(ops) && plan.build.limbs <= 32 && !exec.ntt.tune_file.empty()) {
        try {
            if (choose(program,profile::load(exec.ntt.tune_file),bits,batch,b1,scalar_multiplier(options),exec.verbose,plan)) return true;
        } catch (const std::exception& e) {
            std::cerr << "PARAM3 tune ignored: " << e.what() << '\n';
        }
    }
    return program.prepare(plan,exec.verbose);
}

namespace {
constexpr unsigned first_sigma = 20261203;
void measure(const Stage1Options& options, const Grid& grid, unsigned bits, unsigned batch,
             uint64_t b1, mpz_srcptr scalar, const Rows& cached) {
    auto& program = worker_program();
    const auto& exec = options.execution;
    Plan base;
    if (!program.select(exec.device_index,bits,{},base)) throw std::runtime_error("device selection failed");
    const auto id = identify(program.context().device);
    const unsigned width = base.build.limbs*32;
    const auto steps = mpz_sizeinbase(scalar,2);
    cl_ulong max_alloc = 0;
    if (clGetDeviceInfo(program.context().device,CL_DEVICE_MAX_MEM_ALLOC_SIZE,sizeof(max_alloc),&max_alloc,nullptr) ||
        batch > UINT32_MAX-first_sigma || batch > UINT32_MAX/(5*base.build.limbs) ||
        uint64_t(batch)*5*base.build.limbs*4 > max_alloc) throw std::invalid_argument("batch too large");

    // A fixed odd N near the top of the requested width exercises the same carry
    // boundary on every device. Compare projective slots, so factors need no special case.
    ecm_edwards::Integer modulus;
    mpz_setbit(modulus.v,bits);
    mpz_sub_ui(modulus.v,modulus.v,159);
    ecm_stage1_checkpoint::Context checkpoint;
    Trial reference, actual;
    const auto run = [&](const Plan& p, Trial& data) {
        if (ecm_stage1_stop_requested()) throw std::runtime_error("interrupted");
        uint32_t sigma = first_sigma;
        ecm_stage1::ComputationResult result;
        float ms = 0;
        if (execute(checkpoint,result,modulus.v,scalar,batch,sigma,0,ms,0,{},&p,&data) == ECM_ERROR ||
            !data.active_ns || data.wall_ns < data.active_ns) throw std::runtime_error("incomplete PARAM3 trial");
        return std::make_pair(data.active_ns,data.wall_ns);
    };
    Rows measured;
    unsigned reused = 0;
    Row best{};
    auto consider = [&](const Row& row) {
        if (!best.active_ns || std::tie(row.active_ns,row.mul,row.sqr,row.wg,row.wide) <
                             std::tie(best.active_ns,best.mul,best.sqr,best.wg,best.wide)) best = row;
    };
    const auto trial = [&](const char* mul, const char* sqr, unsigned wg, bool wide) {
        Plan p;
        if (!candidate(program,bits,mul,sqr,wg,wide,p)) return;
        const auto& b = p.build;
        Row row{id.device,id.driver,kernel_key(p),width,bits,batch,b1,steps,b.mul->id,b.sqr->id,
                wg,unsigned(wide),grid.repeats,0,scalar_multiplier(options)};
        const auto key = row.key();
        auto previous = cached.find(key);
        if (!grid.force && previous != cached.end() && previous->second.kernel == row.kernel &&
            previous->second.active_ns && previous->second.scalar_bits == steps && previous->second.repeats >= grid.repeats) {
            consider(previous->second);
            ++reused;
            return;
        }
        if (reference.rows.empty()) {
            base.build.stage1_force_normalize = 1;
            base.build.wide_inputs = false;
            run(base,reference);
        }
        if (!program.prepare(p,0)) {
            std::cerr << "PARAM3 tune skipped unavailable " << row.mul << '/' << row.sqr << " wg=" << wg << '\n';
            return;
        }
        std::vector<std::pair<uint64_t,uint64_t>> times;
        for (unsigned i=0; i<=grid.repeats; ++i) {
            const auto ns = run(p,actual);
            if (actual.rows != reference.rows)
                throw std::runtime_error("PARAM3 endpoint mismatch: " + row.mul + "/" + row.sqr);
            if (i) times.push_back(ns); // exclude the complete warmup run
        }
        std::sort(times.begin(),times.end());
        std::tie(row.active_ns,row.loop_ns) = times[times.size()/2];
        row.spread_ns = times.back().first - times.front().first;
        measured.emplace(key,row);
        consider(row);
        std::cout << "PARAM3 tune: container=" << width << " batch=" << batch << " mul=" << row.mul
                  << " sqr=" << row.sqr << " wg=" << wg << " wide_inputs=" << wide
                  << " loop_ms=" << row.loop_ns/1e6 << " ns_per_curve_bit="
                  << double(row.active_ns)/batch/(steps-1) << timing(row) << std::endl;
    };
    for (auto wg : grid.groups) {
        trial("auto","auto",wg,true);
        trial("auto","auto",wg,false);
        trial("fios","fios",wg,true);
        if (width <= 768) trial("fios","fios_sym",wg,true);
        if (width <= 512) {
            trial("fips","fips",wg,true);
            trial("fips_ptx","fips_ptx",wg,true);
            trial("auto","fips_ptx",wg,true);
            trial("fios","fips_ptx",wg,true);
        }
    }
    if (measured.empty() && !reused) throw std::runtime_error("no supported PARAM3 candidates");
    if (ecm_stage1_stop_requested()) throw std::runtime_error("interrupted");
    profile::publish(exec.ntt.tune_file,measured,grid.force);
    std::cout << "PARAM3 tune complete: bits=" << bits << " batch=" << batch
              << " measured=" << measured.size() << " reused=" << reused
              << " best=" << best.mul << '/' << best.sqr << " wg=" << best.wg
              << " wide_inputs=" << best.wide << " loop_ms=" << best.loop_ns/1e6 << timing(best) << std::endl;
}
} // namespace

int tune(const Stage1Options& options, const string& spec, unsigned bits, double b1) {
    try {
        const auto grid = parse_grid(spec,bits);
        const auto& exec = options.execution;
        if (exec.ntt.tune_file.empty()) throw std::invalid_argument("missing shared tune_file");
        if (!std::isfinite(b1) || b1 < 2 || b1 > 5000000000. || std::floor(b1) != b1)
            throw std::invalid_argument("expected integer B1 in 2..5000000000");
        const auto cached = profile::load(exec.ntt.tune_file);
        if (!configureOpenclDeviceIndex(exec.device_index,true)) throw std::runtime_error("invalid device");
        ecm_edwards::Integer scalar;
        if (!ecm_stage1::compute_batch_s(scalar.v,b1,scalar_multiplier(options),options.persistence.exponent_cache_dir))
            throw std::runtime_error("failed to build LCM");
        for (auto n : grid.bits)
            for (auto batch : grid.batches) measure(options,grid,n,batch,uint64_t(b1),scalar.v,cached);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "OpenCL PARAM3 tune: " << e.what() << '\n';
        return 1;
    }
}
} // namespace ecm_opencl_stage1::param3
