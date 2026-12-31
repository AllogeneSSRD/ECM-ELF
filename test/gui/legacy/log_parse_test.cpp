// Unit test for the pure log/progress parsing layer (src/gui/log_parse.cpp).
// Build: cmake --build <dir> --target ecm_gui_log_parse_test
// Exit code: 0 = all checks passed.
//
// Every expected value here comes from a REAL driver line (the format strings are
// quoted in log_parse.h with their source locations), so a format change shows up
// as a failing test instead of a GUI that silently shows "—".

#include "log_parse.h"
#include "common/stage2/console.h"
#include "ecm/platform/calendar_time.h"
#include "ecm/stage1/prp_proof_progress.h"
#include "ecm/stage1/iteration_progress.h"

#include <cstdio>
#include <string>

// The driver prefixes every line with this (src/opencl_ecm_log.cpp:39); tests must
// use it too, otherwise they exercise the "no timestamp" path by accident.
// A macro (not a variable) so TS "rest of the line" concatenates as a literal.
#define TS "[2026-09-28 18:42:41] "

using namespace ecmgui;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string &what, const std::string &detail = std::string()) {
    if (ok) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s%s%s\n", what.c_str(), detail.empty() ? "" : " -- ",
                    detail.c_str());
    }
}

bool near(double a, double b, double eps = 1e-6) {
    const double d = a - b;
    return (d < 0 ? -d : d) <= eps;
}

} // namespace

int main() {
    {
        const auto gw = parse_line(TS "cpu_stage1_fft: fft_length=4096 fft_description=\"AVX-512 FFT length 4K, Pass1=64\"").stage1;
        check(gw.backend=="cpu" && gw.details.at("fft_length")=="4096" &&
              gw.details.at("fft_description")=="AVX-512 FFT length 4K, Pass1=64", "live GWNUM description");
        for(const auto* bad:{"0","4294967296","-1","12x"})
            check(!parse_line(std::string("cpu_stage1_fft: fft_length=")+bad+" fft_description=\"test\"").stage1.valid(),
                  "reject malformed GWNUM length",bad);
        check(!parse_line("cpu_stage1_fft: fft_length=32 fft_description=\"partial").stage1.valid(),"reject truncated GWNUM description");
        const auto simd=parse_line(TS "ibdwt plan      : M18049 FFT=640 (odd_m=5) 8x(AVX-512) maxerr=0.1").stage1;
        check(simd.details.at("ibdwt_p")=="18049" && simd.details.at("ibdwt_lanes")=="8" &&
              simd.details.at("ibdwt_isa")=="AVX-512","IBDWT plan retains exponent, lanes and ISA");
        Stage2Curve c;
        c.apply(parse_line(TS "stage2_real: B1=1 B2=2 D=22 P=5 N_bits=127 backend=gwpoly fft_length=4096 polymult_isa=AVX-512 fft_description=\"FMA3 FFT length 4K, Pass1=64\"").stage2);
        check(c.fft_length==4096 && c.fft_description=="FMA3 FFT length 4K, Pass1=64" &&
              c.polymult_isa=="AVX-512" && c.p==5, "GWPoly FFT and polymult have independent ISA");
        c.apply(parse_line("stage2_real: backend=eds-gw fft_length=4096 fft_description=\"AVX FFT length 4K\"").stage2);
        check(!c.p && c.polymult_isa.empty() && c.fft_description=="AVX FFT length 4K","GWEDS clears previous backend fields");
        c.apply(parse_line("real_shape: ntt_length=1024").stage2);
        check(c.ntt_length==1024 && !c.fft_length && c.fft_description.empty(),"NTT replaces CPU FFT");
    }
    {
        unsigned value = 17;
        for (const auto* bad : {"", "-1", "+1", "1x", " 1", "4294967296"})
            check(!ecm_log::number(bad, value) && value == 17, "invalid unsigned leaves destination unchanged", bad);
        check(!ecm_log::number(std::string(4096, '0'), value), "oversized numeric token");
        std::tm utc{}, local{};
        check(ecm_platform::utc_time(0, utc) && utc.tm_year == 70 && utc.tm_mon == 0 && utc.tm_mday == 1 &&
              ecm_platform::local_time(0, local) && utc.tm_hour == 0, "independent caller-owned calendar buffers");
    }
    {
        const std::string base = "prp_progress: iter=7/29 iter_per_s=1.25 elapsed=5 ETA=-1";
        const std::string lane = base + " batch=512 p=29 lane=512";
        check(parse_line("[Worker #1] " + lane).progress.valid, "worker prefix without timestamp");
        const auto row = parse_line(lane + " throughput=4.5 s_per_curve=6.444444\r\n").progress;
        check(row.valid && row.lane == 512 && row.batch == 512 && row.eta_s == -1 &&
              near(row.iter_per_s, 1.25) && near(row.throughput, 4.5), "full-width PRP lane and CRLF");
        const auto old = parse_line("prp_progress: iter=14/66 iter_per_s=6 elapsed=10 ETA=25 batch=2 p=29 lane_iter=9").progress;
        check(old.valid && old.pm1_done == 9 && old.pm1_total == 29 && near(old.iter_per_s, 3),
              "legacy PRP batch normalized once");
        for (const auto* suffix : {"x", " batch=1", " batch=513 p=29 lane=1", " batch=1 p=29 lane=0",
                 " batch=1 p=29 lane=2", " batch=2 p=31 lane=1", " batch=1 p=29 lane=1x",
                 " batch=1 p=29 lane_iter=30", " batch=2 p=29 lane=1 lane_iter=3",
                 " batch=2 p=29 lane=1 throughput=nan", " batch=1 p=29 lane=1 throughput=1 s_per_curve=-1"})
            check(!parse_line(base + suffix).progress.valid, "malformed PRP extension rejected", suffix);
        for (const auto* bad : {"nan", "inf", "-inf", "1e500", "1e-500", "1,5", "0x2", "-2", "1.2s", ""})
            check(!parse_line(std::string("prp_progress: iter=7/29 iter_per_s=") + bad + " elapsed=10 ETA=1").progress.valid,
                  "invalid rate rejected", bad);
        check(!parse_line(base + '\0' + " junk").progress.valid && !parse_line(base + "\n" + lane).progress.valid,
              "no NUL truncation or cross-line fields");
        check(!parse_line("iteration_lane: start lane=1 batch=1 p=29 kind=prp cf=2").progress.lane &&
              !parse_line("iteration_lane: end lane=1 batch=1 p=2147483648").progress.retired,
              "invalid lane event cannot start or retire a task");
        const auto pm = parse_line("pm1_stage1_progress: iter=0/0 100.00% iter_per_s=0 elapsed=0.0s ETA=-- "
                                   "first_iter=0 old_B1=13 target_B1=14 phase=extend s_per_curve=0 "
                                   "batch=2 p=29 lane=1 throughput=0").progress;
        check(pm.valid && pm.pm1 && pm.eta_s == -1 && pm.pct == 100 && pm.pm1_first_known,
              "zero-length P-1 and unknown ETA");
        ecm_log::IterationSegment interval{1,3,0,100,300};
        interval.estimate(75,100,5.,5.,false);
        check(interval.percent==25 && interval.eta==45,"segment ETA and projected overall ETA");
        interval.estimate(75,100,-1,0,false);
        check(interval.percent==25 && interval.eta==-1,"resume does not assume a rate");
        interval.estimate(100,100,0.,5.,false);
        check(interval.percent<34 && interval.eta==40,"end of first segment is not task completion");
        interval={2,3,100,200,300};
        interval.estimate(100,100,0.,0.,true);
        check(interval.percent>33 && interval.percent<34 && interval.eta==-1,"build holds previous boundary");
        interval={3,3,200,300,300};
        interval.estimate(100,100,0.,0.,false);
        check(interval.percent==100 && interval.eta==0,"last segment reaches full completion");
        const std::string sample="pm1_stage1_progress: iter=75/100 75% iter_per_s=5 elapsed=15s ETA=5s "
            "target_B1=300 phase=stage1 batch=16 p=33013 lane=1 throughput=60 ";
        const auto split=parse_line(sample+"stage=0 segment=1/3 segment_B1=0/100 full_B1=300 overall_pct=25 overall_ETA=45s").progress;
        check(split.valid && split.pct==25 && split.eta_s==45 && split.pm1_segment_eta==5 &&
              split.pm1_segment.count==3 && split.pm1_done==75 && split.pm1_total==100,"two P-1 progress scopes");
        const auto build=parse_line("pm1_b1_progress: done=3/4 75% elapsed=3s ETA=1s old_B1=100 target_B1=200 "
            "lane=2 batch=16 p=33023 stage=1 segment=2/3 segment_B1=100/200 full_B1=300 overall_pct=33.333333 overall_ETA=--").progress;
        check(build.valid && build.pm1_target_b1==300 && build.pm1_segment.to==200 && build.eta_s==-1 &&
              build.pm1_segment_eta==1 && build.pct<34,"preparation and complete target are distinct");
        check(!parse_line(sample+"stage=0 segment=4/3 segment_B1=0/100 full_B1=300 overall_pct=25 overall_ETA=45s").progress.valid &&
              !parse_line(sample+"stage=0 segment=1/3 segment_B1=0/100 full_B1=300 overall_pct=25 overall_ETA=45ss").progress.valid &&
              !parse_line(sample+"stage=1 segment=1/3 segment_B1=100/50 full_B1=300 overall_pct=25 overall_ETA=--").progress.valid,
              "invalid segment index, range or ETA");
        check(!parse_line("pm1_stage1_progress: iter=0/1 iter_per_s=1 ETA=5ss").progress.valid &&
              !parse_line("pm1_stage1_progress: iter=0/1 101% iter_per_s=1 ETA=--").progress.valid,
              "P-1 unit and percent bounds");
        const auto b1 = parse_line("pm1_b1_progress: done=25/100 25.00% elapsed=10.0s ETA=30.0s "
                                   "old_B1=0 target_B1=1000 lane=2 batch=4 p=127").progress;
        check(b1.valid && b1.pm1 && b1.pm1_phase == "b1" && b1.pm1_done == 25 &&
              b1.pm1_total == 100 && b1.pm1_target_b1 == 1000 && b1.lane == 2 && b1.batch == 4 &&
              b1.proof_exponent == 127 && near(b1.pct, 25) && near(b1.eta_s, 30),
              "B1 generation progress");
        check(!parse_line("pm1_b1_progress: done=101/100 100.00% elapsed=1s ETA=-- "
                          "old_B1=0 target_B1=1000 lane=2 batch=4 p=127").progress.valid &&
              !parse_line("pm1_b1_progress: done=0/100 0.00% elapsed=1s ETA=5ss "
                          "old_B1=0 target_B1=1000 lane=2 batch=4 p=127").progress.valid &&
              !parse_line("pm1_b1_progress: done=0/100 0.00% elapsed=1s ETA=-- "
                          "old_B1=0 target_B1=1000 lane=5 batch=4 p=127").progress.valid,
              "B1 generation progress bounds");
    }
    {
        const std::string base = "prp_proof: phase=fold done=3/5 p=29 power=2 batch=1 elapsed=4 ETA=-1";
        const std::string stats = base + " backend=cpu prep=2 fold=0 at=18446744073709551615";
        const std::string levels = stats + " factor_bits=8 test=1 prep_eta=-1 chain=0 resumed=1 level=2/2 level_done=1/3";
        ecm_prpcf::ProofSample sample;
        check(sample.parse(levels + " fold_eta=8") && sample.at == UINT64_MAX && sample.level == 2,
              "maximum timestamp and consistent proof level");
        check(!sample.parse(levels) && !sample.at && sample.phase.empty() && !sample.level,
              "partial level group discards previous sample");
        for (const auto* suffix : {" backend=", " backend=abcdefghijklmnop", " backend=pending",
                 " backend=cpu prep=1", " backend=cpu prep=1 fold=0 at=18446744073709551616",
                 " backend=cpu prep=1 fold=0 at=-1", " backend=cpu prep=1 fold=0 at=1 factor_bits=8",
                 " backend=cpu prep=1 fold=0 at=1 factor_bits=8 test=2"})
            check(!parse_line(base + suffix).progress.valid, "incomplete or invalid proof group", suffix);
        check(!parse_line(levels + " fold_eta=inf").progress.valid &&
              !parse_line(levels + " fold_eta=1x").progress.valid, "strict final proof field");
    }
    {
        check(parse_line("curve_start: 1/1 record=1 sigma=18446744073709551615 B1=20").stage2.sigma == UINT64_MAX,
              "full-width unsigned sigma");
        for (const auto* bad : {"curve_start: 1/1 sigma=18446744073709551616", "curve_prepare: 2/1",
                  "curve_done: 1/1 record=-1", "curve_done: 1/1 completed=2", "batched_progress: batch=1/0",
                  "[curve 1x] batched_progress: batch=1/2", "[curve 3/2] batched_progress: batch=1/2"})
            check(parse_line(bad).stage2.kind == Stage2Event::Kind::None, "malformed Stage2 counters", bad);
        check(!parse_line("CPU Stage2: P/E threads=[4,6] SMT extra=[1,2").cpu_layout &&
              !parse_line("CPU Stage2: P/E threads=[4,-1] SMT extra=[1,2]").cpu_layout,
              "CPU layout requires both full pairs");
        const auto plan = parse_stage2_device("stage2_plan: save=path device=5 requested=all device=-1 worker=1");
        const auto gpu = parse_stage2_device("stage2_algorithm: bits=29 selected=cuda device=0");
        check(plan && plan->device == -1 && gpu && gpu->device == 0 && gpu->backend == "cuda",
              "device field ignores text in save paths");
        check(!parse_stage2_device("stage2_algorithm: bits=29 selected=cuda device=0x") &&
              !parse_stage2_device("stage2_algorithm: bits=29 selected=" + std::string(32, 'a') + " device=1") &&
              !parse_stage2_device("stage2_plan: device=2147483648"), "device and backend bounds");
        check(parse_line("stage1_ntt_progress: bits=18446744073709551616/100").stage1_ntt.kind == Stage1NttEvent::Kind::None &&
              parse_line("stage1_ntt_progress: bits=1/100x").stage1_ntt.kind == Stage1NttEvent::Kind::None &&
              parse_line("stage1_ntt_progress: bits=1/100 elapsed=nan").stage1_ntt.kind == Stage1NttEvent::Kind::None,
              "NTT rejects malformed counters and timing");
        check(!parse_line("stage1: [bar] 50.0%  18446744073709551616/100").progress.valid,
              "legacy progress count cannot wrap");
        check(!parse_line("GPU: [bar] 50.0%  23, +1 bits iter_per_s=7junk").progress.valid,
              "legacy rate cannot accept a numeric prefix");
        check(!parse_line("factor[0]=123bad curve=1").is_hit, "invalid factor suffix cannot create a hit");
        check(parse_line("stage1_ntt_batch: offset=18446744073709551615 total=18446744073709551615 curves=2").stage1_ntt.kind ==
              Stage1NttEvent::Kind::None, "NTT batch endpoint cannot wrap");
        stage2_console::Summary summary(1, 1, 1);
        const std::string tail = " MB total=400 MB reserve=10 MB arena_cap=90 MB ; P=1 => largest transform "
                                 "(the fold, operand 7 coeffs) = 2 MB ; tree top (operand 4 coeffs) = 1 MB";
        check(summary.observe("mem_budget: free=100" + tail).lines.size() == 2 &&
              !summary.observe("mem_budget: free=inf" + tail).replace, "memory summary handles valid and invalid MB");
    }
    {
        const auto lane = parse_line(TS "iteration_lane: start lane=2 batch=3 p=37 kind=prpdc cf=1").progress;
        check(lane.prp_dc && lane.prp_cf && lane.lane == 2 && lane.batch == 3 && lane.proof_exponent == 37,
              "lane state, kind and cofactor flag");
        check(parse_line(TS "iteration_lane: end lane=2 batch=3 p=37").progress.retired,
              "lane end without an optional kind");
        const auto proof = parse_line(TS "prp_proof: phase=fold done=2/5 p=29 power=2 batch=1 elapsed=3 ETA=4 "
                                         "backend=cuda prep=1 fold=2 at=100 factor_bits=8 test=0.5 prep_eta=-1").progress;
        check(proof.valid && proof.gpu && proof.proof_phase == "fold" && proof.factor_bits == 8 &&
              proof.pm1_done == 2 && proof.pm1_total == 5, "proof fields after stage and backend names");
        check(parse_line(TS "prp_proof: phase=verify done=1/4 p=37 power=4 batch=2 elapsed=8 ETA=24").progress.valid,
              "legacy proof progress without backend or timing details");
        check(!parse_line(TS "prp_proof: phase=abcdefghijklmnop done=1/4 p=37 power=4 batch=2 elapsed=8 ETA=24").progress.valid,
              "overlong proof phase is rejected");
    }
    check(near(parse_line("GPU: [bar] 50.0%  500, +100 bits (~1.20 s/curve) elapsed 1s remaining 1s iter_per_s=1234.5").progress.iter_per_s,1234.5),"Stage1 explicit iteration rate");
    Stage1NttStatus rate;rate.start(8);
    rate.apply(parse_line("stage1_ntt_plan: curves=8 bits=1000 resume=500").stage1_ntt);
    rate.apply(parse_line("stage1_ntt_progress: columns=600/1000 (60%) elapsed=1 iter_per_s=100 eta=4.000").stage1_ntt);
    check(near(rate.progress().iter_per_s,100),"NTT rate is scalar iterations, not batch throughput");
    check(near(rate.batch_eta_s,4),"NTT batch ETA comes from the worker");
    rate.apply(parse_line("stage1_ntt_batch: offset=8 total=16 curves=8").stage1_ntt);
    check(rate.progress().iter_per_s==0,"NTT new batch resets iteration rate");
    check(rate.batch_eta_s<0,"NTT new batch does not reuse the previous batch ETA");
    rate.start(8);
    rate.apply(parse_line("stage1_ntt_plan: curves=8 bits=1000 resume=0").stage1_ntt);
    rate.apply(parse_line("stage1_ntt_progress: bits=500/1000 (50%) elapsed=4 iter_per_s=0").stage1_ntt);
    check(rate.progress().s_per_curve==0,"NTT zero before a sample does not use the cumulative estimate");
    check(rate.apply(parse_line("stage1_ntt_progress: bits=600/1000 (60%) elapsed=6 iter_per_s=50").stage1_ntt),
          "NTT positive worker rate supplies a chart sample");
    check(near(rate.progress().s_per_curve,2.5),"NTT converts the reported rate using the scalar length and active curves");
    rate.apply(parse_line("stage1_ntt_progress: bits=700/1000 (70%) elapsed=7 iter_per_s=100").stage1_ntt);
    check(near(rate.progress().s_per_curve,1.25),"NTT curve time follows the most recent valid sample");
    rate.apply(parse_line("stage1_ntt_batch: offset=16 total=24 curves=8").stage1_ntt);
    rate.apply(parse_line("stage1_ntt_plan: curves=8 bits=1000 resume=0").stage1_ntt);
    check(!rate.apply(parse_line("stage1_ntt_progress: bits=0/1000 (0%) elapsed=0 iter_per_s=0").stage1_ntt),
          "NTT zero rate does not add a chart sample");
    check(near(rate.progress().s_per_curve,1.25),"NTT keeps the last curve time while a batch starts");
    rate.start(8);
    check(!rate.sampled_s_per_curve,"NTT clears the sampled curve time for a new task");
    {
        Stage1NttStatus status;status.start(1000);
        const auto apply=[&](const char* line,double now=-1.){status.apply(parse_line(line).stage1_ntt,now);};
        apply(TS "stage1_ntt_batch_resume: completed=128 total=1000");
        check(near(status.progress().pct,12.8),"NTT restored completed batches");
        apply("stage1_ntt_batch: offset=128 total=1000 curves=32 capacity=32 resumed=1");
        apply("stage1_ntt_plan: device=1 p=16319 curves=32 resume=250 bits=1000");
        check(near(status.progress().pct,13.6)&&status.progress().s_per_curve==0,"NTT restored scalar cursor has no invented speed");
        apply("[Worker #3] " TS "stage1_ntt_progress: columns=500/1000 (50.0%) elapsed=8.000");
        auto p=status.progress();
        check(p.curves_done==128&&p.curves_total==1000&&near(p.pct,14.4)&&near(status.batch_fraction(),.5),"NTT task progress and batch progress are separate");
        check(near(p.s_per_curve,1)&&near(p.eta_s,856),"NTT speed excludes restored work");
        apply("stage1_ntt_timing: columns=750 device_ms=23000 wall_ms=24000 setup_ms=10000 readback_ms=5 stopped=0");
        check(near(status.progress().s_per_curve,1),"NTT timing uses delta columns and excludes setup");
        apply("stage1_ntt_batch_complete: completed=160 total=1000");
        check(near(status.progress().pct,16)&&status.progress().curves_done==160,"NTT batch completion counts once");
        apply("stage1_ntt_batch: offset=160 total=1000 curves=16 capacity=16 resumed=0");
        apply("stage1_ntt_plan: device=1 p=16319 curves=16 resume=0 bits=1000");
        apply("stage1_ntt_progress: bits=250/1000 (25.0%) elapsed=4.000");
        check(near(status.progress().s_per_curve,1)&&near(status.progress().pct,16.4),"NTT adaptive batch size preserves task speed");
        check(parse_line("stage1_ntt_progress: bits=200/0 (100%)").stage1_ntt.kind==Stage1NttEvent::Kind::None,"Malformed NTT progress ignored");
        status.start(300);
        apply("stage1_ntt_batch: offset=256 total=300 curves=96 capacity=96 resumed=0");
        apply("stage1_ntt_plan: device=1 p=16319 curves=96 resume=0 bits=1000");
        apply("stage1_ntt_progress: bits=500/1000 (50.0%) elapsed=48.000");
        check(status.total==352&&near(status.progress().pct,100.*304/352)&&near(status.progress().eta_s,48),"NTT real padded curves extend task denominator");
        status.start(8);
        apply("stage1_ntt_plan: device=1 p=16319 curves=8 resume=0 bits=1000");
        apply("stage1_ntt_progress: bits=250/1000 (25.0%)",10);
        apply("stage1_ntt_progress: bits=500/1000 (50.0%)",12);
        check(near(status.progress().s_per_curve,1),"NTT old workers measure from first observed cursor");
        apply("stage1_ntt_timing: bits=1000 device_ms=7900 wall_ms=8000 setup_ms=10000 readback_ms=1 stopped=0");
        check(status.progress().curves_done==8&&near(status.progress().pct,100)&&status.progress().eta_s==0,"NTT single-batch completion");
        status.start(12);check(!status.progress().valid&&status.measured_seconds==0,"NTT next task resets all samples");
    }
    {
        const auto ntt = parse_line(TS "Stage1 execution: curve=ed param=e backend=ntt ntt_bits=127 "
            "ntt_type=weighted ntt_length=32 ntt_bpw=20 naf=0 ntt_forward_pass_bits=2+3");
        check(ntt.kind == LogKind::Event && ntt.stage1.valid() && ntt.stage1.curve == "ed" &&
              ntt.stage1.param == "e" && ntt.stage1.backend == "ntt", "Stage1 execution event");
        check(ntt.stage1.details.count("ntt_forward_pass_bits") &&
              ntt.stage1.details.at("ntt_forward_pass_bits") == "2+3", "Stage1 optional execution detail");
        const auto cpu = parse_line("Stage1 execution: curve=mont param=m0 backend=cpu cpu_impl=ifma chain=prac");
        check(cpu.stage1.valid() && cpu.stage1.details.count("cpu_impl") &&
              cpu.stage1.details.at("cpu_impl") == "ifma", "Stage1 CPU implementation");
        check(!parse_line("Stage1 execution: curve=ed param=m0 backend=cgbn").stage1.valid(),
              "Malformed Stage1 construction is ignored");
    }
    std::printf("[1] ANSI stripping\n");
    {
        const std::string s = strip_ansi("\033[36mGPU: [=>  ] 10.0%\033[0m\r");
        check(s == "GPU: [=>  ] 10.0%\r", "CSI sequences removed", s);
        check(strip_ansi("plain") == "plain", "plain text untouched");
        check(strip_ansi("\033]0;title\007rest") == "rest", "OSC sequence removed",
              strip_ansi("\033]0;title\007rest"));
    }

    std::printf("[2] timestamp split\n");
    {
        std::string ts, plain;
        split_timestamp("[2026-09-28 18:42:41] worker : 1", ts, plain);
        check(ts == "2026-09-28 18:42:41", "timestamp extracted", ts);
        check(plain == "worker : 1", "payload extracted", plain);
        split_timestamp("[Worker #3] " TS "worker : 3", ts, plain);
        check(ts == "2026-09-28 18:42:41" && plain == "worker : 3", "worker log prefix parsed");
        split_timestamp("[Worker #x] " TS "payload", ts, plain);
        check(ts.empty() && plain == "[Worker #x] " TS "payload", "invalid worker prefix left alone");
        split_timestamp("no timestamp here", ts, plain);
        check(ts.empty() && plain == "no timestamp here", "line without prefix");
        split_timestamp("[not a date] x", ts, plain);
        check(ts.empty() && plain == "[not a date] x", "malformed prefix left alone");
    }

    std::printf("[3] CPU progress line (ecm_driver.cpp:1263)\n");
    {
        const ParsedLine p = parse_line(
            "[2026-09-28 18:42:41] stage1: [====>                    ] 42.3%  42.3/100 "
            "(~1.20 s/curve)  elapsed 51.0s  ETA 69.0s");
        check(p.kind == LogKind::Progress, "classified as progress");
        check(p.progress.valid && !p.progress.gpu, "CPU form");
        check(near(p.progress.pct, 42.3), "percentage", std::to_string(p.progress.pct));
        check(p.progress.curves_done == 42 && p.progress.curves_total == 100,
              "curves done/total");
        check(near(p.progress.s_per_curve, 1.20), "s/curve",
              std::to_string(p.progress.s_per_curve));
        check(near(p.progress.elapsed_s, 51.0), "elapsed",
              std::to_string(p.progress.elapsed_s));
        check(near(p.progress.eta_s, 69.0), "ETA", std::to_string(p.progress.eta_s));
    }

    std::printf("[4] GPU progress line (cgbn_stage1.cu:102)\n");
    {
        const ParsedLine p = parse_line(
            "[2026-09-28 18:42:41] \033[36mGPU: [====>                    ] 42.3%  123456, "
            "+789 bits (~1.20 s/curve)  elapsed 51.0s  remaining 69.0s\033[0m\r");
        check(p.kind == LogKind::Progress, "classified as progress");
        check(p.progress.valid && p.progress.gpu, "GPU form");
        check(near(p.progress.pct, 42.3), "percentage", std::to_string(p.progress.pct));
        check(p.progress.curves_done == 123456, "curve count",
              std::to_string(p.progress.curves_done));
        check(p.progress.bits == 789, "bits", std::to_string(p.progress.bits));
        check(near(p.progress.s_per_curve, 1.20), "s/curve",
              std::to_string(p.progress.s_per_curve));
        check(near(p.progress.eta_s, 69.0), "'remaining' mapped to the ETA field",
              std::to_string(p.progress.eta_s));
        check(p.text.find('\033') == std::string::npos, "ANSI already stripped");
    }

    {
        const auto p=parse_line(TS "GPU: [>                                       ] 2.0%  512, +256 columns (~1.20 s/curve)  elapsed 0.2s  remaining 9.8s");
        check(p.kind==LogKind::Progress && p.progress.gpu,"Edwards NAF GPU progress");
        check(p.progress.columns==256 && p.progress.bits==0,"NAF columns distinct from binary bits");
        check(p.progress.curves_done==512 && near(p.progress.s_per_curve,1.20),"NAF count and rate");
        check(near(p.progress.eta_s,9.8),"NAF remaining time");
    }

    std::printf("[5] events and errors\n");
    {
        const ParsedLine s = parse_line(
            "[2026-09-28 18:42:41] START: ECMSTAGE2=AID,1,2,5351,-1,\"m5351_110e6.save\",0,0,960");
        check(s.kind == LogKind::Event && s.start_line.compare(0, 10, "ECMSTAGE2=") == 0,
              "START carries the worktodo line", s.start_line);
        check(parse_line(TS "Checkpoint saved: s_partial=1/2 (50.0%)") .kind == LogKind::Event,
              "checkpoint is an event");
        check(parse_line(TS "Resuming from checkpoint: 12.0% complete").kind == LogKind::Event,
              "resume is an event");
        const ParsedLine e = parse_line("[2026-09-28 18:42:41] ERROR: not enough fields");
        check(e.kind == LogKind::Error, "ERROR is an error line");
        check(parse_line(TS "FATAL: backend prepare failed; aborting queue.").kind ==
                  LogKind::Error, "FATAL is an error line");
        check(parse_line(TS "# ERROR ECMSTAGE2=garbage").kind == LogKind::Error,
              "a marked worktodo line is an error");
        check(parse_line(
                  TS "GPU: warning: only 12 blocks for 60 SMs - some SMs idle").kind ==
                  LogKind::Error, "driver warnings surface as warnings");
    }

    std::printf("[6] hits and queue completion\n");
    {
        const ParsedLine h = parse_line(TS "factor[3]=1234567890123456789012345678907");
        check(h.is_hit && h.factor == "1234567890123456789012345678907", "factor value",
              h.factor);
        const ParsedLine h2 = parse_line(
            TS "factor[0]=999 curve=37 sigma=12345 param=0 curve_model=mont execution_target=gpu save=m5351_110e6.save");
        check(h2.is_hit && h2.factor == "999" && h2.hit.curve_model == "mont" &&
              h2.hit.execution_target == "gpu", "curve and target hit fields parsed", h2.factor);
        const ParsedLine f = parse_line(
            TS "FACTOR FOUND aid=N/A task=ECMSTAGE2=1,2,5351,-1,\"m5351_110e6.save\",0,0,960");
        check(f.is_hit && f.kind == LogKind::Event, "FACTOR FOUND is a hit event");
        const ParsedLine d = parse_line(TS "===== queue done, 2 task(s) processed =====");
        check(d.queue_done && d.tasks_processed == 2 && d.kind == LogKind::QueueDone,
              "queue completion + task count", std::to_string(d.tasks_processed));
        const auto task=parse_line(TS "stage1_task_done: processed=2");
        check(task.task_completed && task.tasks_processed==2 && !task.queue_done,
              "Stage1 committed task is distinct from queue completion");
        const auto stage2_task=parse_line(TS "task_done: requested=960 available=960 completed=960");
        check(stage2_task.task_completed && !stage2_task.queue_done,
              "Stage2 completion counts one task, with 960 curves");
        check(parse_line(TS "gpu backend : CUDA/CGBN, param0, device 1").kind == LogKind::Event,
              "banner line is an event");
        const auto version=parse_line(TS "ECM-ELF 0.38.0 (Stage1)");
        check(version.kind==LogKind::Event && version.application_version=="ECM-ELF 0.38.0",
              "older Stage1 worker version is captured without GUI substitution");
        const auto stage2_version=parse_line("ECM-ELF 0.38.3 (Stage2)");
        check(stage2_version.kind==LogKind::Event && stage2_version.application_version=="ECM-ELF 0.38.3",
              "Stage2 worker version uses the same parser");
        check(parse_line(TS "some unclassified chatter").kind == LogKind::Raw,
              "unknown lines stay raw");
    }

    std::printf("[6pm] P-1 Stage2, restored baseline, duplicate, stop, complete\n");
    {
        Pm1Stage2Status state;
        const auto apply=[&](const char* line){
            const auto row=parse_line(line);
            check(row.pm1_stage2.exponent!=0 && !row.task_completed && !row.progress.valid,
                  "section telemetry is not a queue completion or a Stage1 sample");
            state.apply(row.pm1_stage2);
        };
        apply(TS "pm1_stage2_plan: M3313 D=30030 poly=2880x13117 B2=20000..60000 sections=400 mem_mib=42.5 start=100 threads=3 budget_mib=4096 fft_length=4096 polymult_isa=AVX-512 fft_description=\"FMA3 FFT length 4K, Pass1=64, Pass2=64, clm=1\"");
        check(state.d==30030 && state.poly1==2880 && state.poly2==13117 && state.fft==4096 &&
              state.fft_description=="FMA3 FFT length 4K, Pass1=64, Pass2=64, clm=1" &&
              state.polymult_isa=="AVX-512","P-1 plan reports actual FFT and separate polynomial ISA");
        apply("pm1_stage2_phase: M3313 phase=tree elapsed=0.20s");
        apply("pm1_stage2_complete: M3313 B1=20000 B2=60000 D=30030 poly=2880x13117 fft=4096 init_s=0.123 main_s=12.200 gcd_s=0.001 maxerr=0.005000 result=NF");
        check(state.fft==4096 && !state.fft_description.empty() && state.polymult_isa=="AVX-512",
              "execution and summary keep matching FFT description");
        apply(TS "pm1_stage2_start: M3313 B1=20000 B2=60000 C_done=30000");
        check(!state.fft && state.fft_description.empty() && state.polymult_isa.empty(),"new task clears FFT metadata");
        apply(TS "pm1_stage2_plan: M3313 D=100 poly=12x48 B2=20000..60000 sections=400 mem_mib=42.5 start=100 threads=3 budget_mib=4096");
        check(state.b1==20000 && state.done==100 && state.threads==3 && state.budget==4096 &&
              state.poly2==48 && state.memory==42.5 && state.current_b2==30000,"plan metadata");
        apply("pm1_stage2_phase: M3313 phase=chirp elapsed=9.50s");
        apply("pm1_stage2_progress: M3313 section=100/400 25.00% B2=30000/60000 elapsed=10.00s");
        check(state.eta<0 && state.history.empty(),"no ETA from restored work");
        apply("pm1_stage2_progress: M3313 section=120/400 30.00% B2=32000/60000 elapsed=15.00s checkpoint=1");
        apply("pm1_stage2_progress: M3313 section=120/400 30.00% B2=32000/60000 elapsed=15.00s");
        apply("pm1_stage2_progress: M3313 section=110/400 27.50% B2=31000/60000 elapsed=14.00s");
        check(state.eta==70 && state.history.size()==1 && state.seconds_per_section==.25 &&
              state.checkpoint_done==120 && state.current_b2==32000,"no duplicate, old or setup samples");
        apply("pm1_stage2_stopped: M3313 B1=20000 B2_progress=32000 sections=120/400");
        check(state.done==120 && state.total==400 && state.eta<0,"stop is not completion");
        apply("pm1_stage2_plan: M3313 D=100 poly=12x48 B2=20000..60000 sections=400 mem_mib=42.5");
        check(!state.checkpoint && state.history.empty() && !state.done,"old plan format resets prior run");
        apply("pm1_stage2_progress: M3313 section=400/400 100.00% B2=60000/60000 elapsed=12.00s");
        apply("pm1_stage2_phase: M3313 phase=gcd elapsed=12.10s");
        check(state.phase=="gcd" && state.eta<0,"no speculative GCD ETA");
        apply("pm1_stage2_complete: M3313 B1=20000 B2=60000 D=100 poly=12x48 fft=2048 init_s=0.123 main_s=12.200 gcd_s=0.001 maxerr=0.005000 result=NF");
        check(state.result=="NF" && state.fft==2048 && state.done==400 && state.gcd_s==.001 &&
              parse_line("pm1_stage2_task_done:").task_completed,"final statistics and separate receipt");
        state.apply({});
        check(!state.exponent && !state.total && state.phase.empty() && state.history.empty(),
              "next START clears section telemetry");
        const auto hit=parse_line("pm1_stage2_complete: M3313 B1=20000 B2=60000 D=100 poly=12x48 fft=2048 init_s=0 main_s=1 gcd_s=0 maxerr=0 result=factor=123 stage=2");
        check(hit.is_hit && hit.hit.factor=="123" && !hit.queue_done,"reported hit");
        for(const auto* suffix:{" fft_length=0"," fft_length=4096 fft_description=\"unfinished",
                                " fft_length=4096 fft_description=\"FMA3\" trailing",
                                " fft_length=4096 polymult_isa=AVX?"," fft_description=\"FMA3\""})
            check(!parse_line(std::string("pm1_stage2_plan: M3313 D=100 poly=12x48 B2=20000..60000 sections=400 mem_mib=42.5")+suffix).pm1_stage2.exponent,
                  "invalid FFT metadata is not a valid plan");
        for(const auto* invalid:{"pm1_stage2_progress: M3313 section=301/300 100.00% B2=100/200 elapsed=1s",
                "pm1_stage2_progress: M3313 section=1/2 50.00% B2=100/200 elapsed=nans",
                "pm1_stage2_progress: M3313 section=1/2 50.00% B2=100/200 elapsed=1s checkpoint=2",
                "pm1_stage2_plan: M3313 D=10 poly=1x2 B2=1..18446744073709551616 sections=2 mem_mib=10"})
            check(!parse_line(invalid).pm1_stage2.exponent,"reject invalid section row");
    }

    std::printf("[6a] Interleaved Stage2 queue progress\n");
    {
        Stage2Status status;
        const auto apply=[&](const char* line){auto event=parse_line(line).stage2;status.apply(event);return event;};
        apply("stage2_plan: save=sample.save requested=7 available=7 completed=1 B2=1000 D=210");
        apply("stage2_queue: workers=2 completed=2"); // One extra durable receipt past a hole.
        apply("curve_start: 2/7 record=10 sigma=17 B1=20 curve_model=ed");
        apply("curve_start: 4/7 record=13 sigma=19 B1=20 curve_model=mont param=0");
        apply("[curve 2] stage2_execution_plan: backend=eds-gw curve=edwards-am B1=20 B2=1000 D=210 arithmetic_bits=12037");
        apply("[curve 2] stage2_execution_estimate: stage1_s_per_curve=27.4614 stage2_s_per_curve=19.0318 runtime_ratio=1");
        apply("[curve 2] stage2_execution_memory: scope=ram estimated_mib=5.50 budget_mib=4096.00");
        apply("[curve 2] stage2_phase: EDS giant steps previous=0 elapsed=2");
        apply("[curve 4] stage2_phase: Publish result previous=3 elapsed=5");
        apply("[curve 2] batched_progress: batch=2/8 t=4 left=9 backend=eds-gw scope=ram used_bytes=6291456");
        apply("[curve 4] stage2_full_wall: init=1 main=4 total=5");
        const auto& eds=status.curve_for(2);
        check(eds.backend=="eds-gw" && eds.d==210 && eds.bits==12037 && eds.p==0 &&
              eds.phase=="EDS giant steps" && eds.batch==2 && eds.batches==8 && eds.batch_left==9 &&
              eds.memory.used_bytes==6291456 && eds.memory.budget_bytes==4096ull*1048576,
              "EDS execution plan and batch update the tagged backend, progress and RAM budget");
        check(status.curve_for(4).backend.empty(),"EDS identity stays with its curve");
        check(format_stage2_estimate(eds)=="eds-gw  |  Estimated stage1 time = 27.46 sec, stage2 time = 19.03 sec, runtime ratio: 0.693x" &&
              status.curve_for(4).runtime_ratio==0,"estimated Stage2/Stage1 ratio stays with the tagged curve");
        const auto hit=apply("[curve 4] stage2_result: record=13 seconds=5 sigma=19 B1=20 curve_model=mont param=0 save=\"sample.save\" \"factors\":[\"123\"]");
        check(hit.curve==4&&hit.factors.size()==1&&status.curve_for(4).factor_hit(hit.factors.front()).sigma==19,
              "tagged factor keeps its curve identity");
        apply("stage2_queue_gpu_free: record=13 wall=5 curve=4");
        apply("curve_prepare: 5/7 record=14 sigma=20 B1=20");
        apply("[curve 5] stage2_phase: Plan Stage2 bounds and memory previous=0 elapsed=1");
        check(status.visible_curves().size()==2&&status.curve_for(2).batch==2&&status.current==2,
              "preparation does not take a displayed slot");
        apply("curve_start: 5/7 record=14 sigma=20 B1=20");
        check(status.visible_curves()[1]->current==5&&status.curve_for(5).phase=="Plan Stage2 bounds and memory",
              "handoff replaces a publishing curve and preserves preparation state");
        // A reported parallel queue rate takes priority over the individual active time.
        auto parallel=status;
        parallel.apply(parse_line("curve_done: 4/7 record=13 completed=3 eta=11.5 wall=60 s active=3 queue_s_per_curve=40").stage2);
        check(parallel.done==3 && parallel.progress(false).s_per_curve==40 && parallel.progress().eta_s==11.5,
              "parallel display uses the reported queue rate and ETA");
        parallel.apply(parse_line("curve_done: 2/7 record=10 completed=4 eta=8 wall=100 s active=7 queue_s_per_curve=55").stage2);
        check(parallel.done==4 && parallel.current==5 && parallel.progress(false).s_per_curve==55 &&
              parallel.progress().s_per_curve==47.5,"queue samples retain latest and mean");
        parallel.apply(parse_line("curve_done: 5/7 record=14 completed=5 eta=4 wall=90 s queue_s_per_curve=60").stage2);
        check(parallel.progress(false).s_per_curve==60 && parallel.progress().s_per_curve==155./3,
              "queue samples remain valid without individual active time");
        // Older drivers without queue throughput fall back to active time only.
        apply("curve_done: 4/7 record=13 completed=3 eta=11.5 wall=60 s active=3");
        check(status.done==3&&status.progress(false).s_per_curve==3&&status.progress(false).eta_s==11.5,
              "out-of-order completion uses active curve time and queue ETA");
        apply("curve_done: 2/7 record=10 completed=4 eta=8 wall=100 s active=7");
        check(status.done==4&&status.progress(false).s_per_curve==7&&status.current==5&&
              status.progress().s_per_curve==5,
              "latest and average speed both exclude queue waits");
        apply("curve_done: 5/7 record=14 completed=5 eta=4 wall=90 s");
        check(status.progress(false).s_per_curve==0&&status.progress().s_per_curve==5,
              "legacy parallel queue timing is not used as an active sample");
        apply("stage2_queue: workers=1 completed=5");
        check(status.workers==1&&status.progress(false).eta_s<0,"mode changes invalidate the previous estimate");
        apply("stage2_stopped: curves_this_run=2");
        check(status.done==5&&status.curves.empty()&&status.progress().eta_s<0,"stop preserves completed count");
    }
    std::printf("[6b] Edwards Stage1 and Stage2 curve identity\n");
    {
        const auto hit=parse_line(TS "factor[0]=1009 curve=0 sigma=17 curve_model=ed execution_target=gpu save=ed_m137_1e3.save").hit;
        check(hit.factor=="1009" && hit.curve_model=="ed" && hit.param==-1,
              "Edwards Stage1 has no Montgomery PARAM");
        Stage2Status state;
        state.apply(parse_line("stage2_plan: save=ed_m137_1e3.save requested=1 available=1 completed=0 B2=40000 D=210").stage2);
        state.apply(parse_line("curve_start: 1/1 record=1 sigma=17 B1=20 checksum=verified curve_model=ed").stage2);
        const auto modulus=parse_line("stage2_modulus: target_bits=137 carrier_bits=274 carrier_exponent=274 lifted=1 target_divides_carrier=1");
        state.apply(modulus.stage2);
        check(modulus.stage2.kind==Stage2Event::Kind::Modulus && modulus.kind==LogKind::Raw &&
              state.carrier_known && state.carrier_exponent==274 && state.bits==274,
              "Stage2 carrier exponent is captured from the engine's modulus line");
        const auto result=parse_line("stage2_result: record=1 seconds=0.1 sigma=18446744073709551615 B1=20 curve_model=ed save=\"D:\\\\My Saves\\\\ed.save\" \"hits\":1,\"factors\":[\"10007\"]").stage2;
        state.apply(result);
        check(result.factors.size()==1 && result.factors[0]=="10007", "Stage2 factor payload parsed");
        const auto ed=state.factor_hit("10007");
        check(ed.curve_model=="ed" && ed.param==-1 && ed.sigma==18446744073709551615ull &&
              ed.save=="D:\\My Saves\\ed.save" && ed.execution_target=="gpu",
              "Stage2 Edwards result preserves full sigma, path and family");
        Stage2Status quiet;quiet.apply(result);
        check(quiet.factor_hit("10007").curve_model=="ed" && quiet.sigma==ed.sigma && quiet.save==ed.save,
              "quiet result carries identity without a curve-start line");
        state.apply(parse_line("curve_start: 1/1 record=2 sigma=26 B1=1000 checksum=absent").stage2);
        check(!state.carrier_known,"a new curve does not inherit the previous carrier");
        state.apply(parse_line("stage2_modulus: target_bits=137 carrier_bits=137 carrier_exponent=0 lifted=0 target_divides_carrier=1").stage2);
        check(state.carrier_known && state.carrier_exponent==0,"ordinary arithmetic reports carrier zero");
        check(state.factor_hit("17").curve_model=="mont" && state.factor_hit("17").param==0,
              "legacy Stage2 resets Edwards identity to Suyama PARAM0");
    }

    std::printf("[7] pipe line splitter\n");
    {
        LineSplitter sp;
        sp.push("a\r\nb\nc", 6);
        std::string l;
        check(sp.next(l) && l == "a", "'\\r\\n' yields 'a'", l);
        check(sp.next(l) && l == "b", "'\\n' yields 'b'", l);
        check(!sp.next(l), "partial line is kept back");
        check(sp.pending() == 1, "one byte pending", std::to_string(sp.pending()));
        sp.push("d\r\n", 3);
        check(sp.next(l) && l == "cd", "partial line completes", l);
        // Bare CR (in-place TTY updates) also ends a line.
        sp.push("x\ry\r", 4);
        check(sp.next(l) && l == "x", "bare CR ends a line", l);
        check(sp.next(l) && l == "y", "second CR line", l);
        // Chunk boundary inside a multi-byte UTF-8 character must not split a line.
        sp.push("zh", 2);
        sp.push("\xE6\x96\x87", 3);
        sp.push("!\n", 2);
        check(sp.next(l) && l == "zh\xE6\x96\x87!", "UTF-8 across chunks reassembled", l);
    }

    // ---- "the worker exe is older than --worker support" ------------------------
    // Measured output of a pre-D1/D2 ecm_cuda launched as `-ini … --worker 1`: the
    // unknown switch lands in the positional list, so it never reaches the queue
    // manager and dies reading a task from stdin. Reproduced with the release build
    // from D:\code\GIMPS\... (2026-09-28).
    {
        const ParsedLine a = parse_line(TS "ecm driver starting");
        check(!a.old_driver, "the plain startup banner is not the old-driver marker");
        const ParsedLine b = parse_line(TS "  mode: cpu-stub, gpucurves=0, ckpt=600s, device=0, group_order=off");
        check(!b.old_driver, "the cpu-stub banner alone is not enough (it is a real mode too)");
        const ParsedLine c = parse_line("No input number on stdin");
        check(c.old_driver, "'No input number on stdin' flags a driver without --worker");
        check(c.kind == LogKind::Error, "and it is classified as an error");
        check(std::string(kOldDriverHint).find("--worker") != std::string::npos,
              "the hint names the missing switch");
        const ParsedLine d = parse_line(TS "===== ECM queue manager =====");
        check(!d.old_driver, "a queue-manager banner does not flag an old driver");
    }

    // ---- `p95_add:` notices (Prime95 handoff, docs/usage/GUI.md 13) -------------
    // The four shapes the driver emits, including a path with a space and an escaped quote
    // in the free-text reason: the strip must survive both.
    {
        const ParsedLine ready = parse_line(TS "p95_add: ready workers=\"1-8\" file=\"D:\\code\\GIMPS\\p95\\worktodo.add\" pending=2");
        check(ready.p95.valid, "the ready notice is recognised");
        check(ready.kind == LogKind::Event, "and it is an Event (it belongs in the log pane)");
        check(ready.p95.level == P95Notice::Level::Ready, "level = ready");
        check(ready.p95.pending_at_start == 2, "pending=2 is read", std::to_string(ready.p95.pending_at_start));
        check(ready.p95.file == "D:\\code\\GIMPS\\p95\\worktodo.add", "the quoted path is unescaped", ready.p95.file);

        const ParsedLine ok = parse_line(TS "p95_add: ok worker=2 added=1 pending_delivered=0 file=\"C:\\p95 dir\\worktodo.add\"");
        check(ok.p95.level == P95Notice::Level::Ok, "level = ok");
        check(ok.p95.worker == 2, "worker=2 is read", std::to_string(ok.p95.worker));
        check(ok.p95.added == 1, "added=1 is read");
        check(ok.p95.file == "C:\\p95 dir\\worktodo.add", "a path with a space survives", ok.p95.file);

        const ParsedLine warn = parse_line(TS "p95_add: warn worker=0 added=1 pending_delivered=0 file=\"D:\\p95\\worktodo.add\" note=\"worktodo.txt has none of the [Worker #3...] sections p95_add_workers asks for; appending without a section header\"");
        check(warn.p95.level == P95Notice::Level::Warn, "level = warn");
        check(warn.p95.worker == 0, "worker=0 (header-less) is read");
        check(warn.p95.note.find("without a section header") != std::string::npos,
              "the free-text note is kept whole", warn.p95.note);

        const ParsedLine pend = parse_line(TS "p95_add: pending worker=1 lines=3 file=\"D:\\p95\\worktodo.add\" error=\"worktodo.add is locked: held by another writer (waited 3000 ms)\"");
        check(pend.p95.level == P95Notice::Level::Pending, "level = pending");
        check(pend.p95.lines == 3, "lines=3 is read", std::to_string(pend.p95.lines));
        check(pend.p95.error.find("locked") != std::string::npos, "the error text is kept", pend.p95.error);
        // An escaped quote inside a value must not end it early: the driver writes \" for a
        // quote that belongs to the text. Single backslashes are literal (a path with
        // single backslashes needs no doubling), and a trailing \\ is one backslash.
        const ParsedLine esc = parse_line(TS "p95_add: pending worker=0 lines=1 file=\"D:\\p95\\worktodo.add\" error=\"cannot append: \\\"bad\\\" name\"");
        check(esc.p95.error.find("bad") != std::string::npos, "escaped quotes survive", esc.p95.error);
        check(esc.p95.error.find("cannot append: \"bad\" name") == 0, "and the escape itself is gone", esc.p95.error);
        // Bytes on the wire: file="D:\p95\\"  (the driver doubles a TRAILING backslash so
        // the closing quote can never be ambiguous).
        const ParsedLine tail = parse_line(TS "p95_add: pending worker=0 lines=1 file=\"D:\\p95\\\\\" error=\"x\"");
        check(tail.p95.file == "D:\\p95\\", "a trailing doubled backslash is one backslash", tail.p95.file);
        const ParsedLine unknown = parse_line(TS "p95_add: something new");
        check(unknown.p95.valid && unknown.p95.level == P95Notice::Level::Ready,
              "an unknown p95_add shape is still a notice (level = ready)");

        // A progress line is NOT a notice, and vice versa.
        const ParsedLine prog = parse_line(TS "GPU: [===>    ] 42.0%  100, +50 bits (~1.00 s/curve)  elapsed 1.0s  remaining 1.0s");
        check(!prog.p95.valid, "a progress line is not a p95 notice");
        check(prog.kind == LogKind::Progress, "and it is still a progress line");
        check(!ok.progress.valid, "a notice is not mistaken for progress");
    }

    std::printf("\npassed: %d   failed: %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
