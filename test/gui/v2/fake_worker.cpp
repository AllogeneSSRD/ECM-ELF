#define main fixture_main
#include "../legacy/fake_worker.cpp"
#undef main
#include "io/files.h"
#include "../../../src/io/toml_file.h"
#include "../../../src/io/generated/ecm_config_generated.h"
int main(int argc, char** argv) {
    g_argc = argc; g_argv = argv;
    std::string config; int worker = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gui-queue-protocol") {
            // Opt-in regression fixture: a real locking worker with no query API.
            if (const char* probe = std::getenv("ECM_TEST_PROTOCOL_PROBE")) {
                if (FILE* file = std::fopen(probe, "ab")) { std::fputs("probe\n", file); std::fclose(file); }
                return 23;
            }
            std::fputs(ecm_queue::owner_protocol, stdout); return 0;
        }
        if (arg == "--config" && i + 1 < argc) config = argv[++i];
        else if (arg == "--worker" && i + 1 < argc) worker = std::stoi(argv[++i]);
    }
    try {
        ecm_queue::OwnerLease lease;
        if (!config.empty()) {
            ecm_config::TomlFile file; std::string error;
            if (!file.load(config, error)) throw std::runtime_error(error);
            const auto value = ecm_config::read_stage1(ecm_config::cli_entries(file.lines(), worker, true));
            lease.acquire((std::filesystem::u8path(config).parent_path() / std::filesystem::u8path(value.worktodo)).u8string(), worker);
            std::printf("queue_owner: acquired worker=%d\n", worker); std::fflush(stdout);
        }
        if (arg_value("--scenario") == "v2-recover-after-breaker") {
            if (!std::filesystem::exists(std::filesystem::u8path(arg_value("--marker")))) {
                out("ERROR: fixture fault still present\nINPUT[config]\nfile=fixture.toml:31\nworker=1\n");
                Sleep(30);
                out("key=stage1_cpu_memory_mib\nvalue=-1\ninvalid budget\nexpected nonnegative integer");
                return 3;
            }
            out("===== queue done, 1 task(s) processed =====\n");
            return 0;
        }
        if (arg_value("--scenario") == "v2-checkpoint-stop") {
            HANDLE stop = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle").c_str(),nullptr,10)));
            DWORD flags = 0; if (!stop || !GetHandleInformation(stop,&flags)) return 4;
            out("START: waiting for v2 checkpoint stop\n");
            if (WaitForSingleObject(stop,30000) != WAIT_OBJECT_0) return 5;
            out("Checkpoint saved: v2 GUI stop event\n"); return 1;
        }
        if(arg_value("--scenario")=="v2-exit-wait"){
            out("START: %s\n",arg_value("--stage2-stop-handle").empty()?"ECMSTAGE1=1,2,127,-1,100,1":"ECMSTAGE2=1,2,137,-1,\"ed_m137.save\",0,0,10");
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle",arg_value("--stage2-stop-handle")).c_str(),nullptr,10)));
            if(!stop||WaitForSingleObject(stop,30000)!=WAIT_OBJECT_0)return 5;
            Sleep(static_cast<DWORD>(std::stoul(arg_value("--stop-delay","1200"))));
            out("Checkpoint saved: v2 exit wait\n");return 1;
        }
        if(arg_value("--scenario")=="v2-performance"){
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle").c_str(),nullptr,10)));
            out("START: ECMSTAGE1=1,2,127,-1,100,1\n");
            const int count=std::atoi(arg_value("--lines","4000").c_str());
            for(int i=0;i<count;++i)out("Checkpoint: isolated performance fixture %d\n",i);
            if(WaitForSingleObject(stop,60000)!=WAIT_OBJECT_0)return 5;
            out("Checkpoint saved: v2 performance stop\n");return 1;
        }
        if(arg_value("--scenario")=="v2-queue-switch"){
            const auto marker=std::filesystem::u8path(arg_value("--marker"));
            const auto deadline=GetTickCount64()+15000;
            while(!std::filesystem::exists(marker)&&GetTickCount64()<deadline)Sleep(10);
            if(!std::filesystem::exists(marker))return 5;
            out("===== queue done, 1 task(s) processed =====\n");return 0;
        }
        if(arg_value("--scenario")=="v2-watch-stage2-log"){
            // A receiver can see pending rows but return without acquiring one.
            const auto marker=arg_value("--marker");
            if(!marker.empty()&&!std::filesystem::exists(std::filesystem::u8path(marker))){
                out_raw("stage2_complete: curves_this_run=0 invalid_tasks=0\n");
                return 0;
            }
            out_raw("START: ECMSTAGE2=1,2,16879,-1,\"ed_m16879.save\",0,0,1\n");
            out_raw("stage2_plan: save=ed_m16879.save requested=1 available=1 completed=0 B2=1000 D=210\n");
            out_raw("task_done: requested=1 available=1 completed=1\n");
            out_raw("stage2_complete: curves_this_run=1 invalid_tasks=0\n");
            return 0;
        }
        if(arg_value("--scenario")=="v2-manager-log"){
            std::printf("[2026-01-01 10:00:00] START: ECMSTAGE1=1,2,127,-1,100,1\n");
            out("Resuming from checkpoint: 10.0%% complete\n");
            out("Checkpoint saved: test\n");
            out_raw("[2026-01-01 10:00:15] stage1_task_done: processed=1\n");
            out_raw("START: PRP=1,2,29,-1,99,0,3,5,\"233,1103\"\n");
            out("iteration_lane: start lane=1 batch=1 p=29 kind=prp cf=1\n");
            for(int i=1;i<=29;++i)
                out("prp_progress: iter=%d/29 iter_per_s=2.0 elapsed=6 ETA=8.5\n",i);
            out("prp_proof: phase=fold done=40/100 p=29 power=5 batch=2 elapsed=8.0 ETA=13.5 backend=cuda\n");
            out("iteration_lane: end lane=1 batch=1 p=29\n");
            out_raw("stage1_task_done: processed=2\n");
            out("===== queue done, 2 task(s) processed =====\n");
            return 0;
        }
        if(arg_value("--scenario")=="v2-pm1-batch"){
            const auto dir=std::filesystem::u8path(arg_value("--marker"));
            const auto wait=[&](const char* name){
                const auto marker=dir/name;
                const auto deadline=GetTickCount64()+10000;
                while(!std::filesystem::exists(marker)&&GetTickCount64()<deadline)Sleep(10);
                return std::filesystem::exists(marker);
            };
            out("START: Pminus1=1,2,1242271,-1,32768,10000000000\n");
            out("pm1_stage1_batch: length=65536 batch=2 available=2 target=95%% B2=10000000000\n");
            out("iteration_lane: start lane=1 batch=2 p=1242271 kind=pm1\n");
            out("iteration_lane: start lane=2 batch=2 p=1242299 kind=pm1\n");
            out("pm1_stage1_pool: active=2 batch=2 B2=10000000000 task=Pminus1=1,2,1242271,-1,32768,10000000000\n");
            out("pm1_stage1_progress: iter=0/47250 iter_per_s=0 ETA=-- batch=2 p=1242271 lane=1\n");
            if(!wait("show-ntt"))return 5;
            out("pm1_stage1_ntt: length=65536 bpw=19 shape=1:4x4x4096:0 graph=4 cached_powers=0\n");
            out("pm1_stage1_progress: iter=6912/47250 iter_per_s=100 ETA=403.38 batch=2 p=1242271 lane=1\n");
            out("pm1_stage1_progress: iter=10000/30000 iter_per_s=200 ETA=100 batch=2 p=1242299 lane=2\n");
            if(!wait("retire-lanes"))return 5;
            out("iteration_lane: end lane=1 batch=2 p=1242271\n");
            out("pm1_stage1_pool: active=1 batch=2 B2=10000000000 task=Pminus1=1,2,1242299,-1,32768,10000000000\n");
            out("iteration_lane: start lane=1 batch=2 p=1242331 kind=pm1\n");
            out("pm1_stage1_progress: iter=0/60000 iter_per_s=0 ETA=-- batch=2 p=1242331 lane=1\n");
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle").c_str(),nullptr,10)));
            return stop&&WaitForSingleObject(stop,10000)==WAIT_OBJECT_0?1:5;
        }
        const bool equivalent_work=arg_value("--scenario")=="v3-cpu-work";
        if(equivalent_work||arg_value("--scenario")=="v2-cpu-details"){
            out("CPU Stage1: P/E threads=[4,2] SMT extra=[1,0]\n");
            out("START: ECM2=1,2,18049,-1,44000000,0,128\n");
            // Older CPU execution records rely on START for B1.
            out("Stage1 execution: curve=ed param=e backend=cpu cpu_impl=simd_ibdwt chain=naf "
                "modulus_bits=18049 threads=6 curves=128 ibdwt_isa=AVX-512 ibdwt_lanes=8 naf=12\n");
            if (equivalent_work) {
                out("stage1: [====> ] 25.0%%  27.0/128 (~2.00 s/curve) elapsed 64.0s ETA 192.0s "
                    "equivalent=32.00000000 batch_curves=32,33,34,35 batch_pct=75 batch_eta=5 "
                    "batch_curves=28,29,30,31 batch_pct=50 batch_eta=9.2\n");
            } else {
                out("stage1: [====> ] 25.0%%  32.0/128 (~2.00 s/curve) elapsed 64.0s ETA 192.0s "
                    "batch_curves=5,6,7,8 batch_pct=75 batch_eta=5 batch_curves=1,2,3,4 batch_pct=50 batch_eta=9.2\n");
            }
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle").c_str(),nullptr,10)));
            return stop&&WaitForSingleObject(stop,15000)==WAIT_OBJECT_0?1:5;
        }
        if(arg_value("--scenario")=="v2-ntt-progress"){
            out("ECM-ELF 0.64.5 (Stage1 fixture)\n");
            out("START: ECM2=1,2,15919,-1,44000000,4400000000,1000,\"1782929\"\n");
            out("stage1_handoff: bits=15899 worker=0\n");
            out("stage1_ntt_batch_selection: source=tune p=15919 remaining=872 batch=32 capacity=64 policy=balanced penalty=0.1 latency_factor=1.25\n");
            out("stage1_ntt_batch_resume: completed=128 total=1000\n");
            out("stage1_ntt_batch: offset=128 total=1000 curves=32 capacity=32 resumed=1\n");
            out("Stage1 execution: curve=ed param=e backend=ntt ntt_bits=15919 ntt_type=weighted ntt_length=1024 ntt_bpw=16 naf=12 "
                "ntt_memory_per_curve_bytes=41867520 ntt_memory_config_mib=6144 ntt_memory_device_bytes=8388608000 "
                "ntt_naf_memory_mb=4096 max_curves_in_memory=98\n");
            out("stage1_ntt_plan: device=1 p=15919 curves=32 resume=250 bits=1000\n");
            out("stage1_ntt_progress: columns=500/1000 (50.0%%) elapsed=8.000 iter_per_s=12.500 eta=40.000\n");
            out("stage1_handoff: bits=15890 worker=2\n");
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle").c_str(),nullptr,10)));
            if(!stop||WaitForSingleObject(stop,60000)!=WAIT_OBJECT_0)return 5;
            out("stage1_handoff: bits=15890 worker=2\n");
            out("Checkpoint saved: NTT presentation stop\n");return 1;
        }
        if(arg_value("--scenario")=="v2-presentation"){
            out("ECM-ELF 0.49.1 (Stage1 fixture)\n");
            out("START: ECMSTAGE1=1,2,%d,-1,100,1,\"1234567\"\n",worker==1?127:5237);
            Sleep(500);
            for(double speed:{1.75,2.25,1.85,2.10,1.95,2.0}){out("stage1: [====> ] 25.0%%  25/100 (~%.2f s/curve) elapsed 50.0s ETA 150.0s\n",speed);Sleep(300);}
            for(int i=0;i<80;++i){out("Checkpoint saved: worker=%d event=%d\n",worker,i);out("RAW ONLY worker=%d sample=%d\n",worker,i);}
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage1-stop-handle").c_str(),nullptr,10)));
            if(!stop||WaitForSingleObject(stop,60000)!=WAIT_OBJECT_0)return 5;
            out("Checkpoint saved: presentation stop worker=%d\n",worker);return 1;
        }
        if(arg_value("--scenario")=="v2-stage2-raw-times"){
            out("stage2_plan: save=fixture.save requested=4 available=4 completed=0 B2=1000 D=210\n");
            int curve=0;
            for(double seconds:{10.,30.,5.}){
                ++curve;out("curve_start: %d/4 record=%d sigma=17 B1=20 checksum=verified curve_model=ed\n",curve,curve);
                if(curve<3)out("stage2_full_wall: init=1 main=%.1f total=%.1f\n",seconds-1,seconds);
                out("curve_done: %d/4 record=%d wall=%.1f\n",curve,curve,curve<3?seconds+100:seconds);
                Sleep(250);
            }
            out("===== queue done, 1 task(s) processed =====\n");return 0;
        }
        if(arg_value("--scenario")=="v2-stage2-phases"){
            out("START: ECMSTAGE2=1,2,137,-1,\"ed_m137.save\",0,0,10\n");
            out("stage2_plan: save=ed_m137.save requested=10 available=10 completed=0 B2=1300000000000 D=1381380\n");
            const char* phases[]{"Read and validate Stage1 point","Plan Stage2 bounds and memory","Generate and normalize baby points","Build baby-point F tree","Prepare polynomial inverse","Giant points, G trees and fold","Normalize fold and descend F tree","Accumulate leaf products and GCD","Validate arithmetic and finalize factors","Optional factor decomposition","Publish result"};
            out("curve_start: 1/10 record=1 sigma=17 B1=260000000 checksum=verified curve_model=ed\n");
            out("real_shape: B1=260000000 B2=1300130000000 S_bits=4283 D=1381380 P=126720\n");
            for(int i=0;i<11;++i)out("stage2_phase: %s previous=%.2f elapsed=%.2f\n",phases[i],i?double(i):0.,double(i*(i+1))/2);
            out("curve_done: 1/10 record=1 wall=66\n");
            Sleep(300);
            out("curve_start: 2/10 record=2 sigma=18 B1=260000000 checksum=verified curve_model=ed\n");
            out("real_shape: B1=260000000 B2=1300130000000 S_bits=4283 D=1381380 P=126720\n");
            out("stage2_memory: scope=ram used_bytes=7864320000 budget_bytes=8589934592\n");
            for(int i=0;i<=5;++i)out("stage2_phase: %s previous=%.2f elapsed=%.2f\n",phases[i],i?double(i):0.,double(i*(i+1))/2);
            out("batched_progress: batch=2/8 t=4 left=12\n");
            HANDLE stop=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(arg_value("--stage2-stop-handle").c_str(),nullptr,10)));
            if(!stop||WaitForSingleObject(stop,60000)!=WAIT_OBJECT_0)return 5;
            out("stage2_stopped: fixture\n");return 0;
        }
        if(arg_value("--scenario")=="v2-stage2-paired"){
            out("stage2_plan: save=fixture.save requested=5 available=5 completed=1 B2=1000 D=210\n");
            out("stage2_queue: workers=2 completed=1\n");
            out("curve_prepare: 2/5 record=9 sigma=17 B1=20 curve_model=ed\n");
            out("[curve 2] real_shape: B1=20 B2=1000 S_bits=318 D=210 P=24 backend=gwpoly\n");
            out("curve_start: 2/5 record=9 sigma=17 B1=20 curve_model=ed\n");
            out("[curve 2] stage2_execution_estimate: stage1_s_per_curve=27.4614 stage2_s_per_curve=19.0318 adjustment_ratio=1 runtime_ratio=0.693039\n");
            out("curve_start: 3/5 record=12 sigma=18 B1=20 curve_model=ed\n");
            out("[curve 3] real_shape: B1=20 B2=1100 S_bits=318 D=330 P=40 backend=eds-gw\n");
            out("[curve 2] stage2_phase: Giant points previous=2 elapsed=3\n");
            out("[curve 3] stage2_phase: Generate and normalize baby points previous=1 elapsed=2\n");
            out("[curve 2] batched_progress: batch=2/8 t=4 left=12\n");
            out("curve_prepare: 4/5 record=18 sigma=19 B1=20 curve_model=ed\n");
            out("[curve 4] stage2_phase: Plan Stage2 bounds and memory previous=1 elapsed=1\n");
            Sleep(1500);
            out("stage2_queue_gpu_free: record=12 wall=5 curve=3\n");
            out("curve_start: 4/5 record=18 sigma=19 B1=20 curve_model=ed\n");
            out("[curve 3] stage2_full_wall: init=1 main=8 total=9\n");
            out("curve_done: 3/5 record=12 completed=2 eta=17 wall=10 s active=8\n");
            out("[curve 2] stage2_full_wall: init=1 main=19 total=20\n");
            out("curve_done: 2/5 record=9 completed=3 eta=7 wall=21 s active=12 queue_s_per_curve=10.5\n");
            out("curve_done: 4/5 record=18 completed=4 eta=6 wall=6 s active=5 queue_s_per_curve=7.5\n");
            out("stage2_queue: workers=1 completed=4\n");
            out("curve_start: 5/5 record=20 sigma=21 B1=20 curve_model=ed\n");
            Sleep(600);
            out("curve_done: 5/5 record=20 completed=5 eta=0 wall=4 s active=3\n");
            out("task_done: requested=5 available=5 completed=5\n");
            out("stage2_complete: curves_this_run=4 invalid_tasks=0\n");
            return 0;
        }
        if(arg_value("--scenario")=="v2-presentation-stage2"){
            out("ECM-ELF 0.49.1 (Stage2 fixture)\n");
            out("START: ECMSTAGE2=1,2,137,-1,\"ed_m137.save\",0,0,10\n");
            out("stage2_plan: save=ed_m137.save requested=10 available=10 completed=2 B2=40000 D=210\n");
            out("curve_start: 3/10 record=3 sigma=17 B1=20 checksum=verified curve_model=ed\n");
            out("real_shape: B1=260000000 B2=1300000000000 S_bits=4283 D=1381380 P=126720\n");
            out("stage2_phase: Giant points previous=0 elapsed=4\n");
            out("batched_progress: batch=2/8 t=4 left=12\n");Sleep(300);return 0;
        }
        return fixture_main(argc, argv);
    } catch (const std::exception& error) { std::fprintf(stderr, "FATAL: %s\n", error.what()); return 23; }
}
