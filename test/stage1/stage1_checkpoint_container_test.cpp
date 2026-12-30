#include "io/stage1_checkpoint.h"
#include "io/stage1_checkpoint_identity.h"
#include "cuda/stage1/montgomery/checkpoint.h"
#include "../../src/cuda/stage1/edwards/checkpoint.h"
#include "../../src/cuda/stage1/edwards/batch.h"
#include "ecm/io/save.h"
#include "io/stage1_binary.h"
#include "io/files.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>
#include <atomic>
#include <iterator>
#include <sstream>

namespace fs=std::filesystem;
static void check(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
static std::string read(const fs::path &p){std::ifstream f(p,std::ios::binary);return {std::istreambuf_iterator<char>(f),{}};}
static void write(const fs::path &p,const std::string &s){std::ofstream f(p,std::ios::binary);f.write(s.data(),s.size());check(bool(f),"fixture write");}
static std::string v1(const std::string &id,const std::vector<uint64_t> &sigmas,const std::vector<std::string> &records) {
    std::ostringstream out;out<<"ECM_STAGE1_BATCH_V1\n"<<id<<'\n'<<records.size()<<'\n';
    for(size_t i=0;i<records.size();++i)out<<sigmas[i]<<' '<<records[i].size()<<'\n'<<records[i]<<'\n';
    const auto body=out.str();return body+"CHECKSUM "+std::to_string(ecm_stage1_checksum(ECM_STAGE1_CHECKSUM_SEED,body.data(),body.size()))+'\n';
}
static void identity_aliases(ecm_stage1_checkpoint::Context& checkpoint,const fs::path& dir) {
    fs::create_directories(dir);const auto path=(dir/"aliases.ckpt").string();
    const std::string legacy="target|ntt-task-v1|65",current="target|ntt-task-v2";
    const auto approve=[&](std::string_view identity){return identity==legacy;};
    write(path,v1(legacy,{0},{"native"}));
    auto aliases=ecm_stage1_checkpoint::find_identity_aliases(path,1,0,approve);
    check(aliases==std::vector<std::string>{legacy},"legacy identity alias not discovered");
    check(!ecm_stage1_checkpoint::matches(path,current,1,0),"identity alias matched without opt-in");
    check(ecm_stage1_checkpoint::matches(path,current,1,0,aliases),"approved legacy identity did not match");
    check(ecm_stage1_checkpoint::find_identity_aliases(path,2,0,approve).empty(),"alias relaxed record count");
    check(ecm_stage1_checkpoint::find_identity_aliases(path,1,0,[](auto){return false;}).empty(),"unapproved identity accepted");
    checkpoint.set_path(path);checkpoint.begin(current,1,false,0,true,aliases);
    checkpoint.validate_pending([](const auto& records,auto&){return records==std::vector<std::string>{"native"};});
    check(checkpoint.write_blob(ecm_stage1_curve_record(0),"verified"),"alias rewrite failed");checkpoint.close(false);
    check(ecm_stage1_checkpoint::matches(path,current,1,0),"rewritten alias is not canonical");
    // Discovery verifies binary and text checksums; Context still enforces ownership and payload validity.
    check(ecm_stage1_checkpoint::find_identity_aliases(path,1,0,[&](auto id){return id==current;})==
          std::vector<std::string>{current},"binary alias not discovered");
    auto corrupt=read(path);corrupt.back()^=1;write(path,corrupt);
    check(ecm_stage1_checkpoint::find_identity_aliases(path,1,0,[&](auto){return true;}).empty(),"corrupt identity alias accepted");
    std::cout<<"checkpoint_identity_aliases=PASS\n";
}
static void journal_cases(const fs::path& dir) {
    using namespace ecm_stage1_checkpoint;
    fs::create_directories(dir);
    Context c;
    const auto path = (dir/"journal.ckpt").string();
    const auto start = [&]() {
        c.set_path(path);
        c.set_backup_limit(0);
        c.begin("target|ed|1000", 16, true, 26);
    };
    start();
    for (uint32_t i=0;i<16;++i) check(c.sigma(i,26+i)==26+i,"journal sigma");
    check(c.write_curve(5, "partial"), "journal first");
    const auto first = read(path);
    check(c.write_curve(12, "done"), "journal second");
    const auto full = read(path);
    check(full.substr(0,first.size())==first && full.size()-first.size()==68,"not incremental");
    c.close(false);
    for (size_t n=first.size()+1;n<full.size();++n) {
        write(path,full.substr(0,n));
        start();
        std::string s;
        check(c.read_blob(ecm_stage1_curve_record(5),s) && s=="partial","torn append lost base");
        check(!c.read_blob(ecm_stage1_curve_record(12),s),"uncommitted append visible");
        c.close(false);
    }
    start();
    check(c.write_curve(12,"repaired"),"write after torn tail");
    c.close(false);
    start();
    std::string s;
    check(c.read_blob(ecm_stage1_curve_record(12),s) && s=="repaired","append behind torn tail");
    c.close(false);
    for (auto at : {size_t(28),first.size()+4,first.size()+28,full.size()-16,full.size()-1}) {
        auto corrupt = full;
        corrupt[at]^=1;
        write(path,corrupt);
        bool rejected=false;
        try {start();} catch(const Error& e) {rejected=e.state==RestoreState::Corrupt;}
        c.close(false);
        check(rejected,"committed corruption accepted");
    }
    write(path,full);
    start();
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    for (uint32_t i=0;i<16;++i)
        workers.emplace_back([&,i]{
            for (unsigned j=1;j<=4;++j)
                if (!c.write_curve(i,std::to_string(100*i+j))) ok=false;
        });
    for (auto& t:workers) t.join();
    check(ok,"group write");
    c.close(false);
    start();
    for (uint32_t i=0;i<16;++i)
        check(c.read_blob(ecm_stage1_curve_record(i),s) && s==std::to_string(100*i+4),"group lost update");
    c.close(true);
    std::cout<<"journal_checks=PASS\n";
}
static void container(ecm_stage1_checkpoint::Context& checkpoint, const fs::path &dir) {
    check(ecm_stage1_binary::crc32c("123456789")==0xe3069283u,"CRC32C reference vector");
    fs::create_directories(dir);const auto p=(dir/".m0_s1_m347_1000.ckpt").string();
    checkpoint.set_backup_limit(2);checkpoint.set_path(p);
    checkpoint.begin("target|mont0|1000",2,true,26);
    check(checkpoint.sigma(0,26)==26 && checkpoint.sigma(1,27)==27,"sigma initialization");
    const std::string a("a\0\nCHECKSUM ",12),b("b\0second",8);
    check(checkpoint.write_blob(ecm_stage1_curve_record(0),a),"first record");
    check(checkpoint.write_blob(ecm_stage1_curve_record(1),b),"second record");
    check(ecm_stage1_binary::is_batch(read(p)),"writer retained obsolete text container");
    const auto backup = ecm_stage1_backup_path(p, 1);
    const auto older = ecm_stage1_backup_path(p, 2);
    const auto backup_temp = ecm_stage1_checkpoint_temp_path(backup);
    const auto primary_before = read(p);
    const auto backup_before = read(backup);
    const auto older_before = read(older);
    fs::create_directory(backup_temp);
    check(!checkpoint.write_blob(ecm_stage1_curve_record(1), "blocked backup"),
          "checkpoint ignored backup staging failure");
    check(read(p) == primary_before && read(backup) == backup_before && read(older) == older_before,
          "failed backup staging replaced an existing checkpoint generation");
    fs::remove(backup_temp);
    checkpoint.close(false);
    auto damaged=read(p);damaged[damaged.size()-6]^=1;write(p,damaged);
    checkpoint.set_path(p);checkpoint.begin("target|mont0|1000",2,true,26);
    std::string restored;check(checkpoint.read_blob(ecm_stage1_curve_record(0),restored) && restored==a,"CRC fallback");
    check(checkpoint.write_blob(ecm_stage1_curve_record(1),b),"post-recovery write");checkpoint.close(false);
    const auto intact=read(p);
    for(unsigned kind=0;kind<4;++kind) {
        auto malformed=intact;
        if(kind==0)malformed.resize(malformed.size()-3);
        else {
            ecm_stage1_binary::Reader layout(std::string_view(malformed).substr(16));const auto identity_size=layout.u64();
            const auto row = size_t(40 + identity_size + 28);
            const auto at = kind == 1 ? size_t(16) : kind == 2 ? row + 12 : row + 20 + a.size();
            if (kind < 3) for (unsigned i = 0; i < 8; ++i) malformed[at+i] = char(255);
            else malformed[at] ^= 1; // per-record CRC, no whole-file checksum
        }
        const auto bad=(dir/("malformed_"+std::to_string(kind)+".ckpt")).string();write(bad,malformed);
        bool rejected=false;checkpoint.set_path(bad);
        try{checkpoint.begin("target|mont0|1000",2,true,26);}catch(const std::runtime_error &){rejected=true;}
        checkpoint.close(false);check(rejected && read(bad)==malformed,"malformed checkpoint accepted or changed");
    }
    for(const auto &trial:{std::string("different|mont0|1000"),std::string("target|mont0|1000")}) {
        bool rejected=false;checkpoint.set_path(p);
        try{checkpoint.begin(trial,2,true,trial[0]=='d'?26:30);}catch(const std::runtime_error &){rejected=true;}
        checkpoint.close(false);check(rejected && read(p)==intact,"identity/sigma rejection");
    }
    // Retain the original V1 bytes as an explicit compatibility fixture.
    const auto old=v1("target|mont0|1000",{26,27},{a,b});write(dir/"legacy_v1.bin",old);write(p,old);
    checkpoint.set_path(p);checkpoint.begin("target|mont0|1000",2,true,26);
    check(checkpoint.read_blob(ecm_stage1_curve_record(1),restored) && restored==b,"V1 read");
    check(checkpoint.write_blob(ecm_stage1_curve_record(1),b),"V1 migration");
    check(ecm_stage1_binary::is_batch(read(p)),"V1 rewrite");checkpoint.close(true);
    check(!fs::exists(p),"completion cleanup");
}
static void edwards(ecm_stage1_checkpoint::Context& checkpoint, const fs::path &dir,const fs::path &audit,bool naf=true) {
    using namespace ecm_cuda_stage1::edwards;fs::create_directories(dir);
    const auto p=(dir/".e_s1_test.ckpt").string();
    ecm_edwards::Integer n,scalar;
    std::string identity,payload;uint32_t count=4;uint64_t b1=1000;
    if(!audit.empty()) {
        std::istringstream source(read(audit));std::string line;std::getline(source,line);check(line=="ECM_STAGE1_BATCH_V1","audit V1");
        std::getline(source,identity);source>>count;uint64_t sigma,size;source>>sigma>>size;check(source.get()=='\n',"audit boundary");
        payload.resize(size);source.read(payload.data(),size);check(bool(source),"audit payload");
        std::istringstream data(payload);std::string tag,nh,sh;unsigned window,doubling;
        data>>tag>>window>>doubling>>nh>>sh>>b1;check(tag=="ECM_GPU_EDWARDS_NAF_V2" && bool(data),"audit codec");
        check(!mpz_set_str(n.v,nh.c_str(),16) && !mpz_set_str(scalar.v,sh.c_str(),16),"audit GMP values");
    } else {
        mpz_set_ui(n.v,1);mpz_mul_2exp(n.v,n.v,127);mpz_sub_ui(n.v,n.v,1);
        mpz_set_ui(scalar.v,12345);mpz_setbit(scalar.v,200);identity="small|ed";
        Batch initial(count);for(unsigned i=0;i<count;++i)initial.sigmas[i]=26+i;
        std::string error;check(initialize(initial,n.v,error),"Edwards setup");
        std::ostringstream old;
        if(naf)old<<"ECM_GPU_EDWARDS_NAF_V2\n6 4\n";
        else old<<"ECM_GPU_EDWARDS_BINARY_V1\n";
        old<<ecm_edwards::hex(n.v)<<'\n'<<ecm_edwards::hex(scalar.v)<<"\n1000 "<<count<<" 0\n";
        for(unsigned i=0;i<count;++i){old<<initial.sigmas[i]<<' '<<initial.hit[i]<<' '<<ecm_edwards::hex(initial.factors[i]);for(unsigned j=0;j<9;++j)old<<' '<<ecm_edwards::hex(initial.state[size_t(i)*9+j]);old<<'\n';}
        payload=old.str();payload+="CHECKSUM "+std::to_string(ecm_io::fingerprint(payload))+'\n';
    }
    std::vector<uint64_t> sigmas(count,0);std::vector<std::string> records(count);records[0]=payload;
    write(p,v1(identity,sigmas,records));checkpoint.set_path(p);checkpoint.begin(identity,count,false,0);
    Batch before(count);check(restore_checkpoint(checkpoint, ecm_stage1_curve_record(0),before,n.v,scalar.v,b1,false).restored(),"legacy Edwards restore");
    const auto bytes=checkpoint_body(before,n.v,scalar.v,b1);
    check(bytes.size()<payload.size() || audit.empty(),"Edwards compactness");
    check(checkpoint.write_blob(ecm_stage1_curve_record(0),bytes),"Edwards binary write");checkpoint.close(false);
    checkpoint.set_path(p);checkpoint.begin(identity,count,false,0);
    Batch after(count);check(restore_checkpoint(checkpoint, ecm_stage1_curve_record(0),after,n.v,scalar.v,b1,false).restored(),"binary Edwards restore");
    check(before.done==after.done && before.sigmas==after.sigmas && before.hit==after.hit,"Edwards metadata changed");
    for(size_t i=0;i<count*9;++i)check(mpz_cmp(before.state[i],after.state[i])==0,"Edwards coordinates changed");
    for(size_t i=0;i<count;++i)check(mpz_cmp(before.factors[i],after.factors[i])==0,"Edwards factor changed");
    mpz_add_ui(scalar.v,scalar.v,2);Batch wrong(count);
    check(!restore_checkpoint(checkpoint, ecm_stage1_curve_record(0),wrong,n.v,scalar.v,b1,false).restored(),"scalar fingerprint did not reject");
    std::cout<<"edwards_payload old_bytes="<<payload.size()<<" new_bytes="<<bytes.size()<<" curves="<<count<<" all_coordinates_equal=1\n";
    checkpoint.close(false);
}
static void deferred_restore(ecm_stage1_checkpoint::Context& checkpoint, const fs::path &dir) {
    using namespace ecm_cuda_stage1::edwards;using namespace ecm_stage1_checkpoint;
    fs::create_directories(dir);const auto p=(dir/"pending.ckpt").string();
    ecm_edwards::Integer n,scalar;mpz_ui_pow_ui(n.v,2,127);mpz_sub_ui(n.v,n.v,1);mpz_set_ui(scalar.v,12345);
    checkpoint.set_path(p);checkpoint.begin("r5|ed",2,true,26);
    Batch initial(2);for(uint32_t i=0;i<2;++i)initial.sigmas[i]=checkpoint.sigma(i,26+i);
    std::string error;check(initialize(initial,n.v,error),"R5 curve setup");
    check(save_checkpoint(checkpoint, ecm_stage1_curve_record(0),initial,n.v,scalar.v,1000),"R5 valid save");
    const auto valid=checkpoint_body(initial,n.v,scalar.v,1000);
    for(unsigned j=5;j<9;++j)mpz_set_ui(initial.state[j],0);
    check(save_checkpoint(checkpoint, ecm_stage1_curve_record(0),initial,n.v,scalar.v,1000),"R5 bad math fixture");
    checkpoint.close(false);const auto damaged=read(p);
    checkpoint.set_path(p);checkpoint.begin("r5|ed",2,false,0,true);
    uint64_t sigma=999;check(!checkpoint.saved_sigma(0,sigma) && sigma==999,"pending seeds exposed");
    bool rejected=false;try{checkpoint.read_blob(ecm_stage1_curve_record(0),error);}catch(const Error &){rejected=true;}
    check(rejected,"pending payload exposed");unsigned attempts=0;
    checkpoint.validate_pending([&](const std::vector<std::string> &records,std::vector<uint64_t> &sigmas) {
        ++attempts;Batch candidate(2);
        if(!decode_checkpoint(records[0],candidate,n.v,scalar.v,1000,false).restored())return false;
        sigmas=candidate.sigmas;return true;
    });
    check(attempts==2 && !checkpoint.pending(),"valid mathematical backup not selected");
    check(checkpoint.saved_sigma(0,sigma) && sigma==26,"accepted sigma lost");
    std::string restored;check(checkpoint.read_blob(ecm_stage1_curve_record(0),restored) && restored==valid,"backup payload changed");
    check(read(p)==damaged,"selection overwrote damaged evidence");
    const auto blocker=ecm_stage1_checkpoint_temp_path(p);fs::create_directory(blocker);
    check(!checkpoint.write_blob(ecm_stage1_curve_record(0),"replacement"),"blocked write succeeded");
    check(checkpoint.read_blob(ecm_stage1_curve_record(0),restored) && restored==valid,"failed write changed accepted state");
    check(read(p)==damaged,"failed write changed physical state");fs::remove(blocker);
    check(checkpoint.write_blob(ecm_stage1_curve_record(0),valid),"retry after blocked write");checkpoint.close(false);
    // An archive containing only bad mathematical state must fail, without RNG or overwrite.
    const auto bad=(dir/"bad_only.ckpt").string();write(bad,damaged);
    checkpoint.set_path(bad);checkpoint.begin("r5|ed",2,false,0,true);
    rejected=false;try{checkpoint.validate_pending([](const auto &,auto &){return false;});}
    catch(const Error &e){rejected=e.state==RestoreState::Corrupt;}
    check(rejected && read(bad)==damaged,"invalid checkpoint silently restarted");checkpoint.close(false);
    const auto seed_only=(dir/"seed_only.ckpt").string();checkpoint.set_path(seed_only);
    checkpoint.begin("r5|ed",2,false,0);const auto import_blocker=ecm_stage1_checkpoint_temp_path(seed_only);
    fs::create_directory(import_blocker);rejected=false;
    try{checkpoint.import_payload(valid,std::vector<uint64_t>{26,27});}
    catch(const Error &e){rejected=e.state==RestoreState::IoFailure;}
    check(rejected && !checkpoint.saved_sigma(0,sigma),"failed import committed seeds");
    check(!checkpoint.read_blob(ecm_stage1_curve_record(0),restored),"failed import committed payload");
    fs::remove(import_blocker);check(checkpoint.import_payload(valid,std::vector<uint64_t>{26,27}),"import retry");
    checkpoint.close(false);
    std::cout<<"deferred_restore=PASS math_backup=1 seed_visibility=1 write_rollback=1 import_rollback=1 invalid_only=1 gpu_runs=0\n";
}
static void construction_publication(ecm_stage1_checkpoint::Context& checkpoint, const fs::path& dir) {
    using namespace ecm_cuda_stage1::edwards;
    ecm_edwards::Integer n, scalar, d, x, y, a24, factor;
    mpz_set_ui(n.v, 137 * 1009);
    mpz_set_ui(scalar.v, 12345);
    check(ecm_edwards::construct(d.v, x.v, y.v, a24.v, factor.v, 677, n.v) == ecm_edwards::Setup::Factor &&
          mpz_cmp_ui(factor.v, 137) == 0, "missing construction factor fixture");
    for (uint64_t sigma : {679, 680}) {
        check(ecm_edwards::construct(d.v, x.v, y.v, a24.v, factor.v, sigma, n.v) == ecm_edwards::Setup::Degenerate &&
              mpz_cmp(factor.v, n.v) == 0, "missing mathematical degeneracy fixture");
    }
    Batch batch(5);
    const std::vector<uint64_t> sigmas{677, 679, 680, 681, 677};
    std::string error;
    for (unsigned workers : {1, 3}) {
        Batch attempt(5);
        attempt.sigmas = sigmas;
        std::vector<uint32_t> published;
        check(initialize(attempt, n.v, error, [&](uint32_t lane, mpz_srcptr value) {
            check(mpz_cmp_ui(value, 137) == 0, "bad construction factor");
            published.push_back(lane);
            return true;
        }, workers), "construction degenerate lane stopped the batch");
        check(published == std::vector<uint32_t>{0, 4}, "construction factor callbacks missing or unordered");
        check(ecm_edwards::construct(d.v, x.v, y.v, a24.v, factor.v, 681, n.v) == ecm_edwards::Setup::Ready &&
              !mpz_cmp(attempt.state[27], d.v) && !mpz_cmp(attempt.state[28], x.v) &&
              !mpz_cmp(attempt.state[29], y.v), "valid curve after degeneracy changed");
    }
    batch.sigmas = sigmas;
    check(initialize(batch, n.v, error), "mixed batch setup");
    batch.done = 1;
    fs::create_directories(dir);
    checkpoint.set_path((dir / "mixed.ckpt").string());
    checkpoint.begin("ed|mixed", batch.count, false, 0);
    const auto path = ecm_stage1_curve_record(0);
    check(save_checkpoint(checkpoint, path, batch, n.v, scalar.v, 2), "mixed checkpoint write");
    checkpoint.close(false);
    checkpoint.set_path((dir / "mixed.ckpt").string());
    checkpoint.begin("ed|mixed", batch.count, false, 0);
    Batch restored(batch.count);
    check(restore_checkpoint(checkpoint, path, restored, n.v, scalar.v, 2, false).restored(),
          "mixed checkpoint restore");
    check(restored.done == batch.done && restored.sigmas == sigmas && restored.hit == batch.hit,
          "mixed checkpoint metadata changed");
    for (size_t i = 0; i < size_t(batch.count) * 9; ++i)
        check(!mpz_cmp(batch.state[i], restored.state[i]), "mixed checkpoint point changed");
    // This point satisfies the placeholder equation but is not neutral.
    mpz_set_ui(restored.state[14], 1);
    mpz_set_ui(restored.state[15], 0);
    check(!decode_checkpoint(checkpoint_body(restored, n.v, scalar.v, 2), batch, n.v, scalar.v,
                             2, false).restored(), "accepted non-neutral skipped lane");
    checkpoint.close(false);
    Batch blocked(1);
    blocked.sigmas[0] = 677;
    check(!initialize(blocked, n.v, error, [](uint32_t, mpz_srcptr) { return false; }),
          "Edwards publication failure ignored");
    Batch invalid(1);
    check(!initialize(invalid, n.v, error), "invalid sigma accepted as mathematical degeneracy");
    std::cout << "edwards_construction_publication=PASS N=138233 factor=677 degenerate=679,680\n";
}
static void legacy(ecm_stage1_checkpoint::Context& checkpoint, const fs::path &dir,const fs::path &source,const std::string &nh) {
    fs::create_directories(dir);const auto bytes=read(source);check(bytes.size()>80,"legacy source length");
    ecm_stage1_binary::Reader h(bytes);check(h.u32()==0x45555047 && h.u32()==5,"legacy V5");
    h.u64();const auto bits=h.u64();h.u32();const auto curves=h.u32();const auto sigma=h.u64();h.u32();h.u32();const auto param=h.u32();
    ecm_edwards::Integer n,s;check(!mpz_set_str(n.v,nh.c_str(),16),"legacy N");mpz_setbit(s.v,bits-1);
    const auto copy=dir/source.filename();write(copy,bytes);
    const auto p=(dir/".m0_s1_legacy.ckpt").string();checkpoint.set_path(p);checkpoint.begin(nh+"|mont",curves,false,0);
    check(!ecm_stage1_import_legacy_gpu(checkpoint, n.v,s.v,curves,param,true,sigma+1),"legacy sigma mismatch accepted");
    check(!ecm_stage1_import_legacy_gpu(checkpoint, n.v,s.v,curves,param==0?3:0,false,0),"legacy parametrization mismatch accepted");
    auto corrupt=bytes;corrupt[72]^=1;corrupt.resize(corrupt.size()-8);
    ecm_stage1_binary::u64(corrupt,ecm_stage1_checksum(ECM_STAGE1_CHECKSUM_SEED,corrupt.data(),corrupt.size()));
    write(copy,corrupt);
    check(!ecm_stage1_import_legacy_gpu(checkpoint, n.v,s.v,curves,param,false,0),"full lane modulus mismatch accepted");
    write(copy,bytes);
    check(ecm_stage1_import_legacy_gpu(checkpoint, n.v,s.v,curves,param,false,0),"legacy V5 import");
    std::string restored;check(checkpoint.read_blob(ecm_stage1_curve_record(0),restored) && restored==bytes,"legacy bytes changed");
    check(checkpoint.sigma(0,1)==sigma,"legacy sigma changed");
    check(read(copy)==bytes,"legacy source overwritten");checkpoint.close(false);
    std::cout<<"legacy_payload bytes="<<bytes.size()<<" curves="<<curves<<" original_equal=1\n";
}
int main(int argc,char **argv) {
    ecm_stage1_checkpoint::Context checkpoint;

    try {
        check(argc>=2,"output required");const fs::path out=argv[1];
        check(!fs::exists(out),"use a fresh test directory");fs::create_directories(out);
        journal_cases(out/"journal");
        identity_aliases(checkpoint,out/"aliases");container(checkpoint, out/"container");edwards(checkpoint, out/"ed_small",{});edwards(checkpoint, out/"ed_binary",{},false);deferred_restore(checkpoint, out/"deferred");construction_publication(checkpoint, out/"construction");
        if(argc==5){edwards(checkpoint, out/"ed_audit",argv[2]);legacy(checkpoint, out/"mont_audit",argv[3],argv[4]);}
        std::cout<<"checkpoint_container_checks=PASS\n";return 0;
    }catch(const std::exception &e){checkpoint.close(false);std::cerr<<e.what()<<'\n';return 1;}
}
