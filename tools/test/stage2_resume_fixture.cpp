#include "ecm/platform/fingerprint.h"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include "ecm/io/stage2_checkpoint.h"
#include "io/stage2_handoff.h"
#include "../../src/platform/compute_log.h"
#include <iostream>

int main(int argc,char **argv) {
    try {
        if(argc!=2)throw std::runtime_error("provide fresh output directory");
        const std::filesystem::path dir=argv[1];std::filesystem::create_directories(dir);
        unsigned checks=0;
        auto check=[&](bool ok){++checks;if(!ok)throw std::runtime_error("resume fixture assertion failed: "+std::to_string(checks));};
        {
            using namespace ecm_handoff;
            const auto file=checkpoint_path(dir/"points.save");
            ecm_io::write_atomic(file,"ECMSTAGE2SHARED1 1 1 0\nsource 0 \"abc\" 2 0 2 2 0 2 18446744073709551615\n"
                                      "\"abc\" 1\n2 44 10 90 \"legacy\"\n");
            auto first=Ledger::read(file);
            check(first.curves.at("abc").at(2).report=="legacy");
            first.initialize(file);
            const auto base=ecm_io::read_file(file);
            check(base.substr(0,8)=="ECMS2J02");
            auto observer=Ledger::read(file);
            first.curves["abc"].emplace(1,CurveResult{33,10,100,"first"});
            first.publications["F|one"]={"public.txt","f\n"};
            first.commit_curve(file,"abc",1,"F|one");
            const auto frame=ecm_io::read_file(file);
            check(frame.substr(0,base.size())==base && frame.find("legacy",base.size())==std::string::npos);
            observer.refresh(file);
            check(observer.curves.at("abc").size()==2 && observer.publications.at("F|one").report=="f\n");
            observer.producers.at("source").status=Status::Sealed;
            observer.commit_producer(file,"source");
            first.refresh(file);
            check(first.producers.at("source").status==Status::Sealed);
            auto& pub=first.publications.at("F|one");
            pub.append.pending=true; pub.append.anchor="abc"; pub.append.offset=3;
            first.commit_publication(file,"F|one");
            check(Ledger::read(file).publications.at("F|one").append.anchor=="abc");
            pub.append={};pub.published=true;pub.report.clear();
            first.commit_publication(file,"F|one");
            check(Ledger::read(file).publications.at("F|one").published);
            // Every prefix of an incomplete final frame must restore exactly the previous transaction.
            for(size_t n=base.size();n<frame.size();++n) {
                auto restored=Ledger::decode(frame.substr(0,n));
                check(restored.publications.empty() && restored.curves.at("abc").size()==1);
            }
            for(size_t i=0;i<frame.size();++i) {
                auto bad=frame;bad[i]^=1;
                bool rejected=false;
                try{(void)Ledger::decode(bad);}catch(const std::runtime_error&){rejected=true;}
                check(rejected);
            }
            ecm_io::write_atomic(file,frame.substr(0,frame.size()-1));
            auto repair=Ledger::read(file);
            repair.curves["def"].emplace(2,CurveResult{44,10,120,"other"});
            repair.commit_curve(file,"def",2,{});
            const auto recovered=Ledger::read(file);
            check(recovered.curves.at("abc").size()==1 && recovered.curves.at("def").at(2).b2==120 &&
                  recovered.publications.empty());
            // A stale writer cannot truncate a transaction it has not seen.
            auto stale=recovered;
            repair.curves["def"].emplace(3,CurveResult{55,10,120,"newer"});
            repair.commit_curve(file,"def",3,{});
            bool conflict=false;
            try{stale.commit_producer(file,"source");}catch(const std::runtime_error&){conflict=true;}
            check(conflict && Ledger::read(file).curves.at("def").at(3).report=="newer");
            auto replacement=Ledger::read(file);
            ecm_io::write_atomic(file,base);
            conflict=false;
            try{replacement.refresh(file);}catch(const std::runtime_error&){conflict=true;}
            check(conflict && ecm_io::read_file(file)==base);

            // A rejected, fully present transaction must never turn into a
            // truncatable tail when a caller catches the refresh error.
            auto invalidated=Ledger::read(file);
            auto corrupt=frame;
            corrupt.back()^=1;
            ecm_io::write_atomic(file,corrupt);
            const auto rejects=[](auto action) {
                try { action(); } catch(const std::runtime_error&) { return true; }
                return false;
            };
            check(rejects([&]{invalidated.refresh(file);}));
            check(rejects([&]{invalidated.commit_producer(file,"source");}));
            check(ecm_io::read_file(file)==corrupt);
            ecm_io::write_atomic(file,frame);
            invalidated.refresh(file);
            check(invalidated.pending.count("F|one")==1);
            // A new writer must not replace another writer's first snapshot.
            Ledger late;
            check(rejects([&]{late.initialize(file);}));
            check(ecm_io::read_file(file)==frame);
            check(rejects([]{Ledger::decode("ECMSTAGE2SHARED1 0 0 1\n\"nf\" 0 \"x\" \"batch\n\" 1 4 \"a\"\n");}));
            check(rejects([]{Ledger::decode("ECMSTAGE2SHARED1 0 1 0\n\"abc\" 1\n-1 44 10 90 \"legacy\"\n");}));

            // A generation change at the exact same length is not a no-op.
            auto outsider=Ledger::read(file);
            const auto swapped=journal::header()+frame.substr(journal::header_size);
            ecm_io::write_atomic(file,swapped);
            check(rejects([&]{outsider.refresh(file);}));
            check(rejects([&]{outsider.commit_producer(file,"source");}));
            check(ecm_io::read_file(file)==swapped);

            // Equal-length synthetic rows must have constant on-disk cost
            // after the one-time target declaration, independent of history.
            const auto many=checkpoint_path(dir/"growth.save");
            Ledger writer;
            writer.initialize(many);
            auto reader=Ledger::read(many);
            const std::string sample(256,'x');
            uint64_t previous=0,stride=0;
            for(uint64_t record=1;record<=1000;++record) {
                writer.curves["abc"].emplace(record,CurveResult{record,1,2,sample});
                writer.commit_curve(many,"abc",record,{});
                const auto bytes=std::filesystem::file_size(many);
                if(record==2)stride=bytes-previous;
                if(record>2)check(bytes-previous==stride);
                previous=bytes;
                if(record%100==0) {
                    reader.refresh(many);
                    check(reader.curves.at("abc").size()==record);
                }
            }
            check(Ledger::read(many).curves.at("abc").size()==1000);
            std::cout<<"journal_rows=1000 bytes="<<previous<<" stride="<<stride<<"\n";
        }
        check(ecm_stage2::sha256_text("abc")=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        stage2_queue::Task a{"AID-A","abcdef",std::string(64,'b'),336,144,44000000000ull,false};
        auto b=a;b.aid="AID-B";check(a.id()!=b.id());
        auto changed=a;changed.b2*=2;check(changed.id()==a.id());
        changed=a;changed.total=300;check(changed.id()==a.id());
        changed=a;++changed.skip;check(changed.id()!=a.id());
        changed=a;changed.save_sha256=std::string(64,'c');check(changed.id()!=a.id());
        a.b1=1000;
        const auto path=a.legacy_path(dir,11694);
        check(a.path(dir,11694).filename()==".ecm_ckpt_stage2_11694_1000.dat");
        std::ostringstream legacy_identity;
        legacy_identity<<std::quoted("row A")<<' '<<std::quoted("old queue path")<<' '<<std::string(64,'d')<<' '
            <<std::quoted("old save path")<<' '<<a.save_sha256<<' '<<std::quoted((dir/"old_results.jsonl").string())
            <<" 336 480 44000000000 0 0 0 1 6400 64 960 1 0 1";
        const auto legacy=dir/"worktodo.txt.progress";
        {std::ofstream out(legacy);out<<"1 3 144 "<<std::quoted(std::string(32,'a'))<<' '
            <<std::quoted(std::string(32,'e'))<<' '<<std::quoted(legacy_identity.str())<<'\n';}
        stage2_queue::State state;
        check(!stage2_queue::import_legacy(legacy,b,[&](const std::string &s){return b.aid=="AID-A" && s=="row A";},state));
        check(stage2_queue::import_legacy(legacy,a,[](const std::string &s){return s=="row A";},state));
        check(state.done==3 && state.total==144 && state.pending==std::string(32,'e'));
        check(state.pending_results==(dir/"old_results.jsonl").string());
        state.save(path);stage2_queue::State loaded;check(loaded.load(path));
        check(loaded.done==3 && loaded.identity==a.id() && loaded.version==3);
        check(loaded.publication_task==a.legacy_id() && loaded.b2==a.b2);
        check(std::filesystem::file_size(path)<1024);
        const auto receipt=dir/"old_results.jsonl";
        {std::ofstream out(receipt,std::ios::binary);out<<"{\"queue_receipt\":\""<<loaded.pending<<"\",\"clean\":true}";}
        check(!stage2_queue::result_written(receipt,loaded.pending));
        {std::ofstream out(receipt,std::ios::binary|std::ios::app);out<<'\n';}
        check(stage2_queue::result_written(receipt,loaded.pending));
        ++loaded.done;loaded.pending.clear();loaded.pending_results.clear();loaded.save(path);
        stage2_queue::State again;check(again.load(path) && again.done==4 && again.pending.empty());
        {std::ofstream out(legacy);out<<"1 144 144 \"x\" \"pending\" \"bad\"\n";}
        bool refused=false;try{stage2_queue::State invalid;invalid.load(legacy);}catch(const std::runtime_error &){refused=true;}
        check(refused);
        // Requested policy is mutable, while input and publication ownership stay stable.
        auto policy=a;policy.skip=0;policy.total=960;policy.b2=10000;
        stage2_queue::State running;running.reconfigure(policy);running.done=150;
        const auto run=running.run,publisher=running.publication_task;
        const auto policy_dir=dir/"policy";running.save(policy.path(policy_dir,11694));
        auto requested=policy;requested.total=300;requested.b2=20000;
        stage2_queue::State resumed;
        check(stage2_queue::load_task(policy_dir,11694,requested,resumed)==policy.path(policy_dir,11694));
        resumed.reconfigure(requested);
        check(resumed.done==150 && resumed.total==300 && resumed.b2==20000 && resumed.run==run && resumed.publication_task==publisher);
        requested.total=100;resumed.reconfigure(requested);
        check(resumed.done==150 && resumed.total==150 && resumed.pending.empty());
        resumed.save(requested.path(policy_dir,11694));
        stage2_queue::State terminal;check(terminal.load(requested.path(policy_dir,11694)) && terminal.done==150 && terminal.total==150);
        terminal.reconfigure(requested);check(terminal.done==150 && terminal.total==150 && terminal.publication_task==publisher);
        requested.total=1200;terminal.reconfigure(requested);check(terminal.total==1200 && terminal.done==150);
        requested.b2=0;requested.auto_b2=true;terminal.reconfigure(requested);check(terminal.auto_b2 && !terminal.b2);
        terminal.pending="not-yet-confirmed";
        terminal.version=3;
        auto changed_policy=requested;changed_policy.total=100;
        refused=false;try{terminal.reconfigure(changed_policy);}catch(const std::runtime_error &){refused=true;}
        check(refused && terminal.total==1200 && terminal.pending=="not-yet-confirmed");
        // A complete receipt is acknowledged before applying a smaller target.
        {std::ofstream out(receipt,std::ios::binary);out<<"{\"queue_receipt\":\"not-yet-confirmed\"}\n";}
        check(stage2_queue::result_written(receipt,terminal.pending));
        ++terminal.done;terminal.pending.clear();terminal.reconfigure(changed_policy);
        check(terminal.done==151 && terminal.total==151);
        auto write_v2=[&](const std::filesystem::path &folder,const stage2_queue::Task &task) {
            std::filesystem::create_directories(folder);
            const auto p=folder/(".ecm_ckpt_stage2_11694_"+task.legacy_id()+".dat");
            std::ofstream out(p);out<<"2 150 "<<task.total<<" \"legacy-run\" \"\" "<<std::quoted(task.legacy_id())<<" \"\"\n";
            return p;
        };
        const auto v2_dir=dir/"v2_changed_bounds";const auto old_path=write_v2(v2_dir,policy);
        requested=policy;requested.total=300;requested.b2=20000;unsigned bound_reads=0;
        stage2_queue::State converted;
        check(stage2_queue::load_task(v2_dir,11694,requested,converted,[&]{++bound_reads;return std::vector<uint64_t>{10000};})==old_path);
        check(bound_reads==1 && converted.done==150 && converted.total==960 && converted.b2==10000 && converted.publication_task==policy.legacy_id());
        converted.version=5;
        converted.reconfigure(requested);converted.save(requested.path(v2_dir,11694));
        check(converted.total==300 && converted.b2==20000 && converted.publication_task==policy.legacy_id());
        stage2_queue::State fast;
        check(stage2_queue::load_task(v2_dir,11694,requested,fast,[&]()->std::vector<uint64_t>{throw std::runtime_error("unexpected legacy scan");})==old_path);
        check(fast.done==150 && fast.b2==20000);
        std::filesystem::rename(old_path,std::filesystem::path(old_path.string()+".migrated.fixture"));
        check(stage2_queue::load_task(v2_dir,11694,requested,fast)==requested.path(v2_dir,11694));
        const auto v2_count_dir=dir/"v2_changed_count";write_v2(v2_count_dir,policy);
        auto smaller=policy;smaller.total=100;stage2_queue::State overrun;
        check(!stage2_queue::load_task(v2_count_dir,11694,smaller,overrun).empty());
        overrun.reconfigure(smaller);check(overrun.done==150 && overrun.total==150);
        const auto ambiguous_dir=dir/"ambiguous";write_v2(ambiguous_dir,policy);
        auto other=policy;other.total=500;other.b2=30000;write_v2(ambiguous_dir,other);
        refused=false;try{stage2_queue::State ambiguous;stage2_queue::load_task(ambiguous_dir,11694,requested,ambiguous,[]{return std::vector<uint64_t>{10000,30000};});}
        catch(const std::runtime_error &){refused=true;}check(refused);
        auto unrelated=requested;unrelated.save_sha256=std::string(64,'c');stage2_queue::State empty;
        check(stage2_queue::load_task(v2_count_dir,11694,unrelated,empty).empty() && empty.identity.empty());
        stage2_queue::State parallel;
        parallel.version=4;
        parallel.reconfigure(policy);
        parallel.reserved={{0,false,"first",receipt.string()},{1,true,"second",receipt.string()},
                           {2,false,"third",receipt.string()}};
        const auto parallel_dir=dir/"parallel";
        const auto parallel_path=policy.legacy_path(parallel_dir,11694);
        parallel.save(parallel_path);
        stage2_queue::State recovered;
        check(stage2_queue::load_task(parallel_dir,11694,policy,recovered)==parallel_path);
        check(recovered.version==4 && recovered.done==0 && recovered.reserved.size()==3 &&
              recovered.reserved[1].completed && recovered.reserved[1].receipt=="second");
        refused=false;
        try {recovered.reconfigure(changed_policy);}
        catch(const std::runtime_error &) {refused=true;}
        check(refused);
        auto collision=policy;collision.aid="same-bit-count-and-B1";
        const auto collision_dir=dir/"collision";
        stage2_queue::State owner;
        owner.reconfigure(policy);
        owner.save(policy.path(collision_dir,11694));
        std::filesystem::path destination;
        stage2_queue::State second;
        check(stage2_queue::load_task(collision_dir,11694,collision,second,{},&destination).empty() &&
              destination.filename()==".ecm_ckpt_stage2_11694_1000-1.dat");
        second.reconfigure(collision);second.save(destination);
        std::filesystem::remove(policy.path(collision_dir,11694));
        check(stage2_queue::load_task(collision_dir,11694,collision,second,{},&destination)==
              collision.path(collision_dir,11694,1));
        recovered.reserved.front().completed=true;
        recovered.advance_completed();
        check(recovered.done==2 && recovered.reserved.size()==1 && recovered.reserved.front().position==2);
        recovered.save(parallel_path);
        stage2_queue::State compressed;
        check(compressed.load(parallel_path) && compressed.version==3 && compressed.done==2 &&
              compressed.pending=="third" && compressed.pending_results==receipt.string());
        stage2_queue::State checkpoint;
        auto three=policy;three.total=3;
        checkpoint.reconfigure(three);
        checkpoint.submission_path=(dir/"submission.json.txt").u8string();
        checkpoint.reserved={{0},{1},{2}};
        const auto nf=[](char key, int b2) {
            return "{\"key\":\""+std::string(64,key)+"\",\"report\":{\"status\":\"NF\",\"curves\":1,\"b2\":"+
                std::to_string(b2)+"}}";
        };
        checkpoint.complete(checkpoint.reserved[1],nf('b',20));
        const auto new_path=dir/"new.dat";
        checkpoint.save(new_path);
        stage2_queue::State restart;
        check(restart.load(new_path) && restart.version==6 && restart.done==0 &&
              restart.reserved[1].completed && restart.latest_nf_position==2 && restart.nf_keys.size()==1);
        restart.complete(restart.reserved.front(),nf('a',10));
        check(restart.done==2 && restart.nf_keys.size()==2 &&
              restart.latest_nf.find("\"b2\":20")!=std::string::npos);
        restart.complete(restart.reserved.front(),nf('b',20));
        check(restart.done==3 && restart.nf_keys.size()==2 && restart.reserved.empty());
        restart.save(new_path);
        {std::fstream change(new_path,std::ios::in|std::ios::out|std::ios::binary);
         change.seekp(2);change.put('0');}
        refused=false;try{restart.load(new_path);}catch(const std::runtime_error &){refused=true;}
        check(refused);
        stage2_log::level=stage2_log::phases;
        stage2_log::phase("Read and validate Stage1 point");
        {stage2_log::PlanningScope quiet;stage2_log::phase("Plan Stage2 bounds and memory");
            stage2_log::print(stage2_log::phases,"candidate information must stay quiet\n");
            {stage2_log::PlanningScope nested;stage2_log::phase("Plan Stage2 bounds and memory");}}
        check(stage2_log::level==stage2_log::phases && stage2_log::phase_silence==0);
        stage2_log::phase("Plan Stage2 bounds and memory");
        std::cout<<"{\"passed\":true,\"checks\":"<<checks<<",\"gpu_curves\":0}\n";
        return 0;
    } catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
