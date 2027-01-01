#include "io/worktodo.h"
#include "io/files.h"
#include "sync/p95.h"
#include "sync/backup.h"
#include "ecm/io/save.h"
#include "ecm/io/results.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif
namespace fs=std::filesystem;
static void check(bool yes,const char *message){if(!yes)throw std::runtime_error(message);}
static void put(const fs::path &p,const std::string &s){ecm_io::write_atomic(p,s);}
static std::string get(const fs::path &p){return ecm_io::read_file(p);}
static std::string point(unsigned sigma){return "METHOD=ECM; SIGMA="+std::to_string(sigma)+"; B1=100; N=127; X=0x1; CHECKSUM="+std::to_string(12700ull*sigma)+"; PROGRAM=fixture;\n";}

static void test_prp_queue(const fs::path& dir) {
    fs::create_directories(dir);
    const auto queue=dir/"worktodo.txt", finished=dir/"finished.txt";
    const std::string row="PRP=N/A,1,2,29,-1,99,0,3,5,\"233,1103\"";
    std::string error;
    const auto publish=[&] {
        check(ecm_queue_prpcf(queue.string(),finished.string(),2,29,{"233"},{"1103","1103"},error),
              "publish local PRP");
    };
    publish();
    publish();
    const auto active=get(queue);
    check(active.find("[Worker #2]")!=active.npos && active.find(row)!=active.npos &&
          active.find(row)==active.rfind(row),"duplicate PRP event");
    put(queue,"[Worker #2]\n");
    put(finished,row+" # PRP P res64=0000000003E258D9 squarings=0 proof=2\n");
    publish();
    check(ecm_queue_prpcf(queue.string(),finished.string(),2,29,{"233","1103"},{"2089"},error),
          "exhausted target");
    check(get(queue)=="[Worker #2]\n","completed or exhausted PRP requeued");
}

static void test_pm1_queue(const fs::path& dir) {
    fs::create_directories(dir);
    Pm1Task task;
    std::string error;
    const std::string row = "Pminus1=0123456789abcdef0123456789abcdef,1,2,37,-1,500, 0 ,67.2,700,\"223\"";
    check(ecm_parse_pm1_line(row, task, error), "Pminus1 fields");
    check(task.p == 37 && task.b1 == 500 && task.factors == std::vector<std::string>{"223"},
          "Pminus1 parser discarded known factors");
    const auto send = pm1_handoff_line(task, pm1_effective_b2(task, 2));
    check(send == "Pminus1=0123456789abcdef0123456789abcdef,1,2,37,-1,500, 1000 ,67.2,700,\"223\"",
          "Pminus1 handoff must change only B2");
    check(pm1_handoff_line(task, pm1_effective_b2(task, 0)) == row, "dual zero must preserve B2=0");
    check(ecm_parse_pm1_line("Pminus1=N/A,1,2,37,-1,3,2e3,\"223,616318177\"", task, error) &&
          pm1_effective_b2(task, 8) == 2000 && task.factors.size() == 2, "explicit B2 / quoted factors");
    check(!ecm_parse_pm1_line("Pminus1=1,2,39,-1,100,0", task, error), "composite exponent");
    check(!ecm_parse_pm1_line("Pminus1=1,2,37,-1,100,0,\"223", task, error), "malformed quoted factors");
    const auto queue = dir/"input";
    const auto add = dir/"worktodo.add";
    const auto receipt = dir/"receipt";
    const auto finished = dir/"finished";
    put(queue, "[Worker #2]\n"+row+"\n"+row+"\n");
    const std::string prefix = "; preserve existing lines\r\n";
    put(add, prefix);
    // A transient finished-file error must be fixed before publishing.
    fs::create_directory(finished);
    CompletedWorktodo completion{row, "done "+row, "", finished.string(), ""};
    completion.pm1_add_file = add.string();
    completion.pm1_line = send;
    const auto mfile = dir/"m0000037";
    put(mfile, "verified endpoint");
    completion.pm1_save_path = mfile.string();
    completion.pm1_save_hash = ecm_io::fingerprint(get(mfile));
    check(ecm_worktodo_store_completion(receipt.string(), completion, error), "store Pminus1 intent");
    check(!ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error) &&
          error.find("cannot publish finished record") != error.npos,
          "finished-file error must retain assignment before delivery");
    fs::remove(finished);
    put(mfile, "mismatched save!!");
    check(!ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error) &&
          error.find("missing or changed") != error.npos && get(add) == prefix,
          "Pminus1 recovery published a task for another save");
    check(get(finished) == completion.record + "\n", "failed delivery lost the finished record");
    fs::remove(mfile);
    check(!ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error) &&
          get(add) == prefix, "Pminus1 recovery published a task without its save");
    put(mfile, "verified endpoint");
    const auto prepared = get(receipt) + "\nPM1-PREPARED\n";
    auto legacy = add;
    legacy += ".pm1-" + std::to_string(ecm_io::fingerprint(ecm_io::file_identity(receipt))) + ".ready";
    put(legacy, send+"\n");
    put(receipt, prepared);
    const auto original_queue = get(queue);
    check(ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error),
          "Pminus1 legacy completion migration to an occupied .add");
    check(get(finished) == completion.record + "\n", "Pminus1 retry duplicated finished");
    check(get(add) == prefix + send + "\n" && !fs::exists(legacy) &&
          !fs::exists(dir/"worktodo.add.txt"), "Pminus1 must preserve .add and clear legacy staging");
    // An old PREPARED receipt without a staging file was already delivered.
    put(receipt, prepared);
    put(queue, original_queue);
    fs::remove(mfile);
    check(ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error),
          "replay already delivered legacy Pminus1 receipt");
    check(get(add) == prefix + send + "\n" && get(queue) == "[Worker #2]\n"+row+"\n",
          "Pminus1 duplicate/over-consumption");
    fs::remove(receipt);
    put(mfile, "verified endpoint");
    check(ecm_worktodo_store_completion(receipt.string(), completion, error) &&
          ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error),
          "fresh identical Pminus1 assignment");
    check(get(add) == prefix+send+"\n", "identical assignment was appended twice");
    put(receipt, get(receipt).substr(0, get(receipt).find("\nECM-ADVANCE\n")));
    put(queue, "[Worker #2]\n"+row+"\n");
    fs::remove(mfile);
    check(ecm_worktodo_commit_completion(receipt.string(), queue.string(), 2, completion, error) &&
          get(add) == prefix+send+"\n" && get(queue) == "[Worker #2]\n",
          "replay newly published Pminus1 receipt after queue interruption");
}
static void test_pm1_edits(const fs::path& dir) {
    fs::create_directories(dir);
    const auto queue=dir/"queue", receipt=dir/"receipt", add=dir/"worktodo.add";
    const auto finished=dir/"finished", save=dir/"save";
    const std::string old="Pminus1=N/A,1,2,37,-1,500,1000";
    const std::string id="0123456789abcdef0123456789abcdef";
    const std::string other="Pminus1=1,2,41,-1,500,1000\n";
    const std::string base="[Worker #1]\n"+other+"[Worker #2]\n";
    put(save,"immutable fixture");
    CompletedWorktodo intent{old,old+" # P-1 Stage1 no factor","",finished.string(),""};
    intent.pm1_add_file=add.string();
    intent.pm1_line=old;
    intent.pm1_save_path=save.string();
    intent.pm1_save_hash=ecm_io::fingerprint(get(save));
    std::string error;
    CompletedWorktodo actual;
    const auto reset=[&](const std::string& data){
        fs::remove(receipt);
        fs::remove(finished);
        fs::remove(add);
        put(queue,data);
        check(ecm_worktodo_store_completion(receipt.string(),intent,error),"store edited fixture");
    };
    const auto commit=[&] {
        return ecm_worktodo_commit_completion(receipt.string(),queue.string(),1,actual,error,false,5);
    };
    const auto deliver=[&](const std::string& edited, const std::string& handoff, bool move=false){
        const auto before=move ? base+edited+"\n" : "[Worker #1]\n"+edited+"\n"+other+"[Worker #2]\n";
        reset(before);
        check(commit(),"edited Pminus1 delivery");
        check(get(queue)==base && get(add)==handoff+"\n" && get(finished)==intent.record+"\n" &&
              !actual.pm1_notice.empty(),"wrong edited ticket, handoff or audit");
        const auto advanced=get(receipt);
        // Resume a crash after publication, before queue write, and after queue write.
        put(receipt,advanced.substr(0,advanced.find("\nECM-ADVANCE\n")));
        put(queue,before);
        fs::remove(add); // receiver consumed it
        check(commit() && get(queue)==base && !fs::exists(add),"edited receipt republished after consumption");
        put(receipt,advanced);
        put(queue,before);
        check(commit() && get(queue)==base && !fs::exists(add),"edited queue replay did not remove exact ticket");
        check(commit() && !fs::exists(add) && get(finished)==intent.record+"\n","edited replay duplicated output");
    };
    for (const std::string b2 : {"600","2000"}) {
        auto row="Pminus1=N/A,1,2,37,-1,500,"+b2;
        deliver(row,row);
    }
    deliver(old,old,true);
    deliver("Pminus1=1,2,37,-1,500,0","Pminus1=1,2,37,-1,500,2500");
    const auto changed="Pminus1="+id+",FFT2=64K,1,2,37,-1,500,800,65,600,\"223\"";
    deliver(changed,changed,true);
    const auto with_id="Pminus1="+id+",1,2,37,-1,500,1000";
    deliver(with_id,with_id);
    intent.ticket=changed;
    intent.record=changed+" # P-1 Stage1 no factor";
    intent.pm1_line=changed;
    deliver(old,old,true); // Remove the AID, FFT hint and old known factor together.
    intent.ticket=old;
    intent.record=old+" # P-1 Stage1 no factor";
    intent.pm1_line=old;
    reset(base+changed+"\n");
    std::string windows;
    for (char ch : get(receipt)) {
        if (ch=='\n') windows+='\r';
        windows+=ch;
    }
    put(receipt,windows);
    check(commit() && get(add)==changed+"\n" && get(queue)==base,
          "Windows receipt line endings changed delivery");
    reset(base+old+"\n");
    put(receipt,get(receipt)+"\nPM1-PUBLISHED\n");
    put(queue,base+changed+"\n");
    check(!commit() && error.find("already published")!=error.npos &&
          !fs::exists(add) && get(queue)==base+changed+"\n","changed a published handoff");
    reset(base+changed+"\n");
    check(ecm_worktodo_commit_completion(receipt.string(),queue.string(),1,actual,error,true) &&
          get(queue)==base+changed+"\n" && !fs::exists(add) && get(finished)==intent.record+"\n",
          "record-only recovery advanced an edited ticket");
    check(commit() && get(queue)==base && get(add)==changed+"\n" &&
          get(finished)==intent.record+"\n","record-only replay lost or duplicated the completion");
    const auto invalid=[&](const std::string& rows, const char* reason){
        reset(base+rows);
        const auto frozen=get(receipt);
        check(!commit() && error.find(reason)!=error.npos && error.find("M37")!=error.npos &&
              error.find("Worker #2")!=error.npos && error.find("line ")!=error.npos &&
              get(receipt)==frozen && get(queue)==base+rows && !fs::exists(add) && !fs::exists(finished),
              "unsafe edit was consumed or diagnostic incomplete");
    };
    invalid(old+",\"7\"\n","invalid known factors");
    invalid(old+",\"223,223\"\n","invalid known factors");
    invalid(old+",\"223,616318177\"\n","leave no cofactor");
    invalid(old+",\"1\"\n","invalid Pminus1 known factor");
    invalid("Pminus1=1,2,37,-1,500,499\n","expected B2");
    invalid("Pminus1=1,2,37,-1,400,900\n","B1 decreased");
    invalid("Pminus1=1,2,37,-1,500,18446744073709551616\n","B2");
    invalid("Pminus1=1,2,37,-1,500,700\nPminus1=1,2,37,-1,500,900\n","ambiguous");
    reset(base);
    check(commit() && actual.pm1_removed && get(queue)==base && !fs::exists(add) &&
          get(finished)==intent.record+"\n" && get(save)=="immutable fixture","deleted row was republished");
    put(queue,base+old+"\n");
    check(commit() && actual.pm1_removed && !fs::exists(add) && get(queue)==base+old+"\n",
          "replay consumed a new assignment after deletion");
    reset(base+"Pminus1=1,2,37,-1,600,1200\n");
    check(commit() && actual.pm1_superseded && !fs::exists(add) && !fs::exists(finished),
          "extension must keep new task pending");
    reset(base+changed+"\n");
    put(save,"changed");
    check(!commit() && error.find("missing or changed")!=error.npos && !fs::exists(add) &&
          get(queue)==base+changed+"\n","edited delivery bypassed save verification");
    std::cout<<"pm1_edits=passed\n";
}

int main(int argc,char **argv)try {
    const bool pm1_only = argc == 3 && std::string(argv[2]) == "--pm1-only";
    check(argc==2 || pm1_only,"supply a fresh evidence directory [--pm1-only]");const auto root=fs::absolute(fs::u8path(argv[1]));
    check(!fs::exists(root),"evidence directory must be fresh");fs::create_directories(root);
    test_prp_queue(root/"prp-queue");
    test_pm1_queue(root/"pm1-queue");
    test_pm1_edits(root/"pm1-edits");
    if (pm1_only) { std::cout << "pm1_queue_contract=passed\n"; return 0; }
    std::string error,line;Ecm2Task ecm;EcmStage2Task task;
    check(!ecm_parse_ecm2_line("ECM=1,2,7,-1,100,wrong,3",ecm,error) && error.find("B2")!=error.npos,"B2 diagnostic");
    check(!ecm_parse_ecm2_line("ECM=1,2,7,-1,100,0,-1",ecm,error),"negative curves accepted");
    check(!ecm_parse_ecm2_line("ECM=1,2,7,-1,100,0,3,18446744073709551616",ecm,error),"sigma overflow accepted");
    check(ecm_parse_ecm2_line("ECM=1,2,7,-1,100,0,3,0",ecm,error) && !ecm.has_sigma,"worktodo sigma zero semantics");
    check(ecm_parse_ecm2_line("ECM=1,2,7,-1,100",ecm,error) && !ecm.has_curves && ecm.curves_to_run==0,"parser applied omitted curve default");
    check(!ecm_parse_ecm2_line("ECM=1,2,7,-1,100,0,3,1,\"broken",ecm,error),"unterminated CSV accepted");
    check(ecm_parse_ecm2_line("ECM2=N/A,1,2,7,-1,100,2000,3",ecm,error) && ecm.aid.empty(),"N/A is not an AID");
    const std::string save_only="ECMSTAGE2N=01234567890123456789012345678901,\"point,2.save\",0,4,2,\"7,31\"";
    check(ecm_worktodo_stage(save_only)==WorktodoStage::Stage2 &&
          ecm_parse_stage2_line(save_only,task,error) && task.modulus_from_save &&
          task.aid=="01234567890123456789012345678901" && task.save_name=="point,2.save" &&
          task.skip_curves==4 && task.curves_to_run==2 && task.factors.size()==2,"save-only task fields");
    check(ecm_parse_stage2_line("ECMSTAGE2N=N/A,points.save",task,error) && task.aid.empty() &&
          task.curves_to_run==0,"save-only task defaults");
    check(!ecm_parse_stage2_line("ECMSTAGE2N=points.save,\"not a factor\"",task,error),
          "save-only task accepted invalid known factor");
    check(ecm_parse_stage2_line("ECMSTAGE2=1,2,7,-1,points.save,\"7\"",task,error) &&
          !task.modulus_from_save && task.curves_to_run==0 && task.factors.size()==1,"Stage2 optional bounds");
    check(ecm_rewrite_stage2_range("ECMSTAGE2N=\"point,2.save\",1e6,\"7\"",3,4,line,error) &&
          line=="ECMSTAGE2N=\"point,2.save\",1e6,3,4,\"7\"","save-only range rewrite");
    const std::string row="ECMSTAGE1=1,2,7,-1,\"m0_name,part_100.save\",1e4,0,3,\"7,31\"";
    check(ecm_rewrite_stage2_range(row,150,2,line,error),"range rewrite");
    check(ecm_parse_stage1_line(line,task,error) && task.skip_curves==150 && task.curves_to_run==2 && task.save_name=="m0_name,part_100.save" && task.factors.size()==2,"CSV range preservation");
    check(!ecm_parse_stage1_line("ECMSTAGE1=1,2,7,-1,m0_100.save,0,invalid,3",task,error),"invalid skip accepted");
    const auto queue=root/"worktodo.txt";put(queue,"# keep\n[Worker #1]\n"+row+"\n[Worker #2]\n"+row+"\n");
    // Reorder/insert future work while the current task is running.
    put(queue,"# changed by external writer\n[Worker #1]\nECM=1,2,11,-1,100\n"+row+"\n"+row+"\n[Worker #2]\n"+row+"\n");
    check(ecm_worktodo_advance(queue.string(),1,row,WorktodoAction::Replace,line),"first identical row matching");
    auto text=get(queue);check(text.find(line)<text.find(row),"wrong duplicate replaced");
    check(text.find("[Worker #2]\n"+row)!=text.npos && text.find("ECM=1,2,11,-1,100")!=text.npos,"foreign/future rows changed");
    const auto receipt=root/"completion";CompletedWorktodo completed{line,line,"",(root/"finished.txt").string(),"test.ckpt"};
    check(ecm_worktodo_store_completion(receipt.string(),completed,error),"store completion");
    check(ecm_worktodo_commit_completion(receipt.string(),queue.string(),1,completed,error),"commit completion");
    const auto advanced=get(queue),finished=get(root/"finished.txt");
    check(ecm_worktodo_commit_completion(receipt.string(),queue.string(),1,completed,error),"resume committed completion");
    check(get(queue)==advanced && get(root/"finished.txt")==finished,"completion replay consumed another duplicate");
    put(queue,advanced+"# edit after crash\n");
    check(!ecm_worktodo_commit_completion(receipt.string(),queue.string(),1,completed,error),"ambiguous recovery must stop");
    const auto tail_receipt=root/"completion_tail";
    put(queue,"[Worker #2]\n"+row+"\n"+save_only+"\n[Worker #3]\n# keep\n[Worker #2]\n# tail\n[Worker #4]\n");
    CompletedWorktodo tail{row,row,"ECMSTAGE2=1,2,7,-1,other.save,2000,0,1",
                           (root/"finished_tail.txt").string(),"",true};
    check(ecm_worktodo_store_completion(tail_receipt.string(),tail,error),"store append completion");
    check(ecm_worktodo_commit_completion(tail_receipt.string(),queue.string(),2,tail,error) &&
          get(queue)=="[Worker #2]\n"+save_only+"\n\n[Worker #3]\n# keep\n\n[Worker #2]\n# tail\n"+tail.replacement+"\n\n[Worker #4]\n",
          "completion did not append to last source worker section");
    const auto tail_committed=get(queue);
    check(ecm_worktodo_commit_completion(tail_receipt.string(),queue.string(),2,tail,error) &&
          get(queue)==tail_committed,"append completion replay duplicated delivery");
    const auto save=root/"m0_m7_100.save";put(save,"# old history\n"+point(10)+point(11));
    ecm_save::Range range;
#ifdef _WIN32
    const auto reader=CreateFileW(save.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,
                                  nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    check(reader!=INVALID_HANDLE_VALUE,"open shared save reader");
#endif
    const bool appended=ecm_save::publish(save.string(),point(21)+point(20)+point(22),true);
#ifdef _WIN32
    CloseHandle(reader);
#endif
    check(appended,"Stage1 append failed while Stage2 held the save open");
    range=ecm_save::publish_batch(save.string(),point(21)+point(20)+point(22),true);
    check(range.valid && range.skip==2 && range.records.size()==3 && ecm_save::record_count(save.string())==5,"actual batch range");
    const auto snapshot=ecm_save::verified_snapshot(range);
    const auto original_range=range;
    {const auto recovered=ecm_save::publish_batch(save.string(),point(22)+point(20)+point(21),true);check(recovered.skip==2 && recovered.records==range.records,"recovered range differs");}
    check(get(save)==snapshot,"recovery rewrote history");
    check(!ecm_save::publish(save.string(),point(11)+point(20)+point(30),true) && get(save)==snapshot,"noncontiguous batch must not publish");
    const auto interrupted=root/"interrupted.save", intent=root/"interrupted.save.append.pending";
    const auto prefix=point(10).substr(0,point(10).size()-1);
    const auto suffix="\n"+point(20)+point(21);
    const auto journal="SAVE-APPEND-1 "+std::to_string(prefix.size())+" "+
        std::to_string(ecm_io::fingerprint(prefix))+" "+
        std::to_string(ecm_io::fingerprint(suffix))+"\n"+suffix;
    put(intent,journal);
    const auto partial=suffix.substr(0,1+point(20).size()+12);
    put(interrupted,prefix+partial);
    check(ecm_save::record_count(interrupted.string())==1,"interrupted batch became visible");
    const auto old=ecm_save::inspect_range(interrupted.string(),0,1);
    check(ecm_save::verified_snapshot(old)==prefix,"snapshot included interrupted append bytes");
    const auto committed_backup=root/"committed_backup";
    ecm_sync::backup_saves(root.u8string(),committed_backup.u8string(),"",true,0);
    check(get(committed_backup/interrupted.filename())==prefix,"backup copied an uncommitted save tail");
    P95TransferConfig committed;
    committed.worktodo_path=(root/"committed_p95/worktodo.txt").u8string();
    committed.sync_dir=(root/"committed_p95/saves").u8string();
    committed.pending_path=(root/"committed_p95.pending").u8string();
    committed.sent_ledger_path=(root/"committed_p95.sent").u8string();
    committed.recover_lost=false;
    const auto prefix_task="ECMSTAGE2=1,2,7,-1,\""+interrupted.u8string()+"\",10000,0,1";
    check(ecm_sync::park_p95(committed,prefix_task,old,error) && ecm_sync::flush_p95(committed,error),
          "deliver committed save prefix to P95");
    check(get(fs::u8path(committed.sync_dir)/interrupted.filename())==prefix,
          "P95 copied an uncommitted save tail");
    const auto other_task="ECMSTAGE2=1,2,7,-1,\""+save.u8string()+"\",10000,0,1";
    check(!ecm_sync::park_p95(committed,other_task,old,error),"P95 accepted a range from another save");
    const auto wrong_skip="ECMSTAGE2=1,2,7,-1,\""+save.u8string()+"\",10000,1,3";
    check(!ecm_sync::park_p95(committed,wrong_skip,original_range,error),"P95 accepted a different saved range");
    {
        ecm_io::FileLock writer(interrupted.u8string());
        check(ecm_save::verified_snapshot(old)==prefix &&
              ecm_save::inspect_range(interrupted.u8string(),0,1).records==old.records,
              "committed snapshot reader waited for a writer gate");
    }
    put(interrupted,prefix+partial+"conflict");
    check(!ecm_save::publish(interrupted.string(),point(20)+point(21),true) &&
          get(interrupted)==prefix+partial+"conflict" && get(intent)==journal,
          "append recovery changed an unexpected tail");
    put(interrupted,prefix+partial);
    const auto recovered=ecm_save::publish_batch(interrupted.string(),point(21)+point(20),true);
    check(recovered.skip==1 && recovered.records.size()==2 && !fs::exists(intent) &&
          get(interrupted)==prefix+suffix,"append recovery duplicated or lost records");
    put(intent,journal);
    check(ecm_save::publish(interrupted.string(),point(20)+point(21),true) &&
          !fs::exists(intent) && get(interrupted)==prefix+suffix,"fully written append recovery duplicated bytes");
    check(ecm_save::record_count((root/"absent.save").string())==0,"missing save count");
    const auto unicode=root/fs::u8path(u8"投递队列");
    fs::create_directories(unicode);
    const auto unicode_queue=unicode/fs::u8path(u8"待办.txt");
    const auto unicode_finished=unicode/fs::u8path(u8"完成.txt");
    put(unicode_queue,"[Worker #2]\n# existing\n");
    put(unicode_finished,other_task+"\n");
    check(ecm_worktodo_append_unique(unicode_queue.u8string(),unicode_finished.u8string(),2,other_task,error) &&
          get(unicode_queue)=="[Worker #2]\n# existing\n","Unicode finished receipt was not deduplicated");
    check(ecm_worktodo_append_unique(unicode_queue.u8string(),unicode_finished.u8string(),2,prefix_task,error) &&
          get(unicode_queue)=="[Worker #2]\n# existing\n"+prefix_task+"\n","Unicode queue update failed");
    std::vector<uint32_t> unicode_workers;
    std::string received;
    check(ecm_worktodo_list_workers(unicode_queue.u8string(),unicode_workers,error) &&
          unicode_workers==std::vector<uint32_t>{2} &&
          ecm_worktodo_read_first_line(unicode_queue.u8string(),2,received,error)==WorktodoReadResult::Task &&
          received==prefix_task,"Unicode queue was written but could not be consumed");
    put(root/"opaque.jsonl","{\"sigma\":9}\n");
    ecm_results::append_text_record(root/"opaque.jsonl","{\"sigma\":3}");
    ecm_results::append_text_record(root/"opaque.jsonl","{\"sigma\":3}");
    check(get(root/"opaque.jsonl")=="{\"sigma\":9}\n{\"sigma\":3}\n","opaque result append/de-duplication");
    P95TransferConfig p95;p95.worktodo_path=(root/"p95/worktodo.txt").string();p95.sync_dir=(root/"p95/saves").string();
    p95.pending_path=(root/"p95_pending.txt").string();p95.sent_ledger_path=(root/"sent.txt").string();p95.recover_lost=false;
    fs::create_directories(fs::u8path(p95.sync_dir));const auto target=fs::u8path(p95.sync_dir)/save.filename();fs::create_directory(target);
    std::string handoff="ECMSTAGE2=1,2,7,-1,\""+save.string()+"\",10000,2,3";
    const auto original_handoff=handoff;
    check(ecm_sync::park_p95(p95,handoff,range,error),"persist P95 responsibility");
    check(!ecm_sync::flush_p95(p95,error) && !fs::exists(root/"p95/worktodo.add"),"file failure exposed P95 task");
    fs::remove(target);
    P95TransferConfig replay_only;replay_only.pending_path=p95.pending_path;
    check(ecm_sync::flush_p95(replay_only,error),error.c_str());
    check(fs::exists(root/"p95/worktodo.add"),"disabled routing discarded an existing P95 intent");
    auto changed_configuration=p95;changed_configuration.worktodo_path=(root/"other-p95/worktodo.txt").string();
    check(ecm_sync::flush_p95(changed_configuration,error),error.c_str());
    check(!fs::exists(root/"other-p95/worktodo.add"),"restart rerouted a pending handoff using changed config");
    check(get(target)==snapshot,"P95 save is not the validated version");
    const auto add=get(root/"p95/worktodo.add");
    check(ecm_parse_stage2_line(add,task,error) && fs::equivalent(fs::u8path(task.save_name),target),"P95 task points at local save");
    check(ecm_sync::flush_p95(p95,error) && get(root/"p95/worktodo.add")==add,"P95 replay duplicated task");
    // A later batch extends the target; an old pending snapshot cannot truncate it.
    range=ecm_save::publish_batch(save.string(),point(30),true);
    handoff="ECMSTAGE2=1,2,7,-1,\""+save.string()+"\",10000,5,1";
    check(ecm_sync::park_p95(p95,handoff,range,error) && ecm_sync::flush_p95(p95,error),"append-only P95 update");
    check(get(target).compare(0,snapshot.size(),snapshot)==0,"published P95 prefix changed");
    const auto delivered=get(root/"p95/worktodo.add");
    check(ecm_sync::park_p95(changed_configuration,original_handoff,original_range,error) && ecm_sync::flush_p95(changed_configuration,error),"replay after concurrent save growth");
    check(get(root/"p95/worktodo.add")==delivered && !fs::exists(root/"other-p95/worktodo.add"),"save growth/config change duplicated an old batch");
    const auto damaged=root/"damaged_100.save";auto damaged_point=point(99);
    const auto checksum_at=damaged_point.find("CHECKSUM="),checksum_end=damaged_point.find(';',checksum_at);
    damaged_point.replace(checksum_at,checksum_end-checksum_at,"CHECKSUM=0");put(damaged,damaged_point);
    const auto bad_range=ecm_save::inspect_range(damaged.string(),0,1);
    const auto bad_line="ECMSTAGE2=1,2,7,-1,\""+damaged.string()+"\",10000,0,1";
    check(!ecm_sync::park_p95(p95,bad_line,bad_range,error) && error.find("CHECKSUM")!=error.npos,"corrupt legacy checksum accepted for P95");
    check(get(root/"p95/worktodo.add")==delivered,"corrupt save exposed P95 work");
    // An AID-free add may already be visible when the sent-ledger write fails.
    // Retain .sending, then acknowledge the actual delivered spelling on retry.
    auto uncertain=p95;
    uncertain.pending_path=(root/"uncertain_pending.txt").string();
    uncertain.sent_ledger_path=(root/"blocked_ledger").string();
    uncertain.keep_aid=false;
    fs::create_directory(uncertain.sent_ledger_path);
    const auto keyed="ECMSTAGE2=ABCDEF0123456789ABCDEF0123456789,1,2,7,-1,\""+save.string()+"\",10000,2,3";
    check(ecm_sync::park_p95(uncertain,keyed,original_range,error),"park uncertain delivery");
    check(!ecm_sync::flush_p95(uncertain,error),"ledger failure reported success");
    size_t sending=0;for(const auto& f:fs::directory_iterator(uncertain.pending_path+".handoff"))
        if(f.path().extension()==".sending")++sending;
    check(sending==1,"ledger failure discarded ambiguous-send evidence");
    const auto before_retry=get(root/"p95/worktodo.add");
#ifdef _WIN32
    fs::path ready;
    for(const auto& f:fs::directory_iterator(uncertain.pending_path+".handoff"))
        if(f.path().extension()==".ready")ready=f.path();
    check(!ready.empty(),"uncertain delivery lost attempted lines");
    HANDLE unreadable=CreateFileW(ready.c_str(),GENERIC_WRITE,FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                                 nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    check(unreadable!=INVALID_HANDLE_VALUE,"create unreadable ready fixture");
    const bool refused_ready=!ecm_sync::flush_p95(uncertain,error);
    CloseHandle(unreadable);
    check(refused_ready && fs::exists(ready),"unreadable ready was acknowledged as empty");
#endif
    fs::remove(uncertain.sent_ledger_path);
    put(uncertain.sent_ledger_path,"historic record\n");
#ifdef _WIN32
    unreadable=CreateFileW(fs::u8path(uncertain.sent_ledger_path).c_str(),GENERIC_WRITE,
                          FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    check(unreadable!=INVALID_HANDLE_VALUE,"create unreadable ledger fixture");
    const bool refused_ledger=!ecm_sync::flush_p95(uncertain,error);
    CloseHandle(unreadable);
    check(refused_ledger && get(uncertain.sent_ledger_path)=="historic record\n",
          "unreadable ledger was replaced or acknowledged");
#endif
    check(ecm_sync::flush_p95(uncertain,error),error.c_str());
    check(get(root/"p95/worktodo.add")==before_retry,"uncertain AID-free retry duplicated assignment");
    check(get(fs::u8path(uncertain.sent_ledger_path)).find("sent ECMSTAGE2=")!=std::string::npos,
          "uncertain retry acknowledged without repairing the sent ledger");
    const auto backup=root/"backup";
    auto unreadable_count=p95;
    unreadable_count.pending_path=(root/"count_probe").string();
    put(unreadable_count.pending_path+".handoff","not a responsibility directory");
    bool count_failed=false;
    try{(void)ecm_sync::pending_p95_count(unreadable_count);}catch(const std::exception&){count_failed=true;}
    check(count_failed,"unreadable handoff directory was reported as zero pending work");
    ecm_sync::backup_saves(root.string(),"",backup.string(),true,0);
    check(get(backup/save.filename())==get(save),"second backup destination lost save bytes");
    check(!fs::exists(backup/"opaque.jsonl"),"backup copied a non-save file");
    const auto blocked=root/"blocked_backup";put(blocked,"not a directory");
    const auto fallback=root/"fallback_backup";
    ecm_sync::backup_saves(root.string(),blocked.string(),fallback.string(),true,0);
    check(get(fallback/save.filename())==get(save),"first backup failure blocked the second destination");
    std::cout<<"host_io_contract=passed parser, live_queue, completion_recovery, actual_range, deduplication, file_before_task, retry, stable_prefix, backup\n";return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
