// Self-checking unit test for the SECTION support of ecm_worktodo (D2, see
// docs/usage/STAGE1.md): the [Worker #N] header syntax, the section-aware
// first_line / advance pair, and list_workers.
//
// Build the CMake target worktodo_sections_test and run io.worktodo.sections.
// Use a nonzero exit status for any failed section or line selection.

#include "io/worktodo.h"
#include "io/config_format.h"

#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string &what, const std::string &detail = "") {
    if (ok) {
        g_pass++;
        printf("  [ok]   %s\n", what.c_str());
    } else {
        g_fail++;
        printf("  [FAIL] %s%s%s\n", what.c_str(), detail.empty() ? "" : " -- ",
               detail.c_str());
    }
}

static void write_file(const std::string &path, const std::vector<std::string> &lines) {
    std::ofstream out(path, std::ios::out | std::ios::trunc | std::ios::binary);
    for (const std::string &l : lines) {
        out << l << "\n";
    }
}

static std::vector<std::string> read_file(const std::string &path) {
    std::vector<std::string> out;
    std::ifstream in(path, std::ios::in | std::ios::binary);
    std::string l;
    while (std::getline(in, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        out.push_back(l);
    }
    return out;
}

static bool contains(const std::vector<std::string> &v, const std::string &want) {
    for (const std::string &s : v) {
        if (s == want) return true;
    }
    return false;
}

static void test_header_syntax() {
    printf("[1] [Worker #N] header syntax\n");
    bool bracket = false;
    check(ecm_worktodo_parse_worker_header("[Worker #1]", &bracket) == 1, "[Worker #1] -> 1");
    check(ecm_worktodo_parse_worker_header("[worker#7]", &bracket) == 7, "[worker#7] -> 7 (case)");
    check(ecm_worktodo_parse_worker_header("[ WORKER  # 12 ]", &bracket) == 12,
          "[ WORKER  # 12 ] -> 12 (spaces)");
    check(ecm_worktodo_parse_worker_header("[Worker #0]", &bracket) == 0, "[Worker #0] -> 0");
    check(ecm_worktodo_parse_worker_header("[Main]", &bracket) == 0 && bracket,
          "[Main] -> 0 but flagged as a bracket line");
    check(ecm_worktodo_parse_worker_header("[Worker x]", &bracket) == 0, "[Worker x] -> 0");
    check(ecm_worktodo_parse_worker_header("ECMSTAGE2=1,2,991,-1,x,0,0,3", &bracket) == 0 && !bracket,
          "task line -> 0 and not a bracket line");
}

// The fixture: two sections, comments, blank lines and a trailing no-section tail.
static const char *kLine1 = "ECMSTAGE2=1,2,991,-1,m991_1e6.save,0,0,3";
static const char *kLine2 = "ECMSTAGE2=1,2,4003,-1,m4003_1e6.save,0,0,3";

static void test_worker_spacing() {
    const std::string path = "worktodo_spacing.tmp";
    const std::string first = "\xef\xbb\xbf[Worker #1]";
    const std::string second = "[Worker #2]", third = "[Worker #3]";
    const std::string extra = "ECMSTAGE2=1,2,997,-1,m997.save,0,0,3";
    std::string error;
    write_file(path, {first, "", "  ", kLine1, second, "", "", third, "", "# keep", kLine2});
    check(ecm_worktodo_append_unique(path, "", 2, extra, error), "append into empty worker", error);
    const std::vector<std::string> expected{first, kLine1, "", second, extra, "", third, "# keep", kLine2};
    check(read_file(path) == expected, "one separator before each header, none before content");
    check(ecm_worktodo_append_unique(path, "", 2, extra, error) && read_file(path) == expected,
          "repeat delivery preserves spacing and task count");
    check(ecm_worktodo_append_unique(path, "", 1, "ECM=1,2,101,-1,100,1", error) &&
          read_file(path) == std::vector<std::string>{first,kLine1,"ECM=1,2,101,-1,100,1","",
                                                      second,extra,"",third,"# keep",kLine2},
          "append precedes the existing separator");
    write_file(path, {"[Worker #1]\r",std::string(kLine1)+"\r","\r",second+"\r",std::string(kLine2)+"\r"});
    check(ecm_worktodo_advance(path, 1, kLine1, WorktodoAction::AppendToWorker, extra),
          "queue rotation into same worker");
    std::ifstream in(path, std::ios::binary);
    check(std::string(std::istreambuf_iterator<char>(in), {}) ==
          "[Worker #1]\r\n" + extra + "\r\n\r\n" + second + "\r\n" + kLine2 + "\r\n",
          "rotation keeps CRLF and does not move the separator above the task");
    in.close();
    std::remove(path.c_str());
    std::remove((path+".edit.lock").c_str());
}

static void test_first_line_and_advance() {
    printf("[2] section-aware first_line / advance\n");
    const std::string path = "worktodo_sections_test.tmp";
    write_file(path, {
        "# leading comment",
        kLine1,                       // before any header -> worker 1
        "",
        "[Worker #2]",
        kLine2,
        "# trailing comment",
    });

    std::string line;
    std::string err;
    check(ecm_worktodo_read_first_line(path, 2, line, err) == WorktodoReadResult::Task &&
              line == kLine2 && err.empty(),
          "shared reader finds worker 2 task", line);
    check(ecm_worktodo_first_line(path, 1, line) && line == kLine1,
          "worker 1 gets the unprefixed line", line);
    line.clear();
    check(ecm_worktodo_first_line(path, 2, line) && line == kLine2,
          "worker 2 gets its own section", line);
    check(!ecm_worktodo_first_line(path, 3, line), "worker 3 has no task line");
    check(ecm_worktodo_read_first_line(path, 3, line, err) == WorktodoReadResult::Empty &&
              line.empty() && err.empty(),
          "shared reader distinguishes an empty worker section");

    // Worker 2 must not touch worker 1's line, headers or comments.
    check(ecm_worktodo_advance(path, 2, kLine2, WorktodoAction::MarkError),
          "advance(worker 2, MarkError) rewrote the file");
    std::vector<std::string> after = read_file(path);
    check(contains(after, std::string("# ERROR ") + kLine2), "worker 2's line is marked", "");
    check(contains(after, kLine1), "worker 1's line is untouched");
    check(contains(after, "[Worker #2]"), "the section header survives");
    check(contains(after, "# leading comment") && contains(after, "# trailing comment"),
          "comments survive");
    check(after.size() == 6, "line count unchanged (only the text of one line changed)");

    // Now worker 1 removes its line: only that line disappears.
    check(ecm_worktodo_advance(path, 1, kLine1, WorktodoAction::Remove),
          "advance(worker 1, Remove) rewrote the file");
    after = read_file(path);
    check(!contains(after, kLine1), "worker 1's line is gone");
    check(contains(after, std::string("# ERROR ") + kLine2), "worker 2's marked line stays");
    check(!ecm_worktodo_first_line(path, 1, line), "worker 1 is now empty");
    line.clear();
    check(!ecm_worktodo_first_line(path, 2, line),
          "worker 2 sees no task either (already marked)");

    // Legacy call shape: worker <= 0 ignores sections (whole file = one queue).
    write_file(path, {kLine1, "[Worker #2]", kLine2});
    line.clear();
    check(ecm_worktodo_first_line(path, 0, line) && line == kLine1,
          "worker 0 (legacy) reads the first task line of the whole file", line);

    // A sectionless file behaves exactly as before for worker 1.
    write_file(path, {"# only", kLine1});
    line.clear();
    check(ecm_worktodo_first_line(path, 1, line) && line == kLine1,
          "sectionless file: worker 1 reads the plain line", line);

    std::remove(path.c_str());
    std::remove((path + ".edit.lock").c_str());
    check(ecm_worktodo_read_first_line(path, 1, line, err) == WorktodoReadResult::Error &&
              line.empty() && !err.empty(),
          "shared reader distinguishes a missing worktodo from an empty queue");
}

static void test_list_workers() {
    printf("[3] list_workers\n");
    const std::string path = "worktodo_sections_test.tmp";
    std::vector<uint32_t> workers;
    std::string err;

    write_file(path, {kLine1, "[Worker #2]", kLine2, "[Worker #7]", kLine2});
    check(ecm_worktodo_list_workers(path, workers, err) && workers.size() == 3 &&
              workers[0] == 1 && workers[1] == 2 && workers[2] == 7,
          "sections 1, 2, 7 reported in ascending order");

    write_file(path, {kLine1, kLine2});
    check(ecm_worktodo_list_workers(path, workers, err) && workers.size() == 1 &&
              workers[0] == 1,
          "sectionless file reports worker 1 only");

    write_file(path, {"# nothing to do", "", "[Worker #4]"});
    check(ecm_worktodo_list_workers(path, workers, err) && workers.empty(),
          "headers without task lines report no worker");

    check(!ecm_worktodo_list_workers("does_not_exist.tmp", workers, err) && !err.empty(),
          "missing file -> false + error text");
    std::remove(path.c_str());
    std::remove((path + ".edit.lock").c_str());
}

static void test_stage_selection_and_transition() {
    printf("[4] mixed-stage selection and in-place transition\n");
    const std::string path="worktodo_sections_test.tmp";
    const std::string stage1="ECMSTAGE1=1,2,991,-1,m991_1e6.save,0,0,3";
    const std::string stage2="ECMSTAGE2=1,2,997,-1,m997_1e6.save,10000000,0,3";
    write_file(path,{"# keep",stage2,stage1,"[Worker #2]",stage1});
    std::string line,err;
    check(ecm_worktodo_read_next_line(path,1,{1,0},WorktodoStage::Stage1,line,err)==WorktodoReadResult::Task && line==stage1,
          "Stage1 priority selects later Stage1 row");
    check(ecm_worktodo_read_next_line(path,1,{1,0},WorktodoStage::Stage2,line,err)==WorktodoReadResult::Empty,
          "Stage2 waits while Stage1 is preferred");
    check(ecm_worktodo_read_next_line(path,1,{2,0},WorktodoStage::Stage2,line,err)==WorktodoReadResult::Task && line==stage2,
          "Stage2 priority selects Stage2 row");
    check(ecm_worktodo_read_next_line(path,1,{1,1},WorktodoStage::Any,line,err)==WorktodoReadResult::Task && line==stage2,
          "skip Stage1 leaves Stage1 untouched and falls back to Stage2");
    check(ecm_worktodo_read_next_line(path,1,{2,2},WorktodoStage::Any,line,err)==WorktodoReadResult::Task && line==stage1,
          "skip Stage2 leaves Stage2 untouched and falls back to Stage1");
    EcmStage2Task parsed;
    check(ecm_parse_stage1_line(stage1,parsed,err) && parsed.n==991,
          "ECMSTAGE1 save task parses");
    const auto converted=std::string("ECMSTAGE2=")+stage1.substr(10);
    check(ecm_worktodo_advance(path,1,stage1,WorktodoAction::Replace,converted),
          "later selected row is replaced in place");
    const auto after=read_file(path);
    check(after.size()==5 && after[0]=="# keep" && after[1]==stage2 && after[2]==converted && after[3]=="[Worker #2]" && after[4]==stage1,
          "replacement preserves order, comments and other worker");
    std::remove(path.c_str());
    std::remove((path+".edit.lock").c_str());
}

static void test_toml_priority_sections() {
    const std::string path="worktodo_sections_test.toml";
    write_file(path,{"config_version = 4", "[shared]", "queue_order=\"stage2_first\"",
                     "[gui]", "process_priority=\"high\"", "[worker.1]",
                     "queue_order=\"stage1_first\"", "[worker.2]", "queue_skip=\"stage2\""});
    std::vector<ecm_config::TomlLine> lines;
    check(ecm_config::read_toml(path,lines),"TOML with GUI and worker sections opens");
    const auto value=[](const ecm_config::Entries &entries,const std::string &key) {
        for(const auto &entry:entries)if(entry.first==key)return entry.second;
        return std::string{};
    };
    const auto worker1=ecm_config::cli_entries(lines,1,true);
    const auto worker2=ecm_config::cli_entries(lines,2,true);
    check(value(worker1,"priority")=="1" && value(worker2,"priority")=="2",
          "CLI priority ignores GUI process priority and respects worker overrides");
    check(value(worker2,"skip")=="2","worker 2 skip override remains visible");
    check(value(ecm_config::section_entries(lines,"gui"),"priority")=="high",
          "GUI priority remains available to the GUI");
    std::remove(path.c_str());
}

static void test_example_queue(const char* path) {
    std::ifstream input(path);
    check(input.is_open(), "open example worktodo", path);
    if (!input) return;
    std::map<std::string, std::set<unsigned long>> exponents;
    mpz_t target;
    mpz_init(target);
    bool worker_one = false;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        if (line == "[Worker #1]") {
            worker_one = true;
            continue;
        }
        const auto type = line.substr(0, line.find('='));
        std::string error;
        Ecm2Task direct;
        EcmStage2Task saved;
        Pm1Task pm1;
        unsigned long exponent = 0;
        bool valid = false;
        if (type == "ECM" || type == "ECM2") {
            valid = ecm_parse_ecm2_line(line, direct, error);
            exponent = direct.n;
        } else if (type == "ECMSTAGE1") {
            valid = ecm_parse_stage1_line(line, saved, error);
            exponent = saved.n;
        } else if (type == "Pminus1") {
            valid = ecm_parse_pm1_line(line, pm1, error);
            exponent = pm1.p;
        }
        const auto label = "example " + type + " M" + std::to_string(exponent);
        check(worker_one && valid, label + " under Worker 1", error);
        if (!valid) continue;
        const bool in_range = exponent >= 1500 && exponent <= (type == "Pminus1" ? 20000000 : 500000);
        check(in_range, label + " in sample range");
        if (!in_range) continue;
        check(exponents[type].insert(exponent).second, label + " is distinct");
        // Validate the supplied factors without starting a worker.
        if (type == "Pminus1") valid = ecm_compute_pm1_target(pm1, target, error);
        else if (type == "ECMSTAGE1") valid = ecm_compute_stage2_n(saved, target, error);
        else valid = ecm_compute_ecm2_n(direct, target, error);
        check(valid, label + " known factors", error);
    }
    mpz_clear(target);
    check(input.eof(), "read complete example queue");
    for (const std::string type : {"ECM", "ECM2", "ECMSTAGE1", "Pminus1"})
        check(exponents[type].size() >= 2, type + " has multiple example exponents");
}

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_header_syntax();
    if (argc == 2) test_example_queue(argv[1]);
    {
        const std::string id(32, '1');
        Ecm2Task direct;
        EcmStage2Task task;
        std::string err, updated;
        check(ecm_parse_ecm2_line("ECM2=" + id + ",fft2=64K,1,2,127,-1,50000,0,4", direct, err) &&
              direct.aid == id && direct.fft_hint == "fft2=64K" && direct.n == 127,
              "ECM2 keeps an FFT hint separate from the ID", err);
        check(ecm_parse_ecm2_line("ECM=FFT=unknown,1,2,127,-1,50000", direct, err) &&
              direct.aid.empty() && direct.fft_hint == "FFT=unknown",
              "FFT hints are opaque, including legacy FFT=", err);
        const auto saved = "ECMSTAGE1=" + id + ",FFT2=64K,1,2,127,-1,\"x_50000.save\",0,0,4";
        check(ecm_parse_stage1_line(saved, task, err) && task.n == 127 && task.aid == id &&
              task.fft_hint == "FFT2=64K" && task.save_name == "x_50000.save",
              "Stage1 locates the save name after ID and FFT2", err);
        check(ecm_rewrite_stage2_save(saved, "new_50000.save", updated, err) &&
              updated.find("FFT2=64K,1,2,127,-1,") != updated.npos &&
              updated.find("new_50000.save") != updated.npos,
              "renaming the save preserves the FFT2 hint", err);
        const std::string csv = R"(ECMSTAGE2=FFT2=2M,1,2,127,-1,  "x, ""y"".save"  ,0,1,4,"7,11")";
        check(ecm_rewrite_stage2_save(csv, "a, \"b\".save", updated, err) &&
              updated == R"(ECMSTAGE2=FFT2=2M,1,2,127,-1,  "a, ""b"".save"  ,0,1,4,"7,11")",
              "save rewrite preserves spaces, FFT hint and quoted factors", err);
        check(ecm_rewrite_stage2_range(csv, 2, 3, updated, err) &&
              updated == R"(ECMSTAGE2=FFT2=2M,1,2,127,-1,  "x, ""y"".save"  ,0,2,3,"7,11")",
              "range rewrite skips escaped quotes and preserves other fields", err);
        check(!ecm_rewrite_stage2_range("ECMSTAGE2=1,2,127,-1,\"unfinished,0,1,4",
                                        2, 3, updated, err),
              "range rewrite rejects unfinished quoted field", err);
        check(ecm_parse_stage2_line("ECMSTAGE2=FFT2=2M,1,2,127,-1,\"a.save\",0,0,4",task,err) &&
              task.aid.empty() && task.fft_hint == "FFT2=2M" && task.n == 127,
              "Stage2 never interprets a lone FFT2 hint as the ID", err);
        ecm_prpcf::Assignment prp;
        check(ecm_prpcf::parse_assignment("PRPDC=" + id + ",FFT2=192K,1,2,127,-1,72,1,3,5,\"23\"",prp,err) &&
              prp.aid==id && prp.fft_hint=="FFT2=192K" && prp.dc && prp.p==127 && prp.factors.size()==1,
              "PRPDC ID and FFT2 do not displace the base, residue type or factors", err);
    }
    {
        const std::string id(32, '1');
        const auto line = "Pminus1=" + id + ",FFT2=128K,1,2,127,-1,5e4, 0 ,72.5,\"7,23\"";
        Pm1Task task;
        std::string error;
        check(ecm_parse_pm1_line(line, task, error) && task.aid == id && task.p == 127 &&
              task.b1 == 50000 && task.b2 == 0 && task.factors.size() == 2,
              "Pminus1 accepts a numeric AID and FFT hint", error);
        check(pm1_handoff_line(task, 1234) == "Pminus1=" + id + ",FFT2=128K,1,2,127,-1,5e4, 1234 ,72.5,\"7,23\"",
              "derived B2 only replaces the bound after FFT2 and AID");
        check(ecm_parse_pm1_line("Pminus1=N/A,FFT2=64K,1,2,127,-1,1000,0", task,error) && task.aid.empty(),
              "Pminus1 recognizes N/A before FFT2");
        check(!ecm_parse_pm1_line("Pminus1=FFT2=,1,2,127,-1,1000,0",task,error) &&
              !ecm_parse_pm1_line("Pfactor=1,2,127,-1,67,1.5",task,error),
              "malformed FFT hints and unconverted Pfactor cannot run locally");
    }
    test_worker_spacing();
    test_first_line_and_advance();
    test_list_workers();
    test_stage_selection_and_transition();
    test_toml_priority_sections();
    printf("\npassed: %d   failed: %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
