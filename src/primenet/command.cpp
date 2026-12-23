#include "client.h"
#include "registration.h"
#include "io/exclusive_lease.h"
#include <csignal>
#include <fstream>
#include <iostream>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace primenet {
namespace {
constexpr const char help[] =
    R"(PrimeNet v5. Default transport: simulation. Explicit https mode contacts PrimeNet.
ecm primenet <command> [--config ecm.toml] [--output FILE]
  setup [--user USER --computer COMPUTER] [--user-id LOGIN] [--transport simulation|https]
       --user names results. --user-id selects the PrimeNet login (defaults to --user).
       Enable and take an initial snapshot. Automatic HTTPS mode can register and fetch work.
  preview [--worker 1] [--input FILE | --source worktodo]
      Inspect ECM, ECM stages, PRP, PRPDC, Pminus1 and Pfactor locally. Default input is stdin.
  register                                 register and synchronize preferences only
  fetch --worker N                         request at most one assignment, no result upload
  progress --worker N [--include-existing prpcf]
       Update progress only. Including assigned PRPCF queue entries can transfer them
       to this computer under the same PrimeNet account.
  retry-prp --worker N --exponent P [--fft-length L]
       Verify a rejected PRPCF assignment. Supply L only for a missing, independently verified FFT length.
  proofs                                   retry pending proof files only, even during backoff
  assignments --worker N                   list server assignments without fetching new work
  sync                                     one cycle
  communicate --actions sync,computer,preferences,progress,reconcile
                                           run only the selected comma-separated actions
  run [--interval 60]                      periodic sync (local scans only in manual mode)
  recover                                 reconcile assignments and run normal sync
  status                                  last local status
  history --from UTC --to UTC [--confirm TOKEN]
       Preview first. Historic submissions are discouraged. UTC format YYYY-MM-DDTHH:MM:SSZ.
)";
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }

// Watch before scanning so a publication racing a sync wakes the next cycle.
using Stamps = std::map<std::string, std::pair<uintmax_t, fs::file_time_type>>;
Stamps stamps(const std::set<std::string> &files) {
    Stamps result;
    for (const auto &path : files) {
        auto file = fs::u8path(path);
        std::error_code error;
        auto size = fs::file_size(file, error);
        result.emplace(path, std::make_pair(size, fs::last_write_time(file, error)));
    }
    return result;
}

void run(const fs::path &path, unsigned interval, unsigned parent, const std::string &expected,
         const fs::path &program_dir) {
    require(interval >= 1 && interval <= 86400, "interval must be 1..86400 seconds");
    Config initial(path, program_dir);
    initial.check_enabled();
    require(expected.empty() || initial.options.transport == expected,
            "PrimeNet transport changed; reload settings");
    fs::create_directories(initial.dir);
    ecm_io::ExclusiveLease lease(initial.dir / "runner");
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
#ifdef _WIN32
    struct Handle {
        HANDLE h;
        ~Handle() {
            if (h)
                CloseHandle(h);
        }
        bool signalled() const { return h && WaitForSingleObject(h, 0) != WAIT_TIMEOUT; }
    };
    Handle owner{parent ? OpenProcess(SYNCHRONIZE, FALSE, parent) : nullptr};
    require(!parent || owner.h, "GUI process unavailable");
    auto name = L"Local\\ECM_ELF_PrimeNet_" + std::to_wstring(GetCurrentProcessId());
    Handle event{CreateEventW(nullptr, TRUE, FALSE, name.c_str())};
    require(event.h != nullptr, "cannot create stop event");
    auto finished = [&]() { return stopped || owner.signalled() || event.signalled(); };
#else
    require(!parent, "parent tracking requires Windows");
    auto finished = []() { return stopped != 0; };
#endif
    std::set<std::string> controls{initial.path.u8string()};
    if (!initial.live())
        controls.insert((initial.dir / "mock.json").u8string());
    unsigned failures = 0;
    while (!finished()) {
        Stamps before;
        auto settings = stamps(controls);
        std::set<std::string> files;
        try {
            Config c(path, program_dir);
            if (!c.options.enabled || c.options.transport != initial.options.transport)
                break;
            if (c.options.auto_upload)
                files = c.files;
            c.stop_requested = finished;
            before = stamps(files);
            // A PRP result is published before its worktodo entry is removed.
            // If the scan landed between these writes, wake on that removal.
            // Do not let our own ordinary fetches drive the polling rate.
            std::set<std::string> queues;
            if (c.options.auto_upload)
                for (const auto &w : c.workers)
                    queues.insert(w.queue);
            auto queue_stamps = stamps(queues);
            auto summary = synchronize(c, Operation::background);
            if (count(summary.get("outbox"), "ready")) {
                files.insert(queues.begin(), queues.end());
                before.insert(queue_stamps.begin(), queue_stamps.end());
            }
            // Ignore our own last_sync_utc write when waiting for new work.
            if (c.toml.get("primenet", "last_sync_utc") != c.options.last_sync_utc)
                settings = stamps(controls);
            failures = 0;
        } catch (const std::exception &e) {
            if (finished())
                break;
            std::cerr << "PrimeNet: " << e.what() << std::endl;
            if (dynamic_cast<const AccountMismatch *>(&e))
                throw;
            if (auto denied = dynamic_cast<const Denied *>(&e); denied && denied->stop())
                throw;
            failures = std::min(failures + 1, 8u);
        }
        unsigned delay = failures ? std::min(3600u, interval << failures) : interval;
        for (unsigned i = 0; i < delay * 4 && !finished(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if (i % 4 == 3 &&
                (stamps(controls) != settings || (!failures && !files.empty() && stamps(files) != before)))
                break;
        }
    }
}

Json setup(const fs::path &path, Fields &args, const fs::path &program_dir) {
    ecm_config::TomlFile file;
    std::string err;
    if (fs::exists(path)) {
        if (!file.load(path.u8string(), err))
            throw Failure(err);
    } else
        file.reset(path.u8string());
    for (auto name : {"user", "computer"}) {
        std::string value = args[name];
        if (value.empty()) {
            auto old = file.get("shared", name);
            std::cerr << "[shared] " << name << " [" << old << "] ";
            require(bool(std::getline(std::cin, value)), "setup cancelled");
            if (value.empty())
                value = old;
        }
        require(!trim(value).empty(), "user and computer are required");
        file.set("shared", name, trim(value));
    }
    if (args.count("user-id")) {
        file.set("primenet", "user_id", trim(args.at("user-id")));
    } else if (args.at("user").empty() || args.at("computer").empty()) {
        std::cerr << "[primenet] user_id (login ID, Enter keeps current or uses [shared].user): ";
        std::string login;
        if (!std::getline(std::cin, login) && !std::cin.eof())
            throw Failure("setup cancelled");
        if (!trim(login).empty())
            file.set("primenet", "user_id", trim(login));
    }
    if (args.count("transport")) {
        const auto &mode = args.at("transport");
        require(mode == "https" || mode == "simulation", "transport must be simulation or https");
        if (file.get("primenet", "transport", "simulation") != mode)
            file.set("primenet", "last_sync_utc", "");
        file.set("primenet", "transport", mode);
    }
    check_registration(file);
    file.set("primenet", "enabled", "true");
    if (!file.save(err))
        throw Failure(err);
    Config c(path, program_dir);
    return synchronize(c, Operation::background);
}
} // namespace
} // namespace primenet
int ecm_primenet_main(int argc, char **argv, const std::string &directory) {
    using namespace primenet;
    fs::path output;
    auto emit = [&](const Json &result) {
        if (output.empty())
            std::cout << result.dump() << std::endl;
        else
            save(output, result);
    };
    try {
        if (argc < 3 || std::string(argv[2]) == "--help" || std::string(argv[2]) == "help") {
            std::cout << help;
            return 0;
        }
        const std::string cmd = argv[2];
        Fields args;
#ifdef _WIN32
        int wideCount = 0;
        std::unique_ptr<wchar_t *, decltype(&LocalFree)> wide(
            CommandLineToArgvW(GetCommandLineW(), &wideCount), LocalFree);
        require(wide && wideCount == argc, "invalid command line");
#endif
        for (int i = 3; i < argc; i += 2) {
            std::string name = argv[i];
            require(i + 1 < argc && name.rfind("--", 0) == 0, "expected --option value");
            name.erase(0, 2);
            static const std::set<std::string> known = {
                "config",    "output",           "user",       "user-id",   "computer", "input", "source",
                "worker",    "interval",         "parent-pid", "from",      "to",       "confirm",
                "transport", "include-existing", "exponent",   "fft-length", "actions"};
            require(known.count(name) && !args.count(name), "unknown or duplicate option: " + name);
#ifdef _WIN32
            args[name] = fs::path(wide.get()[i + 1]).u8string();
#else
            args[name] = argv[i + 1];
#endif
        }
        auto number = [&](const std::string &key, unsigned fallback) {
            if (!args.count(key))
                return fallback;
            const auto value = integer(args[key], key);
            require(value <= UINT32_MAX, "integer out of range");
            return unsigned(value);
        };
        const auto path =
            args.count("config") ? fs::u8path(args["config"]) : fs::u8path(directory) / "ecm.toml";
        const auto program_dir = fs::u8path(directory);
        require((cmd == "communicate") == bool(args.count("actions")),
                "communicate requires --actions and only communicate accepts it");
        if (args.count("user-id"))
            require(cmd == "setup", "--user-id is only supported by setup");
        if (args.count("source"))
            require(cmd == "preview" && args.at("source") == "worktodo" && !args.count("input"),
                    "--source worktodo requires preview without --input");
        if (args.count("fft-length"))
            require(cmd == "retry-prp", "--fft-length requires retry-prp");
        if (args.count("exponent"))
            require(cmd == "retry-prp", "--exponent requires retry-prp");
        if (args.count("include-existing"))
            require(cmd == "progress" && args.at("include-existing") == "prpcf",
                    "--include-existing prpcf is only supported by progress");
        output = fs::u8path(args["output"]);
        if (cmd == "setup")
            emit(setup(path, args, program_dir));
        else if (cmd == "run")
            run(path, number("interval", 60), number("parent-pid", 0), args["transport"], program_dir);
        else {
            Config c(path, program_dir);
            require(!args.count("transport") || c.options.transport == args.at("transport"),
                    "PrimeNet transport changed; reload settings");
            if (cmd == "communicate") {
                const auto &list = args.at("actions");
                require(!list.empty() && list.back() != ',', "missing communication action");
                Communication actions;
                std::istringstream input(list);
                for (std::string item; std::getline(input, item, ',');) {
                    if (item == "sync")
                        actions.routine = true;
                    else if (item == "computer")
                        actions.computer = true;
                    else if (item == "preferences")
                        actions.preferences = true;
                    else if (item == "progress")
                        actions.progress = true;
                    else if (item == "reconcile")
                        actions.reconcile = true;
                    else
                        throw Failure("unknown communication action");
                }
                emit(synchronize(c, Operation::communicate, 0, 0, 0, actions));
            } else if (cmd == "status")
                emit(status(c));
            else if (cmd == "preview") {
                auto &w = c.worker(number("worker", 1));
                const bool queue = args.count("source") != 0;
                if (queue || args.count("input")) {
                    std::ifstream file(fs::u8path(queue ? w.queue : args.at("input")));
                    require(bool(file), "cannot open input file");
                    emit(preview(c, w, file, queue));
                } else
                    emit(preview(c, w, std::cin));
            } else if (cmd == "history")
                emit(history(c, {args["from"], args["to"], args["confirm"]}));
            else if (cmd == "retry-prp") {
                const auto n = number("worker", 0), exponent = number("exponent", 0);
                require(n && n <= c.workers.size() && exponent >= 3, "specify --worker and --exponent");
                emit(synchronize(c, Operation::retry_prp, int(n), unsigned(exponent),
                                 unsigned(number("fft-length", 0))));
            } else if (cmd == "proofs")
                emit(synchronize(c, Operation::proofs));
            else if (cmd == "sync" || cmd == "recover" || cmd == "register")
                emit(synchronize(c, cmd == "recover"    ? Operation::recover
                                    : cmd == "register" ? Operation::registration
                                                        : Operation::sync));
            else if (cmd == "fetch" || cmd == "progress" || cmd == "assignments") {
                const auto n = number("worker", 0);
                require(n && n <= c.workers.size(), "specify a valid --worker");
                const auto operation = cmd == "fetch"                   ? Operation::fetch
                                       : cmd == "assignments"           ? Operation::assignments
                                       : args.count("include-existing") ? Operation::adopt_prp
                                                                        : Operation::progress;
                emit(synchronize(c, operation, int(n)));
            } else
                throw Failure("unknown command: " + cmd);
        }
        return 0;
    } catch (const std::exception &e) {
        auto error = object();
        error.set("error", str(e.what()));
        try {
            emit(error);
        } catch (...) {
            std::cerr << error.dump() << std::endl;
        }
        return 1;
    }
}
