#include <cstring>
#include <memory>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#else
#include <sys/stat.h>
#endif
#include "io/files.h"
#include "io/exclusive_lease.h"
#include "io/tune_file.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace ecm_io {
uint64_t fingerprint(const std::string& bytes) {
    uint64_t value = 14695981039346656037ull;
    for (unsigned char c : bytes) {
        value ^= c;
        value *= 1099511628211ull;
    }
    return value;
}

struct FileLock::State {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

std::string file_identity(const std::filesystem::path& name) {
    std::error_code error;
    // Resolve existing directory aliases before removing '..': a symlink's
    // parent may differ from the lexical parent of the spelling supplied.
    const auto absolute = std::filesystem::absolute(name);
    const auto status = std::filesystem::symlink_status(absolute, error);
    if (error && error != std::errc::no_such_file_or_directory)
        throw std::runtime_error("cannot inspect writer identity: " + name.u8string() + ": " +
                                 error.message());
    if (std::filesystem::is_symlink(status))
        throw std::runtime_error("writer target is a symbolic link; use its actual path: " +
                                 name.u8string());
    if (std::filesystem::is_regular_file(status)) {
        const auto links = std::filesystem::hard_link_count(absolute, error);
        if (error || links > 1)
            throw std::runtime_error("cannot establish unique writer identity (hard link or "
                                     "inaccessible attributes): " +
                                     name.u8string());
    }
    return std::filesystem::weakly_canonical(absolute).u8string();
}

bool file_identity_less(const std::string& first, const std::string& second) {
#ifdef _WIN32
    // A missing leaf retains its original spelling in weakly_canonical.
    // Use the same case-insensitive order for fresh and existing resources.
    const auto a = std::filesystem::u8path(first).wstring();
    const auto b = std::filesystem::u8path(second).wstring();
    const auto compared =
        CompareStringOrdinal(a.c_str(), int(a.size()), b.c_str(), int(b.size()), TRUE);
    if (!compared)
        throw std::runtime_error("cannot compare writer identities");
    return compared == CSTR_LESS_THAN;
#else
    return first < second;
#endif
}

bool same_file_resource(const std::filesystem::path& first, const std::filesystem::path& second) {
    if (first.empty() || second.empty())
        return false;
    const auto a = file_identity(first), b = file_identity(second);
    return !file_identity_less(a, b) && !file_identity_less(b, a);
}

FileLock::FileLock(const std::string& name, FileLockDomain domain, uint32_t wait_ms) {
    auto state = std::make_unique<State>();
    const auto resource = file_identity(std::filesystem::u8path(name));
    const auto path = std::filesystem::u8path(
        resource + (domain == FileLockDomain::QueueEdit ? ".edit.lock" : ".publish.lock"));
    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::milliseconds(wait_ms);
    unsigned long system_error = 0;
    for (;;) {
#ifdef _WIN32
        state->handle =
            CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (state->handle != INVALID_HANDLE_VALUE) {
            state_ = state.release();
            return;
        }
        system_error = GetLastError();
        const bool busy =
            system_error == ERROR_SHARING_VIOLATION || system_error == ERROR_LOCK_VIOLATION;
        // A zero-access metadata observer can keep a DELETE_ON_CLOSE marker
        // delete-pending after its writer closes. Windows reports ACCESS_DENIED
        // until that observer closes; retry within the same bounded budget.
        const bool retryable = busy || system_error == ERROR_ACCESS_DENIED;
#else
        state->fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0600);
        if (state->fd >= 0 && ::flock(state->fd, LOCK_EX | LOCK_NB) == 0) {
            state_ = state.release();
            return;
        }
        system_error = errno;
        const bool busy =
            system_error == EWOULDBLOCK || system_error == EAGAIN || system_error == EINTR;
        const bool retryable = busy;
        if (state->fd >= 0)
            ::close(state->fd);
#endif
        const auto now = std::chrono::steady_clock::now();
        if (!retryable || now >= deadline) {
            const auto waited =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - begin).count();
            throw std::runtime_error(
                std::string(busy ? "writer lock busy: " : "cannot open writer lock: ") + resource +
                "; waited_ms=" + std::to_string(waited) +
                "; system_error=" + std::to_string(system_error));
        }
        std::this_thread::sleep_for(
            (std::min)(std::chrono::milliseconds(50),
                       std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)));
    }
}

FileLock::~FileLock() {
    if (!state_)
        return;
#ifdef _WIN32
    CloseHandle(state_->handle);
#else
    ::flock(state_->fd, LOCK_UN);
    ::close(state_->fd);
#endif
    delete state_;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot read file: " + path.u8string());
    std::ostringstream out;
    out << in.rdbuf();
    if (in.bad())
        throw std::runtime_error("incomplete read: " + path.u8string());
    return out.str();
}

std::optional<std::string> read_tune_file(const std::filesystem::path& path) {
    if (path.empty()) return std::nullopt;
    const auto too_large = [&] {
        return std::runtime_error("tune file exceeds 64 MiB: " + path.u8string());
    };
#ifdef _WIN32
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        const auto error = GetLastError();
        if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return std::nullopt;
        throw std::runtime_error("cannot open tune file: " + path.u8string() +
                                 "; system_error=" + std::to_string(error));
    }
    const std::unique_ptr<void, decltype(&CloseHandle)> guard(file, CloseHandle);
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size))
        throw std::runtime_error("cannot size tune file: " + path.u8string());
    if (size.QuadPart < 0 || static_cast<uint64_t>(size.QuadPart) > tune_file_limit) throw too_large();
    std::string bytes(static_cast<size_t>(size.QuadPart), '\0');
    if (!bytes.empty()) {
        DWORD count = 0;
        if (!ReadFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &count, nullptr) || count != bytes.size())
            throw std::runtime_error("incomplete tune file read: " + path.u8string());
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ENOENT) return std::nullopt;
        throw std::runtime_error("cannot open tune file: " + path.u8string() +
                                 "; system_error=" + std::to_string(errno));
    }
    struct CloseFd { int fd; ~CloseFd() { ::close(fd); } } guard{fd};
    struct stat info{};
    if (::fstat(fd, &info) || !S_ISREG(info.st_mode))
        throw std::runtime_error("cannot size tune file: " + path.u8string());
    if (info.st_size < 0 || static_cast<uint64_t>(info.st_size) > tune_file_limit) throw too_large();
    std::string bytes(static_cast<size_t>(info.st_size), '\0');
    for (size_t at = 0; at < bytes.size();) {
        const auto count = ::read(fd, bytes.data() + at, bytes.size() - at);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("incomplete tune file read: " + path.u8string());
        at += static_cast<size_t>(count);
    }
#endif
    return bytes;
}

TuneFileWriter::TuneFileWriter(const std::filesystem::path& path)
    : path_([&] {
        if (path.empty()) throw std::invalid_argument("empty tune file path");
        const auto target = std::filesystem::u8path(file_identity(path));
        if (!target.parent_path().empty()) std::filesystem::create_directories(target.parent_path());
        return target;
    }()), lock_(path_.u8string()) {}

void TuneFileWriter::write(const std::string& bytes) const {
    if (bytes.size() > tune_file_limit)
        throw std::runtime_error("tune file exceeds 64 MiB: " + path_.u8string());
    write_atomic(path_, bytes);
}

void write_atomic(const std::filesystem::path& path, const std::string& bytes,
                  const std::string& suffix) {
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());
    auto temp = path;
    temp += suffix;
#ifdef _WIN32
    HANDLE f = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot create temporary file: " + temp.u8string());
    bool ok = true;
    size_t at = 0;
    while (at < bytes.size()) {
        DWORD written = 0;
        const DWORD size =
            static_cast<DWORD>((std::min)(bytes.size() - at, size_t(16 * 1024 * 1024)));
        if (!WriteFile(f, bytes.data() + at, size, &written, nullptr) || written != size) {
            ok = false;
            break;
        }
        at += written;
    }
    // A visible destination must already contain a complete, flushed snapshot.
    ok = ok && FlushFileBuffers(f);
    CloseHandle(f);
    if (!ok || !ecm_replace_file(temp, path))
        throw std::runtime_error("cannot flush/publish file: " + path.u8string());
#else
    const int fd = ::open(temp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0)
        throw std::runtime_error("cannot create temporary file: " + temp.string());
    size_t at = 0;
    bool ok = true;
    while (at < bytes.size()) {
        const auto n = ::write(fd, bytes.data() + at, bytes.size() - at);
        if (n <= 0) {
            ok = false;
            break;
        }
        at += size_t(n);
    }
    ok = ok && ::fsync(fd) == 0;
    ::close(fd);
    if (!ok || !ecm_replace_file(temp, path))
        throw std::runtime_error("cannot flush/publish file: " + path.string());
    sync_publication_directory(path);
#endif
}

static void append_file(const std::filesystem::path& path, std::string_view bytes,
                        [[maybe_unused]] unsigned mode) {
#ifdef _WIN32
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot open save for append: " + path.u8string() +
                                 "; system_error=" + std::to_string(GetLastError()));
    LARGE_INTEGER offset{};
    bool ok = SetFilePointerEx(handle, offset, nullptr, FILE_END);
    while (ok && !bytes.empty()) {
        DWORD written = 0;
        const auto chunk = static_cast<DWORD>((std::min)(bytes.size(), size_t(16 * 1024 * 1024)));
        ok = WriteFile(handle, bytes.data(), chunk, &written, nullptr) && written == chunk;
        if (ok) bytes.remove_prefix(written);
    }
    ok = ok && FlushFileBuffers(handle);
    const auto error = ok ? 0 : GetLastError();
    CloseHandle(handle);
#else
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC, mode);
    if (fd < 0)
        throw std::runtime_error("cannot open save for append: " + path.string() +
                                 "; system_error=" + std::to_string(errno));
    bool ok = true;
    while (!bytes.empty()) {
        const auto n = ::write(fd, bytes.data(), (std::min)(bytes.size(), size_t(16 * 1024 * 1024)));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ok = false; break; }
        bytes.remove_prefix(size_t(n));
    }
    ok = ok && ::fsync(fd) == 0;
    const auto error = ok ? 0 : errno;
    ::close(fd);
#endif
    if (!ok) throw std::runtime_error("cannot append/flush save: " + path.u8string() +
                                      "; system_error=" + std::to_string(error));
}

void append_durable(const std::filesystem::path& path, std::string_view bytes) {
    append_file(path, bytes, 0600);
    sync_publication_directory(path);
}

void append_durable_line(const std::filesystem::path& path, std::string_view text) {
    std::string bytes;
    const bool exists = std::filesystem::exists(path);
    if (exists && std::filesystem::file_size(path)) {
        std::ifstream tail(path, std::ios::binary);
        tail.seekg(-1, std::ios::end);
        char last;
        if (!tail.get(last)) throw std::runtime_error("cannot inspect append tail: " + path.u8string());
        if (last != '\n') bytes += '\n';
    }
    bytes.append(text);
    bytes += '\n';
    append_file(path, bytes, 0666);
    if (!exists) sync_publication_directory(path);
}

void sync_publication_directory(const std::filesystem::path& path) {
#ifdef _WIN32
    (void)path; // ecm_replace_file uses MOVEFILE_WRITE_THROUGH.
#else
    // POSIX durability also requires persisting the directory entry after rename.
    const auto parent =
        path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path();
    const int dir = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
    if (dir < 0)
        throw PublicationUncertain("cannot open publication directory after replacement: " +
                                   parent.string());
    const bool durable = ::fsync(dir) == 0;
    ::close(dir);
    if (!durable)
        throw PublicationUncertain("cannot flush publication directory after replacement: " +
                                   parent.string());
#endif
}

} // namespace ecm_io

// A scanner or reader without delete sharing can briefly block atomic rename.
// Bound retries; permanent access errors must still preserve the pending file.
bool ecm_replace_file(const std::filesystem::path& source, const std::filesystem::path& target) {
#ifdef _WIN32
    const auto deadline = GetTickCount64() + 500;
    for (;;) {
        if (MoveFileExW(source.c_str(), target.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            return true;
        const auto error = GetLastError();
        if ((error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION &&
             error != ERROR_LOCK_VIOLATION) ||
            GetTickCount64() >= deadline) {
            SetLastError(error);
            return false;
        }
        Sleep(5);
    }
#else
    std::error_code error;
    std::filesystem::rename(source, target, error);
    return !error;
#endif
}

namespace {

std::string g_work_dir;

bool is_absolute_path(const char* path) {
    if (path == nullptr || path[0] == '\0') {
        return false;
    }
#ifdef _WIN32
    if ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) {
        return path[1] == ':' && (path[2] == '\\' || path[2] == '/');
    }
#endif
    return path[0] == '/';
}

void trim_trailing_slashes(std::string& s) {
    while (!s.empty() && (s.back() == '/' || s.back() == '\\')) {
        s.pop_back();
    }
}

} // namespace

void ecm_io::set_work_dir(const char* dir) {
    if (dir == nullptr || dir[0] == '\0') {
        g_work_dir.clear();
        return;
    }
    g_work_dir = dir;
    trim_trailing_slashes(g_work_dir);
}

const char* ecm_io::work_dir() { return g_work_dir.c_str(); }

std::string ecm_io::resolve_data_path(const char* path) {
    if (path == nullptr || path[0] == '\0') {
        return {};
    }
    if (is_absolute_path(path)) {
        return path;
    }
    if (g_work_dir.empty()) {
        return path;
    }
    return g_work_dir + "/" + path;
}

bool ecm_io::ensure_parent_dir(const char* filepath) {
    if (filepath == nullptr || filepath[0] == '\0') {
        return false;
    }
    std::string parent;
    const char* slash = std::strrchr(filepath, '/');
#ifdef _WIN32
    const char* bslash = std::strrchr(filepath, '\\');
    if (bslash != nullptr && (slash == nullptr || bslash > slash)) {
        slash = bslash;
    }
#endif
    if (slash == nullptr || slash == filepath) {
        return true;
    }
    parent.assign(filepath, slash);
    if (parent.empty()) {
        return true;
    }

    std::string built;
    size_t i = 0;
    if (parent.size() >= 2 && parent[1] == ':') {
        built = parent.substr(0, 2);
        i = 2;
    } else if (!parent.empty() && parent[0] == '/') {
        built = "/";
        i = 1;
    }

    while (i < parent.size()) {
        while (i < parent.size() && (parent[i] == '/' || parent[i] == '\\')) {
            ++i;
        }
        if (i >= parent.size()) {
            break;
        }
        size_t j = i;
        while (j < parent.size() && parent[j] != '/' && parent[j] != '\\') {
            ++j;
        }
        if (!built.empty() && built.back() != '/') {
            built.push_back('/');
        }
        built.append(parent, i, j - i);
#ifdef _WIN32
        _mkdir(built.c_str());
#else
        mkdir(built.c_str(), 0755);
#endif
        i = j;
    }
    return true;
}

#ifndef _WIN32
namespace {
// OFD locks conflict with legacy F_SETLK owners and survive unrelated
// closes of the same file within this process. Keep the legacy fallback.
bool lock_section(int fd, short type, off_t offset) {
    struct flock range{};
    range.l_type = type;
    range.l_whence = SEEK_SET;
    range.l_start = offset;
    range.l_len = 1;
#ifdef F_OFD_SETLK
    if (::fcntl(fd, F_OFD_SETLK, &range) == 0) return true;
    if (errno != EINVAL) return false;
#endif
    return ::fcntl(fd, F_SETLK, &range) == 0;
}
} // namespace
#endif

namespace ecm_io {
struct ExclusiveLease::State {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~State() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
#else
    int fd = -1;
    ~State() { if (fd >= 0) ::close(fd); }
#endif
};

bool ExclusiveLease::try_open(std::filesystem::path marker, Kind kind) {
    if (state_) throw std::logic_error("exclusive lease already held");
    auto state = std::make_unique<State>();
#ifdef _WIN32
    // Share mode zero excludes both old byte-lock users and new owners.
    // Never delete by path after unlocking: a successor may already own it.
    (void)kind;
    // New markers are disposable from the instant they exist, even if
    // the process is terminated before the first instruction after open.
    state->handle = CreateFileW(marker.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (state->handle != INVALID_HANDLE_VALUE) {
        state_ = state.release();
        return true;
    }
    if (GetLastError() != ERROR_FILE_EXISTS) return false;
    // A pre-existing path might be a legacy marker or unrelated data.
    state->handle = CreateFileW(marker.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0,
                                nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (state->handle == INVALID_HANDLE_VALUE) return false;
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(state->handle, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        info.nNumberOfLinks != 1 || info.nFileSizeHigh || info.nFileSizeLow)
        throw std::runtime_error("unsafe exclusive lock carrier: " + marker.u8string());
    // Set the disposition only after validating the actual opened object.
    // Process termination also closes this non-inheritable handle.
    FILE_DISPOSITION_INFO disposition{TRUE};
    if (!SetFileInformationByHandle(state->handle, FileDispositionInfo, &disposition, sizeof(disposition)))
        throw std::runtime_error("cannot arm exclusive lock cleanup: " + marker.u8string());
#else
    // Keep the inode stable. Unlinking it could split a waiting old owner
    // and a new opener across two independent locks.
    state->fd = ::open(marker.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (state->fd < 0) return false;
    struct stat info{};
    if (::fstat(state->fd, &info) || !S_ISREG(info.st_mode) || info.st_nlink != 1 || info.st_size)
        throw std::runtime_error("unsafe exclusive lock carrier: " + marker.u8string());
    if (kind == Kind::Task) {
        if (!lock_section(state->fd, F_WRLCK, 0)) return false;
    } else if (::flock(state->fd, LOCK_EX | LOCK_NB)) return false;
#endif
    state_ = state.release();
    return true;
}

void ExclusiveLease::acquire(const std::filesystem::path& resource) {
    auto marker = std::filesystem::u8path(file_identity(resource));
    marker += ".owner.lock";
    if (!try_open(marker, Kind::Task))
        throw std::runtime_error("task already owned or ownership lock inaccessible: " + marker.u8string());
}

bool ExclusiveLease::try_checkpoint(const std::filesystem::path& checkpoint, bool fail_on_error) {
    auto marker = checkpoint;
    marker += ".lock";
    if (try_open(marker, Kind::Checkpoint)) {
        checkpoint_ = checkpoint.string();
        return true;
    }
    if (fail_on_error) {
#ifdef _WIN32
        const auto code = GetLastError();
        if (code != ERROR_SHARING_VIOLATION &&
            !(code == ERROR_ACCESS_DENIED && std::filesystem::is_regular_file(marker)))
#else
        if (errno != EWOULDBLOCK && errno != EAGAIN)
#endif
            throw std::runtime_error("cannot open checkpoint lock: " + marker.u8string());
    }
    return false;
}

void ExclusiveLease::release() noexcept {
    checkpoint_.clear();
    delete state_;
    state_ = nullptr;
}
} // namespace ecm_io

namespace ecm_queue {
struct OwnerLease::State {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

OwnerLease::OwnerLease(const std::string& queue, int worker, const char* suffix) {
    acquire(queue, worker, suffix);
}

OwnerLease::~OwnerLease() { release(); }

void OwnerLease::acquire(const std::string& queue, int worker, const char* suffix) {
    if (!try_acquire(queue, worker, suffix))
        throw std::runtime_error("queue worker already owned or ownership lock inaccessible: " + queue +
                                 " worker=" + std::to_string(worker));
}

bool OwnerLease::try_acquire(const std::string& queue, int worker, const char* suffix) {
    auto incoming = std::make_unique<State>();
    auto* state = incoming.get();
    if (state_)
        throw std::runtime_error("queue lease already held");
    if (worker < 0 || worker > 1000000)
        throw std::runtime_error("invalid queue worker");
    auto path = std::filesystem::weakly_canonical(
        std::filesystem::absolute(std::filesystem::u8path(queue)));
    if (path.empty() || !std::filesystem::is_directory(path.parent_path()))
        throw std::runtime_error("queue directory does not exist");
#ifdef _WIN32
    // Hard links do not provide a stable name across atomic queue rewrites.
    HANDLE input = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, 0, nullptr);
    if (input != INVALID_HANDLE_VALUE) {
        BY_HANDLE_FILE_INFORMATION info{};
        const bool ambiguous = !GetFileInformationByHandle(input, &info) || info.nNumberOfLinks > 1;
        CloseHandle(input);
        if (ambiguous)
            throw std::runtime_error("cannot establish unique queue identity (hard "
                                     "link or inaccessible attributes)");
    }
    path += suffix;
    state->handle =
        CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                    nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (state->handle != INVALID_HANDLE_VALUE) {
        OVERLAPPED gate{};
        const DWORD flags = LOCKFILE_FAIL_IMMEDIATELY | (worker == 0 ? LOCKFILE_EXCLUSIVE_LOCK : 0);
        if (LockFileEx(state->handle, flags, 0, 1, 0, &gate)) {
            if (worker == 0) {
                state_ = incoming.release();
                return true;
            }
            OVERLAPPED section{};
            section.Offset = static_cast<DWORD>(worker);
            if (LockFileEx(state->handle, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1,
                           0, &section)) {
                state_ = incoming.release();
                return true;
            }
        }
        const auto busy = GetLastError() == ERROR_LOCK_VIOLATION;
        CloseHandle(state->handle);
        state->handle = INVALID_HANDLE_VALUE;
        if (busy) return false;
    }
#else
    path += suffix;
    state->fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (state->fd >= 0) {
        if (lock_section(state->fd, worker ? F_RDLCK : F_WRLCK, 0) &&
            (!worker || lock_section(state->fd, F_WRLCK, worker))) {
            state_ = incoming.release();
            return true;
        }
        const bool busy = errno == EACCES || errno == EAGAIN;
        ::close(state->fd);
        state->fd = -1;
        if (busy) return false;
    }
#endif
    throw std::runtime_error("queue worker already owned or ownership lock inaccessible: " + queue +
                             " worker=" + std::to_string(worker));
}

void OwnerLease::release() noexcept {
    if (!state_)
        return;
#ifdef _WIN32
    if (state_->handle != INVALID_HANDLE_VALUE)
        CloseHandle(state_->handle);
#else
    if (state_->fd >= 0)
        ::close(state_->fd);
#endif
    delete state_;
    state_ = nullptr;
}
} // namespace ecm_queue

namespace ecm_io {
bool ensure_dir(const std::string &dir) {
    if (dir.empty()) return true;
#ifdef _WIN32
    if (_mkdir(dir.c_str()) == 0) return true;
#else
    if (mkdir(dir.c_str(), 0777) == 0) return true;
#endif
    // Preserve the legacy existence-only fallback, including existing non-directories.
#ifdef _WIN32
    return _access(dir.c_str(), 0) == 0;
#else
    return access(dir.c_str(), 0) == 0;
#endif
}

}
