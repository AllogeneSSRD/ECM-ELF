#include "process.h"
#ifdef _WIN32
#include "ecm/platform/windows_image.h"
#endif

namespace s2prod {
namespace fs = std::filesystem;
#ifdef _WIN32
volatile LONG stop_requests = 0;
HANDLE inherited_stop_event = nullptr;

bool set_inherited_stop(uint64_t value) {
    const auto event = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(value));
    if (WaitForSingleObject(event, 0) == WAIT_FAILED)
        return false;
    inherited_stop_event = event;
    return true;
}

fs::path executable() {
    return ecm_platform::windows_image_path();
}

fs::path engine_image() {
#if defined(ECM_STAGE2_MODULE)
    static const int anchor = 0;
    return ecm_platform::windows_image_path(&anchor);
#else
    return executable();
#endif
}

void poll_inherited_stop() {
    if (inherited_stop_event && WaitForSingleObject(inherited_stop_event, 0) == WAIT_OBJECT_0)
        InterlockedCompareExchange(&stop_requests, 1, 0);
}

BOOL WINAPI console_control(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT)
        return FALSE;
    InterlockedIncrement(&stop_requests);
    return TRUE;
}
#else
volatile std::sig_atomic_t stop_requests = 0;

bool set_inherited_stop(uint64_t) {
    return false;
}

fs::path executable() {
    return fs::read_symlink("/proc/self/exe");
}

fs::path engine_image() {
    return executable();
}

void poll_inherited_stop() {
}

void console_control(int) {
    if (stop_requests < 2)
        ++stop_requests;
}
#endif
} // namespace s2prod
