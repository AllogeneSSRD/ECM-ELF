#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace ecm_platform {
inline std::filesystem::path windows_image_path(const void* address = nullptr) {
    HMODULE image = nullptr;
    if (address && !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                       GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       reinterpret_cast<LPCWSTR>(address), &image))
        throw std::runtime_error("cannot locate Windows module");
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(image, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (!length || length >= buffer.size()) throw std::runtime_error("cannot locate Windows image path");
    buffer.resize(length);
    return std::filesystem::path(std::move(buffer));
}
}
