#include "../shared/worker_web.h"
#include "gui_v3_web.h"
#include "../shared/platform.h"
#include "io/json.h"
#include <filesystem>
#include <fstream>
#include <windows.h>

namespace ecmgui_v3 {
using ecmgui::WorkerWeb;
bool is_project_link(std::wstring_view uri) {
    for (const auto* allowed : project_links)
        if (uri == allowed) return true;
    return false;
}

template<size_t N> WorkerWeb::Asset resource(const char* type,const unsigned char (&bytes)[N]){
    return {type,{reinterpret_cast<const char*>(bytes),N-1}};
}
// Desktop and WorkerWeb copy an Asset immediately. Keep dynamic bytes alive
// through that copy, without sharing the buffer between HTTP threads.
static WorkerWeb::Asset languages() {
    namespace fs = std::filesystem;
    using ecm_results::json::Value;
    thread_local std::string bytes;
    Value result; result.type = 'a';
    try {
        const auto base = fs::u8path(ecmgui::exe_dir()) / "localization";
        const auto directory = base / "v3";
        const auto plain = [](const fs::path& path) {
            const auto attrs = GetFileAttributesW(path.c_str());
            return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_REPARSE_POINT);
        };
        size_t budget = 8 * 1024 * 1024;
        if (plain(base) && plain(directory)) {
            // Reserve the first two slots (and their byte budget) for the baseline files.
            const auto append = [&](const fs::path& path) {
                if (!plain(path) || !fs::is_regular_file(path)) return;
                Value pack; pack.type = 'o';
                pack.set("file", Value::string(path.filename().u8string()));
                const auto length = fs::file_size(path);
                if (length && length <= 1024 * 1024 && length <= budget) {
                    budget -= static_cast<size_t>(length);
                    std::string xml(static_cast<size_t>(length), '\0');
                    std::ifstream input(path, std::ios::binary);
                    if (input.read(xml.data(), static_cast<std::streamsize>(length)) && input.peek() == EOF &&
                        xml.find("<EcmGui") != std::string::npos && xml.find("<Native-Langue") != std::string::npos &&
                        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, xml.data(), static_cast<int>(length), nullptr, 0))
                        pack.set("xml", Value::string(xml));
                }
                result.items.push_back(std::move(pack));
            };
            append(directory / "english.xml");
            append(directory / "chineseSimplified.xml");
            for (const auto& item : fs::directory_iterator(directory)) {
                const auto& path = item.path();
                const auto name = path.filename().wstring();
                if (CompareStringOrdinal(path.extension().c_str(), -1, L".xml", -1, TRUE) != CSTR_EQUAL ||
                    CompareStringOrdinal(name.c_str(), -1, L"english.xml", -1, TRUE) == CSTR_EQUAL ||
                    CompareStringOrdinal(name.c_str(), -1, L"chineseSimplified.xml", -1, TRUE) == CSTR_EQUAL) continue;
                if (result.items.size() >= 64) { result.items.push_back(Value::string("limit")); break; }
                append(path);
            }
        }
        bytes = result.dump();
    } catch (const std::exception&) { bytes = "null"; }
    return {"application/json; charset=utf-8", bytes};
}
WorkerWeb::Asset asset(std::string_view path){
    if(path=="/languages.json")return languages();
    if(path=="/")return resource("text/html; charset=utf-8",page);
    if(path=="/gui.js")return resource("text/javascript; charset=utf-8",script);
    if(path=="/gui.css")return resource("text/css; charset=utf-8",style);
    if(path=="/saira.ttf")return resource("font/ttf",font);
    if(path=="/Saira-OFL.txt")return resource("text/plain; charset=utf-8",license);
    return {};
}

} // namespace ecmgui_v3
