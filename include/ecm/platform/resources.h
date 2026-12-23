#pragma once
#include <filesystem>

namespace ecm_resources {
namespace fs = std::filesystem;

// Select one complete layout for this installation. A partial new package must
// never pick up individual files from an older deployment.
inline fs::path root(const fs::path& directory) {
    const auto resources = directory / "resource";
    return fs::exists(resources) ? resources : directory;
}

inline fs::path opencl(const fs::path& image_directory, bool module = false) {
    const auto install = module && image_directory.filename() == "backends"
        ? image_directory.parent_path() : image_directory;
    const auto base = root(install);
    if (base != install) return base / "opencl";
    // Legacy modules kept their kernels next to the DLL.
    return image_directory / "opencl_resources";
}

inline fs::path gui_assets(const fs::path& directory) {
    const auto base = root(directory);
    return base == directory ? directory / "assets" : base / "gui/assets";
}

struct PariPaths {
    fs::path library;
    fs::path data;
};

inline PariPaths pari(const fs::path& directory) {
    const auto base = root(directory);
    if (base == directory) return {directory / "libpari.dll", directory / "pari-data"};
    return {base / "pari/libpari.dll", base / "pari/data"};
}
} // namespace ecm_resources
