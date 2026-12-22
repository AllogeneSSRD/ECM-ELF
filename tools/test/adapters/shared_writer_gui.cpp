#include "shared_writer_pause.h"
namespace ecm_io {
void scheduled_gui_write(const std::filesystem::path& path, const std::string& text,
                         const std::string& suffix) {
    shared_writer_before_publish(path);
    write_atomic(path, text, suffix);
}
} // namespace ecm_io
#define write_atomic scheduled_gui_write
#include "../../../src/ecm/application/gui/worktodo_gen.cpp"
#undef write_atomic
