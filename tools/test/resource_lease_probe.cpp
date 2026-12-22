// One process per attempted ownership. No compute modules or task inputs.
#include "io/exclusive_lease.h"
#include "io/files.h"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        const std::string mode = argv[1];
        const auto target = std::filesystem::u8path(argv[2]);
        ecm_queue::OwnerLease queue;
        ecm_io::ExclusiveLease exclusive;
        if (mode == "task") exclusive.acquire(target);
        else if (mode == "checkpoint") {
            if (!exclusive.try_checkpoint(target)) return 3;
        } else if (mode == "gui") queue.acquire(target.u8string(), 1, ".gui-control.lock");
        else if (mode == "whole") queue.acquire(target.u8string(), 0);
        else if (mode == "first") queue.acquire(target.u8string(), 1);
        else if (mode == "second") queue.acquire(target.u8string(), 2);
        else if (mode == "reopen") {
            for (unsigned i = 0; i < 128; ++i) {
                exclusive.acquire(target);
                exclusive.release();
            }
        } else return 2;
        std::cout << "ready" << std::endl;
        std::cin.get();
        return 0;
    } catch (const std::runtime_error& error) {
        std::cerr << error.what() << '\n';
        return 3;
    }
}
