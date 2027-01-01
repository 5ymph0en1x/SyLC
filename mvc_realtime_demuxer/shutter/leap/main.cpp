// SyLC front end to the SyPlay3D preparation tool. Only this process writes.
// There is no default command, arbitrary input image, or implicit acceptance.
#include <windows.h>
#include <shlobj.h>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include "leap/image.h"
#include "leap/prepare.h"
#include "leap/real_device.h"
#include "leap/sha256.h"

using namespace sj3d::leaptool;
namespace fs = std::filesystem;

namespace {
fs::path records() {
    PWSTR local = nullptr;
    if (FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &local)))
        throw std::runtime_error("LocalAppData unavailable");
    const fs::path root(local);
    CoTaskMemFree(local);
    // Share factory backup and interrupted-write marker, never consent.
    auto data = root / L"SyPlay3D";
    if (!fs::is_directory(data) && fs::is_directory(root / L"SyPlay 3D"))
        data = root / L"SyPlay 3D";
    return data / L"captures" / L"leap";
}

int run(int argc, char** argv) {
    if (sha256_hex(kImage, kImageSize) != kImageSha256 || !sound({kImage, kImageSize})) {
        std::puts("damaged");
        return int(Result::Refused);
    }
    const std::string command = argc > 1 ? argv[1] : "";
    if (argc == 2 && command == "verify") {
        std::puts(kImageSha256);
        return 0;  // no USB or records
    }
    const bool query = command == "state" && argc == 2;
    Options options;
    options.tool_version = "SyLC Leap 1";
    if (!query) {
        if (command != "prepare" || (argc != 3 && argc != 4)) return int(Result::Refused);
        const std::string key = argv[2];
        if (key.size() != 81 || key.substr(16) != std::string(":") + kImageSha256 ||
            key.substr(0, 16).find_first_not_of("0123456789abcdef") != std::string::npos)
            return int(Result::Refused);
        options.expected_id = key.substr(0, 16);
        if (argc == 4) {
            if (std::string(argv[3]) != "--accept") return int(Result::Refused);
            options.accept = true;
        }
    }
    // Held until process exit, including through the final report.
    HANDLE mutex = CreateMutexW(nullptr, FALSE, L"Local\\SyPlay3D-LeapTool");
    const DWORD turn = mutex ? WaitForSingleObject(mutex, 0) : WAIT_FAILED;
    if (turn != WAIT_OBJECT_0 && turn != WAIT_ABANDONED) {
        std::puts("busy");
        return query ? 0 : int(Result::Refused);
    }
    Store store(records());
    auto device = real_leap();
    if (query) {
        std::string id;
        const auto status = state(*device, store, &id);
        std::puts((status + (id.empty() ? "" : " " + id + ":" + kImageSha256)).c_str());
        return 0;
    }
    Log log([](const std::string& line) { std::puts(line.c_str()); });
    return int(prepare(*device, store, options, log));
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run(argc, argv);
    } catch (const std::exception&) {
        std::puts("unknown");
        return int(Result::Unknown);
    }
}
