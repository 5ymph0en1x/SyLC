#include "leap/store.h"

#include <windows.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

#include "leap/image.h"
#include "leap/sha256.h"

namespace sj3d::leaptool {
namespace fs = std::filesystem;

namespace {

bool read_all(const fs::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

bool write_all(const fs::path& file, const std::string& text) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(text.data(), std::streamsize(text.size()));
    out.close();
    return !out.fail();
}

// The same, not over before the disk itself has it.
bool write_through(const fs::path& file, const std::string& text) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    const HANDLE out = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                   FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (out == INVALID_HANDLE_VALUE) return false;
    DWORD done = 0;
    const bool whole = WriteFile(out, text.data(), DWORD(text.size()), &done, nullptr) && done == text.size() &&
                       FlushFileBuffers(out);
    return CloseHandle(out) && whole;
}

// Universal time: the hour of the player's own clock would say where they live.
std::string now_iso() {
    SYSTEMTIME t;
    GetSystemTime(&t);
    char text[32];
    std::snprintf(text, sizeof text, "%04u-%02u-%02uT%02u:%02u:%02uZ", unsigned(t.wYear), unsigned(t.wMonth), unsigned(t.wDay),
                  unsigned(t.wHour), unsigned(t.wMinute), unsigned(t.wSecond));
    return text;
}

}  // namespace

Store::Store(fs::path leap_folder) : folder_(std::move(leap_folder)) {}

std::string Store::id(const Registers& r) { return sha256_hex(r.bytes.data(), r.bytes.size()).substr(0, 16); }

fs::path Store::of(const std::string& id, const wchar_t* file) const { return folder_ / fs::path(id) / file; }

Store::Kept Store::keep(const Registers& r) {
    const fs::path file = of(id(r), L"registers.bin");
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    if (!fs::is_directory(file.parent_path(), ec)) return Kept::CannotWrite;
    FILE* out = nullptr;
    if (!_wfopen_s(&out, file.c_str(), L"wbx") && out) {                // fails if the file is there: never overwritten
        const bool whole = fwrite(r.bytes.data(), 1, r.bytes.size(), out) == r.bytes.size();
        if (fclose(out) == 0 && whole) return Kept::New;
        fs::remove(file, ec);                                           // ours, and not whole
        return Kept::CannotWrite;
    }
    std::string kept;
    if (!fs::exists(file, ec) || !read_all(file, kept)) return Kept::CannotWrite;
    return kept.size() == r.bytes.size() && !std::memcmp(kept.data(), r.bytes.data(), r.bytes.size()) ? Kept::Same : Kept::Differs;
}

bool Store::accepted(const std::string& id) const {
    std::string text;
    if (!read_all(of(id, L"sylc-accepted.txt"), text)) return false;
    const std::string wanted = std::string("image ") + kImageSha256;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == wanted) return true;
    }
    return false;
}

bool Store::accept(const std::string& id, const std::string& tool_version) {
    if (!write_through(of(id, L"sylc-accepted.txt"), "accepted " + now_iso() + "\ntool " + tool_version + "\nimage " + kImageSha256 + "\n"))
        return false;
    return accepted(id);
}

bool Store::failed(const std::string& id) const {
    std::error_code ec;
    return fs::exists(of(id, L"failed.txt"), ec) || bool(ec);
}

bool Store::begin(const std::string& id) {
    return write_through(of(id, L"failed.txt"), "began " + now_iso() + "\nthis preparation did not end\n") && failed(id);
}

bool Store::fail(const std::string& id, const std::string& why) {
    return write_through(of(id, L"failed.txt"), "failed " + now_iso() + "\n" + why + "\n");
}

bool Store::done(const std::string& id) {
    std::error_code ec;
    fs::remove(of(id, L"failed.txt"), ec);
    return !failed(id);
}

void Store::report(const std::string& id, const std::string& text) { write_all(id.empty() ? folder_ / L"report.txt" : of(id, L"report.txt"), text); }

}  // namespace sj3d::leaptool
