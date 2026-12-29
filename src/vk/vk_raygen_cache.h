#pragma once

#include "ignis_log.h"
#include <windows.h>
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace acpt::vk {

// A single optional cache for the raygen pipeline. Vulkan matches shader code
// and pipeline state internally. Check the driver ABI before passing any data.
class RaygenCache {
    using Bytes = std::vector<uint8_t>;
    using VkHeader = VkPipelineCacheHeaderVersionOne;
    struct FileHeader { uint32_t magic, driver, size, checksum; };
    static constexpr uint32_t magic = 0x31435249; // IRC1
    static constexpr size_t limit = 64 * 1024 * 1024;
    VkDevice device_;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties gpu_{};
    std::wstring path_;

    static uint32_t Checksum(const Bytes& data) {
        uint32_t value = 2166136261u;
        for (auto byte : data) value = (value ^ byte) * 16777619u;
        return value;
    }

    bool Compatible(const Bytes& data) const {
        if (data.size() <= sizeof(VkHeader)) return false;
        VkHeader header{};
        std::memcpy(&header, data.data(), sizeof(header));
        return header.headerSize == sizeof(header) &&
               header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
               header.vendorID == gpu_.vendorID && header.deviceID == gpu_.deviceID &&
               !std::memcmp(header.pipelineCacheUUID, gpu_.pipelineCacheUUID, VK_UUID_SIZE);
    }

    Bytes Read() const {
        std::ifstream file(path_.c_str(), std::ios::binary | std::ios::ate);
        if (!file) return {};
        const std::streamoff size = file.tellg();
        FileHeader header{};
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) ||
            header.magic != magic || header.driver != gpu_.driverVersion ||
            header.size <= sizeof(VkHeader) || header.size > limit ||
            size != static_cast<std::streamoff>(sizeof(header) + header.size)) return {};
        Bytes data(header.size);
        if (!file.read(reinterpret_cast<char*>(data.data()), data.size()) ||
            !Compatible(data) || Checksum(data) != header.checksum) return {};
        return data;
    }

public:
    RaygenCache(VkDevice device, VkPhysicalDevice physical) : device_(device) {
        if (!*GetLogPath()) return;
        vkGetPhysicalDeviceProperties(physical, &gpu_);
        VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        try {
            path_ = std::wstring(GetLogPath()) + L".raygen.vkcache";
            const auto data = Read();
            if (!data.empty()) {
                info.initialDataSize = data.size();
                info.pInitialData = data.data();
                if (vkCreatePipelineCache(device_, &info, nullptr, &cache_) == VK_SUCCESS) {
                    Log(L"[VK RTPipeline] Loaded %zu cache bytes\n", data.size());
                    return;
                }
            }
        } catch (...) { /* A missing or unreadable cache must not block rendering. */ }
        info.initialDataSize = 0;
        info.pInitialData = nullptr;
        if (vkCreatePipelineCache(device_, &info, nullptr, &cache_) != VK_SUCCESS)
            cache_ = VK_NULL_HANDLE;
    }

    RaygenCache(const RaygenCache&) = delete;
    RaygenCache& operator=(const RaygenCache&) = delete;
    ~RaygenCache() { if (cache_) vkDestroyPipelineCache(device_, cache_, nullptr); }
    VkPipelineCache Get() const { return cache_; }

    void Save() const noexcept {
        if (!cache_ || path_.empty()) return;
        size_t size = 0;
        if (vkGetPipelineCacheData(device_, cache_, &size, nullptr) != VK_SUCCESS) return;
        Log(L"[VK RTPipeline] Driver returned %zu cache bytes\n", size);
        if (size <= sizeof(VkHeader) || size > limit) return;
        try {
            Bytes data(size);
            if (vkGetPipelineCacheData(device_, cache_, &size, data.data()) != VK_SUCCESS ||
                size != data.size() || !Compatible(data)) return;
            const FileHeader header{magic, gpu_.driverVersion, uint32_t(size), Checksum(data)};
            const auto tmp = path_ + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
            HANDLE file = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE) return;
            DWORD written = 0;
            const bool ok = WriteFile(file, &header, sizeof(header), &written, nullptr) &&
                            written == sizeof(header) &&
                            WriteFile(file, data.data(), header.size, &written, nullptr) &&
                            written == header.size;
            CloseHandle(file);
            if (!ok || !MoveFileExW(tmp.c_str(), path_.c_str(), MOVEFILE_REPLACE_EXISTING))
                DeleteFileW(tmp.c_str());
        } catch (...) { /* Best effort only. */ }
    }
};

} // namespace acpt::vk
