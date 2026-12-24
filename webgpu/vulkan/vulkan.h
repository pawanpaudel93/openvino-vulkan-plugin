// The few Vulkan names that src/vkrt.hpp and the engines use, for the WebGPU build (wgrt.cpp), which has no Vulkan.
// Handles are ids of objects on the page's side.
#pragma once

#include <cstdint>

using VkDeviceSize = uint64_t;
using VkFlags = uint32_t;
using VkMemoryPropertyFlags = VkFlags;
using VkBufferUsageFlags = VkFlags;
#define VK_NULL_HANDLE nullptr
#define VK_WHOLE_SIZE (~0ull)

#define OVGPU_HANDLE(name) using name = struct name##_T*
OVGPU_HANDLE(VkBuffer);
OVGPU_HANDLE(VkCommandBuffer);
OVGPU_HANDLE(VkCommandPool);
OVGPU_HANDLE(VkDescriptorPool);
OVGPU_HANDLE(VkDescriptorSetLayout);
OVGPU_HANDLE(VkDevice);
OVGPU_HANDLE(VkDeviceMemory);
OVGPU_HANDLE(VkFence);
OVGPU_HANDLE(VkInstance);
OVGPU_HANDLE(VkPhysicalDevice);
OVGPU_HANDLE(VkPipeline);
OVGPU_HANDLE(VkPipelineLayout);
OVGPU_HANDLE(VkQueue);
OVGPU_HANDLE(VkShaderModule);
#undef OVGPU_HANDLE

enum VkBufferUsageFlagBits { VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x10, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20 };

struct VkPhysicalDeviceLimits {
    uint32_t maxStorageBufferRange = 0;
    uint32_t maxComputeWorkGroupCount[3] = {};
};
struct VkPhysicalDeviceProperties {
    char deviceName[256] = {};
    VkPhysicalDeviceLimits limits;
};
struct VkPhysicalDeviceMemoryProperties {};
struct VkBufferCopy {
    VkDeviceSize srcOffset, dstOffset, size;
};

// Host-visible buffers are plain memory here, always coherent, so nothing is ever invalidated.
enum VkResult { VK_SUCCESS = 0 };
enum VkStructureType { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6 };
struct VkMappedMemoryRange {
    VkStructureType sType;
    const void* pNext;
    VkDeviceMemory memory;
    VkDeviceSize offset, size;
};
inline VkResult vkInvalidateMappedMemoryRanges(VkDevice, uint32_t, const VkMappedMemoryRange*) { return VK_SUCCESS; }
