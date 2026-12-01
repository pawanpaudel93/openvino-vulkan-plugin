// A minimal Vulkan compute runtime for the VULKAN plugin: one device, one queue, buffers, the embedded kernels, and
// programs (a list of dispatches recorded ONCE into a command buffer and replayed with one submit each time).
//
// Every kernel uses the same descriptor layout (see shaders/common.glsl): binding 0 = Step uniform (per-token data,
// host-visible), binding 1 = Params uniform (per-dispatch constants, written once), bindings 2.. = storage buffers.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vkrt {

// The largest range bound to one storage binding. WebGPU's default maxStorageBufferBindingSize (what kwvk exposes in
// the browser) is 128 MiB, so weights are packed into buffers no larger than this even where the driver allows more.
constexpr VkDeviceSize kMaxBinding = 128ull << 20;
// The most storage buffers one kernel binds (qkrope.comp: 7); devices must allow this many per stage.
constexpr uint32_t kMaxStorageBindings = 7;

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;  // host-visible buffers stay mapped
    bool coherent = true;
    std::string name;
};

// A bound sub-range of a buffer (size 0 = to the end).
struct Range {
    const Buffer* buf = nullptr;
    VkDeviceSize off = 0, size = 0;
};

// The per-dispatch constants; layout matches `Params` in common.glsl (std140: 3 uvec4 + 1 vec4).
struct Params {
    uint32_t u[12] = {};
    float f[4] = {};
};

// Per-token data; layout matches `Step` in common.glsl.
struct Step {
    uint32_t token = 0, pos = 0, pad0 = 0, pad1 = 0;
};

struct Kernel {
    std::string name;
    uint32_t n_storage = 0;
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct Dispatch {
    const Kernel* kernel = nullptr;
    Params params;
    std::vector<Range> storage;  // bindings 2, 3, ... in order
    uint32_t groups = 1;         // workgroups; spread over a 2D grid when > 65535
    bool barrier_after = true;   // compute->compute barrier after it (false: the next dispatch does not depend on it)
};

class Device {
public:
    Device();
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    enum class Mem { DeviceLocal, HostUpload, HostReadback };
    Buffer create_buffer(const std::string& name, VkDeviceSize size, Mem mem, VkBufferUsageFlags usage);
    void destroy_buffer(Buffer& b);
    // Copies host data into a device-local buffer through a staging buffer.
    void upload(const Buffer& dst, VkDeviceSize off, const void* data, VkDeviceSize size);
    void fill_zero(const Buffer& dst);
    // Reads a buffer back through the staging buffer (tests and debugging).
    void download(const Buffer& src, VkDeviceSize off, void* data, VkDeviceSize size);

    // The kernel embedded under `name` (e.g. "matvec"); pipelines are created on first use.
    const Kernel& kernel(const std::string& name);

    VkDevice dev() const { return m_dev; }
    VkQueue queue() const { return m_queue; }
    uint32_t queue_family() const { return m_qfam; }
    const VkPhysicalDeviceProperties& props() const { return m_props; }
    std::string description() const;
    VkDeviceSize storage_align() const;
    VkDeviceSize uniform_align() const;
    VkDeviceSize allocated_bytes() const { return m_allocated; }
    // the size of the largest device-local memory heap (the largest heap when none is device-local)
    VkDeviceSize device_memory_bytes() const;
    VkCommandPool pool() const { return m_pool; }

private:
    static std::string unsuitable(VkPhysicalDevice pd);
    void init();
    void release();
    void destroy_kernel(Kernel& k);
    uint32_t find_memory(uint32_t type_bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer,
                         VkMemoryPropertyFlags* got) const;
    // Records `rec` into a one-off command buffer, submits it and waits.
    void one_shot(const std::function<void(VkCommandBuffer)>& rec);

    VkInstance m_inst = VK_NULL_HANDLE;
    VkPhysicalDevice m_phys = VK_NULL_HANDLE;
    VkDevice m_dev = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_qfam = 0;
    VkPhysicalDeviceProperties m_props{};
    VkPhysicalDeviceMemoryProperties m_mem{};
    VkCommandPool m_pool = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
    Buffer m_staging;
    VkDeviceSize m_allocated = 0;
    std::vector<std::unique_ptr<Kernel>> m_kernels;
};

// A list of dispatches recorded once. Per run: the caller writes the Step buffer, calls submit() (one vkQueueSubmit)
// and wait() (one fence wait). Nothing is re-recorded and no per-dispatch host work happens per run.
class Program {
public:
    // `step` is the host-visible Step uniform buffer shared by all programs; `readback` (optional) gets a
    // shader-write -> host-read barrier at the end so the host can read it after wait().
    Program(Device& dev, const Buffer& step, const std::vector<Dispatch>& dispatches, const Buffer* readback);
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    void submit();
    void wait();
    size_t n_dispatches() const { return m_n_dispatches; }
    size_t n_barriers() const { return m_n_barriers; }

private:
    void init(const Buffer& step, const std::vector<Dispatch>& dispatches, const Buffer* readback);
    void release();

    Device& m_dev;
    Buffer m_params;
    VkDescriptorPool m_dpool = VK_NULL_HANDLE;
    VkCommandBuffer m_cb = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
    size_t m_n_dispatches = 0, m_n_barriers = 0;
};

}  // namespace vkrt
