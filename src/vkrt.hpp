// A minimal Vulkan compute runtime for the VULKAN plugin: one device, one queue, buffers, the embedded kernels, and
// programs (a list of dispatches recorded ONCE into a command buffer and replayed with one submit each time).
//
// Every kernel uses the same descriptor layout (see shaders/common.glsl): binding 0 = Step uniform (per-token data,
// host-visible), binding 1 = Params uniform (per-dispatch constants, written once), bindings 2.. = storage buffers.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vkrt {

// Weights are packed into slab buffers of at most this size (WebGPU's default maxStorageBufferBindingSize), even
// where the device allows more, and the batched prefill's activation buffers stay within it too.
constexpr VkDeviceSize kMaxBinding = 128ull << 20;
// The cap on Device::max_binding(): a buffer that can't be split (the weight scales, the norm weights, one layer's K
// or V cache) may be bound whole up to this size where the device allows it. kwvk requests the adapter's own limits,
// so a browser GPU can allow far more than 128 MiB (4 GiB on an Apple M4 Max in Chromium). 2 GiB covers the f32 weight
// scales of a 27B int4 model (about 1.2-1.5 GiB) and keeps every shader index (f32 or u32 elements) below 2^29.
constexpr VkDeviceSize kMaxWideBinding = 2ull << 30;
// The most storage buffers one kernel binds (qkrope.comp: 7); devices must allow this many per stage.
constexpr uint32_t kMaxStorageBindings = 7;
// The most workgroup shared memory one kernel uses (attn_split.comp: 2304 + 512 + 256 + 256 words); devices must
// allow this much. The prefill kernels use less (pf_attn.comp: 2048 + 256 + 256 words = 10240 bytes; pf_mm.comp:
// 2 x 16 x 64 words = 8192 bytes). WebGPU's default maxComputeWorkgroupStorageSize is 16384.
constexpr uint32_t kSharedBytes = (2304 + 512 + 256 + 256) * 4;

// How decode attention is split (attn_split.comp + attn_merge.comp; the shaders derive the same tile size from HD).
// KV slots are cut into tiles of `tile_keys`; each workgroup of attn_split serves `heads_per_group` query heads of one
// KV head and the tiles s, s + splits, ... of its split s. `splits` is fixed at record time: enough workgroups to
// fill a GPU (~256) at long contexts, never more than the tiles n_ctx holds; at short contexts the unused splits
// exit at once. `part_floats` sizes the partial-result buffer: [n_head][splits][2 + head_dim].
struct AttnPlan {
    uint32_t tile_keys = 0, heads_per_group = 0, groups_per_kv = 0, splits = 0;
    uint32_t split_workgroups = 0;  // attn_split grid
    uint64_t part_floats = 0;
};
inline AttnPlan attn_plan(uint32_t head_dim, uint32_t n_head, uint32_t n_kv, uint32_t n_ctx) {
    AttnPlan a;
    const uint32_t half = head_dim / 2, qpk = n_head / n_kv;
    a.tile_keys = std::min<uint32_t>(256, 2048 / half);
    // one invocation per score (heads x tile keys) and per output pair (heads x half) must fit 256 invocations
    a.heads_per_group = std::min({qpk, 256 / half, 256 / a.tile_keys});
    a.groups_per_kv = (qpk + a.heads_per_group - 1) / a.heads_per_group;
    const uint32_t groups = n_kv * a.groups_per_kv;
    const uint32_t max_tiles = (n_ctx + a.tile_keys - 1) / a.tile_keys;
    a.splits = std::max<uint32_t>(1, std::min<uint32_t>({256, (256 + groups - 1) / groups, max_tiles}));
    a.split_workgroups = groups * a.splits;
    a.part_floats = uint64_t(n_head) * a.splits * (head_dim + 2);
    return a;
}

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

// Per-token data; layout matches `Step` in common.glsl. Prefill programs use pos as the chunk's first position and
// n as its token count (their token ids are in a separate host-visible buffer); the prefill logits program reads
// `row`, the chunk row whose logits it computes.
struct Step {
    uint32_t token = 0, pos = 0, n = 0, row = 0;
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
    // Copies host data into a device-local buffer through the staging buffer.
    void upload(const Buffer& dst, VkDeviceSize off, const void* data, VkDeviceSize size);
    // Batched upload without a host copy of the data: returns `size` (<= staging_size()) bytes of the staging buffer
    // (16-byte aligned) for the caller to fill; they are copied to `dst` at `off` by flush_staged(), which also runs
    // when the staging buffer is full and before every other transfer (upload, fill_zero, download).
    uint8_t* stage(const Buffer& dst, VkDeviceSize off, VkDeviceSize size);
    void flush_staged();
    // Batched upload of data that stays where it is until flush_staged().
    void stream(const Buffer& dst, VkDeviceSize off, const void* src, VkDeviceSize size);
    VkDeviceSize staging_size() const { return m_staging.size; }
    void fill_zero(const Buffer& dst);
    // Reads a buffer back through the staging buffer (tests and debugging).
    void download(const Buffer& src, VkDeviceSize off, void* data, VkDeviceSize size);

    // The kernel embedded under `name` (e.g. "matvec"); pipelines are created on first use.
    const Kernel& kernel(const std::string& name);
    // Waits for the pipelines of the programs recorded so far and throws when one failed (WebGPU makes them in the
    // background; Vulkan has them already).
    void finish_pipelines();

    VkDevice dev() const { return m_dev; }
    VkQueue queue() const { return m_queue; }
    uint32_t queue_family() const { return m_qfam; }
    const VkPhysicalDeviceProperties& props() const { return m_props; }
    std::string description() const;
    VkDeviceSize storage_align() const;
    // the largest range one storage binding may have: maxStorageBufferRange, at least kMaxBinding and at most
    // kMaxWideBinding
    VkDeviceSize max_binding() const;
    VkDeviceSize uniform_align() const;
    VkDeviceSize allocated_bytes() const { return m_allocated; }
    // the size of the largest device-local memory heap (the largest heap when none is device-local)
    VkDeviceSize device_memory_bytes() const;
    VkCommandPool pool() const { return m_pool; }
    // Whether waiting for one submit returns while later ones still run, and a submit may be left without a wait
    // (WebGPU). Under kwvk a wait drains the queue, and a Vulkan fence must be waited for before it is used again.
    static bool waits_one_by_one();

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
    struct Staged {
        VkBuffer dst;
        VkBufferCopy copy;
    };
    std::vector<Staged> m_staged;  // copies waiting in the staging buffer (stage())
    VkDeviceSize m_staged_bytes = 0;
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

// Profiling aid: prints every dispatch of `ds` to stderr, one compact JSON line each, as Program records them
// (kernel, workgroup grid, Params, the storage bindings' buffer/offset/range, barrier after), after one line per
// buffer they use. Lines start "[VULKAN] dump" (the kernel bench in the scope's perf/kernels.html reads them).
// Nothing else changes. Engines call it when dump_program_wanted() (environment OV_VULKAN_DUMP_PROGRAM=1).
bool dump_program_wanted();
void dump_program(const Device& dev, const std::string& label, const std::vector<Dispatch>& ds);

}  // namespace vkrt
