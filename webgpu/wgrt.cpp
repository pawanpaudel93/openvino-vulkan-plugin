// The runtime of src/vkrt.hpp on WebGPU, for OpenVINO built as WebAssembly (wasm32, shared memory). The engines run on it
// unchanged.
//
// WebGPU is asynchronous JavaScript and OpenVINO is synchronous C++, so the GPU belongs to a Web Worker of its own, which
// shares this module's memory. This file writes commands (32-bit words, `Op` below) into blocks of memory and puts them
// into a ring; the worker runs them in order. Nothing is called per command: `ovgpu.start(mailbox)`, the one import,
// tells the worker where the ring is, and after that both sides use only atomic waits. The worker's side is
// cascadia-playground's src/native/gpu-worker.ts; the two must agree on `Mailbox` and `Op`.
#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

#include "vkrt.hpp"

namespace vkrt {
namespace {

struct Embedded {
    const char* name;
    uint32_t n_storage;
    const char* wgsl;
};
const Embedded kEmbedded[] = {
#include "kernels.inc"
};

constexpr uint32_t kVersion = 1, kRing = 64, kError = 1024;
struct Mailbox {
    uint32_t version = kVersion;
    uint32_t sent = 0;    // blocks put into the ring
    uint32_t done = 0;    // blocks the worker has finished with (the memory a block points to is free again)
    uint32_t failed = 0;  // 1: `error` holds the first failure; it stays, as a lost device or a bad shader does
    struct {
        const uint32_t* at;
        uint32_t words;
    } ring[kRing] = {};
    char error[kError] = {};
};
static_assert(sizeof(void*) == 4 && sizeof(Mailbox) == 16 + 8 * kRing + kError, "the worker reads this layout");

enum Op : uint32_t {
    kInfo = 1,  // at -> writes {max storage binding, max workgroups per dimension}, then the adapter's name (256 bytes)
    kCreate,    // buffer, size (2 words)
    kDestroy,   // buffer
    kWrite,     // buffer, offset (2), address, bytes
    kInline,    // buffer, bytes, data...: a write from offset 0
    kClear,     // buffer
    kRead,      // buffer, offset (2), address, bytes; done when the bytes are there
    kKernel,    // kernel, storage buffers, name (address, bytes), WGSL (address, bytes)
    kProgram,   // program, step buffer, params buffer, params slot bytes, dispatches, readbacks,
                //   per dispatch: kernel, x, y, then per storage buffer: buffer, offset (2), bytes
                //   per readback: buffer, offset (2), bytes, address
    kSubmit,    // program
    kWait,      // program; done when its last submit has run and its readbacks are in memory
    kDrop,      // program
    kSync,      // done when every pipeline asked for so far is there
};

extern "C" __attribute__((import_module("ovgpu"), import_name("start"))) void ovgpu_start(Mailbox* m);

// One queue for the process: every Device shares the worker's GPU device.
class Queue {
public:
    Queue() { ovgpu_start(&m_box); }

    void add(std::initializer_list<uint32_t> words) { m_words.insert(m_words.end(), words); }
    void add64(uint64_t v) { add({uint32_t(v), uint32_t(v >> 32)}); }
    void add_bytes(const void* p, size_t bytes) {
        const size_t at = m_words.size();
        m_words.resize(at + (bytes + 3) / 4);
        std::memcpy(&m_words[at], p, bytes);
    }
    // Hands the commands so far to the worker without waiting for them.
    void kick() {
        if (m_words.empty())
            return;
        while (m_box.sent - done() == kRing)
            sleep();
        const uint32_t i = m_box.sent % kRing;
        m_blocks[i].swap(m_words);
        m_words.clear();
        m_box.ring[i] = {m_blocks[i].data(), uint32_t(m_blocks[i].size())};
        __atomic_store_n(&m_box.sent, m_box.sent + 1, __ATOMIC_SEQ_CST);
        __builtin_wasm_memory_atomic_notify(reinterpret_cast<int*>(&m_box.sent), 1);
    }
    // Waits until the blocks handed over so far are done with.
    void settle() {
        while (done() != m_box.sent)
            sleep();
    }
    // Hands over the commands so far and waits until the worker is through with all of them.
    void finish() {
        kick();
        settle();
        if (__atomic_load_n(&m_box.failed, __ATOMIC_SEQ_CST))
            throw std::runtime_error("VULKAN: WebGPU: " + std::string(m_box.error, strnlen(m_box.error, kError)));
    }

private:
    uint32_t done() const { return __atomic_load_n(&m_box.done, __ATOMIC_SEQ_CST); }
    void sleep() {
        const uint32_t seen = done();
        if (seen != m_box.sent)
            __builtin_wasm_memory_atomic_wait32(reinterpret_cast<int*>(&m_box.done), int(seen), -1);
    }
    Mailbox m_box;
    std::vector<uint32_t> m_words, m_blocks[kRing];
};
Queue& gpu() {
    static Queue q;
    return q;
}

template <typename H>
uint32_t id(H h) {
    return uint32_t(reinterpret_cast<uintptr_t>(h));
}
template <typename H>
H next_id() {
    static uint32_t n = 0;
    return reinterpret_cast<H>(uintptr_t(++n));
}

// Kernels the engine has looked up and no program has used yet. A pipeline can take a browser a second to make, so only
// those that are used get one.
std::map<uint32_t, const Embedded*>& unmade() {
    static std::map<uint32_t, const Embedded*> m;
    return m;
}

struct Side {
    std::vector<const Buffer*> sent;  // what a submit sends along: the host-visible buffers its dispatches read
    bool reads_back = false;
    bool unread = false;  // submitted, and its results not waited for
};
std::map<uint32_t, Side>& sides() {
    static std::map<uint32_t, Side> m;
    return m;
}

constexpr VkDeviceSize kStaging = 32ull << 20;

}  // namespace

// ---------------------------------------------------------------- Device

bool Device::waits_one_by_one() {
    return true;
}

Device::Device() {
    init();
}

void Device::init() {
    struct {
        uint32_t binding = 0, groups = 0;
        char name[256] = {};
    } info;
    Queue& q = gpu();
    q.add({kInfo, id(&info)});
    q.finish();
    std::memcpy(m_props.deviceName, info.name, sizeof info.name - 1);
    m_props.limits.maxStorageBufferRange = info.binding;
    m_props.limits.maxComputeWorkGroupCount[0] = info.groups;
    m_staging.map = ::operator new(kStaging, std::align_val_t(16));
    m_staging.size = kStaging;
}

Device::~Device() {
    release();
}

void Device::release() {
    m_staged.clear();
    ::operator delete(m_staging.map, std::align_val_t(16));
    m_staging = {};
}

// WebGPU does not say how much memory there is; creating a buffer that does not fit fails by itself.
VkDeviceSize Device::device_memory_bytes() const { return 1ull << 50; }
std::string Device::description() const { return std::string(m_props.deviceName) + ", WebGPU"; }
VkDeviceSize Device::storage_align() const { return 256; }
VkDeviceSize Device::uniform_align() const { return 256; }
VkDeviceSize Device::max_binding() const {
    return std::min<VkDeviceSize>(kMaxWideBinding, m_props.limits.maxStorageBufferRange);
}

Buffer Device::create_buffer(const std::string& name, VkDeviceSize size, Mem mem, VkBufferUsageFlags) {
    Buffer b;
    b.name = name;
    b.size = size;
    b.buf = next_id<VkBuffer>();
    if (mem != Mem::DeviceLocal)
        b.map = ::operator new((size + 19) / 4 * 4, std::align_val_t(16));
    Queue& q = gpu();
    q.add({kCreate, id(b.buf)});
    q.add64(size);
    m_allocated += size;
    return b;
}

void Device::destroy_buffer(Buffer& b) {
    if (b.buf) {
        Queue& q = gpu();
        q.add({kDestroy, id(b.buf)});
        q.kick();
    }
    ::operator delete(b.map, std::align_val_t(16));
    b = Buffer{};
}

void Device::upload(const Buffer& dst, VkDeviceSize off, const void* data, VkDeviceSize size) {
    const auto* src = static_cast<const uint8_t*>(data);
    for (VkDeviceSize done = 0; done < size;) {
        const VkDeviceSize n = std::min(size - done, m_staging.size);
        std::memcpy(stage(dst, off + done, n), src + done, n);
        done += n;
    }
    flush_staged();
}

uint8_t* Device::stage(const Buffer& dst, VkDeviceSize off, VkDeviceSize size) {
    if (size == 0 || size > m_staging.size)
        throw std::runtime_error("VULKAN: staged copy of " + std::to_string(size) + " bytes (staging buffer " +
                                 std::to_string(m_staging.size) + ")");
    VkDeviceSize at = (m_staged_bytes + 15) / 16 * 16;
    if (at + size > m_staging.size) {
        flush_staged();
        at = 0;
    }
    Staged* last = m_staged.empty() ? nullptr : &m_staged.back();
    if (last && last->dst == dst.buf && last->copy.srcOffset + last->copy.size == at &&
        last->copy.dstOffset + last->copy.size == off)
        last->copy.size += size;  // continues the previous copy
    else
        m_staged.push_back({dst.buf, VkBufferCopy{at, off, size}});
    m_staged_bytes = at + size;
    return static_cast<uint8_t*>(m_staging.map) + at;
}

// The worker takes the data straight from where it is, in the same pieces as from the staging buffer: the browser copies
// each of them into memory of its own.
void Device::stream(const Buffer& dst, VkDeviceSize off, const void* src, VkDeviceSize size) {
    const auto* p = static_cast<const uint8_t*>(src);
    const bool words = off % 4 == 0 && size % 4 == 0;
    Queue& q = gpu();
    for (VkDeviceSize done = 0; done < size;) {
        const VkDeviceSize n = std::min(size - done, m_staging.size);
        if (words) {
            q.add({kWrite, id(dst.buf)});
            q.add64(off + done);
            q.add({id(p + done), uint32_t(n)});
            q.kick();
        } else {
            std::memcpy(stage(dst, off + done, n), p + done, n);
        }
        done += n;
    }
}

// WebGPU copies whole words only. The bytes around an unaligned copy (zero points: one byte per row) are read back
// first.
void Device::flush_staged() {
    std::vector<Staged> todo;
    todo.swap(m_staged);
    m_staged_bytes = 0;
    Queue& q = gpu();
    if (todo.empty()) {
        q.settle();  // of stream()
        return;
    }
    const auto write = [&](VkBuffer dst, VkDeviceSize off, const void* p, VkDeviceSize bytes) {
        q.add({kWrite, id(dst)});
        q.add64(off);
        q.add({id(p), uint32_t(bytes)});
    };
    const auto* from = static_cast<const uint8_t*>(m_staging.map);
    for (const Staged& s : todo) {
        const VkDeviceSize a = s.copy.dstOffset, e = a + s.copy.size, a0 = a / 4 * 4, e1 = (e + 3) / 4 * 4;
        const uint8_t* src = from + s.copy.srcOffset;
        if (a == a0 && e == e1) {
            write(s.dst, a, src, s.copy.size);
            continue;
        }
        std::vector<uint32_t> whole((e1 - a0) / 4);
        auto* w = reinterpret_cast<uint8_t*>(whole.data());
        for (VkDeviceSize edge : {a0, e1 - 4}) {
            q.add({kRead, id(s.dst)});
            q.add64(edge);
            q.add({id(w + (edge - a0)), 4});
        }
        q.finish();
        std::memcpy(w + (a - a0), src, s.copy.size);
        write(s.dst, a0, w, e1 - a0);
        q.finish();
    }
    q.finish();
}

void Device::fill_zero(const Buffer& dst) {
    flush_staged();
    gpu().add({kClear, id(dst.buf)});
}

void Device::download(const Buffer& src, VkDeviceSize off, void* data, VkDeviceSize size) {
    flush_staged();
    const VkDeviceSize a0 = off / 4 * 4, e1 = (off + size + 3) / 4 * 4;
    std::vector<uint32_t> whole((e1 - a0) / 4);
    Queue& q = gpu();
    q.add({kRead, id(src.buf)});
    q.add64(a0);
    q.add({id(whole.data()), uint32_t(e1 - a0)});
    q.finish();
    std::memcpy(data, reinterpret_cast<const uint8_t*>(whole.data()) + (off - a0), size);
}

const Kernel& Device::kernel(const std::string& name) {
    for (const auto& k : m_kernels)
        if (k->name == name)
            return *k;
    for (const Embedded& e : kEmbedded)
        if (name == e.name) {
            auto k = std::make_unique<Kernel>();
            k->name = name;
            k->n_storage = e.n_storage;
            k->pipeline = next_id<VkPipeline>();
            unmade()[id(k->pipeline)] = &e;
            m_kernels.push_back(std::move(k));
            return *m_kernels.back();
        }
    throw std::runtime_error("VULKAN: no embedded kernel '" + name + "'");
}

void Device::finish_pipelines() {
    Queue& q = gpu();
    q.add({kSync});  // a shader the browser refuses fails here, not at the first token
    q.finish();
}

// ---------------------------------------------------------------- Program

Program::Program(Device& dev, const Buffer& step, const std::vector<Dispatch>& ds, const Buffer* readback)
    : m_dev(dev) {
    try {
        init(step, ds, readback);
    } catch (...) {
        release();
        throw;
    }
}

void Program::init(const Buffer& step, const std::vector<Dispatch>& ds, const Buffer* readback) {
    const VkDeviceSize slot = m_dev.uniform_align();
    m_n_dispatches = ds.size();
    std::vector<uint8_t> blob(std::max<size_t>(1, ds.size()) * slot, 0);
    for (size_t i = 0; i < ds.size(); ++i)
        std::memcpy(&blob[i * slot], &ds[i].params, sizeof(Params));
    m_params = m_dev.create_buffer("params", blob.size(), Device::Mem::DeviceLocal, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    m_dev.upload(m_params, 0, blob.data(), blob.size());

    // the parts of `readback` that this program can write: only they come back to the host
    struct Part {
        VkDeviceSize from, to;
    };
    std::vector<Part> parts;
    std::vector<const Buffer*> sent{&step};
    std::vector<uint32_t> words;
    Queue& q = gpu();
    const uint32_t max_x = std::min<uint32_t>(65535, m_dev.props().limits.maxComputeWorkGroupCount[0]);
    for (const Dispatch& x : ds) {
        if (x.storage.size() != x.kernel->n_storage)
            throw std::runtime_error("VULKAN: dispatch of " + x.kernel->name + " binds " +
                                     std::to_string(x.storage.size()) + " buffers, the kernel has " +
                                     std::to_string(x.kernel->n_storage));
        if (auto k = unmade().extract(id(x.kernel->pipeline))) {
            const Embedded& e = *k.mapped();
            q.add({kKernel, k.key(), e.n_storage, id(e.name), uint32_t(std::strlen(e.name)), id(e.wgsl),
                   uint32_t(std::strlen(e.wgsl))});
            q.kick();  // the browser makes it while the rest is recorded
        }
        const uint32_t gx = std::min(x.groups, max_x);
        words.insert(words.end(), {id(x.kernel->pipeline), gx, (x.groups + gx - 1) / gx});
        for (const Range& r : x.storage) {
            if (!r.buf || !r.buf->buf)
                throw std::runtime_error("VULKAN: dispatch of " + x.kernel->name + " has an unset binding");
            const VkDeviceSize size = r.size ? r.size : r.buf->size - r.off;
            if (r.off % m_dev.storage_align() || size > m_dev.max_binding())
                throw std::runtime_error("VULKAN: bad binding range for " + r.buf->name);
            words.insert(words.end(), {id(r.buf->buf), uint32_t(r.off), uint32_t(r.off >> 32), uint32_t(size)});
            if (r.buf == readback)
                parts.push_back({r.off, r.off + (size + 3) / 4 * 4});
            else if (r.buf->map && std::find(sent.begin(), sent.end(), r.buf) == sent.end())
                sent.push_back(r.buf);
        }
    }
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.from < b.from; });
    std::vector<Part> merged;
    for (const Part& p : parts)
        if (!merged.empty() && p.from <= merged.back().to)
            merged.back().to = std::max(merged.back().to, p.to);
        else
            merged.push_back(p);
    for (const Part& p : merged)
        words.insert(words.end(), {id(readback->buf), uint32_t(p.from), uint32_t(p.from >> 32), uint32_t(p.to - p.from),
                                   id(static_cast<uint8_t*>(readback->map) + p.from)});

    m_cb = next_id<VkCommandBuffer>();
    sides()[id(m_cb)] = {std::move(sent), !merged.empty()};
    q.add({kProgram, id(m_cb), id(step.buf), id(m_params.buf), uint32_t(slot), uint32_t(ds.size()),
           uint32_t(merged.size())});
    q.add_bytes(words.data(), words.size() * 4);
    q.finish();
}

Program::~Program() {
    release();
}

void Program::release() {
    if (m_cb) {
        sides().erase(id(m_cb));
        gpu().add({kDrop, id(m_cb)});
        m_cb = VK_NULL_HANDLE;
    }
    m_dev.destroy_buffer(m_params);
}

void Program::submit() {
    Queue& q = gpu();
    Side& s = sides()[id(m_cb)];
    if (s.unread)  // a look-ahead step nobody asked for: its results have to be taken before it can run again
        q.add({kWait, id(m_cb)});
    s.unread = s.reads_back;
    for (const Buffer* b : s.sent) {
        const uint32_t bytes = uint32_t((b->size + 3) / 4 * 4);
        q.add({kInline, id(b->buf), bytes});
        q.add_bytes(b->map, bytes);
    }
    q.add({kSubmit, id(m_cb)});
    q.kick();
}

void Program::wait() {
    Queue& q = gpu();
    q.add({kWait, id(m_cb)});
    q.finish();
    sides()[id(m_cb)].unread = false;
}

bool dump_program_wanted() {
    return false;
}
void dump_program(const Device&, const std::string&, const std::vector<Dispatch>&) {}

}  // namespace vkrt
