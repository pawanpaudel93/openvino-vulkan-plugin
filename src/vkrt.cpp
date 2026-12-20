#include "vkrt.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

namespace vkrt {
namespace {

// SPIR-V compiled at build time by glslc (-mfmt=num) from shaders/*.comp.
const uint32_t kSpvEmbed[] = {
#include "embed.spv.inc"
};
const uint32_t kSpvRmsnorm[] = {
#include "rmsnorm.spv.inc"
};
const uint32_t kSpvMatvec[] = {
#include "matvec.spv.inc"
};
const uint32_t kSpvGateup[] = {
#include "gateup.spv.inc"
};
const uint32_t kSpvQkrope[] = {
#include "qkrope.spv.inc"
};
const uint32_t kSpvAttn[] = {
#include "attn.spv.inc"
};
const uint32_t kSpvAttnSplit[] = {
#include "attn_split.spv.inc"
};
const uint32_t kSpvAttnMerge[] = {
#include "attn_merge.spv.inc"
};
const uint32_t kSpvMatvecQ4[] = {
#include "matvec_q4.spv.inc"
};
const uint32_t kSpvGateupMix[] = {
#include "gateup_mix.spv.inc"
};
const uint32_t kSpvPfEmbed[] = {
#include "pf_embed.spv.inc"
};
const uint32_t kSpvPfRmsnorm[] = {
#include "pf_rmsnorm.spv.inc"
};
const uint32_t kSpvPfMm[] = {
#include "pf_mm.spv.inc"
};
const uint32_t kSpvPfQkrope[] = {
#include "pf_qkrope.spv.inc"
};
const uint32_t kSpvPfAttn[] = {
#include "pf_attn.spv.inc"
};
const uint32_t kSpvConv[] = {
#include "conv.spv.inc"
};
const uint32_t kSpvDeltanet[] = {
#include "deltanet.spv.inc"
};
const uint32_t kSpvGateMul[] = {
#include "gate_mul.spv.inc"
};
// asymmetric weights: the kernels above built with -DZP (one more storage binding: the zero points)
const uint32_t kSpvEmbedZp[] = {
#include "embed_zp.spv.inc"
};
const uint32_t kSpvMatvecZp[] = {
#include "matvec_zp.spv.inc"
};
const uint32_t kSpvMatvecQ4Zp[] = {
#include "matvec_q4_zp.spv.inc"
};
const uint32_t kSpvGateupMixZp[] = {
#include "gateup_mix_zp.spv.inc"
};
const uint32_t kSpvPfEmbedZp[] = {
#include "pf_embed_zp.spv.inc"
};
const uint32_t kSpvPfMmZp[] = {
#include "pf_mm_zp.spv.inc"
};
// matvec.comp with -DZP -DMULTI: several independent matvec_zp linears in one dispatch (a job table, one more binding)
const uint32_t kSpvMatvecZpMulti[] = {
#include "matvec_zp_multi.spv.inc"
};
// Inkling attention: relbias.comp, and attn / attn_split / attn_merge / pf_attn built with -DINK (bias, sink,
// window, KV ring)
const uint32_t kSpvRelbias[] = {
#include "relbias.spv.inc"
};
const uint32_t kSpvAttnInk[] = {
#include "attn_ink.spv.inc"
};
const uint32_t kSpvAttnSplitInk[] = {
#include "attn_split_ink.spv.inc"
};
const uint32_t kSpvAttnMergeInk[] = {
#include "attn_merge_ink.spv.inc"
};
// pf_attn built with -DINK: chunk attention with per-token bias and sink, sliding window (RING 0)
const uint32_t kSpvPfAttnInk[] = {
#include "pf_attn_ink.spv.inc"
};

// Inkling-2 kernels
const uint32_t kSpvMatvecF32[] = {
#include "matvec_f32.spv.inc"
};
const uint32_t kSpvQprep[] = {
#include "qprep.spv.inc"
};
const uint32_t kSpvSconv[] = {
#include "sconv.spv.inc"
};
const uint32_t kSpvDynconv[] = {
#include "dynconv.spv.inc"
};
const uint32_t kSpvKvstore[] = {
#include "kvstore.spv.inc"
};
const uint32_t kSpvRouter[] = {
#include "router.spv.inc"
};
const uint32_t kSpvSoftcap[] = {
#include "softcap.spv.inc"
};
const uint32_t kSpvBlockres[] = {
#include "blockres.spv.inc"
};
const uint32_t kSpvMsgGate[] = {
#include "msg_gate.spv.inc"
};
// Inkling-2 decode kernels built with -DMULTI: several independent calls in one dispatch
const uint32_t kSpvMsgGateMulti[] = {
#include "msg_gate_multi.spv.inc"
};
const uint32_t kSpvRmsnormMulti[] = {
#include "rmsnorm_multi.spv.inc"
};
const uint32_t kSpvMatvecF32Multi[] = {
#include "matvec_f32_multi.spv.inc"
};
const uint32_t kSpvSconvMulti[] = {
#include "sconv_multi.spv.inc"
};
const uint32_t kSpvBlockresMulti[] = {
#include "blockres_multi.spv.inc"
};
const uint32_t kSpvDynconvMulti[] = {
#include "dynconv_multi.spv.inc"
};
// Inkling-2 prefill chunk kernels: the per-token kernels above built with -DPF, and the chunk convs / copy
const uint32_t kSpvQprepPf[] = {
#include "qprep_pf.spv.inc"
};
const uint32_t kSpvRelbiasPf[] = {
#include "relbias_pf.spv.inc"
};
const uint32_t kSpvKvstorePf[] = {
#include "kvstore_pf.spv.inc"
};
const uint32_t kSpvRouterPf[] = {
#include "router_pf.spv.inc"
};
const uint32_t kSpvBlockresPf[] = {
#include "blockres_pf.spv.inc"
};
const uint32_t kSpvMsgGatePf[] = {
#include "msg_gate_pf.spv.inc"
};
const uint32_t kSpvPfSconv[] = {
#include "pf_sconv.spv.inc"
};
const uint32_t kSpvPfDynconv[] = {
#include "pf_dynconv.spv.inc"
};
const uint32_t kSpvPfCopy[] = {
#include "pf_copy.spv.inc"
};
// Inkling's routed experts (u4 asymmetric)
const uint32_t kSpvMoeGateup[] = {
#include "moe_gateup.spv.inc"
};
const uint32_t kSpvMoeDown[] = {
#include "moe_down.spv.inc"
};
// Inkling chunked prompt reading: the MoE pipeline and the split-K small matmuls
const uint32_t kSpvPfRoute[] = {
#include "pf_route.spv.inc"
};
const uint32_t kSpvPfMoe[] = {
#include "pf_moe.spv.inc"
};
const uint32_t kSpvPfMoeCombine[] = {
#include "pf_moe_combine.spv.inc"
};
const uint32_t kSpvPfMmk[] = {
#include "pf_mmk.spv.inc"
};
const uint32_t kSpvPfMmkSum[] = {
#include "pf_mmk_sum.spv.inc"
};
const uint32_t kSpvPfMmF32[] = {
#include "pf_mm_f32.spv.inc"
};
const uint32_t kSpvPfMmZpr[] = {
#include "pf_mm_zpr.spv.inc"
};
// decode variants with fewer dispatches: matvec_qkv.comp, gateup.comp -DNORM, attn.comp -DROPE, qkrope.comp -DPACKED
const uint32_t kSpvMatvecQkv[] = {
#include "matvec_qkv.spv.inc"
};
const uint32_t kSpvGateupNorm[] = {
#include "gateup_norm.spv.inc"
};
const uint32_t kSpvQkropePacked[] = {
#include "qkrope_packed.spv.inc"
};
const uint32_t kSpvAttnRope[] = {
#include "attn_rope.spv.inc"
};
// greedy look-ahead: argmax.comp (and -DFINAL), embed.comp -DDEV_TOKEN (and with -DZP)
const uint32_t kSpvArgmax[] = {
#include "argmax.spv.inc"
};
const uint32_t kSpvArgmaxFinal[] = {
#include "argmax_final.spv.inc"
};
const uint32_t kSpvEmbedDev[] = {
#include "embed_dev.spv.inc"
};
const uint32_t kSpvEmbedZpDev[] = {
#include "embed_zp_dev.spv.inc"
};
// Muse Glimmer: fractional group offsets (-DOFF), post-norms added to the residual (-DADD), sliding window (-DWINDOW)
const uint32_t kSpvMatvecQ4Off[] = {
#include "matvec_q4_off.spv.inc"
};
const uint32_t kSpvGateupOff[] = {
#include "gateup_off.spv.inc"
};
const uint32_t kSpvPfMmOff[] = {
#include "pf_mm_off.spv.inc"
};
const uint32_t kSpvEmbedOff[] = {
#include "embed_off.spv.inc"
};
const uint32_t kSpvEmbedOffDev[] = {
#include "embed_off_dev.spv.inc"
};
const uint32_t kSpvPfEmbedOff[] = {
#include "pf_embed_off.spv.inc"
};
const uint32_t kSpvRmsnormAdd[] = {
#include "rmsnorm_add.spv.inc"
};
const uint32_t kSpvPfRmsnormAdd[] = {
#include "pf_rmsnorm_add.spv.inc"
};
const uint32_t kSpvAttnSplitWin[] = {
#include "attn_split_win.spv.inc"
};
const uint32_t kSpvAttnMergeWin[] = {
#include "attn_merge_win.spv.inc"
};
const uint32_t kSpvPfAttnWin[] = {
#include "pf_attn_win.spv.inc"
};

struct Embedded {
    const char* name;
    const uint32_t* code;
    size_t bytes;
    uint32_t n_storage;  // storage bindings 2..2+n-1, must match the shader
};

const Embedded kEmbedded[] = {
    {"embed", kSpvEmbed, sizeof kSpvEmbed, 3},       {"rmsnorm", kSpvRmsnorm, sizeof kSpvRmsnorm, 3},
    {"matvec", kSpvMatvec, sizeof kSpvMatvec, 4},    {"gateup", kSpvGateup, sizeof kSpvGateup, 5},
    {"qkrope", kSpvQkrope, sizeof kSpvQkrope, 7},    {"attn", kSpvAttn, sizeof kSpvAttn, 4},
    {"attn_split", kSpvAttnSplit, sizeof kSpvAttnSplit, 4}, {"attn_merge", kSpvAttnMerge, sizeof kSpvAttnMerge, 2},
    {"matvec_q4", kSpvMatvecQ4, sizeof kSpvMatvecQ4, 4}, {"gateup_mix", kSpvGateupMix, sizeof kSpvGateupMix, 5},
    {"pf_embed", kSpvPfEmbed, sizeof kSpvPfEmbed, 4},    {"pf_rmsnorm", kSpvPfRmsnorm, sizeof kSpvPfRmsnorm, 3},
    {"pf_mm", kSpvPfMm, sizeof kSpvPfMm, 4},             {"pf_qkrope", kSpvPfQkrope, sizeof kSpvPfQkrope, 7},
    {"pf_attn", kSpvPfAttn, sizeof kSpvPfAttn, 4},
    // hybrid (Gated DeltaNet) models
    {"conv", kSpvConv, sizeof kSpvConv, 3},              {"deltanet", kSpvDeltanet, sizeof kSpvDeltanet, 7},
    {"gate_mul", kSpvGateMul, sizeof kSpvGateMul, 2},
    // asymmetric (zero-point) weights
    {"embed_zp", kSpvEmbedZp, sizeof kSpvEmbedZp, 4},    {"matvec_zp", kSpvMatvecZp, sizeof kSpvMatvecZp, 5},
    {"matvec_q4_zp", kSpvMatvecQ4Zp, sizeof kSpvMatvecQ4Zp, 5},
    {"gateup_mix_zp", kSpvGateupMixZp, sizeof kSpvGateupMixZp, 6},
    {"pf_embed_zp", kSpvPfEmbedZp, sizeof kSpvPfEmbedZp, 5}, {"pf_mm_zp", kSpvPfMmZp, sizeof kSpvPfMmZp, 5},
    {"matvec_zp_multi", kSpvMatvecZpMulti, sizeof kSpvMatvecZpMulti, 6},
    // fused RMSNorm + linear (decode)
    {"matvec_qkv", kSpvMatvecQkv, sizeof kSpvMatvecQkv, 6},
    {"gateup_norm", kSpvGateupNorm, sizeof kSpvGateupNorm, 6}, {"attn_rope", kSpvAttnRope, sizeof kSpvAttnRope, 6},
    {"qkrope_packed", kSpvQkropePacked, sizeof kSpvQkropePacked, 5},
    // greedy look-ahead
    {"argmax", kSpvArgmax, sizeof kSpvArgmax, 2},       {"argmax_final", kSpvArgmaxFinal, sizeof kSpvArgmaxFinal, 3},
    {"embed_dev", kSpvEmbedDev, sizeof kSpvEmbedDev, 4}, {"embed_zp_dev", kSpvEmbedZpDev, sizeof kSpvEmbedZpDev, 5},
    // Muse Glimmer
    {"matvec_q4_off", kSpvMatvecQ4Off, sizeof kSpvMatvecQ4Off, 5},
    {"gateup_off", kSpvGateupOff, sizeof kSpvGateupOff, 6},
    {"pf_mm_off", kSpvPfMmOff, sizeof kSpvPfMmOff, 5},
    {"embed_off", kSpvEmbedOff, sizeof kSpvEmbedOff, 4},
    {"embed_off_dev", kSpvEmbedOffDev, sizeof kSpvEmbedOffDev, 5},
    {"pf_embed_off", kSpvPfEmbedOff, sizeof kSpvPfEmbedOff, 5},
    {"rmsnorm_add", kSpvRmsnormAdd, sizeof kSpvRmsnormAdd, 3},
    {"pf_rmsnorm_add", kSpvPfRmsnormAdd, sizeof kSpvPfRmsnormAdd, 3},
    {"attn_split_win", kSpvAttnSplitWin, sizeof kSpvAttnSplitWin, 4},
    {"attn_merge_win", kSpvAttnMergeWin, sizeof kSpvAttnMergeWin, 2},
    {"pf_attn_win", kSpvPfAttnWin, sizeof kSpvPfAttnWin, 4},
    // Inkling-2
    {"matvec_f32", kSpvMatvecF32, sizeof kSpvMatvecF32, 3},
    {"qprep", kSpvQprep, sizeof kSpvQprep, 2},
    {"sconv", kSpvSconv, sizeof kSpvSconv, 4},
    {"dynconv", kSpvDynconv, sizeof kSpvDynconv, 4},
    {"kvstore", kSpvKvstore, sizeof kSpvKvstore, 4},
    {"router", kSpvRouter, sizeof kSpvRouter, 3},
    {"softcap", kSpvSoftcap, sizeof kSpvSoftcap, 1},
    {"blockres", kSpvBlockres, sizeof kSpvBlockres, 4},
    {"msg_gate", kSpvMsgGate, sizeof kSpvMsgGate, 4},
    // Inkling attention
    {"relbias", kSpvRelbias, sizeof kSpvRelbias, 4},     {"attn_ink", kSpvAttnInk, sizeof kSpvAttnInk, 6},
    {"attn_split_ink", kSpvAttnSplitInk, sizeof kSpvAttnSplitInk, 5},
    {"attn_merge_ink", kSpvAttnMergeInk, sizeof kSpvAttnMergeInk, 3},
    // Inkling-2 prefill chunk (a chunk of st.n tokens from st.pos)
    {"qprep_pf", kSpvQprepPf, sizeof kSpvQprepPf, 2},
    {"relbias_pf", kSpvRelbiasPf, sizeof kSpvRelbiasPf, 4},
    {"kvstore_pf", kSpvKvstorePf, sizeof kSpvKvstorePf, 4},
    {"router_pf", kSpvRouterPf, sizeof kSpvRouterPf, 3},
    {"blockres_pf", kSpvBlockresPf, sizeof kSpvBlockresPf, 4},
    {"msg_gate_pf", kSpvMsgGatePf, sizeof kSpvMsgGatePf, 4},
    {"msg_gate_multi", kSpvMsgGateMulti, sizeof kSpvMsgGateMulti, 4},
    {"rmsnorm_multi", kSpvRmsnormMulti, sizeof kSpvRmsnormMulti, 3},
    {"matvec_f32_multi", kSpvMatvecF32Multi, sizeof kSpvMatvecF32Multi, 3},
    {"sconv_multi", kSpvSconvMulti, sizeof kSpvSconvMulti, 4},
    {"blockres_multi", kSpvBlockresMulti, sizeof kSpvBlockresMulti, 4},
    {"dynconv_multi", kSpvDynconvMulti, sizeof kSpvDynconvMulti, 4},
    {"pf_sconv", kSpvPfSconv, sizeof kSpvPfSconv, 4},
    {"pf_dynconv", kSpvPfDynconv, sizeof kSpvPfDynconv, 4},
    {"pf_copy", kSpvPfCopy, sizeof kSpvPfCopy, 2},
    {"pf_attn_ink", kSpvPfAttnInk, sizeof kSpvPfAttnInk, 6},
    // Inkling MoE (decode): router buffer `uint ids[8]; float weights[8];`
    {"moe_gateup", kSpvMoeGateup, sizeof kSpvMoeGateup, 7}, {"moe_down", kSpvMoeDown, sizeof kSpvMoeDown, 6},
    // Inkling chunked prompt reading: routing plan, chunk experts, combine; split-K small matmuls
    {"pf_route", kSpvPfRoute, sizeof kSpvPfRoute, 2},    {"pf_moe", kSpvPfMoe, sizeof kSpvPfMoe, 6},
    {"pf_moe_combine", kSpvPfMoeCombine, sizeof kSpvPfMoeCombine, 3},
    {"pf_mmk", kSpvPfMmk, sizeof kSpvPfMmk, 5},          {"pf_mmk_sum", kSpvPfMmkSum, sizeof kSpvPfMmkSum, 3},
    {"pf_mm_f32", kSpvPfMmF32, sizeof kSpvPfMmF32, 3},
    // the chunk's wide asymmetric linears: 128 x 64 tiles, weights in registers
    {"pf_mm_zpr", kSpvPfMmZpr, sizeof kSpvPfMmZpr, 5},
};

[[noreturn]] void fail(const std::string& what, VkResult r) {
    throw std::runtime_error("VULKAN: " + what + " failed (VkResult " + std::to_string(int(r)) + ")");
}

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS)
        fail(what, r);
}

VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    return (v + a - 1) / a * a;
}

void compute_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
}

}  // namespace

// ---------------------------------------------------------------- Device

// What the kernels need from a device (shaders/*.comp), or "" when it has it all.
std::string Device::unsuitable(VkPhysicalDevice pd) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    const VkPhysicalDeviceLimits& l = p.limits;
    std::string why;
    auto need = [&](bool ok, const std::string& what) {
        if (!ok)
            why += (why.empty() ? "" : ", ") + what;
    };
    need(p.apiVersion >= VK_API_VERSION_1_2, "Vulkan 1.2");
    need(l.maxComputeWorkGroupInvocations >= 256, "256 invocations per workgroup");
    need(l.maxComputeWorkGroupSize[0] >= 256, "workgroup size x >= 256");
    need(l.maxPerStageDescriptorStorageBuffers >= kMaxStorageBindings,
         std::to_string(kMaxStorageBindings) + " storage buffers per stage");
    need(l.maxPerStageDescriptorUniformBuffers >= 2, "2 uniform buffers per stage");
    need(l.maxComputeSharedMemorySize >= kSharedBytes,
         std::to_string(kSharedBytes) + " bytes of workgroup shared memory");
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
    bool compute = false;
    for (const auto& q : qf)
        compute |= (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    need(compute, "a compute queue");
    return why.empty() ? "" : std::string(p.deviceName) + " lacks " + why;
}

Device::Device() {
    // A throw part-way leaves Vulkan objects that no destructor would free.
    try {
        init();
    } catch (...) {
        release();
        throw;
    }
}

void Device::init() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "openvino_vulkan_plugin";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    check(vkCreateInstance(&ici, nullptr, &m_inst), "vkCreateInstance (is a Vulkan loader + ICD installed?)");

    uint32_t n = 0;
    check(vkEnumeratePhysicalDevices(m_inst, &n, nullptr), "vkEnumeratePhysicalDevices");
    if (n == 0)
        throw std::runtime_error("VULKAN: no Vulkan physical device found (check vulkaninfo)");
    std::vector<VkPhysicalDevice> devs(n);
    const VkResult er = vkEnumeratePhysicalDevices(m_inst, &n, devs.data());
    if (er != VK_SUCCESS && er != VK_INCOMPLETE)
        fail("vkEnumeratePhysicalDevices", er);
    // A real GPU first; a CPU implementation (lavapipe) is used when nothing else exists. Devices without what the
    // kernels need are skipped.
    int best = -1, best_rank = -1;
    std::string rejected;
    for (uint32_t i = 0; i < n; ++i) {
        if (std::string why = unsuitable(devs[i]); !why.empty()) {
            rejected += (rejected.empty() ? "" : "; ") + why;
            continue;
        }
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        int rank = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 4
                   : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3
                   : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    ? 2
                                                                            : 1;
        if (rank > best_rank)
            best = int(i), best_rank = rank;
    }
    if (best < 0)
        throw std::runtime_error("VULKAN: no usable Vulkan device: " + rejected);
    m_phys = devs[best];
    vkGetPhysicalDeviceProperties(m_phys, &m_props);
    vkGetPhysicalDeviceMemoryProperties(m_phys, &m_mem);

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(m_phys, &nq, qf.data());
    m_qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            m_qfam = i;
            break;
        }
    if (m_qfam == UINT32_MAX)
        throw std::runtime_error("VULKAN: the device has no compute queue");

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = m_qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    // No optional features: int8 weights are read as packed uint words and f16 KV values via packHalf2x16, so
    // neither 8-bit/16-bit storage nor shaderFloat16 is required.
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    check(vkCreateDevice(m_phys, &dci, nullptr, &m_dev), "vkCreateDevice");
    vkGetDeviceQueue(m_dev, m_qfam, 0, &m_queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = m_qfam;
    check(vkCreateCommandPool(m_dev, &pci, nullptr, &m_pool), "vkCreateCommandPool");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(m_dev, &fci, nullptr, &m_fence), "vkCreateFence");

    m_staging = create_buffer("staging", 32ull << 20, Mem::HostUpload,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
}

Device::~Device() {
    release();
}

void Device::destroy_kernel(Kernel& k) {
    // vkDestroy* accept VK_NULL_HANDLE, so a partly created kernel is fine
    vkDestroyPipeline(m_dev, k.pipeline, nullptr);
    vkDestroyPipelineLayout(m_dev, k.layout, nullptr);
    vkDestroyDescriptorSetLayout(m_dev, k.dsl, nullptr);
    vkDestroyShaderModule(m_dev, k.module, nullptr);
    k = Kernel{};
}

// Safe on a partly initialized device (each handle is checked or VK_NULL_HANDLE).
void Device::release() {
    m_staged.clear();
    if (m_dev) {
        vkDeviceWaitIdle(m_dev);
        destroy_buffer(m_staging);
        for (auto& k : m_kernels)
            destroy_kernel(*k);
        m_kernels.clear();
        vkDestroyFence(m_dev, m_fence, nullptr);
        vkDestroyCommandPool(m_dev, m_pool, nullptr);
        vkDestroyDevice(m_dev, nullptr);
        m_dev = VK_NULL_HANDLE;
    }
    if (m_inst)
        vkDestroyInstance(m_inst, nullptr);
    m_inst = VK_NULL_HANDLE;
}

VkDeviceSize Device::device_memory_bytes() const {
    VkDeviceSize best = 0, any = 0;
    for (uint32_t i = 0; i < m_mem.memoryHeapCount; ++i) {
        any = std::max(any, m_mem.memoryHeaps[i].size);
        if (m_mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            best = std::max(best, m_mem.memoryHeaps[i].size);
    }
    return best ? best : any;
}

std::string Device::description() const {
    const uint32_t v = m_props.apiVersion;
    return std::string(m_props.deviceName) + ", Vulkan " + std::to_string(VK_API_VERSION_MAJOR(v)) + "." +
           std::to_string(VK_API_VERSION_MINOR(v)) + "." + std::to_string(VK_API_VERSION_PATCH(v));
}

VkDeviceSize Device::storage_align() const {
    return std::max<VkDeviceSize>(256, m_props.limits.minStorageBufferOffsetAlignment);
}

VkDeviceSize Device::max_binding() const {
    return std::min<VkDeviceSize>(kMaxWideBinding,
                                  std::max<VkDeviceSize>(kMaxBinding, m_props.limits.maxStorageBufferRange));
}

VkDeviceSize Device::uniform_align() const {
    return std::max<VkDeviceSize>(256, m_props.limits.minUniformBufferOffsetAlignment);
}

uint32_t Device::find_memory(uint32_t type_bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer,
                             VkMemoryPropertyFlags* got) const {
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < m_mem.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = m_mem.memoryTypes[i].propertyFlags;
        if (!(type_bits & (1u << i)) || (f & want) != want)
            continue;
        const int score = __builtin_popcount(f & prefer);
        if (score > best_score)
            best = int(i), best_score = score;
    }
    if (best < 0)
        throw std::runtime_error("VULKAN: no suitable memory type");
    if (got)
        *got = m_mem.memoryTypes[best].propertyFlags;
    return uint32_t(best);
}

Buffer Device::create_buffer(const std::string& name, VkDeviceSize size, Mem mem, VkBufferUsageFlags usage) {
    Buffer b;
    b.name = name;
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<VkDeviceSize>(size, 16);
    bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(m_dev, &bci, nullptr, &b.buf), ("vkCreateBuffer " + name).c_str());
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(m_dev, b.buf, &req);
    VkMemoryPropertyFlags want = 0, prefer = 0, got = 0;
    switch (mem) {
    case Mem::DeviceLocal:
        prefer = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        break;
    case Mem::HostUpload:
        want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        break;
    case Mem::HostReadback:
        want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        prefer = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        break;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory(req.memoryTypeBits, want, prefer, &got);
    VkResult r = vkAllocateMemory(m_dev, &mai, nullptr, &b.mem);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(m_dev, b.buf, nullptr);
        fail("vkAllocateMemory " + name + " (" + std::to_string(req.size >> 20) + " MiB)", r);
    }
    try {
        check(vkBindBufferMemory(m_dev, b.buf, b.mem, 0), "vkBindBufferMemory");
        if (mem != Mem::DeviceLocal) {
            check(vkMapMemory(m_dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
            b.coherent = (got & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        }
    } catch (...) {
        destroy_buffer(b);
        throw;
    }
    m_allocated += req.size;
    return b;
}

void Device::destroy_buffer(Buffer& b) {
    if (b.map)
        vkUnmapMemory(m_dev, b.mem);
    if (b.buf)
        vkDestroyBuffer(m_dev, b.buf, nullptr);
    if (b.mem)
        vkFreeMemory(m_dev, b.mem, nullptr);
    b = Buffer{};
}

void Device::one_shot(const std::function<void(VkCommandBuffer)>& rec) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = m_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    check(vkAllocateCommandBuffers(m_dev, &ai, &cb), "vkAllocateCommandBuffers");
    try {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer (upload)");
        rec(cb);
        check(vkEndCommandBuffer(cb), "vkEndCommandBuffer (upload)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(vkQueueSubmit(m_queue, 1, &si, m_fence), "vkQueueSubmit (upload)");
        check(vkWaitForFences(m_dev, 1, &m_fence, VK_TRUE, UINT64_MAX), "vkWaitForFences (upload)");
        check(vkResetFences(m_dev, 1, &m_fence), "vkResetFences (upload)");
    } catch (...) {
        // leave the fence unsignaled and the command buffer idle before freeing it
        vkDeviceWaitIdle(m_dev);
        vkResetFences(m_dev, 1, &m_fence);
        vkFreeCommandBuffers(m_dev, m_pool, 1, &cb);
        throw;
    }
    vkFreeCommandBuffers(m_dev, m_pool, 1, &cb);
}

void Device::upload(const Buffer& dst, VkDeviceSize off, const void* data, VkDeviceSize size) {
    flush_staged();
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

void Device::flush_staged() {
    if (m_staged.empty())
        return;
    std::vector<Staged> todo;
    todo.swap(m_staged);  // cleared even when the submit throws
    m_staged_bytes = 0;
    one_shot([&](VkCommandBuffer cb) {
        for (const Staged& s : todo)
            vkCmdCopyBuffer(cb, m_staging.buf, s.dst, 1, &s.copy);
    });
}

void Device::fill_zero(const Buffer& dst) {
    flush_staged();
    one_shot([&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, dst.buf, 0, VK_WHOLE_SIZE, 0); });
}

void Device::download(const Buffer& src, VkDeviceSize off, void* data, VkDeviceSize size) {
    flush_staged();
    auto* out = static_cast<uint8_t*>(data);
    for (VkDeviceSize done = 0; done < size;) {
        const VkDeviceSize n = std::min(size - done, m_staging.size);
        one_shot([&](VkCommandBuffer cb) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                                 0, nullptr, 0, nullptr);
            VkBufferCopy c{off + done, 0, n};
            vkCmdCopyBuffer(cb, src.buf, m_staging.buf, 1, &c);
            VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr,
                                 0, nullptr);
        });
        std::memcpy(out + done, m_staging.map, n);
        done += n;
    }
}

const Kernel& Device::kernel(const std::string& name) {
    for (const auto& k : m_kernels)
        if (k->name == name)
            return *k;
    const Embedded* e = nullptr;
    for (const auto& x : kEmbedded)
        if (name == x.name)
            e = &x;
    if (!e)
        throw std::runtime_error("VULKAN: no embedded kernel '" + name + "'");
    auto k = std::make_unique<Kernel>();
    k->name = name;
    k->n_storage = e->n_storage;
    try {
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = e->bytes;
        smi.pCode = e->code;
        check(vkCreateShaderModule(m_dev, &smi, nullptr, &k->module), ("vkCreateShaderModule " + name).c_str());

        std::vector<VkDescriptorSetLayoutBinding> b(2 + e->n_storage);
        for (uint32_t i = 0; i < b.size(); ++i) {
            b[i].binding = i;
            b[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = uint32_t(b.size());
        dli.pBindings = b.data();
        check(vkCreateDescriptorSetLayout(m_dev, &dli, nullptr, &k->dsl), "vkCreateDescriptorSetLayout");
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &k->dsl;
        check(vkCreatePipelineLayout(m_dev, &pli, nullptr, &k->layout), "vkCreatePipelineLayout");
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = k->module;
        cpi.stage.pName = "main";
        cpi.layout = k->layout;
        check(vkCreateComputePipelines(m_dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &k->pipeline),
              ("vkCreateComputePipelines " + name).c_str());
    } catch (...) {
        destroy_kernel(*k);  // the parts created so far
        throw;
    }
    m_kernels.push_back(std::move(k));
    return *m_kernels.back();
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
    Device& dev = m_dev;
    VkDevice d = dev.dev();
    const VkDeviceSize slot = dev.uniform_align();
    m_n_dispatches = ds.size();

    // all Params in one device-local uniform buffer, one aligned slot per dispatch, uploaded once
    std::vector<uint8_t> blob(ds.size() * slot, 0);
    for (size_t i = 0; i < ds.size(); ++i)
        std::memcpy(&blob[i * slot], &ds[i].params, sizeof(Params));
    m_params = dev.create_buffer("params", std::max<VkDeviceSize>(blob.size(), 256), Device::Mem::DeviceLocal,
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    dev.upload(m_params, 0, blob.data(), blob.size());

    uint32_t n_storage = 0;
    for (const auto& x : ds) {
        if (!x.kernel)
            throw std::runtime_error("VULKAN: a dispatch has no kernel (the engine did not create it for this model)");
        if (x.storage.size() != x.kernel->n_storage)
            throw std::runtime_error("VULKAN: dispatch of " + x.kernel->name + " binds " +
                                     std::to_string(x.storage.size()) + " buffers, the kernel has " +
                                     std::to_string(x.kernel->n_storage));
        n_storage += x.kernel->n_storage;
    }
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, uint32_t(2 * ds.size())},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, std::max(1u, n_storage)}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = uint32_t(std::max<size_t>(1, ds.size()));
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(d, &dpi, nullptr, &m_dpool), "vkCreateDescriptorPool");

    std::vector<VkDescriptorSet> sets(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = m_dpool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &ds[i].kernel->dsl;
        check(vkAllocateDescriptorSets(d, &ai, &sets[i]), "vkAllocateDescriptorSets");
        std::vector<VkDescriptorBufferInfo> bi(2 + ds[i].storage.size());
        bi[0] = {step.buf, 0, sizeof(Step)};
        bi[1] = {m_params.buf, i * slot, sizeof(Params)};
        for (size_t j = 0; j < ds[i].storage.size(); ++j) {
            const Range& r = ds[i].storage[j];
            if (!r.buf || !r.buf->buf)
                throw std::runtime_error("VULKAN: dispatch of " + ds[i].kernel->name + " has an unset binding");
            const VkDeviceSize size = r.size ? r.size : r.buf->size - r.off;
            if (r.off % dev.storage_align() || size > dev.max_binding())
                throw std::runtime_error("VULKAN: bad binding range for " + r.buf->name);
            bi[2 + j] = {r.buf->buf, r.off, size};
        }
        std::vector<VkWriteDescriptorSet> w(bi.size());
        for (size_t j = 0; j < bi.size(); ++j) {
            w[j] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[j].dstSet = sets[i];
            w[j].dstBinding = uint32_t(j);
            w[j].descriptorCount = 1;
            w[j].descriptorType = j < 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[j].pBufferInfo = &bi[j];
        }
        vkUpdateDescriptorSets(d, uint32_t(w.size()), w.data(), 0, nullptr);
    }

    // record once
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = dev.pool();
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(d, &ai, &m_cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(m_cb, &bi), "vkBeginCommandBuffer");
    // Work submitted earlier (the previous token's program) wrote buffers this one reads: order against it.
    compute_barrier(m_cb);
    const uint32_t max_x = std::min<uint32_t>(65535, dev.props().limits.maxComputeWorkGroupCount[0]);
    VkPipeline bound = VK_NULL_HANDLE;
    for (size_t i = 0; i < ds.size(); ++i) {
        const Kernel& k = *ds[i].kernel;
        if (k.pipeline != bound) {
            vkCmdBindPipeline(m_cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
            bound = k.pipeline;
        }
        vkCmdBindDescriptorSets(m_cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, 1, &sets[i], 0, nullptr);
        const uint32_t gx = std::min(ds[i].groups, max_x);
        const uint32_t gy = (ds[i].groups + gx - 1) / gx;
        vkCmdDispatch(m_cb, gx, gy, 1);
        if (ds[i].barrier_after && i + 1 < ds.size()) {
            compute_barrier(m_cb);
            ++m_n_barriers;
        }
    }
    if (readback) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(m_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    check(vkEndCommandBuffer(m_cb), "vkEndCommandBuffer");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(d, &fci, nullptr, &m_fence), "vkCreateFence");
}

Program::~Program() {
    release();
}

// Safe on a partly built program (unset handles are VK_NULL_HANDLE).
void Program::release() {
    VkDevice d = m_dev.dev();
    vkDeviceWaitIdle(d);
    vkDestroyFence(d, m_fence, nullptr);
    if (m_cb)
        vkFreeCommandBuffers(d, m_dev.pool(), 1, &m_cb);
    vkDestroyDescriptorPool(d, m_dpool, nullptr);
    m_dev.destroy_buffer(m_params);
    m_fence = VK_NULL_HANDLE, m_cb = VK_NULL_HANDLE, m_dpool = VK_NULL_HANDLE;
}

void Program::submit() {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m_cb;
    check(vkQueueSubmit(m_dev.queue(), 1, &si, m_fence), "vkQueueSubmit");
}

void Program::wait() {
    const VkResult r = vkWaitForFences(m_dev.dev(), 1, &m_fence, VK_TRUE, UINT64_MAX);
    // reset even after a failed wait, so the next submit does not reuse a signaled or pending fence
    const VkResult rr = vkResetFences(m_dev.dev(), 1, &m_fence);
    check(r, "vkWaitForFences");
    check(rr, "vkResetFences");
}

bool dump_program_wanted() {
    static const bool v = [] {
        const char* e = std::getenv("OV_VULKAN_DUMP_PROGRAM");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return v;
}

void dump_program(const Device& dev, const std::string& label, const std::vector<Dispatch>& ds) {
    // the grid as Program::init records it
    const uint32_t max_x = std::min<uint32_t>(65535, dev.props().limits.maxComputeWorkGroupCount[0]);
    auto line = [](const std::string& s) {
        std::fprintf(stderr, "[VULKAN] dump%s\n", s.c_str());
    };
    std::map<const Buffer*, size_t> ids;
    std::vector<const Buffer*> order;
    for (const Dispatch& x : ds)
        for (const Range& r : x.storage)
            if (r.buf && ids.emplace(r.buf, order.size()).second)
                order.push_back(r.buf);
    {
        std::ostringstream s;
        s << "head {\"program\":\"" << label << "\",\"dispatches\":" << ds.size() << ",\"buffers\":" << order.size()
          << ",\"maxX\":" << max_x << "}";
        line(s.str());
    }
    for (size_t i = 0; i < order.size(); ++i) {
        std::ostringstream s;
        s << "buf {\"program\":\"" << label << "\",\"id\":" << i << ",\"name\":\"" << order[i]->name
          << "\",\"size\":" << order[i]->size << ",\"host\":" << (order[i]->map ? 1 : 0) << "}";
        line(s.str());
    }
    for (size_t i = 0; i < ds.size(); ++i) {
        const Dispatch& x = ds[i];
        const uint32_t gx = std::min(x.groups, max_x), gy = (x.groups + gx - 1) / gx;
        std::ostringstream s;
        s.precision(9);
        s << " {\"p\":\"" << label << "\",\"i\":" << i << ",\"k\":\"" << x.kernel->name << "\",\"g\":[" << gx << ","
          << gy << ",1],\"u\":[";
        for (int j = 0; j < 12; ++j)
            s << (j ? "," : "") << x.params.u[j];
        s << "],\"f\":[";
        for (int j = 0; j < 4; ++j)
            s << (j ? "," : "") << x.params.f[j];
        s << "],\"b\":[";
        for (size_t j = 0; j < x.storage.size(); ++j) {
            const Range& r = x.storage[j];
            const VkDeviceSize size = r.buf ? (r.size ? r.size : r.buf->size - r.off) : 0;
            s << (j ? "," : "") << "[" << (r.buf ? long(ids[r.buf]) : -1) << "," << r.off << "," << size << ","
              << (r.size ? 1 : 0) << "]";
        }
        s << "],\"bar\":" << (x.barrier_after && i + 1 < ds.size() ? 1 : 0) << "}";
        line(s.str());
    }
    std::fflush(stderr);
}

}  // namespace vkrt
