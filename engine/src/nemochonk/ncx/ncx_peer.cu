// ncx_peer.cu - multi-GPU routed experts for ncx (see ncx_peer.hpp)
#include "ncx_peer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <thread>

namespace ncx {

namespace {

#define PCK(x)                                                                                         \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            char b_[512];                                                                              \
            std::snprintf(b_, sizeof b_, "CUDA %s at %s:%d: %s", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            err = b_;                                                                                  \
            return false;                                                                              \
        }                                                                                              \
    } while (0)
#define PCK_FATAL(x)                                                                                   \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "[ncx-peer] CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

static inline uint64_t align256(const Expert& x) { return (x.bytes + 255ull) & ~255ull; }
static inline uint64_t align256_u(uint64_t b) { return (b + 255ull) & ~255ull; }

// Each peer reduces the pairs of the experts it owns (in k order) into one weighted [T, 768] fp32 partial row;
// the primary adds its own pairs (in k order) and the peers' partial sums, then rounds to bf16. This cuts the
// host-staged return payload 10x versus copying every pair row back across PCIe.
__global__ void k_combine_psum(const float* __restrict__ y0, const float* __restrict__ p1, const float* __restrict__ p2,
                               const float* __restrict__ p3, const int32_t* __restrict__ ids,
                               const float* __restrict__ wts, const uint8_t* __restrict__ owner, int K10,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (owner[ids[p]] == 0) acc = fmaf(y0[p * 768 + j], wts[p], acc);
        }
        if (p1) acc += p1[(size_t)t * 768 + j];
        if (p2) acc += p2[(size_t)t * 768 + j];
        if (p3) acc += p3[(size_t)t * 768 + j];
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}
__global__ void k_peer_psum(float* __restrict__ psum, const float* __restrict__ y, const ExpDesc* __restrict__ tab,
                            const int32_t* __restrict__ ids, const float* __restrict__ wts, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < 10; ++k) {
            const size_t p = (size_t)t * 10 + k;
            if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        psum[(size_t)t * 768 + j] = acc;
    }
}

__global__ void k_combine_peer_psum_accum(const float* __restrict__ p1, const float* __restrict__ p2,
                                          const float* __restrict__ p3, float* __restrict__ z_acc, int T, bool first_group) {
    const int t = blockIdx.x;
    if (t >= T) return;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        const size_t i = (size_t)t * 768 + j;
        float acc = first_group ? 0.f : z_acc[i];
        if (p1) acc += p1[i];
        if (p2) acc += p2[i];
        if (p3) acc += p3[i];
        z_acc[i] = acc;
    }
}

// ---- direct mode: mailbox in pinned host memory, flags polled inside kernels ----
struct Mailbox {
    uint32_t in_flag;  uint32_t pad0[31];   // written by the primary: call number whose inputs are ready
    uint32_t out_flag; uint32_t pad1[31];   // written by the peer: call number whose rows are ready
    int32_t ids[8 * 10];
    uint16_t lat[8 * 768];
    float wts[8 * 10];
    float psum[8 * 768];
    unsigned long long dbg[64][8];  // NCX_PEER_TIME: globaltimer stamps per call (seq % 64), see the kernels below
};
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
// .acquire / .release need sm_70+ (PTX ISA); Pascal (sm_6x) falls back to volatile accesses + a system fence (nc-vast2)
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
// primary: publish ids + routing weights + latent of this call
__global__ void k_pm_send(Mailbox* mb, const uint32_t* c0, const int32_t* ids, const uint16_t* lat, const float* wts, int T) {
    volatile int32_t* mi = mb->ids;
    volatile uint16_t* ml = mb->lat;
    volatile float* mw = mb->wts;
    const unsigned long long t0 = gtimer();
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) { mi[i] = ids[i]; mw[i] = wts[i]; }
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) ml[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_rel(&mb->in_flag, *c0 + 1);
        const unsigned s = (*c0 + 1) & 63;
        mb->dbg[s][0] = t0;
        mb->dbg[s][1] = gtimer();
    }
}
// peer: wait for the inputs of this call and copy them to local buffers
__global__ void k_pm_recv(Mailbox* mb, const uint32_t* c1, int32_t* ids, uint16_t* lat, float* wts, int T) {
    __shared__ uint32_t want;
    if (threadIdx.x == 0) {
        want = *c1 + 1;
        mb->dbg[want & 63][4] = gtimer();
        while (ld_acq(&mb->in_flag) < want) {}
        __threadfence_system();
        mb->dbg[want & 63][5] = gtimer();
    }
    __syncthreads();
    const volatile int32_t* mi = mb->ids;
    const volatile uint16_t* ml = mb->lat;
    const volatile float* mw = mb->wts;
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) { ids[i] = mi[i]; wts[i] = mw[i]; }
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) lat[i] = ml[i];
    __syncthreads();
    if (threadIdx.x == 0) mb->dbg[want & 63][6] = gtimer();
}
// peer: reduce the weighted rows of the pairs it owns into [T, 768], publish, then advance the call counter
__global__ void k_pm_store(Mailbox* mb, uint32_t* c1, const ExpDesc* tab, const int32_t* ids, const float* wts,
                           const float* y, int T) {
    volatile float* mp = mb->psum;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        for (int t = 0; t < T; ++t) {
            float acc = 0.f;
            for (int k = 0; k < 10; ++k) {
                const size_t p = (size_t)t * 10 + k;
                if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
            }
            mp[(size_t)t * 768 + j] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t w = *c1 + 1;
        st_rel(&mb->out_flag, w);
        mb->dbg[w & 63][7] = gtimer();
        *c1 = w;
    }
}
// primary: wait for every peer's partial sums of this call, add them to the primary-owned pairs in k order
__global__ void k_pm_combine(Mailbox* m1, Mailbox* m2, Mailbox* m3, const uint32_t* c0, const float* __restrict__ y0,
                             const int32_t* __restrict__ ids, const float* __restrict__ wts, const uint8_t* __restrict__ owner,
                             int K10, __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) {
        const uint32_t want = *c0 + 1;
        const unsigned long long ts = gtimer();
        if (m1) { while (ld_acq(&m1->out_flag) < want) {} }
        if (m2) { while (ld_acq(&m2->out_flag) < want) {} }
        if (m3) { while (ld_acq(&m3->out_flag) < want) {} }
        __threadfence_system();
        if (blockIdx.x == 0 && m1) { m1->dbg[want & 63][2] = ts; m1->dbg[want & 63][3] = gtimer(); }
    }
    __syncthreads();
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (owner[ids[p]] == 0) acc = fmaf(y0[p * 768 + j], wts[p], acc);
        }
        if (m1) acc += ((const volatile float*)m1->psum)[(size_t)t * 768 + j];
        if (m2) acc += ((const volatile float*)m2->psum)[(size_t)t * 768 + j];
        if (m3) acc += ((const volatile float*)m3->psum)[(size_t)t * 768 + j];
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}
__global__ void k_pm_inc(uint32_t* c) { *c += 1; }

}  // namespace

// ---------------------------------------------------------------------------------------------
// planner
// ---------------------------------------------------------------------------------------------
bool peer_plan_pool(const Pack& pack, const uint64_t cap_bytes[kMaxCards], int n_cards, PeerPlan& out, std::string& err) {
    out = PeerPlan{};
    out.n_moe = (int)pack.moe_ids.size();
    out.n_exp = pack.n_experts;
    if (n_cards < 2 || n_cards > kMaxCards) { err = "peer plan: bad card count"; return false; }
    if (pack.experts.size() != (size_t)out.n_moe * (size_t)out.n_exp || pack.experts.empty()) { err = "peer plan: bad expert directory"; return false; }
    out.owner.assign(pack.experts.size(), 0);
    std::vector<int> order(pack.experts.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const auto& xa = pack.experts[(size_t)a];
        const auto& xb = pack.experts[(size_t)b];
        if (xa.p_hit != xb.p_hit) return xa.p_hit > xb.p_hit;
        return xa.bytes > xb.bytes;
    });
    uint64_t used[kMaxCards] = {0, 0, 0, 0};
    double heat[kMaxCards] = {0, 0, 0, 0};
    bool any = false;
    for (int g : order) {
        const uint64_t bytes = align256(pack.experts[(size_t)g]);
        const double h = pack.experts[(size_t)g].p_hit > 0.f ? (double)pack.experts[(size_t)g].p_hit : 0.0;
        int best = -1;
        double bs = 1e300;
        for (int r = 1; r < n_cards; ++r) {
            if (used[r] + bytes > cap_bytes[r]) continue;
            const double sc = (heat[r] + h) / (double)std::max<uint64_t>(1, cap_bytes[r]);
            if (sc < bs) { bs = sc; best = r; }
        }
        if (best < 0) continue;
        out.owner[(size_t)g] = (uint8_t)best;
        used[best] += bytes;
        heat[best] += h;
        any = true;
    }
    if (!any) { err = "no expert fits in the peer VRAM budget"; out.out_of_room = true; return false; }
    for (int r = 0; r < kMaxCards; ++r) { out.bytes[r] = used[r]; out.heat[r] = heat[r]; }
    return true;
}

bool peer_plan_owner(const Pack& pack, const uint64_t cap_bytes[kMaxCards], int n_cards, double s0, PeerPlan& out,
                     std::string& err) {
    const int n_moe = (int)pack.moe_ids.size(), n_exp = pack.n_experts;
    out = PeerPlan{};
    out.n_moe = n_moe;
    out.n_exp = n_exp;
    if (n_cards < 2 || n_cards > kMaxCards) { err = "peer plan: bad card count"; return false; }
    if (n_moe <= 0 || n_exp <= 0 || pack.experts.size() != (size_t)n_moe * (size_t)n_exp) {
        err = "peer plan: bad expert directory";
        return false;
    }
    if (!(s0 > 0.0 && s0 < 1.0)) { err = "peer plan: share must be in (0,1)"; return false; }
    double total = 0;
    for (const auto& x : pack.experts) total += (double)align256(x);
    double cap_sum = 0;
    for (int r = 0; r < n_cards; ++r) cap_sum += (double)cap_bytes[r];
    if (cap_sum < total) { err = "peer plan: the cards cannot hold all experts"; out.out_of_room = true; return false; }
    double peer_cap_sum = 0;
    for (int r = 1; r < n_cards; ++r) peer_cap_sum += (double)cap_bytes[r];
    if (peer_cap_sum <= 0) { err = "peer plan: no peer VRAM available"; out.out_of_room = true; return false; }
    double w[kMaxCards] = {0, 0, 0, 0};
    w[0] = s0;
    for (int r = 1; r < n_cards; ++r) w[r] = (1.0 - s0) * (double)cap_bytes[r] / peer_cap_sum;
    out.owner.assign((size_t)n_moe * (size_t)n_exp, 0);
    double used[kMaxCards] = {0, 0, 0, 0};
    std::vector<int> order((size_t)n_exp);
    std::vector<double> heat((size_t)n_exp);
    for (int m = 0; m < n_moe; ++m) {
        const Expert* ex = &pack.experts[(size_t)m * (size_t)n_exp];
        double B = 0, H = 0;
        for (int e = 0; e < n_exp; ++e) {
            B += (double)align256(ex[e]);
            heat[(size_t)e] = ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0;
            H += heat[(size_t)e];
        }
        if (H <= 0.0) { for (auto& h : heat) h = 1.0; H = (double)n_exp; }
        double quota[kMaxCards] = {0, 0, 0, 0};
        for (int r = 0; r < n_cards; ++r) quota[r] = (double)cap_bytes[r] * B / total;
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (heat[(size_t)a] != heat[(size_t)b]) return heat[(size_t)a] > heat[(size_t)b];
            if (ex[a].bytes != ex[b].bytes) return ex[a].bytes > ex[b].bytes;
            return a < b;
        });
        double lh[kMaxCards] = {0, 0, 0, 0}, lb[kMaxCards] = {0, 0, 0, 0};
        for (int e : order) {
            const double b = (double)align256(ex[e]), h = heat[(size_t)e];
            int best = -1;
            double bs = 1e300;
            for (int r = 0; r < n_cards; ++r) {
                if (lb[r] + b > quota[r] + 1e-6) continue;
                if (w[r] <= 0.0) continue;
                const double sc = (lh[r] + h) / (w[r] * H);
                if (sc < bs) { bs = sc; best = r; }
            }
            if (best < 0) {  // granularity: the card with the most quota room left
                double slack = -1e300;
                for (int r = 0; r < n_cards; ++r) {
                    const double s = quota[r] - lb[r];
                    if (s > slack) { slack = s; best = r; }
                }
            }
            out.owner[(size_t)m * n_exp + e] = (uint8_t)best;
            lh[best] += h;
            lb[best] += b;
        }
        for (int r = 0; r < n_cards; ++r) used[r] += lb[r];
    }
    // repair: every card over its global capacity gives its coldest experts to a card with room
    for (;;) {
        int over = -1;
        for (int r = 0; r < n_cards; ++r) if (used[r] > (double)cap_bytes[r] + 1e-6) { over = r; break; }
        if (over < 0) break;
        std::vector<int> mine;
        for (size_t g = 0; g < pack.experts.size(); ++g) if (out.owner[g] == (uint8_t)over) mine.push_back((int)g);
        std::sort(mine.begin(), mine.end(), [&](int a, int b) {
            const float ha = pack.experts[(size_t)a].p_hit, hb = pack.experts[(size_t)b].p_hit;
            if (ha != hb) return ha < hb;
            return pack.experts[(size_t)a].bytes < pack.experts[(size_t)b].bytes;
        });
        for (int g : mine) {
            if (used[over] <= (double)cap_bytes[over] + 1e-6) break;
            const double b = (double)align256(pack.experts[(size_t)g]);
            int bestq = -1;
            double bestroom = -1;
            for (int q = 0; q < n_cards; ++q) {
                if (q == over) continue;
                if (used[q] + b > (double)cap_bytes[q] + 1e-6) continue;
                const double room = (double)cap_bytes[q] - used[q] - b;
                if (room > bestroom) { bestroom = room; bestq = q; }
            }
            if (bestq < 0) continue;
            out.owner[(size_t)g] = (uint8_t)bestq;
            used[over] -= b;
            used[bestq] += b;
        }
        if (used[over] > (double)cap_bytes[over] + 1e-6) {
            err = "peer plan: capacity repair failed";
            out.out_of_room = true;
            return false;
        }
    }
    // final stats from the repaired owner map
    double out_bytes[kMaxCards] = {0, 0, 0, 0}, out_heat[kMaxCards] = {0, 0, 0, 0};
    double share_acc = 0, worst = 0;
    for (int m = 0; m < n_moe; ++m) {
        const Expert* ex = &pack.experts[(size_t)m * (size_t)n_exp];
        double H = 0;
        for (int e = 0; e < n_exp; ++e) H += ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0;
        const bool fallback = H <= 0.0;
        if (fallback) H = (double)n_exp;
        double hc[kMaxCards] = {0, 0, 0, 0};
        for (int e = 0; e < n_exp; ++e) {
            const int r = out.owner[(size_t)m * n_exp + e];
            const double h = fallback ? 1.0 : (ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0);
            hc[r] += h;
            out_bytes[r] += (double)align256(ex[e]);
        }
        for (int r = 0; r < n_cards; ++r) out_heat[r] += hc[r] / H;
        share_acc += hc[0] / H;
        worst = std::max(worst, std::fabs(hc[0] / H - s0));
    }
    for (int r = 0; r < n_cards; ++r) {
        out.bytes[r] = (uint64_t)out_bytes[r];
        out.heat[r] = out_heat[r] / n_moe;
    }
    out.share0 = share_acc / n_moe;
    out.worst_layer_share0_err = worst;
    return true;
}

// ---------------------------------------------------------------------------------------------
// PeerExperts
// ---------------------------------------------------------------------------------------------
PeerExperts::~PeerExperts() { release(); }

void PeerExperts::release() {
    if (dev0_ >= 0) {
        cudaSetDevice(dev0_);
        for (auto& p : peers_) {
            if (p.d_yp) { cudaFree(p.d_yp); p.d_yp = nullptr; }
            if (p.s0c) { cudaStreamDestroy(p.s0c); p.s0c = nullptr; }
            if (p.ev_yp) { cudaEventDestroy(p.ev_yp); p.ev_yp = nullptr; }
            if (p.ev_in) { cudaEventDestroy(p.ev_in); p.ev_in = nullptr; }
            if (p.h_disp) { cudaFreeHost(p.h_disp); p.h_disp = nullptr; }
            if (p.h_ret) { cudaFreeHost(p.h_ret); p.h_ret = nullptr; }
            if (p.mb) { cudaFreeHost(p.mb); p.mb = nullptr; }
        }
        if (d_sec0_) { cudaFree(d_sec0_); d_sec0_ = nullptr; }
        if (d_tab0_) { cudaFree(d_tab0_); d_tab0_ = nullptr; }
        if (d_own_) { cudaFree(d_own_); d_own_ = nullptr; }
        if (d_c0_) { cudaFree(d_c0_); d_c0_ = nullptr; }
        if (ev_merge_) { cudaEventDestroy(ev_merge_); ev_merge_ = nullptr; }
    }
    for (auto& p : peers_) {
        if (p.dev >= 0) {
            cudaSetDevice(p.dev);
            if (p.s) cudaStreamSynchronize(p.s);
            if (p.gexec[0]) {}
            for (int t = 0; t <= kDirectMaxT; ++t) {
                if (p.gexec[t]) { cudaGraphExecDestroy((cudaGraphExec_t)p.gexec[t]); p.gexec[t] = nullptr; }
            }
            if (p.s) { cudaStreamDestroy(p.s); p.s = nullptr; }
            if (p.ev_out) { cudaEventDestroy(p.ev_out); p.ev_out = nullptr; }
            if (p.d_c) { cudaFree(p.d_c); p.d_c = nullptr; }
            if (p.d_sec) { cudaFree(p.d_sec); p.d_sec = nullptr; }
            if (p.d_tab) { cudaFree(p.d_tab); p.d_tab = nullptr; }
            if (p.d_e8p) { cudaFree(p.d_e8p); p.d_e8p = nullptr; }
            if (p.d_ids) { cudaFree(p.d_ids); p.d_ids = nullptr; }
            if (p.d_wts) { cudaFree(p.d_wts); p.d_wts = nullptr; }
            if (p.d_psum) { cudaFree(p.d_psum); p.d_psum = nullptr; }
            if (p.d_lat) { cudaFree(p.d_lat); p.d_lat = nullptr; }
            if (p.xs.zp) { cudaFree(p.xs.zp); p.xs.zp = nullptr; }
            if (p.xs.zh) { cudaFree(p.xs.zh); p.xs.zh = nullptr; }
            if (p.xs.h) { cudaFree(p.xs.h); p.xs.h = nullptr; }
            if (p.xs.a) { cudaFree(p.xs.a); p.xs.a = nullptr; }
            if (p.xs.y) { cudaFree(p.xs.y); p.xs.y = nullptr; }
            if (p.xs.aq) { cudaFree(p.xs.aq); p.xs.aq = nullptr; }
            if (p.xs.as) { cudaFree(p.xs.as); p.xs.as = nullptr; }
        }
    }
    peers_.clear();
    n_peers_ = 0;
    inited_ = false;
}

bool PeerExperts::init(const Pack& pack, int dev0, const std::vector<int>& dev_peers, int tmax, bool force_staged,
                       std::string& err, bool pool) {
    dev0_ = dev0;
    tmax_ = tmax;
    n_exp_ = pack.n_experts;
    n_moe_ = (int)pack.moe_ids.size();
    if (dev_peers.empty() || (int)dev_peers.size() > kMaxPeers) {
        err = "peer device count must be 1..3";
        return false;
    }
    int ndev = 0;
    PCK(cudaGetDeviceCount(&ndev));
    if (dev0 < 0 || dev0 >= ndev) { err = "primary device " + std::to_string(dev0) + " is not a visible CUDA device"; return false; }
    for (size_t i = 0; i < dev_peers.size(); ++i) {
        const int d = dev_peers[i];
        if (d < 0 || d >= ndev || d == dev0) { err = "peer device " + std::to_string(d) + " is not a distinct visible CUDA device"; return false; }
        for (size_t j = 0; j < i; ++j) if (dev_peers[j] == d) { err = "duplicate peer device " + std::to_string(d); return false; }
    }
    n_peers_ = (int)dev_peers.size();
    peers_.clear();
    peers_.resize((size_t)n_peers_);
    for (int r = 0; r < n_peers_; ++r) peers_[(size_t)r].dev = dev_peers[(size_t)r];
    {   // per-device S3_K decode lookup table used by the expert kernels on every card
        int saved = -1;
        cudaGetDevice(&saved);
        cudaSetDevice(dev0);
        ncx_s3_lut_init();
        for (int r = 0; r < n_peers_; ++r) { cudaSetDevice(peers_[(size_t)r].dev); ncx_s3_lut_init(); }
        if (saved >= 0) cudaSetDevice(saved);
    }
    sz_ids_ = (size_t)tmax * 10 * 4;
    sz_wts_ = (size_t)tmax * 10 * 4;
    sz_lat_ = (size_t)tmax * 768 * 2;
    sz_y_ = (size_t)tmax * 10 * 768 * 4;
    sz_psum_ = (size_t)tmax * 768 * 4;
    for (auto& p : peers_) {
        int c01 = 0, c10 = 0;
        PCK(cudaDeviceCanAccessPeer(&c01, dev0, p.dev));
        PCK(cudaDeviceCanAccessPeer(&c10, p.dev, dev0));
        bool p2p = c01 && c10 && !force_staged;
        if (const char* v = std::getenv("NCX_PEER_STAGED")) if (std::atoi(v)) p2p = false;
        if (p2p) {
            PCK(cudaSetDevice(dev0));
            cudaError_t e = cudaDeviceEnablePeerAccess(p.dev, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p = false;
            PCK(cudaSetDevice(p.dev));
            e = cudaDeviceEnablePeerAccess(dev0, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p = false;
            cudaGetLastError();
        }
        p.p2p = p2p;
    }
    // ---- peer cards ----
    for (auto& p : peers_) {
        PCK(cudaSetDevice(p.dev));
        PCK(cudaFree(0));
        PCK(cudaStreamCreateWithFlags(&p.s, cudaStreamNonBlocking));
        PCK(cudaEventCreateWithFlags(&p.ev_out, cudaEventDisableTiming));
        PCK(cudaMalloc(&p.d_e8p, 2048));
        PCK(cudaMemcpy(p.d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));
        PCK(cudaMalloc(&p.d_ids, sz_ids_));
        PCK(cudaMalloc(&p.d_wts, sz_wts_));
        PCK(cudaMalloc(&p.d_lat, sz_lat_));
        PCK(cudaMalloc(&p.d_psum, sz_psum_));
        // xs.zp / xs.zh / xs.h / xs.a are legacy fields unused by the Ampere/Ada INT8 expert path
        // (grouped INT8 prefill and sm86 decode use sc.z / sc.aq / sc.as / sc.y); skip the 1.7 GiB
        // of VRAM so the peer card can keep that much more of the model resident.
        PCK(cudaMalloc(&p.xs.y, sz_y_));
        PCK(cudaMalloc(&p.xs.aq, (size_t)tmax * 10 * (size_t)expert_aq_pair_bytes()));
        PCK(cudaMalloc(&p.xs.as, (size_t)tmax * 10 * 32 * 4));
        (void)pool;
    }
    // ---- primary side ----
    PCK(cudaSetDevice(dev0));
    PCK(cudaEventCreateWithFlags(&ev_merge_, cudaEventDisableTiming));
    for (auto& p : peers_) {
        PCK(cudaStreamCreateWithFlags(&p.s0c, cudaStreamNonBlocking));
        PCK(cudaEventCreateWithFlags(&p.ev_yp, cudaEventDisableTiming));
        PCK(cudaEventCreateWithFlags(&p.ev_in, cudaEventDisableTiming));
        PCK(cudaMalloc(&p.d_yp, sz_psum_));
        if (!p.p2p) {
            PCK(cudaHostAlloc((void**)&p.h_disp, sz_ids_ + sz_wts_ + sz_lat_, cudaHostAllocPortable));
            PCK(cudaHostAlloc((void**)&p.h_ret, sz_psum_, cudaHostAllocPortable));
        }
    }
    direct_ = !pool;
    if (const char* v = std::getenv("NCX_PEER_DIRECT")) direct_ = std::atoi(v) != 0;
    if (tmax < kDirectMaxT) direct_ = false;
    timing_ = std::getenv("NCX_PEER_TIME") != nullptr;
    if (direct_) {
        PCK(cudaMalloc(&d_c0_, 4));
        PCK(cudaMemset(d_c0_, 0, 4));
        for (auto& p : peers_) {
            PCK(cudaSetDevice(p.dev));
            PCK(cudaHostAlloc(&p.mb, sizeof(Mailbox), cudaHostAllocPortable | cudaHostAllocMapped));
            std::memset(p.mb, 0, sizeof(Mailbox));
            PCK(cudaMalloc(&p.d_c, 4));
            PCK(cudaMemset(p.d_c, 0, 4));
        }
        PCK(cudaSetDevice(dev0));
    }
    inited_ = true;
    return true;
}

size_t PeerExperts::peer_free_bytes(int r) const {
    if (r < 1 || r > n_peers_) return 0;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(peers_[(size_t)(r - 1)].dev);
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(cur);
    return fb;
}

size_t PeerExperts::peer_total_bytes(int r) const {
    if (r < 1 || r > n_peers_) return 0;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(peers_[(size_t)(r - 1)].dev);
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(cur);
    return tb;
}

bool PeerExperts::p2p() const {
    for (const auto& p : peers_) if (!p.p2p) return false;
    return !peers_.empty();
}
bool PeerExperts::p2p(int r) const {
    if (r < 1 || r > n_peers_) return false;
    return peers_[(size_t)(r - 1)].p2p;
}
int PeerExperts::dev(int r) const {
    if (r <= 0) return dev0_;
    if (r > n_peers_) return -1;
    return peers_[(size_t)(r - 1)].dev;
}
uint64_t PeerExperts::peer_bytes_total() const {
    uint64_t t = 0;
    for (int r = 1; r <= n_peers_; ++r) t += shard_bytes_[r];
    return t;
}

void PeerExperts::begin_token(int T, float clamp) {
    if (!use_direct(T)) return;
    for (int r = 0; r < n_peers_; ++r) {
        Peer& p = peers_[(size_t)r];
        PCK_FATAL(cudaSetDevice(p.dev));
        Mailbox* mb_dev = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb_dev, p.mb, 0));
        cudaGraphExec_t ge = (cudaGraphExec_t)p.gexec[T];
        if (!ge) {
            cudaGraph_t gr = nullptr;
            PCK_FATAL(cudaStreamBeginCapture(p.s, cudaStreamCaptureModeThreadLocal));
            for (int slot = 0; slot < n_moe_; ++slot) {
                k_pm_recv<<<1, 256, 0, p.s>>>(mb_dev, p.d_c, p.d_ids, (uint16_t*)p.d_lat, p.d_wts, T);
                launch_expert_prep(p.d_lat, T, p.xs, p.s);
                { auto pr_ = g_probe; g_probe = nullptr;
                  set_expert_rows(T);
                  launch_expert_pairs(p.d_tab + (size_t)slot * n_exp_, p.d_ids, nullptr, T * 10, 10, clamp, p.d_e8p, p.xs, p.s);
                  g_probe = pr_; }
                k_pm_store<<<1, 256, 0, p.s>>>(mb_dev, p.d_c, p.d_tab + (size_t)slot * n_exp_, p.d_ids, p.d_wts, p.xs.y, T);
            }
            PCK_FATAL(cudaStreamEndCapture(p.s, &gr));
            PCK_FATAL(cudaGraphInstantiate(&ge, gr, 0));
            PCK_FATAL(cudaGraphDestroy(gr));
            p.gexec[T] = (void*)ge;
        }
        PCK_FATAL(cudaGraphLaunch(ge, p.s));
    }
    PCK_FATAL(cudaSetDevice(dev0_));
}

bool PeerExperts::load_shards(const Pack& pack, const PeerPlan& plan, ExpDesc*& d_tab0_out, std::string& err) {
    if (!upload(pack, plan, 0, err)) return false;
    d_tab0_out = d_tab0_;
    return true;
}

bool PeerExperts::load_peer_only(const Pack& pack, const PeerPlan& plan, std::string& err) {
    return upload(pack, plan, 1, err);
}

bool PeerExperts::upload(const Pack& pack, const PeerPlan& plan, int first_rank, std::string& err) {
    const int n_cards = 1 + n_peers_;
    const size_t total = pack.experts.size();
    auto dev_of = [&](int r) { return r == 0 ? dev0_ : peers_[(size_t)(r - 1)].dev; };
    // MXFP4 slabs are the untouched native checkpoint experts: the pack sets flags=3 on every slab but only the S*_K / S2_E8P
    // sides are rotated (same fix as Engine::setup_experts)
    auto fix_flags = [&](const Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    if (plan.owner.size() != total) { err = "peer: plan size mismatch"; return false; }
    std::vector<int64_t> loff(total, -1);
    uint64_t bytes[kMaxCards] = {0, 0, 0, 0};
    for (size_t g = 0; g < total; ++g) {
        const int r = plan.owner[g];
        if (r < 0 || r >= n_cards) { err = "peer: plan owner out of range"; return false; }
        if (r < first_rank) continue;
        loff[g] = (int64_t)bytes[r];
        bytes[r] += align256(pack.experts[g]);  // 256-byte aligned slabs
    }
    for (int r = 0; r < kMaxCards; ++r) { shard_bytes_[r] = 0; expert_count_[r] = 0; }
    for (int r = first_rank; r < n_cards; ++r) shard_bytes_[r] = bytes[r];
    uint8_t* d_sec[kMaxCards] = {nullptr, nullptr, nullptr, nullptr};
    for (int r = first_rank; r < n_cards; ++r) {
        PCK(cudaSetDevice(dev_of(r)));
        PCK(cudaMalloc(&d_sec[r], std::max<uint64_t>(bytes[r], 256)));
    }
    d_sec0_ = first_rank == 0 ? d_sec[0] : nullptr;
    for (int r = 1; r < n_cards; ++r) peers_[(size_t)(r - 1)].d_sec = d_sec[r];
    // upload: blocks of ~64 MiB of local bytes per card, read with pread into pinned buffers by 4 threads
    struct Blk { size_t first, last; uint64_t lo, hi; };
    const size_t HB = 128ull << 20;
    for (int r = first_rank; r < n_cards; ++r) {
        std::vector<Blk> blks;
        bool open = false;
        size_t b_first = 0;
        uint64_t lo = 0;
        for (size_t g = 0; g < total; ++g) {
            if (plan.owner[g] != r) continue;
            if (!open) { b_first = g; lo = (uint64_t)loff[g]; open = true; }
            const uint64_t hi = (uint64_t)loff[g] + pack.experts[g].bytes;
            if (hi - lo >= (64ull << 20)) { blks.push_back({b_first, g, lo, hi}); open = false; }
        }
        if (open) {
            size_t lastg = b_first;
            for (size_t g = b_first; g < total; ++g) if (plan.owner[g] == r) lastg = g;
            blks.push_back({b_first, lastg, lo, (uint64_t)loff[lastg] + pack.experts[lastg].bytes});
        }
        if (blks.empty()) continue;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::vector<std::thread> th;
        const int NT = 4;
        for (int t = 0; t < NT; ++t)
            th.emplace_back([&, r]() {
                if (cudaSetDevice(dev_of(r)) != cudaSuccess) { failed = true; return; }
                uint8_t* hb = nullptr;
                cudaStream_t s = nullptr;
                if (cudaHostAlloc(&hb, HB, cudaHostAllocPortable) != cudaSuccess) { failed = true; return; }
                if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) { cudaFreeHost(hb); failed = true; return; }
                while (!failed) {
                    const size_t i = next.fetch_add(1);
                    if (i >= blks.size()) break;
                    const Blk& b = blks[i];
                    if (b.hi - b.lo > HB) { failed = true; break; }
                    for (size_t g = b.first; g <= b.last; ++g) {
                        if (plan.owner[g] != r) continue;
                        if (!pack.pread_all(hb + ((uint64_t)loff[g] - b.lo), pack.experts[g].off, pack.experts[g].bytes)) { failed = true; break; }
                    }
                    if (failed) break;
                    if (cudaMemcpyAsync(d_sec[r] + b.lo, hb, b.hi - b.lo, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                        cudaStreamSynchronize(s) != cudaSuccess) { failed = true; break; }
                }
                if (s) cudaStreamDestroy(s);
                if (hb) cudaFreeHost(hb);
            });
        for (auto& x : th) x.join();
        if (failed) { err = "peer: expert upload failed"; return false; }
    }
    // descriptor tables (index = moe_slot * n_exp + e; nullptr base = owned by another card)
    std::vector<ExpDesc> tab[kMaxCards];
    for (int r = first_rank; r < n_cards; ++r) tab[r].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t g = 0; g < total; ++g) {
        const Expert& x = pack.experts[g];
        const int r = plan.owner[g];
        if (r < first_rank) continue;
        ExpDesc d;
        d.base = d_sec[r] + loff[g];
        d.w2off = x.w2off;
        d.c1 = x.c1;
        d.c2 = x.c2;
        d.flags = fix_flags(x);
        tab[r][g] = d;
        ++expert_count_[r];
    }
    for (int r = first_rank; r < n_cards; ++r) {
        PCK(cudaSetDevice(dev_of(r)));
        ExpDesc* dt = nullptr;
        PCK(cudaMalloc(&dt, total * sizeof(ExpDesc)));
        PCK(cudaMemcpy(dt, tab[r].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
        if (r == 0) d_tab0_ = dt;
        else peers_[(size_t)(r - 1)].d_tab = dt;
    }
    PCK(cudaSetDevice(dev0_));
    PCK(cudaMalloc(&d_own_, total));
    PCK(cudaMemcpy(d_own_, plan.owner.data(), total, cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev0_));
    return true;
}

void PeerExperts::dispatch(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                           const float* d_wts0) {
    const size_t nid = (size_t)T * 10 * 4, nlat = (size_t)T * 768 * 2, ny = (size_t)T * 768 * 4;
    if (use_direct(T)) {
        for (int r = 0; r < n_peers_; ++r) {
            Peer& p = peers_[(size_t)r];
            Mailbox* mb0 = nullptr;
            PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, p.mb, 0));
            k_pm_send<<<1, 256, 0, st0>>>(mb0, d_c0_, d_ids0, (const uint16_t*)d_lat0, d_wts0, T);
        }
        return;
    }
    for (int r = 0; r < n_peers_; ++r) {
        Peer& p = peers_[(size_t)r];
        if (!p.p2p) {
            PCK_FATAL(cudaMemcpyAsync(p.h_disp, d_ids0, nid, cudaMemcpyDeviceToHost, st0));
            PCK_FATAL(cudaMemcpyAsync(p.h_disp + sz_ids_, d_wts0, nid, cudaMemcpyDeviceToHost, st0));
            PCK_FATAL(cudaMemcpyAsync(p.h_disp + sz_ids_ + sz_wts_, d_lat0, nlat, cudaMemcpyDeviceToHost, st0));
        }
        PCK_FATAL(cudaEventRecord(p.ev_in, st0));
        PCK_FATAL(cudaSetDevice(p.dev));
        PCK_FATAL(cudaStreamWaitEvent(p.s, p.ev_in, 0));
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(p.s, ev_merge_, 0));
        if (p.p2p) {
            PCK_FATAL(cudaMemcpyPeerAsync(p.d_ids, p.dev, d_ids0, dev0_, nid, p.s));
            PCK_FATAL(cudaMemcpyPeerAsync(p.d_wts, p.dev, d_wts0, dev0_, nid, p.s));
            PCK_FATAL(cudaMemcpyPeerAsync(p.d_lat, p.dev, d_lat0, dev0_, nlat, p.s));
        } else {
            PCK_FATAL(cudaMemcpyAsync(p.d_ids, p.h_disp, nid, cudaMemcpyHostToDevice, p.s));
            PCK_FATAL(cudaMemcpyAsync(p.d_wts, p.h_disp + sz_ids_, nid, cudaMemcpyHostToDevice, p.s));
            PCK_FATAL(cudaMemcpyAsync(p.d_lat, p.h_disp + sz_ids_ + sz_wts_, nlat, cudaMemcpyHostToDevice, p.s));
        }
        launch_expert_prep(p.d_lat, T, p.xs, p.s);
        { auto pr_ = g_probe; g_probe = nullptr;
          set_expert_rows(T);
          launch_expert_pairs(p.d_tab + (size_t)slot * n_exp_, p.d_ids, nullptr, T * 10, 10, clamp, p.d_e8p, p.xs, p.s);
          g_probe = pr_; }
        k_peer_psum<<<T, 256, 0, p.s>>>(p.d_psum, p.xs.y, p.d_tab + (size_t)slot * n_exp_, p.d_ids, p.d_wts, T);
        if (p.p2p) {
            PCK_FATAL(cudaMemcpyPeerAsync(p.d_yp, dev0_, p.d_psum, p.dev, ny, p.s));
        } else {
            if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(p.s, p.ev_yp, 0));
            PCK_FATAL(cudaMemcpyAsync(p.h_ret, p.d_psum, ny, cudaMemcpyDeviceToHost, p.s));
        }
        PCK_FATAL(cudaEventRecord(p.ev_out, p.s));
        PCK_FATAL(cudaSetDevice(dev0_));
        if (!p.p2p) {
            if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(p.s0c, ev_merge_, 0));
            PCK_FATAL(cudaStreamWaitEvent(p.s0c, p.ev_out, 0));
            PCK_FATAL(cudaMemcpyAsync(p.d_yp, p.h_ret, ny, cudaMemcpyHostToDevice, p.s0c));
            PCK_FATAL(cudaEventRecord(p.ev_yp, p.s0c));
        }
    }
}

void PeerExperts::run_local(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                            ExpertScratch& xs0, cudaStream_t st0) {
    launch_expert_prep(d_lat0, T, xs0, st0);
    set_expert_rows(T);
    launch_expert_pairs(d_tab0_ + (size_t)slot * n_exp_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
}

void PeerExperts::combine_accum(int slot, int T, const int32_t* d_ids0, const float* d_wts0, float* d_z_acc,
                                bool first_group, cudaStream_t st0) {
    (void)slot; (void)d_ids0; (void)d_wts0;
    for (int r = 0; r < n_peers_; ++r) {
        Peer& p = peers_[(size_t)r];
        PCK_FATAL(cudaStreamWaitEvent(st0, p.p2p ? p.ev_out : p.ev_yp, 0));
    }
    const float* y1 = n_peers_ >= 1 ? peers_[0].d_yp : nullptr;
    const float* y2 = n_peers_ >= 2 ? peers_[1].d_yp : nullptr;
    const float* y3 = n_peers_ >= 3 ? peers_[2].d_yp : nullptr;
    k_combine_peer_psum_accum<<<T, 256, 0, st0>>>(y1, y2, y3, d_z_acc, T, first_group);
    PCK_FATAL(cudaEventRecord(ev_merge_, st0));
    merge_recorded_ = true;
}

void PeerExperts::finish(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                         cudaStream_t st0) {
    if (use_direct(T)) {
        Mailbox* mb_dev[kMaxPeers] = {nullptr, nullptr, nullptr};
        for (int r = 0; r < n_peers_; ++r) {
            PCK_FATAL(cudaHostGetDevicePointer((void**)&mb_dev[r], peers_[(size_t)r].mb, 0));
        }
        k_pm_combine<<<T, 256, 0, st0>>>(mb_dev[0], mb_dev[1], mb_dev[2], d_c0_, xs0.y, d_ids0, d_wts0,
                                         d_own_ + (size_t)slot * n_exp_, 10, d_z_out);
        k_pm_inc<<<1, 1, 0, st0>>>(d_c0_);
        return;
    }
    for (int r = 0; r < n_peers_; ++r) {
        Peer& p = peers_[(size_t)r];
        PCK_FATAL(cudaStreamWaitEvent(st0, p.p2p ? p.ev_out : p.ev_yp, 0));
    }
    const float* y1 = n_peers_ >= 1 ? peers_[0].d_yp : nullptr;
    const float* y2 = n_peers_ >= 2 ? peers_[1].d_yp : nullptr;
    const float* y3 = n_peers_ >= 3 ? peers_[2].d_yp : nullptr;
    k_combine_psum<<<T, 256, 0, st0>>>(xs0.y, y1, y2, y3, d_ids0, d_wts0, d_own_ + (size_t)slot * n_exp_, 10, d_z_out);
    PCK_FATAL(cudaEventRecord(ev_merge_, st0));
    merge_recorded_ = true;
}

}  // namespace ncx
