// ncx_peer.hpp - multi-GPU routed experts for ncx (nc-peer lane).
//
// Expert parallelism over the 768-dim latent, EP-N (N = 1 + n_peers, up to 4 cards): GPU 0 runs the trunk
// (attention, dense, shared experts, lm_head, KV) and owns a share of the routed experts; each peer GPU owns
// a share of the rest and holds nothing else. Per MoE layer the primary sends the router ids and the latent
// [T,768] bf16 (1.5 KiB per row) to every peer, each card computes only the pairs of the experts it owns,
// each peer sends its pair rows back and the primary combines in the original k order (so the result is
// bit-identical to one GPU). The routed branch reads the PRE-mixer residual (shortcut MoE), so the peers'
// work overlaps the mixer and the shared expert of the same layer on GPU 0.
//
// Transport: direct peer copies (cudaMemcpyPeerAsync) per peer where cudaDeviceCanAccessPeer says yes,
// otherwise explicit staging through pinned host memory on dedicated copy streams. Both are event-ordered,
// nothing blocks the host.
//
// Placement (plan_owner): per layer, the experts sorted by STRP prior heat are placed greedily on the card
// whose weighted load is lowest (the same objective as the pack's EpDisjointPlanner: heat balance first,
// bytes second) under per-card byte quotas, so asymmetric cards (different VRAM) get the share they can hold.
// plan_pool fills the peer cards with the hottest experts (balanced across peers) and leaves the rest to the
// primary dynamic pool / RAM tiers.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

namespace ncx {

static constexpr int kMaxPeers = 3;
static constexpr int kMaxCards = 1 + kMaxPeers;

struct PeerPlan {
    std::vector<uint8_t> owner;  // [n_moe * n_experts] -> 0 primary, 1..n_peers peer card, 0 unowned in pool mode
    uint64_t bytes[kMaxCards] = {0, 0, 0, 0};
    double heat[kMaxCards] = {0, 0, 0, 0};  // summed prior heat of each card (mean over layers of the per-layer share)
    double share0 = 0;                      // achieved heat share of the primary, mean over layers
    double worst_layer_share0_err = 0;
    int n_moe = 0, n_exp = 0;
    bool out_of_room = false;    // set when the plan failed because the cards lack room (not a malformed pack or share)
};

// cap_bytes: expert bytes each card can hold (index 0 primary, 1..n_peers peers). target_share0: heat share
// the primary should serve (0 < s < 1); the remaining share is split across the peers in proportion to
// their capacities. n_cards is 1 + n_peers (2..kMaxCards).
bool peer_plan_owner(const Pack& pack, const uint64_t cap_bytes[kMaxCards], int n_cards, double target_share0,
                     PeerPlan& out, std::string& err);

// Fill the peer cards with the hottest experts under cap_bytes[1..n_cards-1]. The primary keeps its
// dynamic pool. n_cards is 1 + n_peers (2..kMaxCards).
bool peer_plan_pool(const Pack& pack, const uint64_t cap_bytes[kMaxCards], int n_cards, PeerPlan& out,
                    std::string& err);

class PeerExperts {
public:
    ~PeerExperts();
    // dev0: primary CUDA device; dev_peers: 1..kMaxPeers peer CUDA device ids. Allocates peer-side scratch
    // only; shards are uploaded by load_shards() / load_peer_only().
    bool init(const Pack& pack, int dev0, const std::vector<int>& dev_peers, int tmax, bool force_staged,
              std::string& err, bool pool = false);
    // free / total bytes on peer r (1..n_peers) after init() (what the peer shard may use)
    size_t peer_free_bytes(int r) const;
    size_t peer_total_bytes(int r) const;
    bool load_shards(const Pack& pack, const PeerPlan& plan, ExpDesc*& d_tab0_out, std::string& err);
    bool load_peer_only(const Pack& pack, const PeerPlan& plan, std::string& err);
    bool p2p() const;           // true when every peer has P2P enabled
    bool p2p(int r) const;      // peer index 1..n_peers
    int n_peers() const { return n_peers_; }
    int dev(int r) const;       // card index 0 = primary, 1..n_peers = peers
    int dev0() const { return dev0_; }
    uint64_t shard_bytes(int r) const { return (r >= 0 && r <= n_peers_) ? shard_bytes_[r] : 0; }
    uint64_t peer_bytes_total() const;
    int expert_count(int r) const { return (r >= 0 && r <= n_peers_) ? expert_count_[r] : 0; }
    double peer_wait_ms() const { return 0; }

    // ---- per MoE layer (all calls are asynchronous) ----
    // 1) on st0 after router + down projection: send ids, routing weights and latent to every peer and start their expert kernels.
    void dispatch(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                  const float* d_wts0 = nullptr);
    // 2) on st0: this card's own pairs (the engine passes its scratch / e8p table)
    void run_local(int moe_slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                   ExpertScratch& xs0, cudaStream_t st0);
    // 3) on st0 when the routed output is needed: wait for the peers' rows and combine (bit-identical order to the single GPU path)
    void finish(int moe_slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                cudaStream_t st0);

    // Layer-major peer-pool prefill keeps partial sums in FP32 across expert groups.
    void combine_accum(int moe_slot, int T, const int32_t* d_ids0, const float* d_wts0, float* d_z_acc,
                       bool first_group, cudaStream_t st0);

    // ---- direct mode (decode, T <= 8): no events, no host calls per layer. The cards hand over through a mailbox in pinned
    // host memory and poll its flags from inside kernels, so the whole decode step is CUDA-graph capturable on every card
    // (the PR engine's STRATA_PEER_DIRECT_SIGNAL idea). begin_token() launches each peer card's graph for the whole token and
    // must be called once at the start of every forward() before the first dispatch(); it does nothing when use_direct(T) is false.
    bool use_direct(int T) const { return direct_ && T <= kDirectMaxT; }
    void begin_token(int T, float clamp);
    static constexpr int kDirectMaxT = 8;

private:
    struct Peer {
        int dev = -1;
        bool p2p = false;
        cudaStream_t s = nullptr;
        cudaEvent_t ev_out = nullptr, ev_yp = nullptr, ev_in = nullptr;
        uint8_t* d_sec = nullptr;
        ExpDesc* d_tab = nullptr;
        uint8_t* d_e8p = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        __nv_bfloat16* d_lat = nullptr;
        float* d_psum = nullptr;      // [T, 768] weighted partial sums of the pairs this peer owns
        ExpertScratch xs;
        float* d_yp = nullptr;        // primary landing buffer for this peer's partial sums
        cudaStream_t s0c = nullptr;   // primary copy stream (staged return path)
        uint8_t* h_disp = nullptr;    // [T*10 ids | T*10 wts | T*768 bf16] pinned staging
        float* h_ret = nullptr;       // [T, 768] pinned partial-sum staging
        void* mb = nullptr;           // Mailbox in pinned host memory (this peer's)
        uint32_t* d_c = nullptr;      // per-peer call counter
        void* gexec[kDirectMaxT + 1] = {};
        cudaEvent_t tev0[64] = {}, tev1[64] = {};
    };
    bool upload(const Pack& pack, const PeerPlan& plan, int first_rank, std::string& err);
    void release();
    std::vector<Peer> peers_;
    int n_peers_ = 0;
    int dev0_ = 0, tmax_ = 0, n_exp_ = 512, n_moe_ = 0;
    uint64_t shard_bytes_[kMaxCards] = {0, 0, 0, 0};
    int expert_count_[kMaxCards] = {0, 0, 0, 0};
    ExpDesc* d_tab0_ = nullptr;
    uint8_t* d_sec0_ = nullptr;
    uint8_t* d_own_ = nullptr;   // [n_moe * n_exp] owner card (0 primary, 1..n_peers peer)
    uint32_t* d_c0_ = nullptr;   // primary call counter
    cudaEvent_t ev_merge_ = nullptr;
    bool merge_recorded_ = false;
    bool direct_ = true, timing_ = false, inited_ = false;
    size_t sz_ids_ = 0, sz_wts_ = 0, sz_lat_ = 0, sz_y_ = 0, sz_psum_ = 0;
};

}  // namespace ncx
