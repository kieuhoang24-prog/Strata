// ncx_peer_engine.inc - Engine::setup_experts_peer (included by ncx_main.cu after the Engine definition; nc-peer lane)
//
// The default split must fit every card's shard. --peer-pool keeps only the peer shards static
// and returns to setup_experts() to size the primary pool after transport allocations.
void Engine::setup_experts_peer() {
    const double t0 = now_s();
    std::string err;
    // NCX_PEER_STRICT=1 keeps the old behaviour (exit 6 when the split cannot be set up); without it the engine falls back to
    // running every expert on GPU0 alone, exactly as if --peer-device had not been given.
    const char* strict_env = std::getenv("NCX_PEER_STRICT");
    const bool strict = strict_env && *strict_env && std::atoi(strict_env) != 0;
    auto one_card = [&](const char* why) {
        std::fprintf(stderr, "[ncx] peer: %s; running the experts on GPU0 alone (as without --peer-device). NCX_PEER_STRICT=1 exits instead\n", why);
        const std::vector<int> devs = peer_devs;
        const bool any_p2p = peer && peer->p2p();
        peer.reset();
        for (int d : devs) {
            if (d > 0 && cudaSetDevice(d) == cudaSuccess) {
                if (any_p2p && cudaSetDevice(0) == cudaSuccess) { cudaDeviceDisablePeerAccess(d); cudaSetDevice(d); }
#if defined(STRATA_USE_HIP)
                (void)hipDeviceReset();
#else
                cudaDeviceReset();
#endif
            }
        }
        cudaGetLastError();
        peer_devs.clear();
        peer_pool = false;
        peer_own1.clear();
        peer_expert_count = 0;
        CK(cudaSetDevice(0));
        setup_experts();
    };
    peer.reset(new ncx::PeerExperts());
    if (!peer->init(pack, 0, peer_devs, Tmax, peer_staged, err, peer_pool)) {
        std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str());
        if (strict) std::exit(6);
        one_card("the peer cards cannot be used");
        return;
    }
    CK(cudaSetDevice(0));
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    size_t history_reserve = 0;
    if (want_hist) {
        size_t ngdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++ngdp;
        history_reserve = gdp_history_bytes(ngdp);
    }
    const double vision_res = vision_loaded_gpu ? 0.0 : vision_gib_plan;
    size_t reserve_pad0 = (size_t)(acfg.reserve_gib * 1073741824.0) + (96ull << 20);
    if (const char* pr = std::getenv("NCX_PRIMARY_RESERVE_MIB")) {
        if (*pr) reserve_pad0 = (size_t)(std::max(0.0, std::atof(pr)) * 1048576.0);
    }
    const size_t reserve0 = reserve_pad0 + (size_t)((vision_res + mtp_gib_plan) * 1073741824.0) + history_reserve;
    uint64_t cap[ncx::kMaxCards] = {0, 0, 0, 0};
    const size_t cap0_budget = budget_total > used_now + reserve0 ? budget_total - used_now - reserve0 : 0;
    const size_t cap0_free = fb > reserve0 ? fb - reserve0 : 0;
    cap[0] = std::min(cap0_budget, cap0_free);
    const int n_cards = 1 + peer->n_peers();
    size_t reserve_peer = (size_t)(0.375 * 1073741824.0) + (96ull << 20);
    if (const char* pr = std::getenv("NCX_PEER_RESERVE_MIB")) {
        if (*pr) reserve_peer = (size_t)(std::max(0.0, std::atof(pr)) * 1048576.0);
    }
    for (int r = 1; r < n_cards; ++r) {
        const size_t f_r = peer->peer_free_bytes(r);
        const size_t t_r = peer->peer_total_bytes(r);
        size_t b_r = t_r;
        if ((size_t)(r - 1) < peer_vram_caps.size() && peer_vram_caps[(size_t)(r - 1)] > 0)
            b_r = std::min<size_t>(t_r, (size_t)(peer_vram_caps[(size_t)(r - 1)] * 1073741824.0));
        const size_t used_r = t_r > f_r ? t_r - f_r : 0;
        const size_t reserve_r = reserve_peer;
        cap[r] = b_r > used_r + reserve_r ? b_r - used_r - reserve_r : 0;
    }
    double share0 = peer_share0 > 0 ? peer_share0 : 0.25;
    ncx::PeerPlan pp;
    if (peer_pool) {
        if (!ncx::peer_plan_pool(pack, cap, n_cards, pp, err)) {
            std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str());
            if (strict) std::exit(6);
            one_card("no expert fits in the peer VRAM budget");
            return;
        }
        if (!peer->load_peer_only(pack, pp, err)) { std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str()); std::exit(8); }
        peer_own1.swap(pp.owner);
        peer_expert_count = (int)std::count_if(peer_own1.begin(), peer_own1.end(), [](uint8_t v) { return v != 0; });
        return;
    }
    if (!ncx::peer_plan_owner(pack, cap, n_cards, share0, pp, err)) {
        std::fprintf(stderr, "[ncx] peer: %s (experts %.2f GiB, room", err.c_str(), pack.sec_len[4] / 1073741824.0);
        for (int r = 0; r < n_cards; ++r) std::fprintf(stderr, " %s%.2f GiB on GPU%d", r ? "+" : "", cap[r] / 1073741824.0, r == 0 ? 0 : peer->dev(r));
        std::fprintf(stderr, ")\n");
        if (strict || !pp.out_of_room) std::exit(6);
        one_card("the experts do not fit the cards");
        return;
    }
    ncx::ExpDesc* d_tab0 = nullptr;
    if (!peer->load_shards(pack, pp, d_tab0, err)) { std::fprintf(stderr, "[ncx] peer: %s\n", err.c_str()); std::exit(8); }
    CK(cudaSetDevice(0));
    bytes_experts = (size_t)peer->shard_bytes(0);
    tier.full = true;  // fully resident: bench stats report hit rate 1.0 and no SSD reads
    tier.slot_bytes = 0;
    peer_own1 = pp.owner;
    peer_expert_count = (int)std::count_if(peer_own1.begin(), peer_own1.end(), [](uint8_t v) { return v != 0; });
    std::fprintf(stderr,
                 "[ncx] experts: PEER EP-%d (%s), GPU0 %.2f GiB (%.1f%% of bytes, heat share %.3f, target %.2f)",
                 n_cards, peer->p2p() ? "P2P direct" : "host-staged", peer->shard_bytes(0) / 1073741824.0,
                 100.0 * (double)pp.bytes[0] / (double)(pp.bytes[0] + peer->peer_bytes_total()), pp.share0, share0);
    for (int r = 1; r < n_cards; ++r)
        std::fprintf(stderr, " + GPU%d %.2f GiB", peer->dev(r), peer->shard_bytes(r) / 1073741824.0);
    std::fprintf(stderr, "; room was");
    for (int r = 0; r < n_cards; ++r) std::fprintf(stderr, " %s%.2f GiB", r ? "+" : "", cap[r] / 1073741824.0);
    std::fprintf(stderr, "; load %.1fs\n", now_s() - t0);
}
