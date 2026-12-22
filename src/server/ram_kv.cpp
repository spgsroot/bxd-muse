#include "server/openai_server.h"
#if defined(AXD_HAVE_CUDA)
#include <algorithm>
#include <cstdio>
#include "platform/platform.h"

namespace axd::server {
// Called immediately before generate_speculative under engine_mu_. BXD's normal
// prefix checks (including both SWA high-water marks) remain the final authority.
int OpenAIServer::select_kv(std::span<const int32_t> prompt, int resident) {
  constexpr size_t threshold = 4096;
  constexpr uint64_t reserve = 4096ull << 20;
  if (target_.stats().dynamic_ffn) target_.refresh_ffn_cache();
  const size_t max_entries = std::max<size_t>(12, 3 * (ram_budget_ >> 30));
  if (!ram_budget_ || prompt.empty() || !cached_img_hashes_.empty()) return resident;
  auto reusable = [&](int n) {
    return target_.can_reuse_kv_prefix(n) && (!dflash_drafter_ || dflash_drafter_->can_reuse_kv_prefix(n));
  };
  if (!reusable(resident)) resident = 0;
  try {
    const auto mem = vx::platform::memory_info();
    const uint64_t avail = mem.commit_limit ? std::min(mem.available, mem.commit_avail) : mem.available;
    if (avail <= reserve) {
      backing_ = nullptr;
      ram_kv_.clear(); ram_bytes_ = 0;
      return resident;
    }
    // Normal continuation costs no PCIe transfers and no host-side comparison.
    if (size_t(resident) >= threshold && size_t(resident) + 512 >= cached_kv_tokens_.size()) {
      clean_rows_ = std::min(clean_rows_, size_t(resident));
      return resident;
    }
    auto best = ram_kv_.end();
    size_t reuse = resident;
    for (auto it = ram_kv_.begin(); it != ram_kv_.end(); ++it) {
      const size_t limit = std::min(prompt.size() - 1, it->tokens.size());
      if (limit < threshold || limit <= reuse) continue;
      const size_t n = std::mismatch(prompt.begin(), prompt.begin() + limit, it->tokens.begin()).first - prompt.begin();
      if (n >= threshold && n >= size_t(it->layout.min_reusable) && n > reuse) {
        best = it; reuse = n;
      }
    }
    // Protect the requested image while saving the previous resident.
    if (best != ram_kv_.end()) ram_kv_.splice(ram_kv_.end(), ram_kv_, best);
    const int len = target_.seq_len();
    if (cached_kv_tokens_.size() >= threshold && cached_kv_tokens_.size() == size_t(len) &&
        (!dflash_drafter_ || dflash_drafter_->committed_len() == len) && reusable(len) &&
        (best != ram_kv_.end() || resident == 0)) {
      RamKv old;
      old.layout.incremental = incremental_;
      old.peak = target_.describe_kv(old.layout);
      if (dflash_drafter_) old.draft_peak = dflash_drafter_->describe_kv(old.layout);
      const size_t bytes = old.layout.bytes + sizeof(int32_t) * cached_kv_tokens_.size();
      size_t clean = 0;
      if (backing_ && bytes <= ram_budget_ && old.layout.compatible(backing_->layout)) {
        auto item = std::find_if(ram_kv_.begin(), ram_kv_.end(), [&](auto& entry) { return &entry == backing_; });
        if (item != best && item != ram_kv_.end()) {
          const size_t count = std::min({clean_rows_, item->tokens.size(), cached_kv_tokens_.size()});
          if (std::equal(item->tokens.begin(), item->tokens.begin() + count, cached_kv_tokens_.begin())) clean = count;
          old.blob = std::move(item->blob);
          ram_bytes_ -= item->size();
          ram_kv_.erase(item);
        }
      }
      backing_ = nullptr;
      const size_t need = old.blob ? sizeof(int32_t) * cached_kv_tokens_.size() : bytes;
      if (bytes <= ram_budget_ && need <= avail - reserve) {
        while (!ram_kv_.empty() && ram_kv_.begin() != best &&
               (ram_bytes_.load() + bytes > ram_budget_ || ram_kv_.size() >= max_entries)) {
          ram_bytes_ -= ram_kv_.front().size(); ram_kv_.pop_front();
        }
        if (ram_bytes_.load() + bytes <= ram_budget_) {
          if (!old.blob) old.blob.reset(new uint8_t[old.layout.bytes]);
          old.tokens = cached_kv_tokens_;
          delta_bytes_ += old.layout.copy(target_.device(), old.blob.get(), false, clean);
          ram_kv_.push_back(std::move(old));
          ram_bytes_ += bytes; ++ram_saves_;
        }
      }
    }
    if (best == ram_kv_.end()) {
      clean_rows_ = std::min(clean_rows_, size_t(resident));
      return resident;
    }
    const int n = static_cast<int>(best->tokens.size());
    best->layout.copy(target_.device(), best->blob.get(), true);
    target_.restored_kv(n, best->peak);
    if (dflash_drafter_) dflash_drafter_->restored_kv(n, best->draft_peak);
    backing_ = nullptr;
    if (!reusable(static_cast<int>(reuse))) return 0;
    if (incremental_) {
      backing_ = &*best;
      clean_rows_ = reuse;
    } else {
      ram_bytes_ -= best->size(); ram_kv_.erase(best);
    }
    ++ram_hits_;
    return static_cast<int>(reuse);
  } catch (const std::exception&) {
    // Never use a half-restored state. The next prefill starts at position zero.
    target_.reset_kv();
    if (dflash_drafter_) dflash_drafter_->reset_kv();
    backing_ = nullptr;
    ram_kv_.clear(); ram_bytes_ = 0;
    std::fprintf(stderr, "RAM KV transfer failed; using cold prefill.\n");
    return 0;
  }
}
}  // namespace axd::server
#endif
