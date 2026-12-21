#pragma once
// Request-local exact suffix lookup for DFlash2. Buckets are only a candidate
// filter: every returned window passes the original full int32 token comparison.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace axd::spec {

class PromptLookup {
 public:
  static constexpr int kThreshold = 512;

  void reset(std::span<const int32_t> prompt, int max_new, bool index) {
    enabled_ = index;
    committed_ = static_cast<int>(prompt.size());
    const size_t capacity = prompt.size() + static_cast<size_t>(std::clamp(max_new, 0, 16384));
    tokens_.reserve(capacity + 32);
    tokens_.assign(prompt.begin(), prompt.end());
    links_.clear();
    buckets_.clear();
    queries_ = 0;
  }

  int size() const { return committed_; }
  size_t index_bytes() const { return links_.capacity() * sizeof(int32_t) + buckets_.capacity() * sizeof(Bucket); }
  uint64_t queries() const { return queries_; }

  void append(int32_t token) {
    // Overwrite the unverified proposal; never index it as accepted history.
    if (tokens_.size() == static_cast<size_t>(committed_)) tokens_.push_back(token);
    else tokens_[committed_] = token;
    ++committed_;
  }

  // Contiguous [committed | temporary] storage. The returned pointer is valid
  // until the next prepare/append/reset. The caller initializes every extra row it reads.
  int32_t* prepare(int extra) {
    const size_t required = static_cast<size_t>(committed_) + extra;
    if (tokens_.size() < required) tokens_.resize(required);
    if (enabled_ && committed_ >= kThreshold) {
      if (buckets_.empty()) {
        size_t count = 1024;
        while (count < static_cast<size_t>(committed_) / 2 && count < 262144) count *= 2;
        buckets_.resize(count);
        links_.reserve(tokens_.capacity());
      }
      while (links_.size() + 3 <= static_cast<size_t>(committed_)) {
        const int pos = static_cast<int>(links_.size());
        auto& b = bucket(tokens_.data() + pos);
        links_.push_back(b.head);
        b.head = pos;
        ++b.count;
      }
    }
    return tokens_.data();
  }

  // Find the *last* occurrence of seq[length-k:length] at start <= last.
  // last can be reduced at a hardware bucket cliff to exclude draft self-matches.
  int latest(int length, int k, int last) {
    ++queries_;
    if (last < 0 || k < 0 || k > length || length < 0 || static_cast<size_t>(length) > tokens_.size()) return -1;
    last = std::min(last, length - k - 1);
    if (k == 0) return last; // explicit SFX_CLIFF_K=0: preserve the empty match
    const int32_t* seq = tokens_.data();
    const int32_t* pattern = seq + length - k;
    const size_t bytes = static_cast<size_t>(k) * sizeof(int32_t);
    if (buckets_.empty() || k < 3) {
      for (int j = last; j >= 0; --j)
        if (std::memcmp(seq + j, pattern, bytes) == 0) return j;
      return -1;
    }

    // Pick the least common trigram in the window. An earlier trigram can be
    // extremely frequent in code, indentation and deliberately repetitive prompts.
    int offset = 0;
    const Bucket* best = &bucket(pattern);
    for (int i = 1; i + 3 <= k && best->count > 0; ++i) {
      const auto& b = bucket(pattern + i);
      if (b.count < best->count) { best = &b; offset = i; }
    }
    // Newer candidates whose anchor is not yet committed go first, including
    // matches spanning the history/draft boundary. This range is at most one draft.
    const int first_unindexed = static_cast<int>(links_.size()) - offset;
    for (int j = last; j >= first_unindexed && j >= 0; --j)
      if (std::memcmp(seq + j, pattern, bytes) == 0) return j;
    for (int p = best->head; p >= offset; p = links_[p]) {
      const int j = p - offset;
      if (j <= last && std::memcmp(seq + j, pattern, bytes) == 0) return j;
    }
    return -1;
  }

 private:
  struct Bucket { int32_t head = -1; int32_t count = 0; };
  Bucket& bucket(const int32_t* tokens) {
    // Same integer finalizer as TokenRecyclingCache::hash2, with a third token.
    uint64_t x = (uint64_t(uint32_t(tokens[0])) << 32) | uint32_t(tokens[1]);
    x ^= uint64_t(uint32_t(tokens[2])) * 0x9e3779b97f4a7c15ull;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return buckets_[x & (buckets_.size() - 1)];
  }
  bool enabled_ = false;
  int committed_ = 0;
  uint64_t queries_ = 0;
  std::vector<int32_t> tokens_, links_;
  std::vector<Bucket> buckets_;
};

} // namespace axd::spec
