// SPDX-License-Identifier: Apache-2.0
//
// PromptViews copy drafter adapted from gufo-org/gufo (#2664 & #2696, MIT License,
// Copyright (c) gufo contributors, src/runtime/speculative/prompt_views.{hpp,cpp}).
// Generates virtual line-number-stripped, CRLF/LF-preserving, and JSON-string-body views
// strictly per request on a cancellable background thread (zero cross-user leakage).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crucible::prompt_views {

inline constexpr std::size_t kResumeBack = 32;
inline constexpr std::size_t kResumeWindow = 256;
inline constexpr std::size_t kResumeMinMatch = 4;
inline constexpr std::size_t kLookupMaxMatch = 64;

namespace detail {

inline constexpr std::uint32_t kViewNone = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::string_view kArrow = "\xE2\x86\x92";  // UTF-8 right arrow

inline std::string_view LineAt(std::string_view s, std::size_t at) {
  const std::size_t nl = s.find('\n', at);
  return s.substr(at, nl == std::string_view::npos ? std::string_view::npos : nl + 1 - at);
}

inline std::string ReplyLines(std::string_view source) {
  std::string text;
  text.reserve(source.size());
  for (std::size_t i = 0; i < source.size(); ++i) {
    if (!source.substr(i).starts_with("\r\n")) text += source[i];
  }
  return text;
}

inline bool Resumes(std::size_t from, std::size_t last) noexcept {
  return from + kResumeBack >= last && from <= last + kResumeWindow;
}

inline std::uint64_t Mix(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline std::uint64_t PromptHash(std::span<const int> prompt) noexcept {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  for (const int t : prompt) h = (h ^ static_cast<std::uint32_t>(t)) * 0x100000001b3ULL;
  return h;
}

}  // namespace detail

// Bytes of `line` that are a line number and its mark ("12|", "12:", "12\t", "12->"); 0 for none.
inline std::size_t LineNumberLength(std::string_view line) {
  std::size_t p = 0;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
  const std::size_t d = p;
  while (p < line.size() && line[p] >= '0' && line[p] <= '9') ++p;
  if (p == d || p - d > 7) return 0;
  while (p < line.size() && line[p] == ' ') ++p;
  if (p == line.size()) return 0;
  if (line[p] == '|' || line[p] == '\t') return p + 1;
  if (line.substr(p).starts_with(detail::kArrow)) return p + detail::kArrow.size();
  if (line[p] == ':' && line[p - 1] != ' ') return p + 1;
  return 0;
}

namespace detail {

inline std::size_t NumberedRun(std::string_view text, std::size_t at) {
  std::size_t end = at;
  std::size_t lines = 0;
  for (std::int32_t last = -1; end < text.size(); ++lines) {
    const std::string_view l = LineAt(text, end);
    if (LineNumberLength(l) == 0) break;
    std::int32_t number = 0;
    for (std::size_t p = l.find_first_not_of(" \t"); p < l.size() && l[p] >= '0' && l[p] <= '9'; ++p) {
      number = number * 10 + (l[p] - '0');
    }
    if (number <= last) break;
    last = number;
    end += l.size();
  }
  return lines < 3 ? 0 : end - at;
}

template <typename Take>
inline void ForEachRun(std::string_view text, const Take& take) {
  for (std::size_t at = 0; at < text.size();) {
    if (const std::size_t run = NumberedRun(text, at); run > 0) {
      take(text.substr(at, run), true);
      at += run;
      continue;
    }
    std::size_t end = at;
    std::size_t lines = 0;
    for (; end < text.size() && NumberedRun(text, end) == 0; ++lines) end += LineAt(text, end).size();
    if (lines > 1) take(text.substr(at, end - at), false);
    at = end;
  }
}

template <typename Take>
inline void ForEachReplyRun(std::string_view source, const Take& take) {
  ForEachRun(source, [&](std::string_view run, bool numbered) {
    const std::string lines = ReplyLines(run);
    if (lines.size() != run.size()) take(run, numbered);
    take(lines, numbered);
  });
}

inline std::string Bare(std::string_view run) {
  bool spaced = true;
  for (std::size_t p = 0; p < run.size() && spaced;) {
    const std::string_view l = LineAt(run, p);
    const std::size_t n = LineNumberLength(l);
    spaced = (l[n - 1] == ':' || l[n - 1] == '|') &&
             (n == l.size() || l[n] == ' ' || l[n] == '\n' || l[n] == '\r');
    p += l.size();
  }
  std::string bare;
  bare.reserve(run.size());
  for (std::size_t p = 0; p < run.size();) {
    const std::string_view l = LineAt(run, p);
    std::size_t n = LineNumberLength(l);
    if (spaced && n < l.size() && l[n] == ' ') ++n;
    bare.append(l.substr(n));
    p += l.size();
  }
  return bare;
}

inline std::string JsonBody(std::string_view s) {
  std::string o;
  o.reserve(s.size() + s.size() / 8);
  for (const char c : s) {
    switch (c) {
      case '\\': o += "\\\\"; break;
      case '"': o += "\\\""; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          constexpr char kHex[] = "0123456789abcdef";
          o += "\\u00";
          o += kHex[(c >> 4) & 0xf];
          o += kHex[c & 0xf];
        } else {
          o += c;
        }
    }
  }
  return o;
}

}  // namespace detail

struct ViewTexts {
  std::vector<std::string> plain;
  std::vector<std::string> json;
};

inline ViewTexts ViewsOf(std::string_view source) {
  ViewTexts out;
  detail::ForEachReplyRun(source, [&](std::string_view run, bool numbered) {
    if (!numbered) {
      out.json.push_back(detail::JsonBody(run));
      return;
    }
    out.plain.push_back(detail::Bare(run));
    out.json.push_back(detail::JsonBody(out.plain.back()));
  });
  return out;
}

inline std::vector<std::string> WithoutLineNumbers(std::string_view source) {
  std::vector<std::string> out;
  detail::ForEachRun(detail::ReplyLines(source), [&](std::string_view run, bool numbered) {
    if (numbered) out.push_back(detail::Bare(run));
  });
  return out;
}

struct ViewTokenizer {
  std::function<bool(std::uint32_t token, std::string& text)> append;
  std::function<void(std::string_view text, std::vector<std::uint32_t>& ids)> encode;
};

struct ViewCopy {
  std::size_t match = 0;
  std::vector<int> tokens;
  bool json = false;
  std::size_t start = 0;
};

struct ViewResume {
  bool json = false;
  std::size_t start = 0;
};

class PromptViews {
 public:
  static constexpr std::size_t kPromptMax = std::size_t{256} * 1024;
  static constexpr std::size_t kMatchCap = 1024;

  PromptViews(std::span<const int> prompt, ViewTokenizer tokenizer)
      : size_(prompt.size()),
        hash_(detail::PromptHash(prompt)),
        state_(std::make_shared<State>()) {
    state_->tokenizer = std::move(tokenizer);
    const std::size_t keep = std::min(prompt.size(), kPromptMax);
    std::vector<std::uint32_t> tail;
    tail.reserve(keep);
    for (std::size_t i = prompt.size() - keep; i < prompt.size(); ++i) {
      tail.push_back(prompt[i] >= 0 ? static_cast<std::uint32_t>(prompt[i]) : 0u);
    }
    std::thread([state = state_, tail = std::move(tail)] {
      try {
        Build(*state, tail);
      } catch (const std::exception&) {
      }
      {
        const std::lock_guard lock(state->mutex);
        state->ended = true;
      }
      state->ended_cv.notify_all();
    }).detach();
  }

  ~PromptViews() { state_->stop.store(true, std::memory_order_relaxed); }
  PromptViews(const PromptViews&) = delete;
  PromptViews& operator=(const PromptViews&) = delete;

  bool IsOf(std::span<const int> prompt) const noexcept {
    return prompt.size() == size_ && detail::PromptHash(prompt) == hash_;
  }
  bool Ready() const noexcept { return state_->ready.load(std::memory_order_acquire); }
  void Wait() const {
    std::unique_lock lock(state_->mutex);
    state_->ended_cv.wait(lock, [&] { return state_->ended; });
  }

  ViewCopy Find(std::span<const int> history, std::span<const int> tail, std::size_t least,
                std::size_t depth, bool json, const std::optional<ViewResume>& resume = std::nullopt) const {
    if (!Ready()) return {};
    const auto find = [&](const Side& side, bool of_json) {
      auto copy = side.Find(history, tail, least, depth,
                            resume && resume->json == of_json ? std::optional(resume->start) : std::nullopt);
      copy.json = of_json;
      return copy;
    };
    auto p = find(state_->plain, false);
    auto j = find(state_->json, true);
    if (j.match == 0 || p.match > j.match || (p.match == j.match && !json)) return p;
    return j;
  }

  bool OnlyInView(std::span<const int> history, std::span<const int> tail, const ViewCopy& copy) const {
    const char sign = copy.json ? '\\' : '\n';
    std::string text;
    for (std::size_t i = copy.json ? 0 : 1; i < copy.match; ++i) {
      const int token = i < tail.size() ? tail[tail.size() - 1 - i]
                                        : history[history.size() + tail.size() - 1 - i];
      if (token < 0) continue;
      text.clear();
      state_->tokenizer.append(static_cast<std::uint32_t>(token), text);
      if (text.find(sign) != std::string::npos) return true;
    }
    return false;
  }

  std::size_t Tokens() const noexcept {
    return Ready() ? state_->plain.tok.size() + state_->json.tok.size() : 0;
  }

 private:
  static constexpr std::size_t kKey = 4;
  static constexpr int kCandidates = 256;
  static constexpr std::size_t kComparisons = 16384;
  static constexpr int kEnd = -1;

  struct Side {
    std::vector<int> tok;
    std::unordered_map<std::uint64_t, std::uint32_t> last;
    std::vector<std::uint32_t> prev;

    void Add(const std::vector<std::uint32_t>& ids) {
      if (ids.size() <= kKey) return;
      for (const std::uint32_t id : ids) tok.push_back(static_cast<int>(id));
      tok.push_back(kEnd);
    }

    void Index() {
      prev.assign(tok.size(), detail::kViewNone);
      last.reserve(tok.size());
      for (std::size_t i = kKey - 1; i < tok.size(); ++i) {
        std::uint64_t h = 0;
        bool whole = true;
        for (std::size_t k = 0; k < kKey; ++k) {
          const int t = tok[i + 1 - kKey + k];
          if (t == kEnd) {
            whole = false;
            break;
          }
          h = detail::Mix(h ^ static_cast<std::uint32_t>(t));
        }
        if (!whole) continue;
        const auto [it, added] = last.try_emplace(h, static_cast<std::uint32_t>(i));
        if (!added) {
          prev[i] = it->second;
          it->second = static_cast<std::uint32_t>(i);
        }
      }
    }

    ViewCopy Find(std::span<const int> history, std::span<const int> tail, std::size_t least,
                  std::size_t depth, std::optional<std::size_t> resume) const {
      ViewCopy out;
      const std::size_t n = history.size() + tail.size();
      if (n < kKey || depth == 0 || tok.empty()) return out;
      const auto at = [&](std::size_t i) {
        return i < history.size() ? history[i] : tail[i - history.size()];
      };
      std::uint64_t h = 0;
      for (std::size_t k = 0; k < kKey; ++k) h = detail::Mix(h ^ static_cast<std::uint32_t>(at(n - kKey + k)));
      const auto it = last.find(h);
      if (it == last.end()) return out;
      const auto left = [&](std::size_t i) {
        std::size_t count = 0;
        while (count < depth && tok[i + count] != kEnd) ++count;
        return count;
      };
      std::size_t follow = 0;
      std::size_t spent = 0;
      int seen = 0;
      for (std::uint32_t e = it->second; e != detail::kViewNone && seen < kCandidates && spent < kComparisons;
           e = prev[e], ++seen) {
        const std::size_t from = std::size_t{e} + 1;
        if (tok[from] == kEnd) continue;
        std::size_t len = 0;
        while (len < kMatchCap && len <= e && len < n && tok[e - len] == at(n - 1 - len)) ++len;
        spent += len + 1;
        const bool resumes = resume && detail::Resumes(from, *resume);
        const std::size_t need = resumes ? std::min(least, kResumeMinMatch) : least;
        if (len < need || len < kKey || len < out.match || (len == out.match && follow == depth)) continue;
        const std::size_t after = left(from);
        if (len == out.match && after <= follow) continue;
        out.match = len;
        out.start = from;
        follow = after;
        if (len == kMatchCap && follow == depth) break;
      }
      out.tokens.assign(tok.begin() + static_cast<std::ptrdiff_t>(out.start),
                        tok.begin() + static_cast<std::ptrdiff_t>(out.start + follow));
      return out;
    }
  };

  struct State {
    ViewTokenizer tokenizer;
    Side plain, json;
    std::atomic<bool> ready{false};
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable ended_cv;
    bool ended = false;
  };

  static void Build(State& s, const std::vector<std::uint32_t>& prompt) {
    const auto stopped = [&] { return s.stop.load(std::memory_order_relaxed); };
    std::string text;
    std::vector<std::uint32_t> ids;
    const auto add = [&](Side& side, const std::vector<std::string>& views) {
      for (const std::string& v : views) {
        if (stopped()) return;
        ids.clear();
        s.tokenizer.encode(v, ids);
        side.Add(ids);
      }
    };
    const auto flush = [&] {
      const ViewTexts v = ViewsOf(text);
      add(s.plain, v.plain);
      add(s.json, v.json);
      text.clear();
    };
    for (const std::uint32_t id : prompt) {
      if (stopped()) return;
      if (!s.tokenizer.append(id, text)) flush();
    }
    flush();
    if (stopped()) return;
    s.plain.Index();
    s.json.Index();
    s.ready.store(true, std::memory_order_release);
  }

  std::size_t size_ = 0;
  std::uint64_t hash_ = 0;
  std::shared_ptr<State> state_;
};

// Strictly per-request / per-slot isolated view lookup (zero cross-user state sharing).
class ViewLookup {
 public:
  void Clear() {
    views_.reset();
    resume_.reset();
    built_ = false;
  }
  bool Built() const noexcept { return built_; }
  bool HasResume() const noexcept { return resume_.has_value(); }

  void Build(std::span<const int> prompt, ViewTokenizer tokenizer) {
    resume_.reset();
    built_ = true;
    if (views_ && views_->IsOf(prompt)) return;
    views_.reset();
    try {
      views_ = std::make_unique<PromptViews>(prompt, std::move(tokenizer));
    } catch (const std::exception&) {
    }
  }

  void WaitForTest() const {
    if (views_) views_->Wait();
  }

  ViewCopy Find(std::span<const int> reply, std::span<const int> tail, std::size_t minimum,
                std::size_t context_match, std::size_t depth, bool json) const {
    if (!views_ || context_match >= kLookupMaxMatch) return {};
    auto copy = views_->Find(reply, tail, minimum, depth, json, resume_);
    if (copy.match <= context_match) return {};
    const bool resumes = resume_ && resume_->json == copy.json && detail::Resumes(copy.start, resume_->start);
    if (!resumes && !(json && copy.json) && !views_->OnlyInView(reply, tail, copy)) return {};
    return copy;
  }

  void Observe(ViewResume from, std::size_t proposed, std::size_t accepted) noexcept {
    resume_.reset();
    if (proposed > 0 && 2 * accepted >= proposed) {
      resume_ = ViewResume{from.json, from.start + accepted};
    }
  }

 private:
  std::unique_ptr<const PromptViews> views_;
  std::optional<ViewResume> resume_;
  bool built_ = false;
};

// Shared read-only Tekken v15 byte-rank vocabulary for async PromptViews tokenization.
// Never stores any prompt or reply data; each Slot owns its own isolated ViewLookup.
struct TekkenViewVocab {
  static constexpr std::uint32_t kSpecials = 1000;
  std::vector<std::string> pieces;
  std::unordered_map<std::string, std::uint32_t> rank_by_bytes;

  static std::string DecodeBase64(std::string_view in) {
    static constexpr std::array<int8_t, 256> kDec = [] {
      std::array<int8_t, 256> t{};
      t.fill(-1);
      for (int c = 'A'; c <= 'Z'; ++c) t[size_t(c)] = int8_t(c - 'A');
      for (int c = 'a'; c <= 'z'; ++c) t[size_t(c)] = int8_t(26 + c - 'a');
      for (int c = '0'; c <= '9'; ++c) t[size_t(c)] = int8_t(52 + c - '0');
      t[size_t('+')] = 62;
      t[size_t('/')] = 63;
      return t;
    }();
    std::string out;
    out.reserve(in.size() * 3 / 4);
    int val = 0, bits = -8;
    for (unsigned char c : in) {
      if (c == '=') break;
      const int d = kDec[c];
      if (d < 0) continue;
      val = (val << 6) | d;
      bits += 6;
      if (bits >= 0) {
        out.push_back(char((val >> bits) & 0xFF));
        bits -= 8;
      }
    }
    return out;
  }

  static std::shared_ptr<const TekkenViewVocab> LoadFromDir(const std::string& checkpoint_dir) {
    if (checkpoint_dir.empty()) return nullptr;
    const std::string path = checkpoint_dir + "/tekken.json";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return nullptr;
    const std::streamoff sz = in.tellg();
    if (sz <= 0 || sz > (64LL << 20)) return nullptr;
    std::string json(static_cast<std::size_t>(sz), '\0');
    in.seekg(0);
    if (!in.read(json.data(), sz)) return nullptr;
    return ParseTekkenJson(json);
  }

  static std::shared_ptr<const TekkenViewVocab> ParseTekkenJson(std::string_view json) {
    const std::size_t vocab_pos = json.find("\"vocab\"");
    if (vocab_pos == std::string_view::npos) return nullptr;
    const std::size_t arr = json.find('[', vocab_pos);
    if (arr == std::string_view::npos) return nullptr;
    auto v = std::make_shared<TekkenViewVocab>();
    v->pieces.resize(kSpecials);
    std::size_t p = arr + 1;
    while (p < json.size()) {
      const std::size_t tb = json.find("\"token_bytes\"", p);
      if (tb == std::string_view::npos) break;
      const std::size_t close_arr = json.find(']', p);
      if (close_arr != std::string_view::npos && close_arr < tb) break;
      const std::size_t q1 = json.find('"', json.find(':', tb) + 1);
      if (q1 == std::string_view::npos) break;
      const std::size_t q2 = json.find('"', q1 + 1);
      if (q2 == std::string_view::npos) break;
      std::string decoded = DecodeBase64(json.substr(q1 + 1, q2 - q1 - 1));
      const std::uint32_t id = static_cast<std::uint32_t>(v->pieces.size());
      v->rank_by_bytes.emplace(decoded, id);
      v->pieces.push_back(std::move(decoded));
      p = q2 + 1;
    }
    if (v->pieces.size() <= kSpecials + 256) return nullptr;
    return v;
  }

  bool AppendToken(std::uint32_t token, std::string& text) const {
    if (token < kSpecials || token >= pieces.size()) return false;
    text.append(pieces[token]);
    return true;
  }

  // Exact BPE merge-by-lowest-rank over short UTF-8 chunks bounded by whitespace/punctuation.
  void EncodeText(std::string_view text, std::vector<std::uint32_t>& ids) const {
    std::size_t i = 0;
    std::vector<std::string> parts;
    while (i < text.size()) {
      const std::size_t start = i;
      const bool nl = text[i] == '\n' || text[i] == '\r';
      ++i;
      if (nl) {
        while (i < text.size() && (text[i] == '\n' || text[i] == '\r')) ++i;
      } else {
        while (i < text.size() && text[i] != '\n' && text[i] != '\r' && (i - start) < 64) {
          if (text[i] == ' ' && i > start && text[i - 1] != ' ') break;
          ++i;
        }
      }
      EncodePiece(text.substr(start, i - start), parts, ids);
    }
  }

  static ViewTokenizer MakeTokenizer(const std::shared_ptr<const TekkenViewVocab>& vocab) {
    return {
        [vocab](std::uint32_t tok, std::string& out) { return vocab->AppendToken(tok, out); },
        [vocab](std::string_view text, std::vector<std::uint32_t>& ids) { vocab->EncodeText(text, ids); },
    };
  }

 private:
  void EncodePiece(std::string_view piece, std::vector<std::string>& parts,
                   std::vector<std::uint32_t>& ids) const {
    if (const auto it = rank_by_bytes.find(std::string(piece)); it != rank_by_bytes.end()) {
      ids.push_back(it->second);
      return;
    }
    parts.clear();
    parts.reserve(piece.size());
    for (char c : piece) parts.emplace_back(1, c);
    while (parts.size() > 1) {
      std::uint32_t best_rank = detail::kViewNone;
      std::size_t best_idx = 0;
      std::string merged;
      for (std::size_t j = 0; j + 1 < parts.size(); ++j) {
        merged.assign(parts[j]).append(parts[j + 1]);
        const auto it = rank_by_bytes.find(merged);
        if (it != rank_by_bytes.end() && it->second < best_rank) {
          best_rank = it->second;
          best_idx = j;
        }
      }
      if (best_rank == detail::kViewNone) break;
      parts[best_idx].append(parts[best_idx + 1]);
      parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }
    for (const std::string& p : parts) {
      const auto it = rank_by_bytes.find(p);
      if (it != rank_by_bytes.end()) {
        ids.push_back(it->second);
      } else {
        for (unsigned char b : p) ids.push_back(kSpecials + std::uint32_t(b));
      }
    }
  }
};

// Compact per-slot wrapper isolating PromptViews strictly to one request lifecycle.
struct NemoSlotViews {
  ViewLookup lookup;
  std::optional<ViewResume> pending;
  std::size_t proposed = 0;
  std::vector<int> draft_buf;

  void Reset() {
    lookup.Clear();
    pending.reset();
    proposed = 0;
    draft_buf.clear();
    if (draft_buf.capacity() < 8) draft_buf.reserve(8);
  }

  void Start(std::span<const int> prompt, const std::shared_ptr<const TekkenViewVocab>& vocab) {
    Reset();
    if (vocab && !prompt.empty()) lookup.Build(prompt, TekkenViewVocab::MakeTokenizer(vocab));
  }

  bool HasResume() const noexcept { return lookup.HasResume(); }

  void DraftInto(std::vector<int>& out, std::span<const int> output, std::size_t min_match,
                 std::size_t depth, bool json_hint = false,
                 std::size_t context_match = std::numeric_limits<std::size_t>::max()) {
    pending.reset();
    proposed = 0;
    if (depth == 0 || output.empty() || !lookup.Built()) return;
    const std::size_t raw_match =
        context_match == std::numeric_limits<std::size_t>::max() ? out.size() : context_match;
    auto copy = lookup.Find(output, {}, min_match, raw_match, depth, json_hint);
    if (!copy.tokens.empty()) {
      pending = ViewResume{copy.json, copy.start};
      proposed = copy.tokens.size();
      out.assign(copy.tokens.begin(), copy.tokens.end());
    }
  }

  template <class Lookup, class Guard>
  bool DraftFromSlot(std::vector<int>& out, Lookup& raw, Guard& guard, int max_copy, int lookup_min,
                     bool has_neural, std::size_t completion_tokens, bool json_hint) {
    out.clear();
    const bool probe_raw = guard.ShouldProbe(has_neural);
    if (!probe_raw && !HasResume()) return false;
    const int min_m = guard.EffectiveMinMatch(lookup_min, has_neural);
    int raw_match_len = 0;
    if (probe_raw) {
      raw_match_len = raw.CopySuffixDraftInto(out, max_copy, min_m);
    }
    std::array<int, 64> view_tail;
    const std::size_t tail_n = raw.OutputTail(completion_tokens, view_tail);
    DraftInto(out, {view_tail.data(), tail_n}, std::size_t(min_m), std::size_t(max_copy), json_hint,
              std::size_t(raw_match_len));
    return true;
  }

  void ObserveAccepted(std::size_t accepted) noexcept {
    if (pending && proposed > 0) lookup.Observe(*pending, proposed, accepted);
    pending.reset();
    proposed = 0;
  }
};

}  // namespace crucible::prompt_views
