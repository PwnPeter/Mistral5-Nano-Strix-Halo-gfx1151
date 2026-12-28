#pragma once

#include "schema.h"
#include "../../exl3/safetensors.h"
#include "../../runtime/sha256.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <future>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_set>

namespace crucible::nemochonk {
inline void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(std::string("NemoChonk: ") + message);
}
inline constexpr size_t kStage = 64 << 20;
inline constexpr size_t kHeaderLimit = 8 << 20;
inline std::string Shard(int i) {
  return "consolidated-0000" + std::to_string(i+1) + "-of-00004.safetensors";
}
class File {
 public:
  explicit File(const std::string& path) : fd_(open(path.c_str(), O_RDONLY|O_CLOEXEC|O_NONBLOCK)) {
    Require(fd_ >= 0, "cannot open checkpoint file");
    struct stat s{};
    if (fstat(fd_, &s) || !S_ISREG(s.st_mode) || s.st_size <= 0) {
      close(fd_);
      throw std::runtime_error("NemoChonk: expected nonempty regular file");
    }
    size = uint64_t(s.st_size);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { close(fd_); }
  void Read(uint64_t off, void* buf, size_t n) const {
    Require(off <= size && n <= size - off, "truncated file");
    auto dst = static_cast<uint8_t*>(buf);
    while (n) {
      auto got = pread(fd_, dst, n, off);
      if (got < 0 && errno == EINTR) continue;
      Require(got > 0, "failed to read checkpoint");
      off += got;
      dst += got;
      n -= got;
    }
  }
  std::string Header() const {
    static_assert(std::endian::native == std::endian::little);
    uint64_t n;
    Read(0, &n, sizeof(n));
    Require(n && n <= kHeaderLimit && n <= size-8, "invalid safetensors header length");
    std::string header(n, '\0');
    Read(8, header.data(), n);
    return header;
  }
  uint64_t size;
 private:
  int fd_;
};
inline std::string ReadText(const std::string& path) {
  File file(path);
  Require(file.size <= kHeaderLimit, "oversized JSON");
  std::string s(file.size, '\0');
  file.Read(0, s.data(), s.size());
  return s;
}

template<class F> void Object(st::Scanner& s, F field) {
  std::unordered_set<std::string> keys;
  s.Expect('{');
  while (!s.Peek('}')) {
    std::string name = s.Str();
    Require(name.size() <= 256 && keys.insert(name).second, "duplicate or oversized key");
    s.Expect(':');
    field(name);
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ValidateParams(std::string_view text) {
  // Bind the direct ABI to the same revision as the Rust server. Several flags
  // change arithmetic without changing a single tensor shape (e.g. MTP norms).
  Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(text.data()),text.size());
  Require(hash.HexDigest() == "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
          "incompatible params.json; use the original Nano Preview revision 9cd610c3");
}
using Index = std::unordered_map<std::string,int>;
inline Index ParseIndex(std::string_view json, const Layout& schema) {
  st::Scanner s(json, "index", true);
  Index index;
  Object(s, [&](const auto& field) {
    if (field == "metadata") return s.Skip();
    Require(field == "weight_map", "unexpected index field");
    Object(s, [&](const auto& key) {
      auto file = s.Str();
      int i = 0;
      while (i < 4 && file != Shard(i)) ++i;
      Require(i < 4 && schema.contains(key), "unexpected shard or tensor");
      index.emplace(key,i);
    });
  });
  s.Finish();
  Require(index.size() == schema.size(), "incomplete tensor index");
  return index;
}
struct Entry { std::string name; uint64_t start, end; };
inline std::vector<Entry> ParseNemoHeader(std::string_view text, const Layout& schema, uint64_t payload) {
  st::Scanner s(text, "shard", true);
  std::vector<Entry> entries;
  Object(s, [&](const std::string& key) {
    if (key == "__metadata__") return s.Skip();
    Require(schema.contains(key), "unknown tensor");
    const auto& t = schema.at(key);
    Entry e{key,0,0};
    int fields = 0;
    Object(s, [&](const auto& tag) {
      if (tag == "shape") Require(s.IntArray() == t.shape, "wrong shape");
      else if (tag == "dtype") Require(s.Str() == t.dtype, "wrong dtype");
      else if (tag == "data_offsets") {
        s.Expect('['); e.start = s.Uint(); s.Expect(','); e.end = s.Uint(); s.Expect(']');
      } else throw std::runtime_error("NemoChonk: unexpected tensor attribute");
      ++fields;
    });
    Require(fields == 3 && e.end <= payload && e.end >= e.start && e.end-e.start == t.Bytes(),
            "invalid tensor extent");
    entries.push_back(std::move(e));
  });
  s.Finish();
  std::sort(entries.begin(), entries.end(), [](auto& a, auto& b) { return a.start < b.start; });
  uint64_t next = 0;
  for (const auto& e : entries) {
    Require(e.start == next, "overlapping or missing payload");
    next = e.end;
  }
  Require(next == payload, "trailing payload");
  return entries;
}

// Copy is synchronous, in file order, on this thread. Reads of up to one chunk run ahead of it on other threads, because
// one reader cannot keep an NVMe drive busy. Only one shard is open.
inline constexpr size_t kReadAhead = 4;
// An optional reader transform may replace a piece in place. Zero means
// unchanged. The byte count travels with the piece, never the buffer slot.
template<class Staging = std::vector<uint8_t>, class Copy, class Prepare = std::nullptr_t>
void Stream(const std::string& root, const Layout& schema, const Index& index, Copy copy,
            size_t chunk = kStage, Prepare prepare = nullptr) {
  Require(chunk && chunk <= kStage, "invalid staging size");
  constexpr bool transform = !std::is_same_v<Prepare,std::nullptr_t>;
  struct Piece { const Entry* entry; uint64_t start, bytes, ready = 0; };
  struct Part { uint64_t start, bytes; std::vector<Piece> pieces; };  // Adjacent tensors, or a piece of a large one
  std::array<Staging,kReadAhead> staging;
  for (auto& s : staging) s.resize(chunk);
  size_t count = 0;
  for (int i = 0; i < 4; ++i) {
    File file(root + "/" + Shard(i));
    auto header = file.Header();
    const uint64_t base = 8 + header.size();
    const auto entries = ParseNemoHeader(header, schema, file.size-base);
    std::vector<Part> parts;
    for (const auto& e : entries) {
      Require(index.at(e.name) == i, "wrong shard");
      ++count;
      if (!schema.at(e.name).resident) continue;
      for (auto p = e.start; p < e.end;) {
        const auto bytes = std::min<uint64_t>(chunk,e.end-p);
        // The staging buffer has 16-byte alignment. Each piece keeps it.
        if (parts.empty() || parts.back().start+parts.back().bytes != p || parts.back().bytes%16 || parts.back().bytes+bytes > chunk)
          parts.push_back({p,0,{}});
        parts.back().pieces.push_back({&e,p,bytes});
        parts.back().bytes += bytes;
        p += bytes;
      }
    }
    std::deque<std::future<void>> reads;
    for (size_t part = 0, next = 0; part < parts.size(); ++part) {
      for (; next < std::min(parts.size(),part+kReadAhead); ++next)
        reads.push_back(std::async(std::launch::async,[&file,&prepare,&p=parts[next],to=staging[next%kReadAhead].data(),base] {
          file.Read(base+p.start, to, p.bytes);
          if constexpr (transform) for (auto& piece : p.pieces) {
            const auto& e = *piece.entry;
            piece.ready = prepare(e.name,piece.start-e.start,to+(piece.start-p.start),piece.bytes);
            Require(piece.ready<=piece.bytes,"oversized staged tensor");
          }
        }));
      reads.front().get();
      reads.pop_front();
      for (const auto& [e, start, bytes, ready] : parts[part].pieces) {
        const auto* src=staging[part%kReadAhead].data()+(start-parts[part].start);
        if constexpr (transform) copy(e->name,start-e->start,src,bytes,ready);
        else copy(e->name,start-e->start,src,bytes);
      }
    }
  }
  Require(count == index.size(), "missing tensors");
}
}  // namespace crucible::nemochonk
