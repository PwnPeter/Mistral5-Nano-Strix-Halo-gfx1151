// weights_test SAMPLE.safetensors -> the storage formats of the engine against real tensors of the checkpoint.
//
// The sample has the first 64 rows of one tensor for each role (revision 9cd610c).
// BF16 matrices: the Huffman format and the strands of the decode passes must give back each bit.
// MXFP8 matrices: params.json prescribes E4M3 values with one power-of-two scale for 32 columns (`qformat_weight`). The
// packing kernel and the strands must store exactly these values. The BF16 values on the disk are the weights before
// that rounding.
#include "engine/model/nemochonk/kernels/huffman.h"
#include "engine/model/nemochonk/kernels/mxfp8.h"
#include "engine/model/nemochonk/kernels/strand.h"
#include "engine/model/nemochonk/linear.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>

using namespace crucible::nemochonk;
namespace huffman = kernels::huffman;
namespace mx8 = kernels::mx8;
namespace strand = kernels::strand;

struct Tensor { std::string dtype; size_t rows, cols, begin; };

template <class T>
T* Device(size_t n, const void* source = nullptr) {
  void* p = nullptr;
  if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) throw std::bad_alloc();
  if (source) hipMemcpy(p, source, n * sizeof(T), hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

int main(int argc, char** argv) {
  std::ifstream in(argc == 2 ? argv[1] : "", std::ios::binary);
  const std::string file((std::istreambuf_iterator<char>(in)), {});
  uint64_t size = 0;
  if (file.size() < 8) return std::fputs("usage: weights_test SAMPLE.safetensors\n", stderr), 2;
  std::memcpy(&size, file.data(), 8);
  const std::string head = file.substr(8, size);
  const char* data = file.data() + 8 + size;
  std::map<std::string, Tensor> tensors;
  const std::regex entry(R"re("([^"]+)": \{"dtype": "(\w+)", "shape": \[(\d+), (\d+)\], "data_offsets": \[(\d+), \d+\]\})re");
  for (std::sregex_iterator it(head.begin(), head.end(), entry), end; it != end; ++it)
    tensors[(*it)[1]] = {(*it)[2], std::stoul((*it)[3]), std::stoul((*it)[4]), std::stoul((*it)[5])};
  int failed = 0, bf16 = 0, mx = 0;
  for (const auto& [name, t] : tensors) {
    if (t.dtype != "BF16") continue;
    std::vector<uint16_t> w(t.rows * t.cols);
    std::memcpy(w.data(), data + t.begin, w.size() * 2);
    const auto scale = tensors.find(name.substr(0, name.size() - 6) + "qscale_weight");
    if (scale == tensors.end()) {
      const auto packed = huffman::Pack(w);
      bool same = packed.rows.size() * huffman::kCols == w.size();
      for (size_t r = 0; same && r < packed.rows.size(); ++r) {
        const auto row = huffman::DecodeRow(packed, r);
        same = !std::memcmp(row.data(), w.data() + r * huffman::kCols, huffman::kCols * 2);
      }
      const double bits = 8. * (packed.words.size() * 4 + packed.rows.size() * sizeof(huffman::Row)) / w.size();
      const auto s = strand::Pack(w, unsigned(t.cols), false);
      const double strand_bits = 32. * (s.words.size() + s.starts.size()) / w.size();
      same &= strand::Unpack(s) == w;
      failed += !same || bits > 11.5 || strand_bits > 11.2;
      ++bf16;
      std::printf("%-4s %-48s %7zu weights, %.3f bits each, %.3f in strands, no bit lost\n", same ? "ok" : "FAIL", name.c_str(),
                  w.size(), bits, strand_bits);
      continue;
    }
    std::vector<float> s(w.size() / 32);
    std::memcpy(s.data(), data + scale->second.begin, s.size() * 4);
    auto* codes = Device<uint8_t>(w.size());
    auto* exponents = Device<uint8_t>(s.size());
    const int zero = 0;
    auto* bad = Device<int>(1, &zero);
    // The loader stores 4096-column matrices in strips.
    const bool striped = t.cols == 4096;
    bool same = kernels::PackMx8(Device<uint16_t>(w.size(), w.data()), Device<float>(s.size(), s.data()), codes, exponents,
                                 t.rows, t.cols, bad, nullptr, striped) == hipSuccess && !*bad;
    for (size_t i = 0; i < w.size(); ++i) {
      const size_t at = striped ? mx8::StripOffset(i) : i;
      const float want = linear_detail::as_mxfp8(linear_detail::bf16_value(w[i]), s[i / 32]);
      same &= linear_detail::unpack_e4m3(codes[at]) * linear_detail::ue8m0(exponents[at / 32]) == want;
    }
    const auto raw = w;
    strand::RoundMx8(w, s);
    const auto packed = strand::Pack(w, unsigned(t.cols), true);
    const auto back = strand::Unpack(packed);
    const double bits = 32. * (packed.words.size() + packed.starts.size()) / w.size();
    for (size_t i = 0; i < w.size(); ++i)
      same &= linear_detail::bf16_value(back[i]) == linear_detail::as_mxfp8(linear_detail::bf16_value(raw[i]), s[i / 32]);
    failed += !same || bits > 7.2;
    ++mx;
    std::printf("%-4s %-48s %7zu weights, 8.250 bits each, %.3f in strands, the values of the format\n", same ? "ok" : "FAIL",
                name.c_str(), w.size(), bits);
  }
  std::printf("%s: %d BF16 and %d MXFP8 tensors of the checkpoint\n", failed || !bf16 || !mx ? "FAIL" : "PASS", bf16, mx);
  return failed || !bf16 || !mx;
}
