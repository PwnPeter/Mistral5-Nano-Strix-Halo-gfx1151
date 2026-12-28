// SPDX-License-Identifier: Apache-2.0
// The decode grids that read the checkpoint weights without loss. Each output must be the exact dot product to FP32
// accuracy, and a row must have the same bits for every pass width: MTP then accepts what a one-row pass would emit.
#include "huffman_fixture.h"
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/weights.h"
#include "../../engine/model/nemochonk/kernels/strand_expand.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <random>

namespace {
namespace nn = crucible::nemochonk;
namespace k = nn::kernels;
namespace nd = k::native_decode;
using fixture::Buffer;

constexpr int kRows = nd::kMaxRows;
constexpr int kWidths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
std::mt19937 rng(0x1151);

void Fail(const char* what, int rows, int r, int i, double got, double want) {
  std::fprintf(stderr, "FAIL %s rows=%d row=%d output=%d got=%.9g want=%.9g\n", what, rows, r, i, got, want);
  std::exit(1);
}

double Value(uint16_t bits) { return k::format::Expand(bits); }

// A matrix with its exact BF16 values on the host and its strands on the device.
struct Matrix {
  int n, width;
  std::vector<uint16_t> values;
  nn::StrandMatrix strands;

  Matrix(int n, int width, bool mx) : n(n), width(width) {
    if (!mx) {
      values = huffman_fixture::Weights(n, width, size_t(n) * width >= 2 * 3072);
      strands.Load(k::strand::Pack(values, width, false));
      return;
    }
    std::vector<float> scales(size_t(n) * width / 32);
    values.resize(size_t(n) * width);
    for (float& s : scales) s = std::ldexp(1.f, int(rng() % 14) - 17);
    scales[1] = 0x1p-126f;  // Products of this group are BF16 subnormals.
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = k::format::Bfloat((int(rng() % 2049) - 1024) * std::ldexp(1.f, -int(rng() % 12)) * scales[i / 32]);
    // The format rounds each value to E4M3. The packer of the prompt passes has the same values.
    Buffer<uint16_t> source(values);
    Buffer<float> powers(scales);
    Buffer<int> bad(std::vector<int>{0});
    nn::ScaledMatrix scaled;
    scaled.Load(source.ptr, powers.ptr, n, width, bad.ptr);
    NK_CHECK(hipDeviceSynchronize());
    if (bad.Get()[0]) std::exit(2);
    const auto raw = values;
    k::strand::RoundMx8(values, scales);
    for (size_t i = 0; i < values.size(); ++i)
      if (values[i] != k::format::Prepare(raw[i], scales[i / 32])) Fail("MXFP8 value", 0, i / width, i % width, Value(values[i]), 0);
    strands.Load(k::strand::Pack(values, width, true));
  }
};

// Exact BF16 inputs, as FP32 rows and in the packed layout of the residual reader.
struct Input {
  int width;
  std::vector<uint16_t> bits;
  Buffer<float> rows;
  Buffer<uint16_t> packed;

  static std::vector<uint16_t> Draw(int width) {
    std::vector<uint16_t> x(size_t(kRows) * width);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = k::format::Bfloat(normal(rng) * (rng() % 50 ? 1.f : 40.f));
    return x;
  }
  static std::vector<float> Expand(const std::vector<uint16_t>& bits) {
    std::vector<float> x(bits.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = k::format::Expand(bits[i]);
    return x;
  }
  static std::vector<uint16_t> Pack(const std::vector<uint16_t>& bits) {
    std::vector<uint16_t> x(bits.size());
    for (size_t i = 0; i < x.size(); ++i) x[i / 512 * 512 + i % 16 / 8 * 256 + i % 512 / 16 * 8 + i % 8] = bits[i];
    return x;
  }
  explicit Input(int width) : width(width), bits(Draw(width)), rows(Expand(bits)), packed(Pack(bits)) {}
};

// Independent layout and reduction. One wave walks raw BF16 rows in 256-column
// steps. A fold inside a segment or a different K permutation must fail this test.
__global__ void Ascending(const uint16_t* w, const uint16_t* x, float* out, int k, bool round) {
  const int lane = threadIdx.x, row = blockIdx.y, col = blockIdx.x;
  float sum = 0;
  for (int j = lane * 8; j < k; j += 256) {
    for (int t = 0; t < 8; t += 2) {
      uint32_t a, b;
      __builtin_memcpy(&a, x + row * k + j + t, 4);
      __builtin_memcpy(&b, w + col * k + j + t, 4);
      sum = nd::Dot(a, b, sum);
    }
  }
  for (int d = 16; d; d /= 2) sum += __shfl_xor(sum, d, 32);
  if (!lane) out[row * gridDim.x + col] = round ? k::format::Expand(k::format::Bfloat(sum)) : sum;
}

// One output block of a grid: where a matrix writes and what it must write.
struct Output {
  const char* name;
  const Matrix& w;
  const Input& x;
  bool round;
  int stride;
  Buffer<float> y;
  std::vector<double> exact, bound;
  std::vector<float> last, ascending;

  Output(const char* name, const Matrix& w, const Input& x, bool round)
      : name(name), w(w), x(x), round(round), stride(w.n + 5), y(size_t(kRows + 1) * stride),
        exact(size_t(kRows) * w.n), bound(exact.size()) {
    Buffer<uint16_t> matrix(w.values), inputs(x.bits);
    Buffer<float> reference(size_t(kRows) * w.n);
    Ascending<<<dim3(w.n, kRows), 32>>>(matrix.ptr, inputs.ptr, reference.ptr, w.width, round);
    NK_CHECK(hipGetLastError());
    ascending = reference.Get();
    for (int r = 0; r < kRows; ++r)
      for (int i = 0; i < w.n; ++i) {
        double sum = 0, size = 0;
        for (int c = 0; c < w.width; ++c) {
          const double p = Value(w.values[size_t(i) * w.width + c]) * Value(x.bits[size_t(r) * w.width + c]);
          sum += p;
          size += std::abs(p);
        }
        exact[size_t(r) * w.n + i] = sum;
        // One rounding for each of the products of a lane and for each step of the reduction.
        bound[size_t(r) * w.n + i] = size * (w.width / 32 + 5) * 0x1p-24 + (round ? std::abs(sum) * 0x1p-8 : 0) + 1e-40;
      }
  }
  nd::Strands Job(bool packed) const {
    return {w.strands.view, packed ? static_cast<const void*>(x.packed.ptr) : x.rows.ptr, y.ptr, stride, round};
  }
  void Clear() const { NK_CHECK(hipMemset(y.ptr, 0x7f, y.n * sizeof(float))); }
  void CheckPadding(const std::vector<float>& got, int rows) const {
    for (int r = 0; r <= kRows; ++r)
      for (int i = r < rows ? w.n : 0; i < stride; ++i) {
        const auto bits = std::bit_cast<uint32_t>(got[size_t(r) * stride + i]);
        if (bits == 0x7f7f7f7fu) continue;
        std::fprintf(stderr, "FAIL %s padding rows=%d row=%d output=%d got=0x%08x want=0x7f7f7f7f\n",
                     name, rows, r, i, unsigned(bits));
        std::exit(1);
      }
  }
  void Check(int rows) {
    const auto got = y.Get();
    CheckPadding(got, rows);
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < w.n; ++i) {
        const float v = got[size_t(r) * stride + i];
        const size_t at = size_t(r) * w.n + i;
        if (std::memcmp(&v, &ascending[at], 4)) Fail("ascending K", rows, r, i, v, ascending[at]);
        if (!(std::abs(v - exact[at]) <= bound[at])) Fail(name, rows, r, i, v, exact[at]);
        if (round && (std::bit_cast<uint32_t>(v) & 0xffff)) Fail("BF16 rounding", rows, r, i, v, exact[at]);
      }
    last = got;
  }
};

// Run a grid at every width. Row r of a wide pass must have the bits of a one-row pass over that row.
template <class Launch>
void Sweep(const char* title, std::vector<Output*> outputs, Launch launch) {
  // The one-row passes over each input row.
  std::vector<std::vector<float>> single(outputs.size());
  for (int r = 0; r < kRows; ++r) {
    for (auto* o : outputs) o->Clear();
    NK_CHECK(launch(1, r));
    for (size_t j = 0; j < outputs.size(); ++j) {
      const auto y = outputs[j]->y.Get();
      outputs[j]->CheckPadding(y, 1);
      single[j].insert(single[j].end(), y.begin(), y.begin() + outputs[j]->w.n);
    }
  }
  for (int rows : kWidths) {
    for (auto* o : outputs) o->Clear();
    NK_CHECK(launch(rows, 0));
    for (size_t j = 0; j < outputs.size(); ++j) {
      auto& o = *outputs[j];
      o.Check(rows);
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < o.w.n; ++i) {
          const float a = o.last[size_t(r) * o.stride + i], b = single[j][size_t(r) * o.w.n + i];
          if (std::memcmp(&a, &b, 4)) Fail(o.name, rows, r, i, a, b);
        }
    }
  }
  std::printf("PASS %s: ascending-K bits, exact products, one-row bits and no stray writes at 1..16 rows\n", title);
}

// A one-row pass over row r reads the inputs from that row on.
template <class Job>
Job From(Job job, int r, int width, bool packed) {
  const size_t skip = size_t(r) * width;
  job.x = packed ? static_cast<const void*>(static_cast<const uint16_t*>(job.x) + skip)
                 : static_cast<const float*>(job.x) + skip;
  return job;
}

void RecurrentInputs() {
  // Six GDP projections of one input and the two routing projections of the shortcut. The sizes leave partial blocks.
  Input x(3072), shortcut(3072);
  Matrix q(64, 3072, false), key(96, 3072, false), v(48, 3072, false), gate(32, 3072, false), decay(24, 3072, false),
      beta(72, 3072, false), route(40, 3072, false), down(17, 3072, false);
  Output out[] = {{"q", q, x, true},         {"k", key, x, true},       {"v", v, x, true},
                  {"gate", gate, x, true},   {"decay", decay, x, true}, {"beta", beta, x, true},
                  {"route", route, shortcut, false}, {"down", down, shortcut, false}};
  std::vector<Output*> all;
  for (auto& o : out) all.push_back(&o);
  Sweep("GDP inputs", all, [&](int rows, int r) {
    std::vector<nd::Strands> jobs;
    for (auto& o : out) jobs.push_back(From(o.Job(true), r, 3072, true));
    return nd::ProjectInputs(jobs, rows);
  });
}

void AttentionInputs() {
  Input prepared(3072), raw(3072), shortcut(3072);
  Matrix q(70, 3072, true), key(16, 3072, true), v(24, 3072, true), index(128, 3072, false), weight(4, 3072, false),
      route(33, 3072, false), down(48, 3072, false), narrow(3, 3072, false), tail(5, 3072, false);
  Output mx[] = {{"q", q, prepared, true}, {"k", key, prepared, true}, {"v", v, prepared, true}};
  Output bf[] = {{"index key", index, raw, true}, {"index weight", weight, raw, true},
                 {"route", route, shortcut, false}, {"down", down, shortcut, false},
                 {"index under four", narrow, raw, true}, {"index over four", tail, raw, true}};
  std::vector<Output*> all;
  for (auto& o : mx) all.push_back(&o);
  for (auto& o : bf) all.push_back(&o);
  Sweep("DSA inputs", all, [&](int rows, int r) {
    std::vector<nd::Strands> jobs;
    for (auto* o : all) jobs.push_back(From(o->Job(true), r, 3072, true));
    return nd::ProjectInputs(jobs, rows);
  });
}

void MixtureOutputs() {
  Input activated(4096), mixture(768);
  Matrix shared(128, 4096, true), up(76, 768, false);
  Output out[] = {{"shared W2", shared, activated, true}, {"up", up, mixture, true}};
  Sweep("MoE outputs", {&out[0], &out[1]}, [&](int rows, int r) {
    return nd::ProjectOutputs(From(out[0].Job(true), r, 4096, true), From(out[1].Job(false), r, 768, false), rows);
  });
}

// The projections that can share a grid with routed experts, in their own grid.
template <int K, bool Packed, bool Mx>
void Alone(const char* name, int n) {
  Input x(K);
  Matrix w(n, K, Mx);
  Output out(name, w, x, true);
  Sweep(name, {&out}, [&](int rows, int r) {
    const auto job = From(out.Job(Packed), r, K, Packed);
    return nd::DecodeWidth(rows, [&]<int R>() {
      nd::Alone<K, R, Packed, Mx><<<nd::Blocks<K, nd::kWaves>(job.w), nd::kStrandThreads>>>(job, rows);
    });
  });
}

void DenseLayer() {
  Input x(3072), mid(12288);
  Matrix w1(96, 3072, true), w2(37, 12288, true);
  Output out("dense W2", w2, mid, true);
  Sweep("dense W2", {&out}, [&](int rows, int r) { return nd::ProjectDense(From(out.Job(true), r, 12288, true), rows); });

  // W1 writes activated, MX-prepared BF16 rows in the packed layout. Compare with the separate kernels.
  Output plain("dense W1", w1, x, true);
  Buffer<uint16_t> got(size_t(kRows) * w1.n + 32), want(got.n);
  const auto widen = [&](int rows) {  // The separate kernels, with a packed row of 96 columns.
    const auto y = plain.y.Get();
    std::vector<float> tight(size_t(rows) * w1.n);
    for (int r = 0; r < rows; ++r) std::copy_n(y.begin() + size_t(r) * plain.stride, w1.n, tight.begin() + size_t(r) * w1.n);
    Buffer<float> in(tight), out(tight.size());
    k::linear::InputKernel<true><<<unsigned((tight.size() + 255) / 256), 256>>>(in.ptr, out.ptr, tight.size(), true);
    NK_CHECK(hipGetLastError());
    return out.Get();
  };
  for (int rows : kWidths) {
    plain.Clear();
    NK_CHECK(nd::ProjectInputs(std::vector<nd::Strands>{plain.Job(true)}, rows));
    plain.Check(rows);
    const auto expected = widen(rows);
    NK_CHECK(hipMemset(got.ptr, 0x7f, got.n * 2));
    NK_CHECK(nd::ActivateDense(w1.strands.view, x.packed.ptr, got.ptr, rows));
    const auto y = got.Get();
    for (int i = 0; i < rows * w1.n; ++i) {
      const int at = i / 512 * 512 + i % 16 / 8 * 256 + i % 512 / 16 * 8 + i % 8;
      if (y[at] != k::format::Bfloat(expected[i]))
        Fail("dense W1", rows, i / w1.n, i % w1.n, k::format::Expand(y[at]), expected[i]);
    }
  }
  std::printf("PASS dense W1: activated and packed like the separate kernels at 1..16 rows\n");
}

// Compare both restored layouts with unencoded bytes, then compare the
// four-chain small-prompt fallback against the old Huffman arithmetic.
void GdpRestoration() {
  constexpr int n=256, width=3072, count=n*width;
  Matrix w(n,width,false), key(384,width,false), value(128,width,false), gate(128,width,false);
  const nd::GdpStack src{w.strands.view,key.strands.view,value.strands.view,gate.strands.view};
  const int total=(n+key.n+value.n+gate.n)*width;
  Buffer<uint16_t> flat(count+8), tiled(total+8);
  NK_CHECK(hipMemset(flat.ptr,0x55,flat.n*2));
  NK_CHECK(hipMemset(tiled.ptr,0x55,tiled.n*2));
  NK_CHECK(nd::RestoreGdpRow(w.strands.view,flat.ptr));
  NK_CHECK(nd::RestoreGdpPanels(src,tiled.ptr));
  const auto a=flat.Get(), b=tiled.Get();
  int base=0;
  for (const auto* matrix : {&w,&key,&value,&gate}) {
    for (int i=0;i<matrix->n*width;++i) {
      const int row=i/width, col=i%width;
      const int j=base+(row/128*width+col/8*8)*128+row%128*8+col%8;
      if (b[j]!=matrix->values[i]) Fail("GDP panels",n,row,col,b[j],matrix->values[i]);
      if (!base && a[i]!=w.values[i]) Fail("GDP flat",n,row,col,a[i],w.values[i]);
    }
    base+=matrix->n*width;
  }
  for (int i=0;i<8;++i)
    if (a[count+i]!=0x5555 || b[total+i]!=0x5555) Fail("GDP overrun",n,0,i,a[count+i],0x5555);
  nn::LosslessMatrix prior;
  prior.Load(w.values);
  Buffer<float> x(huffman_fixture::Inputs(8,width)), actual(8*n), expected(8*n);
  for (int r : {1,3,6,8}) {
    NK_CHECK(k::huffman::Project(prior.view,x.ptr,expected.ptr,r,nullptr));
    NK_CHECK(k::DenseDecode(flat.ptr,x.ptr,actual.ptr,r,n,width,n,nullptr));
    const auto got=actual.Get(), want=expected.Get();
    if (std::memcmp(got.data(),want.data(),size_t(r)*n*sizeof(float))) Fail("GDP dots",r,0,0,got[0],want[0]);
  }
  std::puts("PASS GDP strand restoration: four matrices and seven panels, row-major, sentinels and 1/3/6/8-row FP32 dots");
}
}  // namespace

int main() {
  GdpRestoration();
  RecurrentInputs();
  AttentionInputs();
  MixtureOutputs();
  Alone<1536, false, false>("GDP output", 83);
  Alone<4096, false, true>("DSA output", 192);
  Alone<3072, true, true>("shared W1", 83);
  DenseLayer();
}
