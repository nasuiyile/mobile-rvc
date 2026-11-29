#include "native_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "common.hpp"
#include "conv_kernels.hpp"
#include "pth_reader.hpp"  // MappedFile
#include "thread_pool.hpp"

namespace rvc {

namespace {

constexpr int kMargin = 64;  // zero columns on both sides of every conv input row

inline int round_up(int v, int m) { return (v + m - 1) / m * m; }
inline int ld_for(int L) { return round_up(L, kConvTileT) + 2 * kMargin; }

struct Tensor {
  std::vector<float> v;
  std::vector<int64_t> shape;
};

class WeightFile {
 public:
  explicit WeightFile(const std::string& dir)
      : man_(Json::parse(read_file(join_path(dir, "manifest.json")))), file_(join_path(dir, "weights.bin")) {
    for (auto& t : man_["tensors"].items()) idx_[t["name"].str()] = &t;
  }
  const Json& manifest() const { return man_; }
  bool has(const std::string& n) const { return idx_.count(n) > 0; }
  Tensor get(const std::string& n) const {
    auto it = idx_.find(n);
    if (it == idx_.end()) throw Error("weights: missing " + n);
    const Json& t = *it->second;
    Tensor r;
    for (auto& s : t["shape"].items()) r.shape.push_back(s.i64());
    size_t off = static_cast<size_t>(t["offset"].i64()), nb = static_cast<size_t>(t["nbytes"].i64());
    if (off + nb > file_.size() || t["dtype"].str() != "f16") throw Error("weights: bad entry " + n);
    r.v.resize(nb / 2);
    const uint8_t* p = file_.data() + off;
    for (size_t i = 0; i < r.v.size(); ++i) {
      uint16_t h;
      memcpy(&h, p + 2 * i, 2);
      r.v[i] = half_to_float(h);
    }
    return r;
  }
  // weight_norm(dim=0): w = v * g / ||v||
  Tensor wn(const std::string& prefix) const {
    Tensor g = get(prefix + ".weight_g"), v = get(prefix + ".weight_v");
    size_t c0 = static_cast<size_t>(v.shape[0]), inner = v.v.size() / c0;
    for (size_t c = 0; c < c0; ++c) {
      double s = 0;
      for (size_t i = 0; i < inner; ++i) s += static_cast<double>(v.v[c * inner + i]) * v.v[c * inner + i];
      double k = g.v[c] / std::sqrt(s);
      for (size_t i = 0; i < inner; ++i) v.v[c * inner + i] = static_cast<float>(v.v[c * inner + i] * k);
    }
    return v;
  }

 private:
  Json man_;
  MappedFile file_;
  std::map<std::string, const Json*> idx_;
};

std::vector<int> ints(const Json& a) {
  std::vector<int> v;
  for (auto& x : a.items()) v.push_back(x.i32());
  return v;
}

}  // namespace

NativeDecoder::NativeDecoder(const std::string& model_dir, const std::vector<float>& g, int threads, bool want_fp16,
                             const std::vector<int>& affinity) {
  fp16_ = want_fp16 && fp16_supported();
  pool_.reset(new ThreadPool(threads, affinity));
  WeightFile wf(model_dir);
  const Json& sig = wf.manifest()["signature"];
  std::vector<int> rates = ints(sig["upsample_rates"]), kernels = ints(sig["upsample_kernel_sizes"]);
  std::vector<int> rk = ints(sig["resblock_kernel_sizes"]);
  std::vector<std::vector<int>> rd;
  for (auto& d : sig["resblock_dilation_sizes"].items()) rd.push_back(ints(d));
  int c0 = sig["upsample_initial_channel"].i32();
  cin_ = sig["inter_channels"].i32();
  resblock1_ = sig["resblock"].str() == "1";
  num_kernels_ = static_cast<int>(rk.size());
  upp_ = 1;
  for (int r : rates) upp_ *= r;

  // conv_pre with the speaker-conditioning term folded into its bias
  {
    Tensor w = wf.get("dec.conv_pre.weight"), b = wf.get("dec.conv_pre.bias");
    Tensor cw = wf.get("dec.cond.weight"), cb = wf.get("dec.cond.bias");
    int Co = static_cast<int>(w.shape[0]), Ci = static_cast<int>(w.shape[1]), K = static_cast<int>(w.shape[2]);
    int gin = static_cast<int>(cw.shape[1]);
    if (static_cast<int>(g.size()) != gin) throw Error("speaker embedding size mismatch");
    std::vector<float> bias(Co);
    for (int co = 0; co < Co; ++co) {
      double s = b.v[co] + cb.v[co];
      for (int k = 0; k < gin; ++k) s += static_cast<double>(cw.v[static_cast<size_t>(co) * gin + k]) * g[k];
      bias[co] = static_cast<float>(s);
    }
    std::vector<int> kidx, off;
    for (int k = 0; k < K; ++k) { kidx.push_back(k); off.push_back(k - (K - 1) / 2); }
    pack(conv_pre_, w.v, Co, Ci, K, kidx, off, bias.data());
  }

  int ch = c0;
  for (size_t i = 0; i < rates.size(); ++i) {
    Stage st;
    st.rate = rates[i];
    st.cin = ch;
    st.cout = ch / 2;
    int u = rates[i], K = kernels[i], p = (K - u) / 2;
    Tensor wt = wf.wn("dec.ups." + std::to_string(i));  // [cin][cout][K]
    Tensor bt = wf.get("dec.ups." + std::to_string(i) + ".bias");
    // transposed conv -> one ordinary conv per output phase (dense [cout][cin][K] view)
    std::vector<float> dense(static_cast<size_t>(st.cout) * st.cin * K);
    for (int ci = 0; ci < st.cin; ++ci)
      for (int co = 0; co < st.cout; ++co)
        for (int k = 0; k < K; ++k)
          dense[(static_cast<size_t>(co) * st.cin + ci) * K + k] = wt.v[(static_cast<size_t>(ci) * st.cout + co) * K + k];
    for (int ph = 0; ph < u; ++ph) {
      std::vector<int> kidx, off;
      for (int k = 0; k < K; ++k) {
        int d = k - p - ph;
        if (((d % u) + u) % u == 0) { kidx.push_back(k); off.push_back(-(d / u)); }
      }
      Conv c;
      pack(c, dense, st.cout, st.cin, K, kidx, off, bt.v.data());
      st.phases.push_back(std::move(c));
    }
    // noise conv (strided) -> polyphase channels
    {
      Tensor nw = wf.get("dec.noise_convs." + std::to_string(i) + ".weight");
      Tensor nb = wf.get("dec.noise_convs." + std::to_string(i) + ".bias");
      int kn = static_cast<int>(nw.shape[2]);
      if (i + 1 < rates.size()) {
        int s = 1;
        for (size_t r = i + 1; r < rates.size(); ++r) s *= rates[r];
        st.noise_s = s;
        // W'[co][phi][q] = W[co][0][q*s + phi + s/2], q in {-1,0,1}
        std::vector<float> wp(static_cast<size_t>(st.cout) * s * 3, 0.f);
        for (int co = 0; co < st.cout; ++co)
          for (int ph = 0; ph < s; ++ph)
            for (int q = -1; q <= 1; ++q) {
              int k = q * s + ph + s / 2;
              if (k >= 0 && k < kn) wp[(static_cast<size_t>(co) * s + ph) * 3 + (q + 1)] = nw.v[static_cast<size_t>(co) * kn + k];
            }
        pack(st.noise, wp, st.cout, s, 3, {0, 1, 2}, {-1, 0, 1}, nb.v.data());
      } else {
        st.noise_s = 1;
        pack(st.noise, nw.v, st.cout, 1, kn, {0}, {0}, nb.v.data());
      }
    }
    // resblocks
    for (int j = 0; j < num_kernels_; ++j) {
      int idx = static_cast<int>(i) * num_kernels_ + j;
      std::string pre = "dec.resblocks." + std::to_string(idx);
      int k = rk[j];
      std::vector<Conv> convs;
      auto add = [&](const std::string& name, int dil) {
        Tensor w = wf.wn(name);
        Tensor b = wf.get(name + ".bias");
        std::vector<int> kidx, off;
        for (int t = 0; t < k; ++t) { kidx.push_back(t); off.push_back((t - (k - 1) / 2) * dil); }
        Conv c;
        pack(c, w.v, st.cout, st.cout, k, kidx, off, b.v.data());
        convs.push_back(std::move(c));
      };
      for (size_t m = 0; m < rd[j].size(); ++m) {
        if (resblock1_) {
          add(pre + ".convs1." + std::to_string(m), rd[j][m]);
          add(pre + ".convs2." + std::to_string(m), 1);
        } else {
          add(pre + ".convs." + std::to_string(m), rd[j][m]);
        }
      }
      st.res.push_back(std::move(convs));
    }
    ch = st.cout;
    stages_.push_back(std::move(st));
  }
  {
    Tensor w = wf.get("dec.conv_post.weight");  // [1][ch][7], no bias
    int K = static_cast<int>(w.shape[2]), Ci = static_cast<int>(w.shape[1]);
    std::vector<float> w8(static_cast<size_t>(kConvCoTile) * Ci * K, 0.f);
    std::copy(w.v.begin(), w.v.end(), w8.begin());
    std::vector<int> kidx, off;
    for (int k = 0; k < K; ++k) { kidx.push_back(k); off.push_back(k - (K - 1) / 2); }
    pack(conv_post_, w8, kConvCoTile, Ci, K, kidx, off, nullptr);
  }
  RVC_LOGI("native decoder: %zu stages, upp %d, %s", stages_.size(), upp_, fp16_ ? "fp16" : "fp32");
}

NativeDecoder::~NativeDecoder() = default;

void NativeDecoder::pack(Conv& c, const std::vector<float>& w, int Co, int Ci, int K, const std::vector<int>& kidx,
                         const std::vector<int>& off, const float* bias) {
  c.Co = Co;
  c.Ci = Ci;
  c.ntaps = static_cast<int>(kidx.size());
  c.off = off;
  c.bias.assign(Co, 0.f);
  if (bias) std::copy(bias, bias + Co, c.bias.begin());
  std::vector<float> p(static_cast<size_t>(Co) * Ci * c.ntaps);
  size_t q = 0;
  for (int cot = 0; cot < Co / kConvCoTile; ++cot)
    for (int ci = 0; ci < Ci; ++ci)
      for (int t = 0; t < c.ntaps; ++t)
        for (int l = 0; l < kConvCoTile; ++l)
          p[q++] = w[(static_cast<size_t>(cot * kConvCoTile + l) * Ci + ci) * K + kidx[t]];
  if (fp16_) {
    c.w16.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) c.w16[i] = float_to_half(p[i]);
  } else {
    c.w32.swap(p);
  }
}

const std::vector<int>& NativeDecoder::thread_ids() const { return pool_->thread_ids(); }

void NativeDecoder::conv(const Conv& c, ConvArgs a) {
  a.Co = c.Co;
  a.Ci = c.Ci;
  a.ntaps = c.ntaps;
  a.off = c.off.data();
  a.w = fp16_ ? static_cast<const void*>(c.w16.data()) : static_cast<const void*>(c.w32.data());
  a.bias = c.bias.data();
  if (fp16_) conv_f16(a, *pool_);
  else conv_f32(a, *pool_);
}

// Every activation that a convolution reads lives in one of three conv-input buffers (fp16
// for the fp16 kernel), written by the convolution before it together with its leaky ReLU.
// fp32 copies exist only where a residual needs them: the stage input xn, the running
// residual r of one resblock, and the sum xs over the resblocks.
void NativeDecoder::run(const float* z, int T, const float* har, float* out) {
  // buffer sizing: largest channels x row stride over all stages
  size_t need = static_cast<size_t>(std::max(cin_, conv_pre_.Co)) * ld_for(T);
  {
    int L = T;
    for (auto& st : stages_) {
      int Lo = L * st.rate;
      need = std::max(need, static_cast<size_t>(std::max(st.cin, st.cout)) * ld_for(Lo));
      need = std::max(need, static_cast<size_t>(st.noise_s) * ld_for(Lo));
      L = Lo;
    }
    need = std::max(need, static_cast<size_t>(kConvCoTile) * ld_for(L));
  }
  const size_t es = fp16_ ? 2 : 4;
  if (need > buf_need_) {
    for (auto& b : fbuf_) b.assign(need, 0.f);
    abuf_.assign((3 * need * es + 3) / 4, 0.f);
    buf_need_ = need;
    for (auto& l : alayout_) l = {0, 0};
  }
  ThreadPool& pool = *pool_;
  uint8_t* const abase = reinterpret_cast<uint8_t*>(abuf_.data());
  // conv-input view i: column 0 of row 0
  auto A = [&](int i) -> void* { return abase + (static_cast<size_t>(i) * buf_need_ + kMargin) * es; };
  float* const XN = fbuf_[0].data();
  float* const R = fbuf_[1].data();
  float* const XS = fbuf_[2].data();

  // Conv-input buffer i is about to hold C rows of L columns: the margins and the columns a
  // tile may leave beyond L must read as zeros (the convolutions' padding). They stay zero
  // while the buffer keeps this layout, since convolutions only write columns [0, L) and
  // zeros up to the end of their last tile.
  auto prep = [&](int i, int C, int L) {
    if (alayout_[i].first == C && alayout_[i].second == L) return;
    alayout_[i] = {C, L};
    const int ld = ld_for(L);
    uint8_t* base = abase + static_cast<size_t>(i) * buf_need_ * es;
    for (int c = 0; c < C; ++c) {
      uint8_t* row = base + static_cast<size_t>(c) * ld * es;
      memset(row, 0, kMargin * es);
      memset(row + static_cast<size_t>(kMargin + L) * es, 0, static_cast<size_t>(ld - kMargin - L) * es);
    }
  };
  // rows of plain float data (z, the harmonic source) as a conv input: row c = src(c)[t * stride]
  auto load = [&](int i, int C, int L, int stride, const std::function<const float*(int)>& src) {
    prep(i, C, L);
    const int ld = ld_for(L);
    tmp_.resize(static_cast<size_t>(L));
    for (int c = 0; c < C; ++c) {
      const float* s = src(c);
      void* row = static_cast<uint8_t*>(A(i)) + static_cast<size_t>(c) * ld * es;
      if (fp16_) {
        const float* p = s;
        if (stride != 1) {
          for (int t = 0; t < L; ++t) tmp_[t] = s[static_cast<size_t>(t) * stride];
          p = tmp_.data();
        }
        f32_to_f16(p, static_cast<uint16_t*>(row), L);
      } else {
        float* r = static_cast<float*>(row);
        for (int t = 0; t < L; ++t) r[t] = s[static_cast<size_t>(t) * stride];
      }
    }
  };
  // a conv from input buffer `in` (row stride ldx) over T outputs; the rest is set by the caller
  auto args = [&](int in, int ldx, int Tn) {
    ConvArgs a;
    a.x = A(in);
    a.ldx = ldx;
    a.T = Tn;
    return a;
  };

  // conv_pre(z) (+ cond(g) folded in its bias) -> leaky_relu: input of the first stage
  int L = T;
  load(0, cin_, L, 1, [&](int c) { return z + static_cast<size_t>(c) * T; });
  int p = 1;  // conv-input buffer holding the current stage's input
  {
    ConvArgs a = args(0, ld_for(L), L);
    prep(p, conv_pre_.Co, L);
    a.a = A(p);
    a.lda = ld_for(L);
    a.slope = 0.1f;
    conv(conv_pre_, a);
  }

  for (size_t si = 0; si < stages_.size(); ++si) {
    Stage& st = stages_[si];
    const int Lo = L * st.rate, ldi = ld_for(L), ldo = ld_for(Lo);
    const int q = (p + 1) % 3, S = (p + 2) % 3;
    // transposed conv: one conv per output phase, written interleaved
    for (int ph = 0; ph < st.rate; ++ph) {
      ConvArgs a = args(p, ldi, L);
      a.y = XN + ph;
      a.ldy = ldo;
      a.ystride = st.rate;
      conv(st.phases[ph], a);
    }
    // xn += noise_conv(har), har as noise_s polyphase channels; S = leaky_relu(xn) is the
    // first input of every resblock
    load(q, st.noise_s, Lo, st.noise_s, [&](int ph) { return har + ph; });
    {
      ConvArgs a = args(q, ldo, Lo);
      a.prev = XN;
      a.ldprev = ldo;
      a.y = XN;
      a.ldy = ldo;
      prep(S, st.cout, Lo);
      a.a = A(S);
      a.lda = ldo;
      a.slope = 0.1f;
      conv(st.noise, a);
    }
    // resblocks. The stage input is dead: its buffer and the harmonic source's are scratch.
    const bool last_stage = si + 1 == stages_.size();
    int next = p;
    for (int j = 0; j < num_kernels_; ++j) {
      auto& convs = st.res[j];
      const bool last_j = j + 1 == num_kernels_;
      const size_t per = resblock1_ ? 2 : 1, blocks = convs.size() / per;
      int in = S;  // conv-input buffer holding leaky_relu(current residual)
      for (size_t m = 0; m < blocks; ++m) {
        if (resblock1_) {
          // xt = c1(leaky_relu(x)): only its activation is needed
          const int u = in == p ? q : p;
          ConvArgs a = args(in, ldo, Lo);
          prep(u, st.cout, Lo);
          a.a = A(u);
          a.lda = ldo;
          a.slope = 0.1f;
          conv(convs[m * per], a);
          in = u;
        }
        // x = c(leaky_relu(.)) + x
        ConvArgs a = args(in, ldo, Lo);
        a.prev = m == 0 ? XN : R;
        a.ldprev = ldo;
        const int o = in == p ? q : p;
        if (m + 1 < blocks) {
          a.y = R;
          a.ldy = ldo;
          prep(o, st.cout, Lo);
          a.a = A(o);
          a.lda = ldo;
          a.slope = 0.1f;
          in = o;
        } else {
          // the resblock's output joins the sum; the last one also finishes the stage:
          // xs / num_kernels -> leaky_relu -> input of the next stage (or of conv_post)
          if (j > 0) {
            a.add = XS;
            a.ldadd = ldo;
          }
          if (!last_j) {
            a.y = XS;
            a.ldy = ldo;
          } else {
            prep(o, st.cout, Lo);
            a.a = A(o);
            a.lda = ldo;
            a.scale = 1.f / num_kernels_;
            a.slope = last_stage ? 0.01f : 0.1f;
            next = o;
          }
        }
        conv(convs[m * per + per - 1], a);
      }
    }
    p = next;
    L = Lo;
  }
  // conv_post -> tanh
  {
    ConvArgs a = args(p, ld_for(L), L);
    a.y = R;
    a.ldy = ld_for(L);
    conv(conv_post_, a);
  }
  const int chunk = 2048;
  pool.parallel_for((L + chunk - 1) / chunk, [&](int i) {
    const int t1 = std::min(L, (i + 1) * chunk);
    for (int t = i * chunk; t < t1; ++t) out[t] = std::tanh(R[t]);
  });
}

}  // namespace rvc
