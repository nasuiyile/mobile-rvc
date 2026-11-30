#include "f0_models.hpp"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "common.hpp"
#include "json.hpp"
#include "pth_reader.hpp"

namespace rvc {

// ------------------------------------------------------------------ FCPE
FcpeModel::FcpeModel(const std::string& assets, const BackendConfig& cfg, int64_t frames, const std::string& tag) {
  const Json man = Json::parse(read_file(join_path(assets, "fcpe/manifest.json")));
  for (auto& v : man["cent_table"].items()) cent_table_.push_back(static_cast<float>(v.num()));
  f0_min_ = static_cast<float>(man["f0_min"].num());
  std::vector<std::pair<std::string, int64_t>> dims;
  if (frames > 0) dims.push_back({"T", frames});
  model_.reset(new OnnxModel(join_path(assets, "fcpe/" + man["graph"].str()), cfg, dims, tag));
}

std::vector<float> FcpeModel::infer(const float* x16, int n) {
  std::vector<float> mag;
  stft_.process(x16, n, mag);
  const int T = stft_.frames(n), nb = stft_.bins();
  std::vector<Ort::Value> in;
  in.push_back(make_tensor<float>(mag.data(), mag.size(), {1, T, nb}));
  auto out = model_->run({"mag"}, in, {"latent"});
  const int C = static_cast<int>(out[0].GetTensorTypeAndShapeInfo().GetShape()[2]);
  return fcpe_decode(out[0].GetTensorData<float>(), T, C, cent_table_, 0.006f, f0_min_);
}

// ------------------------------------------------------------------ RMVPE
RmvpeModel::RmvpeModel(const std::string& dir, const BackendConfig& cfg, int64_t frames, const std::string& tag) {
  const Json man = Json::parse(read_file(join_path(dir, "manifest.json")));
  std::vector<std::pair<std::string, int64_t>> dims;
  if (frames > 0) dims.push_back({"T", frames});
  model_.reset(new OnnxModel(join_path(dir, man["graph"].str()), cfg, dims, tag,
                             file_fingerprint(join_path(dir, man["data_file"].str()))));
}

std::vector<float> RmvpeModel::salience(const float* x16, int n) {
  std::vector<float> mel;
  mel_.process(x16, n, mel);
  const int T = RmvpeMel::frames(n), Tp = RmvpeMel::padded(T);
  std::vector<Ort::Value> in;
  in.push_back(make_tensor<float>(mel.data(), mel.size(), {1, 128, Tp}));
  auto out = model_->run({"mel"}, in, {"salience"});
  const float* s = out[0].GetTensorData<float>();
  return std::vector<float>(s, s + static_cast<size_t>(T) * 360);
}

std::vector<float> RmvpeModel::infer(const float* x16, int n, float thred) {
  const std::vector<float> s = salience(x16, n);
  return rmvpe_decode(s.data(), RmvpeMel::frames(n), thred);
}

std::vector<float> RmvpeModel::infer_long(const float* x16, int n, float thred) {
  const int T = RmvpeMel::frames(n);
  if (T <= 3072) return infer(x16, n, thred);
  // the whole log-mel at once, then the network on slices of it
  std::vector<float> mel;
  mel_.process(x16, n, mel);
  const int Tp = RmvpeMel::padded(T), core = 2048, ctx = 512;
  std::vector<float> f0(static_cast<size_t>(T));
  std::vector<float> part;
  for (int c0 = 0; c0 < T; c0 += core) {
    const int c1 = std::min(T, c0 + core), a = std::max(0, c0 - ctx), b = std::min(T, c1 + ctx);
    const int L = b - a, Lp = RmvpeMel::padded(L);
    part.assign(static_cast<size_t>(128) * Lp, 0.f);
    for (int m = 0; m < 128; ++m)
      std::copy(mel.begin() + static_cast<long>(m) * Tp + a, mel.begin() + static_cast<long>(m) * Tp + b,
                part.begin() + static_cast<long>(m) * Lp);
    std::vector<Ort::Value> in;
    in.push_back(make_tensor<float>(part.data(), part.size(), {1, 128, Lp}));
    auto out = model_->run({"mel"}, in, {"salience"});
    const float* s = out[0].GetTensorData<float>() + static_cast<size_t>(c0 - a) * 360;
    std::vector<float> f = rmvpe_decode(s, c1 - c0, thred);
    std::copy(f.begin(), f.end(), f0.begin() + c0);
  }
  return f0;
}

// ------------------------------------------------------------------ install
namespace {

void remove_tree(const std::string& path) {
  if (DIR* d = opendir(path.c_str())) {
    while (dirent* e = readdir(d)) {
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
      const std::string p = join_path(path, e->d_name);
      struct stat st;
      if (lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) remove_tree(p);
      else remove(p.c_str());
    }
    closedir(d);
    rmdir(path.c_str());
  }
}

long long file_size(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0 ? static_cast<long long>(st.st_size) : -1;
}

bool same_layout(const Json& a, const Json& b) {
  return a.num_or("data_size", -1) == b.num_or("data_size", -2) && a["tensors"].dump() == b["tensors"].dump();
}

}  // namespace

void install_rmvpe(const std::string& template_dir, const std::string& pt_path, const std::string& dir) {
  const Json man = Json::parse(read_file(join_path(template_dir, "manifest.json")));
  PthFile pth(pt_path);
  const PyObj& sd = pth.root();
  if (sd.kind != PyObj::Dict) throw Error("rmvpe.pt: not a state dict");
  const std::string tmp = dir + ".tmp";
  remove_tree(tmp);
  if (mkdir(tmp.c_str(), 0755) != 0) throw Error("cannot create " + tmp);
  const std::string bin = join_path(tmp, man["data_file"].str());
  FILE* f = fopen(bin.c_str(), "wb");
  if (!f) throw Error("cannot write " + bin);
  struct Closer {
    FILE*& f;
    ~Closer() { if (f) fclose(f); }
  } closer{f};
  const size_t size = static_cast<size_t>(man["data_size"].i64());
  size_t pos = 0;
  const std::vector<char> zeros(4096, 0);
  auto put = [&](const void* p, size_t nb) {
    if (fwrite(p, 1, nb, f) != nb) throw Error("write failed (storage full?)");
    pos += nb;
  };
  auto pad_to = [&](size_t off) {
    while (pos < off) put(zeros.data(), std::min(zeros.size(), off - pos));
  };
  for (auto& t : man["tensors"].items()) {
    const std::string& name = t["name"].str();
    const PyObj* v = sd.get(name);
    if (!v || v->kind != PyObj::Tensor) throw Error("rmvpe.pt lacks tensor " + name);
    const Json& shp = t["shape"];
    bool ok = shp.size() == v->tensor.shape.size();
    for (size_t i = 0; ok && i < shp.size(); ++i) ok = shp[i].i64() == v->tensor.shape[i];
    if (!ok || t["dtype"].str() != "f16") throw Error("rmvpe.pt: unexpected tensor " + name);
    const std::vector<uint16_t> h = pth.tensor_f16(v->tensor);
    const size_t off = static_cast<size_t>(t["offset"].i64()), nb = static_cast<size_t>(t["nbytes"].i64());
    if (nb != h.size() * 2 || off < pos || off + nb > size) throw Error("bad manifest entry " + name);
    pad_to(off);
    put(h.data(), nb);
  }
  pad_to(size);
  if (fclose(f) != 0) {
    f = nullptr;
    throw Error("write failed (storage full?)");
  }
  f = nullptr;
  copy_file(join_path(template_dir, man["graph"].str()), join_path(tmp, man["graph"].str()));
  copy_file(join_path(template_dir, "manifest.json"), join_path(tmp, "manifest.json"));
  const std::string old = dir + ".old";
  remove_tree(old);
  if (file_exists(dir) && rename(dir.c_str(), old.c_str()) != 0) throw Error("cannot replace " + dir);
  if (rename(tmp.c_str(), dir.c_str()) != 0) throw Error("cannot install " + dir);
  remove_tree(old);
}

std::string prepare_rmvpe(const std::string& template_dir, const std::string& dir) {
  const std::string mp = join_path(dir, "manifest.json");
  if (dir.empty() || !file_exists(mp)) return "RMVPE 模型还没有下载";
  try {
    const Json man = Json::parse(read_file(mp));
    const std::string tp = join_path(template_dir, "manifest.json");
    if (file_exists(tp)) {
      const Json tman = Json::parse(read_file(tp));
      if (!same_layout(man, tman)) return "RMVPE 模型格式已更新，请重新下载";
      const std::string g = tman["graph"].str(), src = join_path(template_dir, g), dst = join_path(dir, g);
      const std::string want = read_file(src);
      if (!file_exists(dst) || read_file(dst) != want) {
        write_file(dst, want);
        RVC_LOGI("rmvpe graph updated from the app's template");
      }
    }
    if (file_size(join_path(dir, man["data_file"].str())) != man["data_size"].i64()) return "RMVPE 模型文件不完整，请重新下载";
    if (!file_exists(join_path(dir, man["graph"].str()))) return "RMVPE 模型文件不完整，请重新下载";
  } catch (const std::exception& e) {
    return std::string("RMVPE 模型损坏，请重新下载（") + e.what() + "）";
  }
  return "";
}

}  // namespace rvc
