// Neural pitch extractors (ONNX Runtime sessions) and the on-device RMVPE install.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "f0.hpp"
#include "ort_model.hpp"

namespace rvc {

// FCPE (torchfcpe fcpe_c_v001) from assets/fcpe: FCPEInfer.infer(decoder "local_argmax", 0.006).
class FcpeModel {
 public:
  // frames > 0: the only input length the session takes (static shapes for accelerators).
  FcpeModel(const std::string& assets, const BackendConfig& cfg, int64_t frames, const std::string& tag);
  std::vector<float> infer(const float* x16, int n);  // n / 160 + 1 frames
  const OnnxModel& session() const { return *model_; }

 private:
  std::unique_ptr<OnnxModel> model_;
  std::vector<float> cent_table_;
  float f0_min_ = 32.7f;
  FcpeStft stft_;
};

// RMVPE (RVC's rmvpe.pt) installed in `dir` (see install_rmvpe): RMVPE.infer_from_audio(thred).
class RmvpeModel {
 public:
  // frames > 0: the only padded mel length the session takes (a multiple of 32).
  RmvpeModel(const std::string& dir, const BackendConfig& cfg, int64_t frames, const std::string& tag);
  std::vector<float> infer(const float* x16, int n, float thred = 0.03f);  // n / 160 + 1 frames
  // Whole files: in one piece up to ~30 s, longer ones in overlapping pieces (the network's
  // memory grows with the length; the pieces change a few frames in a minute by cents).
  std::vector<float> infer_long(const float* x16, int n, float thred = 0.03f);
  const OnnxModel& session() const { return *model_; }

 private:
  std::vector<float> salience(const float* x16, int n);  // [frames][360]
  std::unique_ptr<OnnxModel> model_;
  RmvpeMel mel_;
};

// RMVPE weights the app accepts: RVC's rmvpe.pt (huggingface lj1995/VoiceConversionWebUI).
constexpr const char* kRmvpeSha256 = "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193";
constexpr long long kRmvpeSize = 181184272;

// Builds an installed RMVPE in `dir` from the graph template (assets/rmvpe: rmvpe.onnx +
// manifest.json) and the checkpoint: dir/rmvpe.bin holds the checkpoint's fp16 tensors at the
// manifest's offsets. Replaces what was there only once everything is written.
void install_rmvpe(const std::string& template_dir, const std::string& pt_path, const std::string& dir);

// "" when `dir` holds a usable RMVPE, else why not. Takes over a newer graph from the template
// when its weight layout is unchanged (app updates need no new download).
std::string prepare_rmvpe(const std::string& template_dir, const std::string& dir);

}  // namespace rvc
