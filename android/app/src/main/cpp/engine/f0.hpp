// Pitch (f0) extraction methods as RVC offers them: FCPE, PM, Harvest and RMVPE.
//
// This header holds the parts that need no neural network runtime (and build on the desktop for
// tests): PM, Harvest, the RMVPE log-mel front end and the decoders that turn a network's
// 360-bin salience into Hz. The ONNX sessions are in f0_models.hpp.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "dsp.hpp"

namespace rvc {

enum class F0Method { FCPE, PM, HARVEST, RMVPE };

F0Method f0_method_from(const std::string& s);  // "fcpe" | "pm" | "harvest" | "rmvpe"; throws otherwise
const char* f0_method_name(F0Method m);

// ------------------------------------------------------------------ PM
// Praat's "To Pitch (ac)" (Boersma 1993, Hanning window, not "very accurate"), as
// parselmouth.Sound(x, sr).to_pitch_ac(...).selected_array["frequency"] returns it. This is an
// independent implementation of the published algorithm; it contains no Praat code.
struct PitchAcParams {
  double time_step = 0.0;  // s; <= 0: 0.75 / pitch_floor
  double pitch_floor = 75.0;
  double pitch_ceiling = 600.0;
  int max_candidates = 15;
  double silence_threshold = 0.03;
  double voicing_threshold = 0.45;
  double octave_cost = 0.01;
  double octave_jump_cost = 0.35;
  double voiced_unvoiced_cost = 0.14;
};

// Frequencies of the frames on the best path (0 = unvoiced). t1: time of the first frame (s,
// samples are at (i + 0.5) / sr). Empty when the signal is shorter than one analysis window.
std::vector<double> pitch_ac(const double* x, size_t n, double sr, const PitchAcParams& p, double* t1 = nullptr);

// ------------------------------------------------------------------ Harvest
// WORLD Harvest (pyworld.harvest), optionally refined by StoneMask (pyworld.stonemask).
// Returns GetSamplesForHarvest(fs, n, frame_period) frames.
std::vector<double> harvest_f0(const double* x, size_t n, int fs, double f0_floor, double f0_ceil, double frame_period,
                               bool stonemask);
// The same for whole files: Harvest's memory grows with the length (~7 MB per second), so files
// over 30 s go in 20 s pieces that see 5 s more on either side. Its voicing decisions reach
// further than that: pieces flip a few short runs of voicing (measured 18 of 20000 frames) and
// move the pitch by less than 0.1 cent.
std::vector<double> harvest_f0_long(const double* x, size_t n, int fs, double f0_floor, double f0_ceil, double frame_period,
                                    bool stonemask);

// scipy.signal.medfilt(x, 3): median of each value and its neighbours, zeros beyond the ends.
void medfilt3(std::vector<double>& x);

// ------------------------------------------------------------------ RMVPE front end / decoding
// RMVPE's MelSpectrogram(128 mels, 16 kHz, n_fft = win = 1024, hop 160, 30-8000 Hz, HTK mel scale,
// Slaney norm) on torch.stft(center=True, reflect padding): log(clamp(mel, 1e-5)).
class RmvpeMel {
 public:
  RmvpeMel();
  static int frames(int n) { return n / 160 + 1; }
  static int padded(int frames) { return 32 * ((frames - 1) / 32 + 1); }  // mel2hidden's padding
  // mel: [128][Tp] row-major (Tp = padded(frames(n))), frames beyond frames(n) zero as in
  // mel2hidden's F.pad. Needs n > 512 (reflect padding).
  void process(const float* x, int n, std::vector<float>& mel) const;
  const std::vector<float>& basis() const { return basis_; }  // [128][513]

 private:
  std::vector<float> window_, basis_;
  FFT fft_;
};

// RMVPE.decode (to_local_average_cents + cents to Hz): salience [T][360] -> f0 (0 = unvoiced).
std::vector<float> rmvpe_decode(const float* salience, int T, float thred);

// FCPE "local_argmax" decoding (FCPEInfer.infer, threshold): latent [T][C], cent_table [C].
std::vector<float> fcpe_decode(const float* latent, int T, int C, const std::vector<float>& cent_table, float threshold,
                               float f0_min);

}  // namespace rvc
