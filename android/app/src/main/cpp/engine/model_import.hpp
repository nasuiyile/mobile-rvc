// On-device import of an original RVC voice model (.pth [+ .index]).
#pragma once

#include <string>

#include "json.hpp"

namespace rvc {

struct ImportResult {
  std::string model_dir;
  Json meta;  // contents of model.json
};

// assets_dir: directory holding synth/<key>/manifest.json templates.
// Writes into out_dir: weights.bin, the template graphs, emb_g.bin, model.json, index.bin.
ImportResult import_rvc_model(const std::string& assets_dir, const std::string& pth_path,
                              const std::string& index_path, const std::string& out_dir,
                              const std::string& display_name);

// Convert a faiss index for an already imported model and update its model.json.
Json attach_index(const std::string& model_dir, const std::string& index_path);

// Lightweight inspection (no files written): version, sr, f0, config, matching template.
Json inspect_rvc_model(const std::string& assets_dir, const std::string& pth_path);

// Writes one of the base weight files (hubert/contentvec.bin, fcpe/fcpe.bin) from the public
// checkpoint it was exported from. spec: that file's entry in assets/weights.json (written by
// tools/rvc_mobile/weight_sources.py): the checkpoint tensor and dtype of every byte range.
// Writes out_path + ".tmp" and renames it; the caller checks the result's SHA-256.
void build_weight_file(const Json& spec, const std::string& ckpt_path, const std::string& out_path);

}  // namespace rvc
