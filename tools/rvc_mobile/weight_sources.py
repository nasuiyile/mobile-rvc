"""Describe how the app can rebuild the large weight files from public checkpoints.

The lite APKs ship the graphs and templates but not ``hubert/contentvec.bin`` (189 MB) and
``fcpe/fcpe.bin`` (43 MB). They download the original checkpoints the exports were made from
(public copies on ModelScope and on Chinese PyPI mirrors, reachable without a VPN) and write
the weight files from them. This writes ``<assets>/weights.json``: for every weight file its
size and SHA-256 (the app checks what it built against them), where to get the checkpoint,
and which checkpoint tensor goes to which byte range. Every range is verified here against
the exported file, so the rebuilt files are byte-identical to the ones in the full APKs.

    python -m rvc_mobile.weight_sources --assets ../build/apk_assets/rvc --hubert ../build/hubert_base
"""

import argparse
import hashlib
import json
import os
import pathlib

import numpy as np
import onnx
import torch
from onnx import TensorProto

MS = "https://www.modelscope.cn/models"
WHEEL = "packages/15/98/66da447498a2835b01cb3ae851e1333035a9fbf228e5c6f3e3c4351c06b6/torchfcpe-0.0.4-py3-none-any.whl"

# RVC's Transformers-format hubert_base (huggingface.co/lj1995/VoiceConversionWebUI/hubert_base)
HUBERT_MIRRORS = [
    ["魔搭社区", f"{MS}/rookie6667/RVC-BaseModels/resolve/master/hubert_base/pytorch_model.bin"],
    ["魔搭社区（镜像 2）", f"{MS}/licyks/rvc-model/resolve/master/hubert/hubert_base/pytorch_model.bin"],
    ["魔搭社区（镜像 3）", f"{MS}/YinLai/yinlai-rvc/resolve/master/hubert_base/pytorch_model.bin"],
    ["HuggingFace", "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base/pytorch_model.bin"],
]
# torchfcpe's bundled fcpe_c_v001.pt, alone on ModelScope or inside the torchfcpe wheel
FCPE_MIRRORS = [["魔搭社区", f"{MS}/licyks/rvc-model/resolve/master/fcpe/fcpe_c_v001.pt"]]
FCPE_WHEEL = {
    "kind": "zip", "name": "torchfcpe-0.0.4-py3-none-any.whl", "size": 40222012,
    "sha256": "f042c463d850d76c6f4899a0b84f0b694bb560adf05f4de951097a756d17472d",
    "entry": "torchfcpe/assets/fcpe_c_v001.pt",
    "mirrors": [["清华 PyPI 镜像", f"https://pypi.tuna.tsinghua.edu.cn/{WHEEL}"],
                ["阿里云 PyPI 镜像", f"https://mirrors.aliyun.com/pypi/{WHEEL}"],
                ["PyPI", f"https://files.pythonhosted.org/{WHEEL}"]],
}

DTYPES = {TensorProto.FLOAT16: ("f16", np.float16), TensorProto.FLOAT: ("f32", np.float32)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def external_ranges(graph_paths, data_file):
    """{initializer name: (offset, length, dims, dtype)} of the graphs' tensors stored in data_file."""
    out = {}
    for p in graph_paths:
        m = onnx.load(p, load_external_data=False)
        for t in m.graph.initializer:
            if t.data_location != TensorProto.EXTERNAL:
                continue
            kv = {e.key: e.value for e in t.external_data}
            if kv.get("location") != data_file:
                continue
            out[t.name] = (int(kv["offset"]), int(kv["length"]), list(t.dims), t.data_type)
    return out


def describe(assets, rel, graphs, ckpt_path, state, prefix, rename, sources, label):
    path = os.path.join(assets, rel)
    blob = open(path, "rb").read()
    ranges = external_ranges([os.path.join(assets, g) for g in graphs], os.path.basename(rel))
    tensors = []
    for name, (off, length, dims, dt) in sorted(ranges.items(), key=lambda kv: kv[1][0]):
        if not name.startswith(prefix):
            raise SystemExit(f"{rel}: unexpected initializer {name}")
        key = name[len(prefix):]
        if key not in state:
            key = rename(key)
        if key not in state:
            raise SystemExit(f"{rel}: {name} -> {key} not in {ckpt_path}")
        tag, npd = DTYPES[dt]
        arr = state[key].detach().cpu().float().numpy().astype(npd)
        if list(arr.shape) != dims or arr.tobytes() != blob[off:off + length]:
            raise SystemExit(f"{rel}: bytes of {name} differ from checkpoint tensor {key}")
        tensors.append({"key": key, "offset": off, "nbytes": length, "dtype": tag, "shape": dims})
    covered = sum(t["nbytes"] for t in tensors)
    return {
        "path": rel, "label": label, "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
        "checkpoint": {"name": os.path.basename(ckpt_path), "size": os.path.getsize(ckpt_path), "sha256": sha256(ckpt_path)},
        "sources": sources, "tensors": tensors, "_covered": covered,
    }


def weight_norm_rename(k):
    # transformers keeps the positional conv's weight norm as a parametrization; older
    # checkpoint files have the classic weight_g / weight_v
    return k.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, help="the exported rvc/ directory")
    ap.add_argument("--hubert", required=True, help="RVC assets/hubert_base directory (Transformers format)")
    args = ap.parse_args()

    files = []
    hub = os.path.join(args.hubert, "pytorch_model.bin")
    sd = torch.load(hub, map_location="cpu", weights_only=True)
    files.append(describe(args.assets, "hubert/contentvec.bin", ["hubert/hubert_v1.onnx", "hubert/hubert_v2.onnx"], hub, sd,
                          "hf.", weight_norm_rename, [{"kind": "file", "mirrors": HUBERT_MIRRORS}], "HuBERT"))
    sd = None

    import torchfcpe
    fc = str(pathlib.Path(torchfcpe.__file__).parent / "assets" / "fcpe_c_v001.pt")
    ck = torch.load(fc, map_location="cpu", weights_only=True)
    d = describe(args.assets, "fcpe/fcpe.bin", ["fcpe/fcpe.onnx"], fc, ck["model"], "model.", weight_norm_rename,
                 [{"kind": "file", "mirrors": FCPE_MIRRORS}, FCPE_WHEEL], "FCPE")
    d["dict_path"] = ["model"]
    files.append(d)

    for f in files:
        print(f"[weights] {f['path']}: {len(f['tensors'])} tensors, {f.pop('_covered') / 1e6:.1f} of {f['size'] / 1e6:.1f} MB from "
              f"{f['checkpoint']['name']}")
    with open(os.path.join(args.assets, "weights.json"), "w", encoding="utf-8") as fp:
        json.dump({"format": 1, "files": files}, fp, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
