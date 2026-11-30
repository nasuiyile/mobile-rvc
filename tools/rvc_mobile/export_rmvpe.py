"""Export the RMVPE graph template for the app (``<out>/rmvpe/{rmvpe.onnx, manifest.json}``).

RMVPE's weights (RVC's assets/rmvpe/rmvpe.pt, 181 MB) are not bundled: the app downloads the
original rmvpe.pt on request and writes ``rmvpe.bin`` from it at the offsets in manifest.json
(the raw fp16 tensors of the checkpoint; the graph casts them to fp32), next to this graph. The graph::

    mel[1,128,T] (log mel, T a multiple of 32; computed natively) -> E2E -> salience[1,T,360]

The template does not depend on the weights, so without --pt random ones are used. With
--pt the weight file is written too (``--bin``), for desktop checks.
"""

import argparse
import hashlib
import os

import torch

from .onnx_tools import DataLayout, check_all_params_used, externalize, save_graph, torch_export, write_json
from .rmvpe_model import load_e2e

# The rmvpe.pt the app accepts (RVC's, as on huggingface.co/lj1995/VoiceConversionWebUI).
RMVPE_SHA256 = "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"
RMVPE_SIZE = 181184272


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pt", help="rmvpe.pt (optional; random weights otherwise)")
    ap.add_argument("--bin", action="store_true", help="also write rmvpe.bin (needs --pt)")
    args = ap.parse_args()
    if args.pt:
        h = hashlib.sha256(open(args.pt, "rb").read()).hexdigest()
        if h != RMVPE_SHA256:
            print(f"[rmvpe] warning: {args.pt} is not RVC's rmvpe.pt (sha256 {h})")
    torch.manual_seed(0)
    model = load_e2e(args.pt)
    if not args.pt:
        # distinct values everywhere: the exporter merges initializers that are equal (fresh
        # BatchNorm statistics are all ones and zeros), and then names would go missing
        with torch.no_grad():
            for v in model.state_dict().values():
                if v.dtype == torch.float32:
                    v.copy_(torch.rand_like(v) + 0.5)
    params = {k: v.detach().numpy() for k, v in model.state_dict().items() if v.dtype == torch.float32}
    out_dir = os.path.join(args.out, "rmvpe")
    os.makedirs(out_dir, exist_ok=True)
    layout = DataLayout("rmvpe.bin")
    mel = torch.randn(1, 128, 64)
    # PRESERVE: the eval peephole would fold BatchNorm into the convolutions, and then the
    # initializers would no longer be the checkpoint's tensors
    m = torch_export(model, (mel,), ["mel"], ["salience"], {"mel": {2: "T"}, "salience": {1: "T"}},
                     training=torch.onnx.TrainingMode.PRESERVE)
    used = externalize(m, params, layout, store_dtype="f16")
    check_all_params_used(used, params)
    save_graph(m, os.path.join(out_dir, "rmvpe.onnx"))
    if args.bin:
        if not args.pt:
            raise SystemExit("--bin needs --pt")
        layout.write(os.path.join(out_dir, "rmvpe.bin"))
    write_json({
        "format": 1, "graph": "rmvpe.onnx", "data_file": "rmvpe.bin", "data_size": layout.size,
        "source": {"file": "rmvpe.pt", "sha256": RMVPE_SHA256, "size": RMVPE_SIZE},
        "tensors": layout.manifest(),
    }, os.path.join(out_dir, "manifest.json"))
    print(f"[rmvpe] {len(used)} tensors, {layout.size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
