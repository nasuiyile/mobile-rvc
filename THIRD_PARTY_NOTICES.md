# Third-party notices

mobile-rvc is licensed under the MIT License (see `LICENSE`). Parts of it are
ported from, or bundle, the third-party works listed below. Their copyright
notices and license texts are reproduced here as their licenses require.

## Ported source code

| Project | Used for | License |
|---|---|---|
| [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | Inference pipeline, realtime processing, synthesizer structure (`android/app/src/main/cpp/engine`, `tools/rvc_mobile`) | MIT |
| TorchGate by Asaf Zorea, as vendored in RVC `tools/torchgate` | Spectral noise gate (`noise_gate.cpp`) | MIT (via RVC) |
| [CNChTu/FCPE](https://github.com/CNChTu/FCPE) (torchfcpe) | Pitch estimator export and STFT front end | MIT |
| RMVPE network and decoding, as in RVC `infer/lib/rmvpe.py` | RMVPE export and front end (`tools/rvc_mobile/rmvpe_model.py`, `f0.cpp`) | MIT (via RVC) |
| [WORLD](https://github.com/mmorise/World) by M. Morise | Harvest and StoneMask pitch extraction (`android/app/src/main/cpp/third_party/world`, unmodified) | Modified BSD |

The PM pitch method (`f0.cpp`, `pitch_ac`) is an independent implementation of the
autocorrelation method published by P. Boersma (1993), checked against the output of Praat /
parselmouth; it contains no Praat code.

## Bundled models

| Model | Source | License |
|---|---|---|
| hubert_base (ContentVec/HuBERT features) | RVC release assets, `huggingface.co/lj1995/VoiceConversionWebUI` | MIT (RVC) |
| FCPE weights | torchfcpe package | MIT |
| RMVPE weights (`rmvpe.pt`) | Not bundled: downloaded by the app on request from mirrors of RVC's release assets, `huggingface.co/lj1995/VoiceConversionWebUI` | MIT (RVC) |

## Bundled libraries

| Library | License |
|---|---|
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (`onnxruntime-android`, `onnxruntime-android-qnn`) | MIT |
| Qualcomm QNN runtime (pulled in by `onnxruntime-android-qnn`, `qnn` variant only) | Qualcomm license terms shipped with that package |
| [Shizuku API](https://github.com/RikkaApps/Shizuku-API) | Apache-2.0 |
| [HiddenApiBypass](https://github.com/LSPosed/AndroidHiddenApiBypass) | Apache-2.0 |
| AndroidX / Jetpack Compose | Apache-2.0 |

The Apache License 2.0 text is available at <https://www.apache.org/licenses/LICENSE-2.0>.

---

## RVC-Project/Retrieval-based-Voice-Conversion-WebUI

```
MIT License

Copyright (c) 2023 liujing04
Copyright (c) 2023 源文雨
Copyright (c) 2023 Ftps

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## CNChTu/FCPE (torchfcpe)

```
MIT License

Copyright (c) 2023 CN_ChiTu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## WORLD (M. Morise)

```
/* ----------------------------------------------------------------- */
/*           WORLD: High-quality speech analysis,                    */
/*           manipulation and synthesis system                       */
/*           developed by M. Morise                                  */
/*           http://www.kisc.meiji.ac.jp/~mmorise/world/english/     */
/* ----------------------------------------------------------------- */
/*                                                                   */
/*  Copyright (c) 2010  M. Morise                                    */
/*                                                                   */
/* All rights reserved.                                              */
/*                                                                   */
/* Redistribution and use in source and binary forms, with or        */
/* without modification, are permitted provided that the following   */
/* conditions are met:                                               */
/*                                                                   */
/* - Redistributions of source code must retain the above copyright  */
/*   notice, this list of conditions and the following disclaimer.   */
/* - Redistributions in binary form must reproduce the above         */
/*   copyright notice, this list of conditions and the following     */
/*   disclaimer in the documentation and/or other materials provided */
/*   with the distribution.                                          */
/* - Neither the name of the M. Morise nor the names of its          */
/*   contributors may be used to endorse or promote products derived */
/*   from this software without specific prior written permission.   */
/*                                                                   */
/* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND            */
/* CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,       */
/* INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF          */
/* MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE          */
/* DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS */
/* BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,          */
/* EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED   */
/* TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,     */
/* DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON */
/* ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,   */
/* OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY    */
/* OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE           */
/* POSSIBILITY OF SUCH DAMAGE.                                       */
/* ----------------------------------------------------------------- */
```
