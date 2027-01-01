# Third-Party Notices

SyLC 3D Player's real-time 2D->3D AI conversion feature bundles or
redistributes the following third-party components. The Depth Anything V3
model weights below are no longer bundled in the player binary; they are
redistributed from the project's own HuggingFace repository
(https://huggingface.co/Symphoenix/sylc_TRT) and downloaded on demand. The
attribution obligation is unchanged by that: SyLC is still the redistributor.
This notice is provided to satisfy those attribution requirements; it does not
modify SyLC's own license.

## FFmpeg

The portable ZIP contains the unmodified Windows x64 shared build of FFmpeg
8.0.1 by Gyan Doshi. SyLC uses `ffmpeg.exe`, `ffprobe.exe`, libavcodec,
libavdevice, libavfilter, libavformat, libavutil, libswresample and libswscale.
Copyright (c) the FFmpeg developers. The [GPL v3 licence](runtime/FFmpeg-LICENSE.txt)
ships with the player. Run `runtime\ffmpeg.exe -buildconf` to see the build options.

- [FFmpeg source at revision 894da5ca7d](https://github.com/FFmpeg/FFmpeg/tree/894da5ca7d)
- [Gyan's 8.0.1 release](https://github.com/GyanD/codexffmpeg/releases/tag/8.0.1)
  · `ffmpeg-8.0.1-full_build-shared.zip`
- SHA-256 of that upstream archive
  `e4a40b46e3a3f3e5f2ed28352bd1fd6c733ae3808a8743682ef7f0d4e20c7d51`

## Shutter glasses and Leap Motion

The preparation helper, loader and RAM emitter are adapted from SyPlay3D
(5ymph0en1x, revision 7bd15a2b876c63aaede67ea9776d04d7c8283507, GPLv3).
Sources are under `mvc_realtime_demuxer/shutter/leap/`. The register definitions
from [fx3lafw](https://github.com/zeldin/fx3lafw) are copyright (c) 2018 Marcus Comstedt.
The MIT license is included in `firmware/tiers/fx3lafw/LICENSE.md` there and
in `runtime/leap/LICENSE.md` in the portable player.

## MediaPipe face geometry

The portable player includes the short-range BlazeFace detector and the
468-point Face Mesh network converted to ONNX by Yakhyokhuja Valikhujaev.
Both are distributed unchanged. The renderer uses topology derived from
Google's canonical MediaPipe face model. The files are covered by the
[Apache License 2.0](models/face/LICENSE.txt). See the [credits, source
links, checksums and modifications](models/face/NOTICE.txt).

## Depth Anything V3 Small (model weights)

- **What**: `models/da3_small_756.onnx`, the second candidate of the "Quality"
  depth preset's own model chain for real-time 2D->3D conversion (used when
  that preset's `da3_base_756.onnx` below is absent); and
  `models/da3_small_518.onnx`, the same weights re-exported at a 518x518
  inference grid, which is the "Performance" preset's model and the "Balanced"
  preset's second candidate; and the adaptive exports at 756x406, 756x378,
  756x350, 756x322, 518x280, 518x266, 518x238 and 518x210, selected for
  stable encoded mattes or an already-cropped wide source. Distributed in the
  `small` pack.
- **Source**: local re-exports at the fixed square and adaptive grids above,
  of the original Depth Anything V3 "Small" checkpoint at
  https://huggingface.co/depth-anything/DA3-SMALL
  (`tools_dev/da3_to_onnx.py --variant small --size 756`, the same command
  with `--size 518`, or paired `--width` / `--height`). Earlier development builds instead shipped
  `models/da3_small.onnx`, the community ONNX export at
  https://huggingface.co/onnx-community/depth-anything-v3-small (pinned
  revision `0b6a7f3bf5595f9950b91389e0da3a0de130324c`, see
  `tools_dev/fetch_da3_model.py`), which derives from the same DA3-SMALL
  checkpoint and carries the same license; it is no longer bundled.
- **License**: Apache License 2.0, verified against the model repository's
  card metadata (`license: apache-2.0`, model `depth-anything/DA3-SMALL`).
  Only the Small and Base checkpoints are used; the Large and Giant Depth
  Anything V3 variants are licensed CC-BY-NC-4.0 and are never fetched,
  bundled, or redistributed by SyLC.
- **Copyright**: (c) the Depth Anything V3 authors, per the model card at
  the source repository above.
- **License text**: https://www.apache.org/licenses/LICENSE-2.0

## Depth Anything V3 Base (model weights)

- **What**: `models/da3_base_756.onnx`, the depth-estimation model of the
  "Quality" depth preset (the default preset for real-time 2D->3D conversion)
  and the first candidate of its chain; `da3_small_756.onnx` above is the next
  candidate of that same chain when this file is absent. Also
  `models/da3_base_518.onnx`, the same weights re-exported at a 518x518
  inference grid, which is the "Balanced" preset's first candidate; and
  the adaptive Base exports at 756x406, 756x378, 756x350, 756x322, 518x280,
  518x266, 518x238 and 518x210. Distributed in the `base` pack.
- **Source**: local re-exports at the fixed square and adaptive grids above,
  of the original Depth Anything V3 "Base" checkpoint at
  https://huggingface.co/depth-anything/DA3-BASE
  (`tools_dev/da3_to_onnx.py --variant base --size 756`, the same command
  with `--size 518`, and paired `--width` / `--height` arguments for each
  adaptive graph).
- **License**: Apache License 2.0, verified verbatim against the model
  repository's `README.md` frontmatter (`license: apache-2.0`). Only the
  Small and Base checkpoints are used; the Large and Giant Depth Anything V3
  variants are licensed CC-BY-NC-4.0 (verified `license: cc-by-nc-4.0` on the
  DA3-GIANT model card) and are never fetched, bundled, or redistributed by
  SyLC.
- **Copyright**: (c) the Depth Anything V3 authors, per the model card at
  the source repository above.
- **License text**: https://www.apache.org/licenses/LICENSE-2.0

## ONNX Runtime

- **What**: `onnxruntime.dll`, the inference engine that runs the depth
  model (`mvc_realtime_demuxer/src/depth_engine.cpp` dynamically loads it; no
  static linking).
- **Version**: 1.24.4 (`Microsoft.ML.OnnxRuntime.DirectML` NuGet package).
- **Source**: https://github.com/Microsoft/onnxruntime
- **License**: MIT License.
- **Copyright**: (c) Microsoft Corporation.

## DirectML

- **What**: `DirectML.dll`, the DirectX 12 machine-learning execution
  provider ONNX Runtime uses for GPU-accelerated inference on Windows.
- **Version**: 1.15.4 (`Microsoft.AI.DirectML` NuGet package).
- **Source**: https://aka.ms/DirectML
- **License**: Microsoft Software License Terms (redistributable package;
  not open source). Distributed as-is per those terms alongside
  `onnxruntime.dll`.
- **Copyright**: (c) Microsoft Corporation.

## Human matte runtime (fetched on demand, not distributed by SyLC)

Nothing in this section is bundled with, or redistributed by, SyLC 3D Player.
When the user asks for the optional human matte (2D->3D menu, "Human matte"),
the player downloads each component below directly from its publisher onto the
user's machine, after showing the MatAnyone 2 licence and obtaining the user's
agreement. The exact files, with their SHA-256 digests, are listed in
`models/MATTE_MANIFEST.json`.

- **MatAnyone 2** -- source code (commit `0079197acd6d16a741f71558809c06c586c579e0`)
  and the `matanyone2.pth` checkpoint, from
  https://github.com/pq-yang/MatAnyone2. **S-Lab License 1.0: non-commercial
  use only; redistribution is subject to its terms.** Copyright (c) the
  MatAnyone 2 authors (S-Lab, Nanyang Technological University). The licence
  text is installed beside the runtime as `LICENSE-MATANYONE2.txt`.
- **CPython 3.14.2**, Windows embeddable package, from https://www.python.org.
  Python Software Foundation License Version 2.
- **PyTorch 2.10.0 and torchvision 0.25.0** (CUDA 12.8 builds), from
  https://download.pytorch.org. BSD 3-Clause License; the wheels carry NVIDIA
  CUDA runtime libraries under NVIDIA's own licence terms.
- **torchvision pretrained weights** -- `lraspp_mobilenet_v3_large`,
  `mobilenet_v3_large`, `resnet18`, `resnet50` -- from
  https://download.pytorch.org/models. BSD 3-Clause License (torchvision).
- **Python packages from PyPI**, each under its own licence, whose text is
  installed with the package: NumPy (BSD-3-Clause, with bundled components
  under 0BSD, MIT, Zlib and CC0-1.0), OpenCV
  (`opencv-python-headless`, Apache-2.0), Pillow (MIT-CMU), omegaconf
  (BSD-3-Clause), hydra-core (MIT), antlr4-python3-runtime (BSD-3-Clause),
  PyYAML (MIT), huggingface_hub (Apache-2.0), imageio (BSD-2-Clause), tqdm
  (MPL-2.0 AND MIT), requests (Apache-2.0), urllib3 (MIT), certifi (MPL-2.0),
  charset-normalizer (MIT), idna (BSD-3-Clause), filelock (MIT),
  fsspec (BSD-3-Clause), Jinja2 (BSD-3-Clause), MarkupSafe (BSD-3-Clause),
  mpmath (BSD-3-Clause), networkx (BSD-3-Clause), sympy (BSD-3-Clause),
  packaging (Apache-2.0 OR BSD-2-Clause), setuptools (MIT),
  typing_extensions (PSF-2.0), colorama (BSD-3-Clause).
