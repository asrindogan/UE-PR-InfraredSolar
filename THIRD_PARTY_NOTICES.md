# Third-party notices

The code in this repository is released under the MIT License in [`LICENSE`](LICENSE). The repository also contains or is derived from the third-party material listed below. That material stays under its own license, reproduced or referenced here.

## InfraredSolarModules dataset

- Source: <https://github.com/RaptorMaps/InfraredSolarModules> (Raptor Maps, Inc.)
- Paper: Millendorf, M., Obropta, E., and Vadhavkar, N. "Infrared Solar Module Dataset for Anomaly Detection." ICLR 2020 Workshop on AI for Earth Sciences. <https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf>
- License: MIT (full text below)

The dataset itself is not committed (`InfraredSolarModules/` is in `.gitignore`). The following files contain dataset images or crops of them:

- `app/frontend/samples/*.jpg`: 24 sample images (two per class) shown in the web application. The license is also stored next to them in [`app/frontend/samples/LICENSE`](app/frontend/samples/LICENSE).
- `results/figures/` and `results/verification/figures/`: `dataset_samples.png`, `augmentation_examples.png`, `gradcam.png` and `misclassified_*.png`
- `notebooks/InfraredSolar.ipynb` and `results/verification/executed.ipynb`: the saved cell outputs include the figures above

The trained models in `models/` and `results/` were trained on this dataset.

```
MIT License

Copyright (c) 2020 Raptor Maps, Inc.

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

## IBM Plex fonts

- Files: `app/frontend/fonts/IBMPlexSans.woff2`, `app/frontend/fonts/IBMPlexMono-400.woff2`, `app/frontend/fonts/IBMPlexMono-500.woff2`
- Source: <https://github.com/IBM/plex>
- Copyright © 2017 IBM Corp. with Reserved Font Name "Plex"
- License: SIL Open Font License 1.1. The full text is in [`app/frontend/fonts/LICENSE-OFL.txt`](app/frontend/fonts/LICENSE-OFL.txt).

## torchvision ResNet-18 ImageNet weights

- Files: `models/best_standard_resnet18/model.pt` and `models/best_weighted_resnet18/model.pt` (plus any `resnet18_*` checkpoints produced by training). These models were fine-tuned from `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`).
- Source: <https://github.com/pytorch/vision>
- License: BSD 3-Clause (full text below)

These weights were pretrained on ImageNet. ImageNet's own terms of access limit use of the images to non-commercial research and education. Check whether those terms matter for your use before using the ResNet-18 checkpoints commercially.

```
BSD 3-Clause License

Copyright (c) Soumith Chintala 2016,
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
