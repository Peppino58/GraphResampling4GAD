# Third-party code

The MIT licence in `LICENSE` covers only the code written by the authors of
this repository. The files below contain, or are derived from, third-party code
and keep their upstream terms. The header of each file names the upstream
files it derives from, the pinned commit, and every deviation.

## Upstreams with a licence

| Files | Upstream (pinned commit) | Licence |
|---|---|---|
| `models/consisgad.py` | [Xtra-Computing/ConsisGAD](https://github.com/Xtra-Computing/ConsisGAD) @ `36811c5` | MIT (text below) |
| `models/godm/` (`godm.py`, `sage.py`, `__init__.py`) | [kayzliu/godm](https://github.com/kayzliu/godm) @ `bf1e61d` | Apache-2.0 (`LICENSES/Apache-2.0.txt`); modified, changes listed in `__init__.py` |
| `models/godm/diffusion.py` | [amazon-science/tabsyn](https://github.com/amazon-science/tabsyn), via GODM | Apache-2.0 (`LICENSES/Apache-2.0.txt`); NOTICE: "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved." |
| `models/tfm4gad.py` | [Cloudy1225/TFM4GAD](https://github.com/Cloudy1225/TFM4GAD) @ `4bb8a51` | Apache-2.0, as stated in the upstream README ("Code: Apache-2.0"); the repository ships no LICENSE file |

**TabPFN.** TFM4GAD and the TabPFN-v2 detector on Φ use the `tabpfn` package
(6.0.6, Apache-2.0, not redistributed here) with the TabPFN-v2 classifier
checkpoint `tabpfn-v2-classifier.ckpt`
(sha256 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`),
downloaded by the package from
[Prior-Labs/TabPFN-v2-clf](https://huggingface.co/Prior-Labs/TabPFN-v2-clf).
The weights are not redistributed. They are licensed under the Prior Labs
License 1.1 (Apache-2.0 with an attribution clause). Built with PriorLabs-TabPFN.

## Upstreams without a licence

The following upstream repositories ship no licence file and state no licence.
The code derived from them is **not covered by the MIT licence of this
repository**: all rights in it remain with its authors. It is included only so
that the experiments of the paper can be reproduced, and it will be removed at
the authors' request.

| Files | Upstream (pinned commit) |
|---|---|
| `models/gnn.py` (BWGNN, GCN, GIN, GraphSAGE, MLP), `models/detector.py` (base detectors and training loop), `models/gadbench_baselines.py` (GHRN, PC-GNN), `models/tuned_trees.py` (search space) | [squareRoot3/GADBench](https://github.com/squareRoot3/GADBench) @ `f9aa021` |
| `models/spacegnn.py` | [xydong127/SpaceGNN](https://github.com/xydong127/SpaceGNN) @ `921c03f` |
| `models/lightgad.py` | [lxdgogogo/LIGHTGAD](https://github.com/lxdgogogo/LIGHTGAD) @ `c727e11` |

The APF port is not included (its upstream has no licence); its per-trial
results are.

## ConsisGAD licence

```
MIT License

Copyright (c) 2023-2024 Xtra Computing Group, NUS, Singapore.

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
