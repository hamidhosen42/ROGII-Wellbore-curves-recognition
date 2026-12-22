# ROGII 2: Wellbore Curve Tracing (early-phase code)

Code from the first three weeks of our work on the Kaggle competition
[ROGII 2 – Wellbore Curve Tracing](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing)
(25 Nov – 5 Dec 2026). In that time our public LB score went from 0.31 to 0.67.

**Final result:** private LB **0.8625**, rank **186 of 725** (public 0.8555). The final solution, experiments
E7–E23 and the Kaggle write-up are in the team repository:
**https://github.com/Foysal348/rogii2-wellbore-curve-tracing**.
This repository covers only the phase before that. Its findings shaped the later work.

---

## 1. The task in one paragraph

Each training sample is a scanned well log: a tall image, roughly 1,000 px wide and up to ~100,000 rows deep,
with several hand-drawn or printed curves. The model must return every curve as a polyline of `[x, y]` points.
The score is a curve-level panoptic-quality metric (Curve-PQ):
- the image is cut into 1,600-row windows;
- predicted and true curves are matched by the Hungarian algorithm with a 4 px tolerance;
- a pair counts as a match when F ≥ 0.5;
- the PQ is averaged over windows, then over wells.

This makes it as much a **grouping** problem as a segmentation problem. Finding the ink is easy; deciding which
pixel belongs to which curve, where curves touch or cross, is hard.

## 2. Architecture

**Early-phase pipeline (this repository).** The host's public U-Net produces a curve probability map. Everything
after the map is our code in `src/`. Row A is the best version, public LB 0.6663. Row B shows the earlier versions
that led to it. The drawing script is `docs/figures/make_early_pipeline.py`.

![Early-phase pipeline](docs/figures/early_pipeline.png)

**Final team solution (private LB 0.8625).** The public 0.8545 pipeline runs unchanged. Our mode-aware residual
editor works on top of it: a LightGBM model that deletes, adds or replaces whole curves in each 1,600-row window.
Its candidate curves include the colour-rows decoder from this repository, run on our own U-Net maps. Code and
details: [team repository](https://github.com/Foysal348/rogii2-wellbore-curve-tracing), `Experiment 23` and
`Write-up/`.

![Final solution architecture](docs/figures/final_architecture.png)

## 3. What we built, in order

| Date (2026) | Step | Code | Public LB |
|---|---|---|---|
| 25 Nov | Per-pixel LightGBM on CPU (colour, local contrast, run-length features) → mask → linking | `src/pixfeat.py`, `src/train_pix.py`, `kaggle/cpu_infer.py`, `kaggle/kernel_cpu*`, `kaggle/kernel_rogii2-v*` | 0.310–0.337 |
| 25 Nov | Host's public U-Net baseline, submitted unchanged (reference point) | `src/host.py` (copy of the host code) | 0.4161 |
| 26–30 Nov | Host U-Net maps + **our window-tour linking** (skeleton graph per 1,600-row window, straightest continuation through junctions) | `src/link.py`, `kaggle/gpu_variants.py`, `kaggle/kernel_rogii2-host-variants` | **0.6168** |
| 1 Dec | **Colour rows** decoder (colour layers on the skeleton, one point per row) + learned LightGBM keep/drop curve filter | `src/colour_rows.py`, `src/curve_feats.py`, `work/crows_filter.py`, `kaggle/crows_infer.py`, `kaggle/kernel_rogii2-crows` | **0.6317** |
| 2–4 Dec | CPU variants that reuse the saved test probability maps (mask/filter thresholds) | `kaggle/crows_variants.py`, `kaggle/kernel_rogii2-crows-variants` | 0.6474 |
| 5 Dec | Skeleton ∪ **row-wise probability ridge** (recovers points the skeleton loses) | `src/colour_rows.py` (`extra=`), `kaggle/kernel_rogii2-crows-ridge` | **0.6663** |

After 5 Dec the work moved to the team repository: our own U-Net and ConvNeXtV2 maps, window selectors,
instance embeddings, then the public 0.8545 pipeline plus our residual editor.

## 4. Main findings from this phase

All numbers below are local scores with the official metric. They come from two fixed sets of 40 wells from
train batch b12: `val40`, used for tuning, and `hold40`, used for checking.

1. **The loss is in grouping, not in segmentation** (`src/eval_maskoracle.py`):

   | Setup | val40 | hold40 |
   |---|---|---|
   | Host mask + our tour linking (what we submitted) | 0.681 | 0.589 |
   | Host mask + perfect grouping | 0.909 | 0.849 |
   | Ground-truth mask + perfect grouping | 0.942 | 0.914 |

   Mask recall is close to 1.0, so a better segmentation model alone cannot close the gap.
2. **Curves are functions of depth.** Ground-truth curves never go up by more than 2 px. Curves that touch differ in
   ink colour in about 87 % of cases (`work/colour_sep.py`). This is why the colour-layer and row-wise decoders
   work.
3. **Linking per 1,600-row window costs nothing.** The metric scores each window on its own. Tour linking beat the
   host's linking by a wide margin: hold40 0.59 vs 0.34.
4. **What did not work:**
   - row-wise multi-track tracker (`src/track.py`): fails on jagged curves;
   - junction decomposition (`src/mono.py`): too many fragments;
   - per-pixel colour layers (`src/colour_link.py`): 0.585;
   - tour + colour_rows hybrid (`work/hybrid.py`): worse than either alone;
   - pooling several colour_rows configurations: no oracle gain.
5. **Remaining misses of colour_rows** (hold40, `work/miss_why.py`): two curves of the same colour merged into one
   29 %, curve not found 18 %, curve split into fragments 15 %.
6. **The local hold40 ranking matched the LB ranking** for every variant set we submitted. The ridge, for example,
   was predicted at +0.021 and gave +0.019 on the LB.

## 5. Repository layout

```
src/                     core library (all run locally on CPU)
  host.py                host's public U-Net + linking, linking constants exposed as kwargs
  host_prob.py           cache host probability maps for local wells (data/prob_host/<id>.png)
  link.py                window-tour linking: mask -> skeleton graph -> polylines
  colour_rows.py         colour-layer + row-wise curve extraction (+ optional probability ridge / embedding)
  curve_feats.py         features of one predicted curve, for the learned keep/drop filter
  pixfeat.py, train_pix.py   per-pixel LightGBM segmentation (first CPU baseline)
  track.py, mono.py, colour_link.py   grouping methods that were tried and dropped
  eval_host.py           score a linking config on cached maps:  CFG='{...}' python src/eval_host.py ids.txt
  eval_oracle.py, eval_maskoracle.py  upper bounds (perfect mask / perfect grouping)
  shrink_submission.py   re-simplify polylines (RDP, 2 px) to make the submission smaller
  *.sh                   parameter sweeps, data download, and kernel watch / validate / submit helpers
kaggle/                  Kaggle kernels
  build*.py              inline src/ modules + model text into one script and write kernel-metadata.json
  pipeline.py            own U-Net train/val/test pipeline (crops -> U-Net -> tiled inference -> linking)
  cpu_infer.py, gpu_variants.py, crows_infer.py, crows_variants.py   inference entry points
  kernel*/               the built kernels exactly as they were pushed
work/                    analysis scripts and their text results
  sweep_*.txt, eval_*.txt, tol*.txt   sweep and evaluation logs (mean S per config)
  crows_filter.py, crows_oracle.py, hybrid.py, inst_oracle.py, miss_why.py, colour_sep.py, draw_curves.py
  tomorrow_variants.json the 5 linking variants of the 30 Nov GPU run
docs/figures/             architecture diagrams (early_pipeline.png, final_architecture.png) + drawing script
validate_submission.py   format/rule checker for a submission zip (run before every submit)
ROGII Wellbore curves recognition — deep research report.pdf   literature review written before we started
```

## 6. How to run

**Environment.** Python 3.12 with the following packages. The versions are the ones we used.

| Package | Version |
|---|---|
| numpy | 2.5 |
| pandas | 3.1 |
| scipy | 1.18 |
| scikit-image | 0.26 |
| opencv-python-headless | 5.1 |
| pillow | 13.0 |
| lightgbm | 4.7 |
| torch | 2.15 |
| segmentation_models_pytorch | 0.6 |
| kaggle | 2.2 |

```bash
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas scipy scikit-image opencv-python-headless \
    pillow lightgbm torch segmentation_models_pytorch kaggle
```

**Data.** The competition data is **not** in this repository: the rules forbid redistributing it.
1. Download it into `data/` with the Kaggle CLI (`src/dl.sh <file> ...` does it file by file).
2. Put `metric.py` from the competition's data page there as well.
3. The local well lists are `data/val40_ids.txt` and `data/hold40_ids.txt`, two disjoint sets of 40 b12 wells.

**Typical local loop** (CPU only):

```bash
# 1. cache the host model's probability maps for the local wells (~1 s per tile on CPU)
.venv/bin/python src/host_prob.py data/val40_ids.txt data/hold40_ids.txt
# 2. score a linking / decoding config with the official metric
CFG='{"method":"tour","thr":0.4,"dup":0,"min_pix":10,"join_r":10,"group_min_pix":1200}' \
    .venv/bin/python src/eval_host.py data/hold40_ids.txt
# 3. train and cross-fit the colour_rows curve filter (val40 <-> hold40)
.venv/bin/python work/crows_filter.py
# 4. validate a submission before uploading it
.venv/bin/python -I validate_submission.py submission.csv.zip data/sample_submission.csv data
```

**On Kaggle:**
1. Build a kernel with one of the `kaggle/build*.py` scripts.
2. Push it with `kaggle kernels push -p kaggle/kernel_<slug>`.
3. GPU kernels read the host U-Net weights from the host's public notebook output (`kernel_sources`).

Run times we measured:

| Kernel | Hardware | Run time |
|---|---|---|
| `rogii2-crows` | 2×T4 GPU | 2.9 h |
| `rogii2-host-variants` (bound by CPU linking) | GPU | 10.2 h |
| `rogii2-crows-ridge` | CPU only | 3.4 h |

**Credentials.** The scripts read the Kaggle token from a local `token.txt` into the `KAGGLE_API_TOKEN`
environment variable. `token.txt`, `kaggle.json`, `data/`, weights (`*.pt`) and zips are git-ignored.

## 7. Credits

- The competition host (asimandia) for the data, the metric and the public U-Net baseline. `src/host.py` is
  their code, with only the linking constants turned into arguments.
- The final solution builds on the public 0.8545 notebook by MatveyVarfolomeev, which builds on earlier work by
  Simon Makumi and Moran Zavdi (Aeterna). See the team repository for details.
- Team: Md. Hamid Hosen ([hosen42](https://www.kaggle.com/hosen42)) and Foysal
  ([foysalemonshanto](https://www.kaggle.com/foysalemonshanto)).
