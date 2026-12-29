# Test-time Anatomical Canonicalization (TAC)

Reference implementation and analysis code for *Cross-domain ultrasound structure detection
through anatomy-guided nuisance inference and uncertainty-aware evidence fusion*.

TAC rescales each incoming ultrasound frame with a frozen detector. In addition to the model,
the source site supplies class size and layout statistics and a reference resolution selected
on source validation data. Inference uses no source images or labeled target frames.

* Anatomical nuisance inference (ANI) estimates a common scale and its spread from the initial boxes.
* Uncertainty-guided view acquisition (UVA) evaluates the inferred scale and two neighboring
  scales with and without a flip. The full method always uses seven passes including the first
  pass. A separate gating experiment varies the number of passes.
* Structure-aware decision fusion (SDF) maps boxes back to the original frame, combines them by
  weighted boxes fusion (WBF) and discounts unassigned boxes using a layout prior.
  The prior allows multiple instances when the source annotations contain them.

## Results

The [current tables and plots](paper_figures/current/) can be regenerated from the included
aggregate results on a CPU. No ultrasound images, checkpoints or Detectron2 installation are
needed to reproduce these summaries. AP is the mean over six transfer directions per seed,
reported as mean ± population standard deviation across three seeds.

| Setting | Source AP | Strongest baseline AP | TAC AP | TAC AP50 |
| --- | ---: | ---: | ---: | ---: |
| Heart-4CC, Faster R-CNN | 46.99 | WBF + re-scoring 53.63 | **55.21 ± 0.15** | 89.98 |
| Heart-4CC, RetinaNet | 42.24 | WBF + re-scoring 49.10 | **52.34 ± 0.03** | 87.78 |
| Abdomen, Faster R-CNN | 64.25 | CoTTA-det 69.51 | **70.02 ± 0.34** | 90.75 |
| Spine, Faster R-CNN | 54.68 | CoTTA-det 57.42 | **58.38 ± 0.25** | 92.27 |

| Configuration | Runner key | Passes per frame | Use |
| --- | --- | ---: | --- |
| TAC | `u7_k17` | 7 | Main comparisons, adaptive spacing |
| TAC-Lite | `tac` | 3 | First pass and the central pair |
| TAC-Refine | `tac_rounds2` or `tacr2` | 3 or 5 | Conditional refinement, composition and examples |
| Fixed spacing | `tac_v7` | 7 | Control with multipliers 0.85 and 1.15 |

The cardiac Faster R-CNN composition experiment uses TAC-Refine scales. CoTTA-det on these
inputs reaches 56.19 AP with 18 teacher passes and backpropagation per frame, in addition to
scale estimation. On 235 c1 → c2 test frames with seed 42 and batch size one, TAC and the
seven-pass fixed-spacing control both averaged 0.52 s/frame on the same RTX A6000.
Peak allocated GPU memory was 6.8 GiB for TAC and 6.2 GiB for the control.

## Interactive walkthrough

<https://lpc-97.github.io/tac-fetal-ultrasound/> opens with the scale correction on one real
frame using TAC-Refine. The demo uses a score threshold of 0.3 and class-matched IoU of at least 0.5.
The paper displays boxes at 0.5. In the first cardiac example this yields five matches in the paper
and seven in the demo.

1. **Look once.** The frozen detector returns nine boxes, and not one of them lands on a structure.
2. **Compare.** Each box claims a structure, and the source prior says how large that structure
   usually is. The dashed outline is that size; the box overshoots it.
3. **Agree on a number.** Each box alone implies a factor. On this frame they run from x0.33 to
   x0.51, and the weighted consensus is x0.44.
4. **Resample.** The frame is resampled and the boxes shrink onto the dashed outlines. A second
   pass on the corrected frame settles the factor at x0.33.
5. **Look again.** Eight of the eight annotated structures are recovered, against none before.

Every box is one the frozen detector actually produced and every factor is one the deployed code
computed, including the per-box factor and the first-round consensus.

Below that, four stepped animations open up the mechanisms for anyone who wants them: how the level
assignment of the feature pyramid moves under a scale shift (measured histograms), the three
closed-form alternations of the estimator (the deployed intermediate values), the curvature that
places the extra views, and the fusion rule followed by resolution under the layout prior. A fifth
panel repeats the five beats on four real frames:

| frame | shift | structures recovered |
| --- | --- | --- |
| Heart, four-chamber, center 1 model on a center 3 image | x2.85 | 0 of 9 -> 7 of 9 |
| Heart, four-chamber, center 3 model on a center 2 image | x0.33 | 0 of 8 -> 8 of 8 |
| Abdomen, transverse, Samsung model on a Philips image | x1.57 | 4 of 5 -> 4 of 5, one unmatched box dropped |
| Spine, sagittal, GE model on a Samsung image | x2.05 | 4 of 4 -> 4 of 4, one unmatched box dropped |

The page is a single self-contained file under `docs/`, with no external scripts. The four frames in
`docs/assets/` are de-identified examples that also appear in the qualitative figure of the paper;
they and the rendered paper figures under `paper_figures/out/` are the only images in this repository,
and the datasets themselves are not redistributed.

## What this repository contains

The model runners require additional files. TAC is implemented as an addition to the
[Adaptive Teacher](https://github.com/facebookresearch/adaptive_teacher) detection codebase, and the
files below are meant to be dropped into a clone of it. See `NOTICE` for attribution and licensing.

Known gaps, stated so that nobody looks for them: `tta_canon.py` imports `AnatPrior` from
`adapteacher/engine/tta_distill.py` (the prior loader) and `GeneralizedRCNNWithTTA` from
`adapteacher/modeling/tta_aug.py` (the 18-view fusion of T^3A); neither file is included, the second because
it is not ours to publish. The `Trainer == 'canon'` dispatch in `train_net.py`, the dataset registrations,
the `RetinaNetTTA` meta-architecture of the one-stage configuration, the Faster R-CNN source configuration
and the trainers of the reimplemented baselines (`iouf`, `amrod`, `distill`, ...) named in
`runners/run_baselines.sh` are also not included. The runners expect the conda environment at
`${TAC_SCRATCH}/miniconda3/envs/ttaod`.

```
adapteacher/engine/tta_canon.py       the TAC test-time loop: ANI, UVA, view construction, fusion
adapteacher/engine/canon_input.py     resampling of the input to the canonical scale
adapteacher/modeling/anat_fusion.py   structure resolution under the pairwise layout prior (ICM)
adapteacher/modeling/fusion_fast.py   the Gaussian heat-map fusion of T^3A (Pu et al., AAAI 2026),
                                      re-implemented for the fusion-rule comparison
tools/anat_prior.py                   estimation of the source size and layout priors from annotations
configs/canon_config_keys.py.in       the SEMISUPNET.CANON keys to add to adapteacher/config.py
configs/od_r50fpn_retinanet_FZ.yaml   the one-stage detector configuration
runners/                              evaluation and experiment launchers
analysis/                             evaluation scripts and the two
                                      provenance audits (run configuration, data leakage)
paper_figures/current/                current result generators and aggregate data
paper_figures/tables/                 earlier table exports
paper_figures/out/                    earlier figure exports
```

## Installation

Build the Adaptive Teacher environment as its own README describes (Python 3.7, PyTorch 1.9.1+cu111,
Detectron2 0.5), then copy the files of this repository over the clone, keeping the paths, and append
`configs/canon_config_keys.py.in` to the `add_*_config` function of `adapteacher/config.py`.

```bash
pip install ensemble-boxes        # weighted boxes fusion
```

Two environment variables locate the project at run time. `TAC_ROOT` is the project root, the
directory holding `datasets/`, `output/` and `results/`; it defaults to the current directory.
`TAC_SCRATCH` is a writable scratch prefix for the caches the runners export, and defaults to
`/tmp`.

## Reproducing the experiments

1. **Source detectors.** The frozen-BatchNorm Faster R-CNN models use batch 8, 10k iterations and
   learning rate 0.01. The RetinaNet models use `configs/od_r50fpn_retinanet_FZ.yaml` with the schedule
   of the paper passed on the command line: `SOLVER.IMS_PER_BATCH 4 SOLVER.BASE_LR 0.005
   SOLVER.MAX_ITER 20000 SOLVER.STEPS "(14000, 18000)"`. `runners/eval_fz_seeds.sh` and
   `runners/eval_rt_seeds.sh` evaluate the trained models for seeds 42, 43 and 44.
2. **Estimate the source priors.** `tools/anat_prior.py` writes one JSON per source domain, holding the
   per-structure log-size Gaussians and the pairwise layout Gaussians. The reference scale is
   calibrated afterwards: the seed-42 source model is evaluated on its own validation split at short
   edges of 300 to 1200 px (500 to 1200 px for RetinaNet, abdomen and spine), and the best scale is
   stored in the same JSON as `indomain_best_scale`. Without that key the runner uses 800 px.
3. **Run TAC and the ablations.** Use the keys in the configuration table above. To include
   the factor dump used for composition, run

   ```bash
   VARIANTS="u7_k17 tac tacr2 tac_v7" SPLIT=test SEED=42 GPU=0 bash runners/run_canon.sh
   ```

   `runners/launch_utest.sh` queues the uncertainty-aware variants over seeds and directions.
4. **Baselines.** `runners/run_baselines.sh` runs the test-time adaptation baselines with the
   configuration search described in the paper; `runners/run_compose.sh` runs them on the canonicalized
   input.
5. **Rebuild the metrics and charts from aggregate data.** From the repository root run

   ```bash
   python paper_figures/current/tables.py
   python paper_figures/current/plots.py
   ```

   See the [result guide](paper_figures/current/) for dependencies and the mapping of plots to
   experiments. The older scripts directly under `paper_figures/` depend on the original analysis
   tree and use historical names. Use `current/` for the results above.

## Data

The fetal ultrasound datasets are not redistributed here. Availability is stated in the paper's data
availability section; requests go to the data owners, under the ethics constraints described there.
The code expects COCO-format annotations under `datasets/<dataset>/<domain>/{train,val,test}.json`, with
the dataset directory names used in `tools/anat_prior.py` and `analysis/make_factor_files.py`.

## Citation

```bibtex
@article{tac2026,
  title   = {Cross-domain ultrasound structure detection through anatomy-guided nuisance
             inference and uncertainty-aware evidence fusion},
  journal = {Information Fusion},
  year    = {2026}
}
```

## License

The upstream Adaptive Teacher code this work extends is released under Attribution-NonCommercial 4.0
International (CC BY-NC 4.0), whose text is reproduced in `LICENSE`. The additions in this repository
are released on the same terms, for non-commercial research use, with attribution. See `NOTICE`.
