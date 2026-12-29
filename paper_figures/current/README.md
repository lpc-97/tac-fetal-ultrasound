# TAC result tables and figures

Run both commands from the repository root. The tables use the Python standard library.
The figures were tested with Python 3.8, NumPy 1.22.3 and Matplotlib 3.7.5.

```bash
python paper_figures/current/tables.py
python paper_figures/current/plots.py
```

Both scripts accept `--out PATH` and default to `paper_figures/current/generated/`.
The first writes a CSV summary and the LaTeX row bodies for Tables 3–8. The second writes
vector PDFs and 400 dpi PNGs of the four quantitative figures. Figures 1, 2 and 7 are schematics
or image examples. No image files are required here.
Plots use Times New Roman if installed and fall back to Liberation Serif or STIXGeneral.

## Inputs

* `detectors.json` stores AP for seeds 42, 43 and 44, in that order. Each entry is already
  averaged over six directed transfers. The error bars in Figure 3 show the population
  standard deviation of those three AP values. AP50 is averaged over all 18 evaluations. Direction
  means for Table 3 follow c1→c2, c1→c3, c2→c1, c2→c3, c3→c1 and c3→c2.
  T3A uses the setting selected on validation data for each direction. In-domain references
  use the target-trained source detector with one pass.
* `controls.json` stores the original and canonical inputs in that order for each method in
  the composition experiment. Its cardiac controls also include the fusion and pass-count
  ablations. Time and peak memory refer only to c1→c2, seed 42, batch size one on an RTX A6000.
  Fixed and adaptive spacing were timed consecutively on the same GPU with the same
  checkpoint and 235 frames. Each time is the evaluation time divided by the frame count.
  Peak memory is the maximum allocated by PyTorch, in GiB. It excludes unused cached blocks.
* `diagnostics.json` stores aggregate strata for the scale, feature pyramid and structure
  plots. The first panel of Figure 4 uses one output after two passes and a separate
  three-view experiment. The labels control uses the annotation-derived scale.
  The two subgroup panels use source, stream median, TAC-Lite and annotation-derived scale,
  in that order. A direction and seed contribute to subgroup AP with at least five frames.
  Figure 5 gives P2–P5 percentages for source, target and rescaled target. Its lower
  panels use the mean percentages of frames in 32 log-spaced bins from 0.25 to 4.
  Each seed contributes one distribution of TAC-Refine factors per transfer direction.
  The vertical reference line marks a factor of one. Figure 6 stores
  source, T3A, re-scored WBF and TAC-Refine AP in each anatomical category.

## Reading the results

| Output | Experiment |
| --- | --- |
| `tab_main_heart.tex`, `tab_other.tex` | Main comparisons with seven-pass TAC |
| `tab_compose.tex` | Updates on the same TAC-Refine inputs |
| `tab_ablation.tex` | View acquisition and three-pass controls |
| `tab_fusion.tex` | Fusion rules, fixed grids and gated inference |
| `tab_cost.tex` | Profiling and corresponding mean AP |
| `fig3_cost` | AP against detector passes for frozen models |
| `fig4_scale` | Scale choice, shift magnitude and sparse detections |
| `fig5_pyramid`, `fig6_structures` | Pyramid assignments and per-structure AP with TAC-Refine |

The two-pass ANI control and the three-pass canonical-only control retain an unflipped
prediction from separate runs. The latter also evaluates and discards the flip.
The original run keys are preserved to distinguish the two.

The scripts reproduce summaries from aggregate measurements. Re-evaluating COCO AP from
individual detections requires the original images, annotations and model outputs.
For LaTeX inclusion use the manuscript definitions of `\sd`, `\cmark`, `\xmark`,
`oursbg` and `sectionbg`, plus the corresponding bibliography keys.
