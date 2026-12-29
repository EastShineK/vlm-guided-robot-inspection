# Experiment results

All observations and results on this page come from Isaac Sim. The warehouse inspection, Nav2-driven drum update and coverage studies used the mobile robot's sensor stream. The three-asset-scene update batch used preset camera poses and is reported independently.

## Language-guided inspection

The benchmark ran seven conditions on each of 12 development tasks and 30 final tasks (84 and 210 condition runs, respectively). The table reports the **final 30 tasks per condition**. Success used the instruction and scene truth to score the observed outcome. The wall-clock mean includes unsuccessful episodes.

| Condition | Task success | Mean duration (s) |
| --- | ---: | ---: |
| Current RGB-D view | 6/30 | 13.3 |
| RGB-D keyframe retrieval | 14/30 | 72.3 |
| Semantic object map | 8/30 | 79.6 |
| Object map + 3DGS | 11/30 | 66.5 |
| Object map + representative keyframe + re-observation | 13/30 | 88.7 |
| Object map + 3DGS + re-observation | 13/30 | 101.9 |
| USD oracle with privileged target locations | 27/30 | 79.4 |

The matched re-observation conditions each executed eight successful follow-up goals and eight follow-up verifications. Their paired success difference was 0 percentage points with a 95% bootstrap interval of −10 to +10 points. The oracle had access to simulator target locations and quantifies the gap under privileged information. [Benchmark runner and scoring](../tools/inspection_evaluation/README.md)

The demo's distant extinguisher episode is a focused diagnostic from a separate run. The verifier initially returned `verified`, but the projected target was about 9.8 pixels wide. The evidence gate made the effective result `uncertain`. Nav2 reached the selected follow-up goal and the larger live image provided sufficient evidence. [Recorded task and result](sample-result.json)

The [inspection replay](reference/extinguisher-inspection.gif) uses the two actual RGB frames, the saved occupancy map, and the first and follow-up Nav2 feedback poses. It shows the sequence of decisions and observations.

## Digital twin changes

In the robot-driven warehouse experiment, Nav2 reached six of six goals and collected 30 synchronized RGB-D pairs. The update was scored on three held-out locations. The refined drum reduced changed-region depth MAE from **218 to 171 mm** relative to the RGB-D seed, while RGB PSNR fell from **20.29 to 19.00 dB**. Removal improved changed-region PSNR from **9.85 to 27.14 dB**. Occlusion and unchanged controls retained the drum.

The [drum survey replay](reference/drum-survey.gif) shows an unchanged reference view, then the addition-state RGB image and camera pose recorded at each of the six Nav2 stops. The experiment collected five scene conditions per stop.

![Reference, seeded and refined renders of the added drum at a held-out robot camera pose](reference/barrel-addition.jpg)

In an independent preset-view batch, all nine objects passed the addition, removal and preservation checks across three asset scenes. The table reports changed-region RGB PSNR (dB) across six held-out views per case. Each object received 20,000 refinement steps. Across the 54 views, there were zero false deletions in the occlusion and no-change controls. RGB mean absolute error outside the edit bounds was at most 0.0001 on a 0–1 scale when rounded to four decimal places.

| Scene | Object | Before addition | Seeded | Refined | Before removal | After removal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full Warehouse | Safety cone | 8.26 | 15.69 | 32.93 | 8.38 | 37.48 |
| Full Warehouse | Plastic drum | 12.28 | 23.08 | 34.80 | 12.53 | 36.57 |
| Full Warehouse | Pushcart | 11.52 | 19.46 | 33.30 | 11.54 | 38.63 |
| Office | Waste bin | 5.13 | 25.64 | 29.40 | 5.05 | 38.23 |
| Office | Office chair | 6.08 | 29.63 | 36.56 | 6.03 | 35.33 |
| Office | Storage box | 8.70 | 22.18 | 37.41 | 8.61 | 38.75 |
| Small Warehouse Digital Twin | Industrial cart | 10.80 | 16.08 | 27.74 | 10.96 | 39.51 |
| Small Warehouse Digital Twin | Cardboard box | 16.74 | 20.26 | 26.86 | 17.04 | 33.48 |
| Small Warehouse Digital Twin | Storage tote | 13.11 | 23.52 | 28.54 | 12.80 | 31.64 |
| **Mean** | | **10.29** | **21.73** | **31.95** | **10.33** | **36.62** |

A later robot-driven drum study used 270 synchronized RGB-D pairs from 54 locations. With 12,000 steps per model, 9, 24 and 40 training locations yielded **25.37, 25.83 and 26.12 dB** on eight held-out views. Validation on six separate locations selected the 24-view checkpoint. One distant south view still showed roughly 519 mm of drum-depth error. [Twin update and multi-view study](../tools/twin_update/README.md)

The README shows held-out view 021 from this later study. The 24-view checkpoint recovers the handle and rim more clearly than the RGB-D seed. [Full comparison](reference/barrel-addition-multiview.jpg)

## Robot coverage and scene quality

The baseline warehouse survey contained 423 robot RGB-D pairs at 1280 × 960 from 18 Nav2 goals. The route comparison gave each strategy ten more observations, then used the same eight held-out robot views. Coverage measures the fraction of valid target surface voxels with sufficiently diverse robot observations. PSNR is RGB fidelity and depth MAE is mean absolute depth error.

| Additional capture route | Surface coverage | Travel (m) | RGB PSNR (dB) | Depth MAE (mm) |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 16.88% | 25.46 | 16.73 | 710 |
| Coverage-guided | 28.82% | 18.11 | 18.27 | 871 |
| Coverage + render error | 37.40% | 17.04 | 19.28 | 453 |

The render-error route improved overall RGB and depth scores, but floor RGB PSNR fell from 17.87 to 17.50 dB compared with coverage guidance alone. A later study added six camera views around the cart and increased its multi-direction support from 69.3% to 90.0%. Adaptive density control (ADC) alone reduced cart PSNR from 22.08 to 21.50 dB on four fresh views. ADC plus the extra views reached 22.39 dB and reduced depth MAE from 91.6 to 71.5 mm relative to fixed density.

The final color-only refinement used six additional south-side floor views for 6,000 training steps. Mean floor PSNR rose from **17.80 to 18.29 dB** on the eight regression views. On four fresh south views, mean PSNR in the targeted floor region rose from **21.87 to 22.47 dB**. Geometry remained fixed, and floor depth and cart RGB passed the preservation checks. Two fresh views still regressed in the target region.

| Fresh south view | Targeted floor PSNR change |
| --- | ---: |
| 001 | +0.53 dB |
| 002 | −0.58 dB |
| 003 | −2.22 dB |
| 004 | +4.67 dB |

**View 004** improved on the floor-region metric. The zoomed crop shows how much lettering remains unresolved.

![Held-out south view 004. Robot RGB, prior twin and final twin. Floor markings improve after refinement.](reference/floor-improved.jpg)

**View 003** shows the remaining failure. The floor-region score fell and the lettering remains blurry from this angle.

![Held-out south view 003. Robot RGB, prior twin and final twin. Floor marking fidelity degrades in the final render.](reference/floor-regression.jpg)

Coverage estimates and refinement metrics apply to surfaces visible from the robot's sensor poses. Navigation used simulator poses and a prebuilt map. [Coverage and refinement procedure](../tools/scene_coverage/README.md)

## Evidence provenance

| Experiment or figure | Archived run and evidence |
| --- | --- |
| Distant inspection replay and RGB frame pair | `run_20261203_132808_886`, case result and two Nav2 results, saved costmap, and the two verification requests and RGB frames |
| Obstacle replay | `run_20261201_170401_680`, dynamic trial 03 viewport and trial report |
| Inspection comparison | `run_20261204_125837_414`, `results_final/report.json` |
| Warehouse drum survey and images | `run_20261208_165619_786`, the six capture folders, episode result, and held-out visit 001 addition and removal sheets |
| Three asset scenes | `run_20261207_151528_563`, three per-scene update reports |
| Robot-driven view-count study and README drum addition | `run_20261209_161927_502`, study report and held-out view 021 from `trial00_021_view_counts.png` |
| High-resolution survey | `run_20261209_173008_270`, RGB-D survey |
| Fixed and active route comparison | `run_20261210_171135_196`, fresh test and surface-coverage report |
| Cart ADC study | `run_20261211_144536_731`, fresh robot-view report |
| Final floor comparisons | `run_20261211_174525_391`, supplement score report and two fresh south comparison sheets |
