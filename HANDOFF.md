# Handoff: SWaT drift fixes (branch `jiyubranch`)

To continue with Claude on another machine, paste:

> Read HANDOFF.md in this repo. We are on branch `jiyubranch`. First check the dataset in `data/` against the
> "Dataset" section, then continue with step 2 under "Next steps".

## The project in one paragraph
SWaT 2015 (iTrust water plant). Question: do attack labels transfer across attack types? One model (Deep SAD,
1D-CNN encoder) is trained four times: **A** normal only, **B** + 4 sensor-spoofing attacks, **C** + 4 actuator
attacks, **D** + 4 combined attacks. All four are tested on the same 20 held-out attacks. Baselines: Isolation
Forest (A) and Random Forest (B-D). Everything is in `swat_workflow.ipynb`. `app.py` is a Streamlit replay demo.

## Why we are changing things
The plant **drifts** between the normal week (22-28 Dec) and the attack week (28 Dec-2 Jan). Chemical analyser
tags move a lot during normal operation, e.g. AIT201's daily mean goes from 0 to -17 training standard
deviations by 2 Jan; tank levels and flows (LIT/FIT) do not move. Two consequences:
1. **The frozen threshold breaks.** It was set so normal data alerts 0.1% of the time, but attack-week normal data
   alerted 17-53% of the time, so "attacks caught" was mostly luck.
2. **Labels teach a shortcut.** Labelled attacks come only from the drifted week and normal training data only
   from the earlier week, so the model learns "later week = attack". Adding labels made Deep SAD worse
   (D minus A: -0.133 AUROC on stable tags, worse in 5/5 seeds) and Random Forest scored below 0.5 AUROC.

## Done: step 1, fix the measuring (results in `outputs/s1_metrics/`)
- `CFG["exp"]` sets the output folder `outputs/<exp>/`. `CFG["train_tag"]` names the cached Deep SAD scores in
  `data/processed/`. A cache that was trained with other settings now stops the run (fingerprint check), so
  **give every training change a new `train_tag`**.
- **Calibration slice**: attack-week normal windows before `calib_end` (29 Dec 10:00) are not test data.
- **Three threshold views**: *frozen* (99.9th percentile of normal-week hold-out, the original plan), *calibrated*
  (99.9th percentile of the calibration slice), *matched* (each model alerts on 1% of normal test time; for comparing models only).
- **Chance column**: the catches a detector with the same false alarms would get by luck.
- Paired AUROC per seed (run X minus run A); unlisted attack-labelled seconds (29 Dec 06:30) are now ignored.

Key step 1 numbers (Deep SAD run A):

| | all 37 tags | stable 32 tags |
|---|---|---|
| AUROC | 0.535 | 0.692 |
| frozen: caught (chance), normal time in alert | 16.2 (14.0), 53% | 15.2 (7.7), 19% |
| calibrated: caught (chance), normal time in alert | 10.6 (9.7), 34% | 7.0 (1.7), 2.4% |
| matched 1%: caught (chance) | 3.6 (1.1) | 5.8 (0.9) |

Labels do not help yet (B-D vs A are within noise or worse). Isolation Forest has the best all-tags AUROC (0.66).

## Next steps
**Step 2: fix what the model trains on** (new `exp`, e.g. `s2_trainmix`, and new `train_tag`, e.g. `s2`)
- Split the calibration slice in time: the first half becomes extra **normal training** data, the second half sets
  the calibrated threshold. Never train on the windows that set the threshold. Do this for all runs A-D equally,
  so they still differ only in attack labels.
- Deep SAD currently samples normal windows only from the normal-week tensor (`gN`, indices `E_tr`). The simplest
  change is one combined tensor `[XN_all; XA_all]` with attack-week indices offset by `len(XN_all)`, used for the
  pretraining, the centre c and the Deep SAD loss.
- Isolation Forest and Random Forest: add the same calibration-train windows to their normal training features.
- Set `label_skip=120` so labelled windows lie fully inside the attack. **Careful:** attack #34 (training, run C)
  lasts only 101 s, so it would get zero windows. Use `min(label_skip, duration - 1)` or similar.
- Add every new setting to `TRAIN_KEYS` (cell with the Deep SAD code) so the cache fingerprint covers it.
- What success looks like: Random Forest's normal time in alert drops a lot, and B/C/D no longer score below A.

**Step 3: make the input drift-resistant** (new `exp`/`train_tag`)
- Feed each window as change within the window: subtract each tag's first value (or the window mean) inside
  `batch()`. For the tree baselines, drop the absolute per-window mean and keep spread and net change.
- Blind spot: attacks that hold a sensor at a believable constant value only show in absolute level. Compare with step 2.

**Step 4: attack split (team decision, changes the slide numbers)**
- Some held-out attacks continue straight from training attacks: #27 (train) to #28 (held out, 3,409 of 4,462
  test windows), #34 to #35, #11 and #10, #40 and #39. Keep linked pairs on the same side. This means rebuilding
  the frozen `outputs/attack_table.csv`.

**Later**
- Smaller fixes: ignore the 5 no-impact attacks (needs `List_of_attacks_Final.xlsx`); note that the stable set
  drops the target tags of held-out attacks #19, #20, #38 and #39.
- `app.py` still reads `outputs/` (the original run). Point it at an experiment folder. On Windows run it with
  `.venv\Scripts\streamlit run app.py`.
- Evaluation on the 2026 dataset once the model is settled. Its normal data will need its own calibration.

## Dataset
- **Complete and tracked in git**: `data/processed/normal.parquet` (495,000 rows x 51 tags) and
  `data/processed/attack.parquet` (449,919 rows, with labels). These are the full historian data.
- **Partial**: `data/processed/net_nonread.parquet` is the network log of 28 Dec only (attacks 1-11). The parser
  only reads `data/raw/28_Dec_CSV/`; other days need code changes and a different per-day clock-offset check.
- **Not in git** (`.gitignore`: `data/raw`): `SWaT_Dataset_Normal_v1.xlsx`, `SWaT_Dataset_Attack_v0.xlsx`,
  `List_of_attacks_Final.xlsx`, `28_Dec_CSV/*.csv`. Only needed to rebuild from scratch.
- **Not decided yet**: the tracked Parquet files are the full dataset on GitHub, which conflicts with the iTrust
  agreement as stated on slide 7. If they get untracked, other machines need `data/processed/` copied by hand.

## Environment notes
- The original results were trained on a CUDA GPU (about 90 s per seed for runs A-D). Deep SAD on CPU is very slow.
- Packages: numpy, pandas, pyarrow, scikit-learn, matplotlib, torch (CUDA build), openpyxl, streamlit, ipykernel,
  nbconvert. Run the whole notebook with
  `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 swat_workflow.ipynb`.
- Cached stages are skipped: Deep SAD scores in `data/processed/deepsad_scores_<train_tag>_<features>.npz`
  (the original run's files have no tag), the attack table in `outputs/attack_table.csv` (frozen, shared).
