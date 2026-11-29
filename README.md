# FLAIR reproduction, analysis, and track validation (DS340W)

This repository reproduces **FLAIR**, a zero-shot pipeline for tracking sharks in aerial video, adds instrumentation to study where the pipeline spends computation and how its candidate and track filtering behaves, and tests two modular changes: an automatic, track-level CLIP check that replaces FLAIR's manual track pruning (run end-to-end in notebook 04), and a temporal candidate corroboration (TCC) gate that skips propagation for isolated candidates (evaluated offline by a replay of logged candidates).

- Course project: DS340W, Penn State
- Team: Sam Ruch & Shawn Agaon
- Original paper: Lalgudi et al. (2025), *Zero-shot shark tracking and biometrics from aerial imagery*, Methods in Ecology and Evolution (doi:10.1111/2041-210X.70116; arXiv:2501.05717)
- Original code (MIT): https://github.com/conservation-technology-group/FLAIR

## What FLAIR does

1. SAM2 automatic mask generation on sampled frames (30-frame spacing in the blacktip reproduction; other clips use their configured sampling interval, e.g. 24 for the 23.976 fps videos 5 and 6), then a size filter.
2. CLIP zero-shot filtering keeps candidate boxes that look like the target animal.
3. SAM2 video propagation tracks each accepted box through the video. A track is confirmed only when a later, independent detection overlaps it (IoU > 0.7); unconfirmed tracks are deleted.
4. An optional manual step keeps the tracks that are truly sharks.

## Notebooks

**`02_FLAIR_efficient.ipynb`** is our reproduction of the parent paper's pipeline. **`03_FLAIR_efficient_analysis.ipynb`** builds on it for our own analysis. **`04_FLAIR_track_validation.ipynb`** is our modified pipeline (the novel block). `01` is the original-style baseline.

| Notebook | What it is |
|---|---|
| `notebooks/01_FLAIR_baseline.ipynb` | Our working copy of the original FLAIR Colab notebook, adapted to run from Google Drive. |
| `notebooks/02_FLAIR_efficient.ipynb` | Cleanup of 01: dead code removed, all paths and settings in one config cell, early error checks, results saved to Drive, built-in regression check. The core FLAIR algorithm and reproduction parameters are preserved; on the example clip, the cleaned notebook matches the baseline output (mean Dice 1.0). The notebook ends with a Parent Paper Reproduction Check section. |
| `notebooks/03_FLAIR_efficient_analysis.ipynb` | 02 plus read-only instrumentation: work counters, a snapshot of every track before FLAIR's final filter, a per-track feature table, and a comparison of CLIP scores for candidates on and off the kept track. Pipeline masks are unchanged. |
| `notebooks/04_FLAIR_track_validation.ipynb` | A copy of 02 (without 03's instrumentation) with the manual `KEEP_KEYS` pruning step replaced by automatic track-level CLIP validation (set `TRACK_FILTER` to `"manual"`, `"median_clip"` or `"q25_clip"`). Adds an optional ground-truth evaluation cell and writes `validation/tracks.csv`, `selection.json` and `evaluation.json` for each run. Everything else in the pipeline is unchanged. |

## Repository layout

- `notebooks/` : the four notebooks described above
- `code/` : the modified block and its offline test harness (see "Novel block" below)
  - `track_validation.py`: the track-level CLIP validation block
  - `evaluation.py`: metrics (best-match Dice, union Dice, recall), track labeling, gate check
  - `gate_runner.py`: the released-mask test (the "offline gate") on the released masks, plus diagnostics
  - `test_modules.py`, `test_gate_runner.py`: tests on synthetic data (run with `python3 <file>`)
  - `README_gate.txt`: how to run the released-mask test ("offline gate") in Colab
- `analysis/` : TCC gate replay (`replay_gate_comparison.py`) and figure scripts
- `demo_data/` : the example blacktip video and its ground-truth masks, for the technical demo (third-party data, credited in `demo_data/README.md`)
- `PROTOCOL.md` : the validator rule, metrics and pass criteria, specified after preliminary analysis but before the multi-clip validator evaluation (our own record, not an independently timestamped preregistration)
- `results/` : result files
  - `dice_summary.csv`: Dice summary table read by the workflow in `code/README_gate.txt` (cell 1)
  - `gate_replay/`: outputs of the TCC gate replay (`variant_comparison.csv`, `gate_replay_summary.json`)
  - `track_validation/`: result files for the novel block
    - `offline_gate/`: frozen scorer on released masks, 9 clips (`diagnostics/` has crop montages for videos 3 and 5)
    - `offline_gate_padded/`: post hoc, exploratory pad-to-square variant, 9 clips
    - `e2e_blacktip/`, `e2e_video2/`, `e2e_video5/`, `e2e_video6/`: end-to-end runs of notebook 04 (`validation/` holds per-track scores, the selection and the evaluation; `run_info.json` holds the settings)
  - outputs from the blacktip run (notebook 03), at the top level of `results/`:
    - `analysis_run_output.pdf`: printed Colab output of the full notebook 03 run, including the review plots and tables
    - `funnel.json`: stage counts and compute (frame-passes)
    - `track_features.csv`: per-track features for all 8 tracks FLAIR created
    - `clip_candidates.csv`: CLIP scores for all 22 candidate boxes
    - `candidate_summary.json`: summary of the on-track vs. off-track comparison
    - `clip_candidates.png`: plot of those scores
    - `run_info.json`: configuration, timings and environment

**Terminology.** The paper calls the scoring of the authors' released masks the *released-mask test*. This repository's file and directory names (`offline_gate/`, `offline_gate_padded/`, `gate_runner.py`, `README_gate.txt`) keep the earlier name "offline gate", which refers to the validator, not to the temporal candidate corroboration (TCC) gate. The TCC gate is evaluated by an *offline replay*.

## How to run (Colab)

1. Open `02_FLAIR_efficient.ipynb` (the reproduction), `03_FLAIR_efficient_analysis.ipynb` (the analysis) or `04_FLAIR_track_validation.ipynb` (the modified pipeline) in Google Colab and choose a **GPU** runtime.
2. Put the input video on Google Drive and edit the **Configuration** cell: `PROJECT_DIR`, `SOURCE_VIDEO`, and optionally `RUN_NAME`, `CLIP_START` / `CLIP_END`.
3. Run all. The first run installs dependencies and downloads the SAM2 checkpoint if it is not already on Drive (a few minutes).
4. For notebooks 02 and 03, or notebook 04 with `TRACK_FILTER = "manual"`, check the review grid, set `KEEP_KEYS` to the track ID(s) that are true sharks, and run again if needed. In notebook 04, `KEEP_KEYS` applies only to the manual path; with `TRACK_FILTER = "median_clip"` (the default) or `"q25_clip"` the tracks are selected automatically.

Results are saved to `PROJECT_DIR/runs/<RUN_NAME>/` on Drive: zipped masks, boxes, the tracked video, `run_info.json`, an `analysis/` folder (notebook 03 only) and a `validation/` folder (notebook 04 only).

## Technical demo (quick start)

This runs notebook 04 on the 8-second blacktip clip from a fresh download of this repository and reproduces the blacktip row of the paper's Table III. You need a Google account and Google Colab with a GPU runtime. We ran it end to end on an NVIDIA L4 (torch 2.6.0+cu124) from a new Drive folder, and it reproduced our committed blacktip results exactly. Other CUDA GPUs may give small numerical or runtime differences, and we have not tested them with this demo path.

1. Open https://colab.research.google.com, choose **File, Open notebook**, select the **GitHub** tab, enter `sam-r-33/DS340WCourseProject`, and open `notebooks/04_FLAIR_track_validation.ipynb`. (Alternative: download the repository ZIP from GitHub with **Code, Download ZIP**, unzip it, and use **File, Upload notebook**.)
2. Choose **Runtime, Change runtime type**, select a **GPU** (L4 if available) and, if your plan offers it, the **High-RAM** option, then connect. Our verified run used an L4 with High-RAM; we have not tested this exact demo workflow on other GPUs or standard RAM.
3. Leave every cell as it is. The first code cell downloads the repository from GitHub and unzips it into `/content/DS340WCourseProject-main`. The **Configuration** cell already points to that folder, sets `EVAL_VIDEO = "blacktip"`, and writes outputs and the SAM 2 checkpoint to a **new** Drive folder, `MyDrive/DS340_demo`. That folder must not exist yet; the notebook creates it.
4. Choose **Runtime, Run all**. Allow Drive access when asked. The first run installs dependencies and downloads the SAM 2 checkpoint into `DS340_demo/checkpoints/`. If Colab asks you to restart the runtime, restart it (do not disconnect) and **Run all** again.
5. Results are written to `MyDrive/DS340_demo/runs/dev/`. The ground-truth scoring cell prints the Dice and recall values and saves them to `validation/evaluation.json`; the kept track and its score are in `validation/tracks.csv`.

**Verified L4 technical-demo result**
- 237 frames, 8 sampled for mask generation, 22 candidate boxes, 13 kept after CLIP filtering;
- exactly 1 track retained (track ID 2), track-level CLIP median 0.998 (0.9981);
- 12 annotated frames inside the clip; best-match Dice 0.903 and union Dice 0.903 (0.9028), recall 1.0 (Table III, blacktip row);
- `evaluation.json` and `tracks.csv` are identical to the committed `results/track_validation/e2e_blacktip/validation/` files;
- the pipeline stages took about 4 minutes (mask generation 46 s, CLIP filtering 7 s, propagation 169 s), plus the install and checkpoint download.

**Core result that should reproduce**
- the blacktip shark track is retained by the automatic validator;
- its track-level CLIP score stays above the 0.95 threshold;
- best-match and union Dice stay approximately 0.903, and recall stays 1.0.

**May vary with the GPU and software environment**
- the track ID, the exact CLIP decimals, and intermediate mask or candidate counts;
- runtime;
- possibly the number of tracks, if a borderline candidate changes upstream.

**Messages that are expected and do not affect the result:** a Hugging Face `HF_TOKEN` warning; a SAM 2 warning about `_C.so` and "Skipping the post-processing step"; "Duplicate mask!" lines during propagation; and "No baseline found ... skipping regression check" at the end (that check compares against notebook 01 output, which is not part of the demo).

The notebook scores up to 10 frames per track, so its median (0.998) is slightly higher than the 0.996 in Section III-C of the paper, which came from notebook 03 and used up to 5 frames. The data in `demo_data/` is third-party and credited in `demo_data/README.md`.

## Data

We use the public dataset released with the FLAIR paper:

- Zenodo record: https://doi.org/10.5281/zenodo.15845961 (DOI 10.5281/zenodo.15845961, CC BY 4.0)
- FLAIR code archive: https://doi.org/10.5281/zenodo.16056059 (DOI 10.5281/zenodo.16056059, MIT)

The dataset is about 45 GB, so it is **not** stored in this repository. The only exception is `demo_data/`, which holds the example blacktip video and its 25 ground-truth masks so the technical demo can run without the full dataset. The reproduction and instrumentation study uses the example blacktip reef shark clip (`example_video_blacktip.mp4`, from `FLAIR_code.zip` in the Zenodo record and in the original FLAIR repository), first 8 seconds, 237 frames. The track-validation experiments additionally use the released masks and ground-truth sampled frames for nine clips, plus end-to-end runs on blacktip and videos 2, 5 and 6.

## Results: reproduction and instrumentation (one clip)

All numbers in this section come from a single 8-second blacktip shark clip and are descriptive, not a validated evaluation. Raw outputs are in `results/` (top level).

**Reproduction check.** Notebook 02 on the first 8 seconds of the example blacktip clip (237 frames, NVIDIA L4) produced pruned masks matching the original notebook's output (mean and minimum Dice 1.0; regression check: PASS, threshold mean Dice 0.95). **This compares against the original notebook's output, not the paper's ground-truth Dice.**

**Pipeline funnel**

| Stage | Count |
|---|---|
| Frames used for mask generation | 8 of 237 |
| SAM2 masks (raw) | 435 |
| After size filter (bounding-box dimensions within the configured 75 to 300 px range) | 22 |
| Accepted by CLIP (confidence > 0.95) | 13 |
| Tracks created | 8 |
| Confirmed by FLAIR | 1 |
| Deleted by FLAIR's final filter | 7 |

**Compute.** Propagation processed 986 frames in total, 4.16 times the 237 video frames. 747 of those frame-passes (76%) were spent in calls launched for tracks that FLAIR later deleted; 239 (24%) went to the surviving shark track. Stage times: mask generation 47 s, CLIP 7 s, propagation 171 s. Frame-passes count the frames SAM2 propagation processes; they are a workload proxy, not measured runtime. Note that "deleted" does not always mean "false"; see below.

**CLIP scores.** We labeled each CLIP candidate by whether it overlaps the track kept in `KEEP_KEYS` (7 candidates on the kept track, 15 not). The weakest on-track probability was 0.992 and two off-track candidates scored above it; a logit margin (target prompt minus the strongest other prompt) was no better (three off-track candidates above the weakest on-track value). So a single-frame CLIP score did not cleanly separate shark from non-shark candidates on this clip. Here "on the kept track" means an IoU of at least 0.5 with that track, among all 22 size-filtered candidates. The TCC replay below instead counts any positive IoU with the kept track, among the 13 CLIP-accepted candidates (8 shark-overlapping, 5 off-shark), so one candidate (IoU 0.476) is off-track here but shark-overlapping there. Both definitions use our own kept track as a proxy, not independent ground truth.

## Novel block: automatic track-level CLIP validation

**What changed.** FLAIR provides an optional final manual pruning step: a person looks at each track and lists the real sharks in `KEEP_KEYS`. In notebook 04 that step is replaced by a rule that uses FLAIR's own CLIP model. For each track we sample up to 10 evenly spaced frames in which the track's mask is non-empty, crop each frame the way FLAIR does (mask box + 25 px), score the crop with the same CLIP model, prompts and preprocessing, and keep the track if the median score (`median_clip`, primary) or the 25th percentile (`q25_clip`, secondary) is at least 0.95. The 0.95 threshold is inherited from FLAIR's candidate filter. The aggregation rule, threshold and pass criteria were specified after preliminary analysis (per-track CLIP scores on the blacktip clip and a saved-mask failure analysis on videos 2, 5 and 6) but before the multi-clip validator evaluation, and were not changed after seeing the multi-clip results. They are recorded in [`PROTOCOL.md`](PROTOCOL.md), which is our own record, not an independently timestamped preregistration.

**Metrics.** *Best-match Dice*, as implemented in the authors' released scoring code, takes for each ground-truth shark observation the maximum Dice with any retained predicted track, averages over sharks within each scored frame, then averages over frames. It does not penalize unmatched extra tracks. *Union Dice* compares the union of the retained predicted masks with the union of the ground-truth masks, so extra area counts against it. *Recall* is the share of ground-truth shark observations (frame-shark pairs) matched at Dice at least 0.5. A *shark-associated* track has at least 50% of its mask area inside the ground-truth union in at least 50% of the scored annotated frames where its mask is non-empty. The *oracle* keeps exactly the shark-associated tracks; it is a ground-truth-informed reference, not a guaranteed upper bound and not deployable. For a fixed set of masks, pruning cannot increase best-match Dice or recall, while union Dice can rise or fall.

### End-to-end evaluation on source video (notebook 04)

Each track is scored on up to 10 evenly spaced non-empty frames across the whole track. "Baseline" keeps every track FLAIR produced in the same run.

| Clip | Tracks (shark / extra) | Baseline Dice (best-match / union) | After `median_clip` | Outcome |
|---|---|---|---|---|
| blacktip (8 s) | 1 (1 / 0) | 0.903 / 0.903 | unchanged | neutral |
| video 2 | 15 (2 / 13) | 0.659 / 0.142, recall 0.934 | 0.659 / 0.686, recall 0.934, 12 of 13 extras removed | helped |
| video 5 | 3 (1 / 2) | 0.822 / 0.371, recall 1.0 | shark deleted: 0.000 / 0.000, recall 0 | harmed |
| video 6 | 3 (1 / 2) | 0.717 / 0.281, recall 0.767 | all tracks deleted: 0.000 / 0.000, recall 0 | harmed |

Helped on 1 of 4 clips, harmed on 2, neutral on 1. In video 2 one track classified as extra under our shark-association criterion (track 13) is kept at 0.989. Its shark overlap meets the criterion in only 17 of its 36 non-empty annotated frames (0.472, below 0.5), yet it supplies useful matches on some frames: the oracle, which excludes it, has lower best-match Dice (0.614) and recall (0.895) than the unpruned baseline. In videos 5 and 6 the real shark's median score (0.893 and 0.942) is below the extras' or below the threshold. Our end-to-end baseline on video 2 contains fewer tracks than the released masks (our run produced 15 vs. 27), so these numbers are relative to our own runs.

### Released-mask evaluation (the "offline gate", 9 clips, frozen scorer)

Median-score rule, scored on annotated frames only. Details per clip are in `results/track_validation/offline_gate/`.

| Clip | Extra tracks removed | Shark-associated track deleted? | Notes |
|---|---|---|---|
| video 2 | 23 of 24 | no | union Dice 0.124 to 0.674 (oracle 0.689) |
| video 6 | 2 of 3 | no | union 0.633 to 0.724 (oracle 0.788) |
| video 5 | 0 of 2 | **yes** | shark 0.916 below both extras (0.969, 0.956); Dice 0.814 to 0 |
| video 3 | none present | **yes** | a real shark at 0.871 deleted; Dice 0.852 to 0.585, recall 1.0 to 0.61 |
| white1 | none present | **yes** | only shark (0.937, 4 observations) deleted; Dice 0.920 to 0 |
| videos 1, 4, 7, blacktip | none present | no | no change (video 7's shark is close to the line at 0.955) |

**The pre-specified pass criteria are not met** (they required `median_clip` to pass on videos 5 and 2 and not to harm others). The raw 25th-percentile rule is worse: it deletes real sharks on videos 1 and 7 as well.

**The released-mask and end-to-end evaluations can differ.** The released-mask test scores tracks only on annotated frames, where the shark is likely visible; end-to-end runs score each track across its whole life. On video 6, for example, the shark scores 0.964 in the released-mask track table but its end-to-end median is 0.942. The two runs use different masks and sampling, so we do not establish the cause. The difference is consistent with the released-mask test being optimistic, but we checked only this one clip and cannot say by how much.

### Exploratory: pad-to-square variant (post hoc)

CLIP's default preprocessing center-crops to a square, which can trim elongated sharks. After seeing the results above we tried padding each crop to a square first. **This was chosen after looking at videos 2, 3, 5 and 6, so it is not part of the pre-specified protocol and is reported only as exploratory** (`results/track_validation/offline_gate_padded/`). In the offline annotated-frame evaluation, the padded median rule did not delete any shark-associated track on the nine clips; video 6 had all extras removed (union Dice 0.788, equal to the oracle); video 2 had 19 of 24 extras removed (union 0.267); video 5 had no extras removed. The margins are thin (white1's shark scores 0.957, video 7's 0.967), the variant has not been tested end-to-end, and only videos 1, 4 and 7 are clean no-harm evidence, since the others were used to design or inspect it.

### Reproducing the novel-block results

- **Tests (no GPU or data needed):** `python3 code/test_modules.py` and `python3 code/test_gate_runner.py`.
- **Released-mask test ("offline gate"):** follow `code/README_gate.txt` in Colab. The workflow reads `results/dice_summary.csv` (included in this repository) and also needs the released masks and ground truth from the Zenodo record, in `UnzippedData/`.
- **End-to-end:** open `notebooks/04_FLAIR_track_validation.ipynb`, set `TRACK_FILTER`, `SOURCE_VIDEO` (or `FRAMES_SOURCE_DIR`) and the ground-truth paths in the Configuration cell, and run all. Do not re-run the Configuration cell partway through a session, because it resets the run state.
- **TCC gate replay:** see "Temporal candidate corroboration (TCC) gate (offline replay)" below (CPU only).

## Temporal candidate corroboration (TCC) gate (offline replay)

A second modular change: before SAM 2 propagation, drop a CLIP-accepted box that has no accepted box on an adjacent sampled frame within one mean box diagonal. It is **not** part of notebook 04. It is evaluated by a replay of the logged blacktip candidates (`results/clip_candidates.csv`, `results/track_features.csv`) through FLAIR's propagation schedule.

Run from the repository root (CPU only, takes seconds): `python3 analysis/replay_gate_comparison.py results`

The script first asserts that the replay reproduces the logged baseline (8 tracks, 868 + 118 = 986 frame-passes). Expected result for the default setting (lambda = 1): 507 frame-passes (48.6% fewer; frame-passes are a workload proxy, not measured runtime), 3 tracks launched, 0 off-shark tracks, 8 of 8 shark-overlapping candidates retained. Outputs: `results/gate_replay/variant_comparison.csv` and `gate_replay_summary.json`.

This is a simulation on one clip. It has not been run inside the pipeline on a GPU, so GPU runtime savings have not been measured. The on-shark and off-shark tags used to count off-shark tracks come from our own choice of kept track on the blacktip clip (a candidate is shark-overlapping if it has positive IoU with that track), not from ground-truth masks; this differs from the IoU >= 0.5 labels in notebook 03. The parameter ranges over which the gate passes were identified retrospectively with these labels.

Known blind spot: the gate can reject a shark detected on only one sampled frame (for example one that enters on the last sampled frame, moves quickly, or is visible only briefly) if no sufficiently close accepted neighbor exists. Exempting the last sampled frame (variant D2) addresses some of these cases but gives a smaller replay-estimated reduction (36.7% fewer frame-passes). If the gate would reject every candidate, it is switched off for that video.

Optional: `python3 analysis/make_figures_tcc.py results` and `python3 analysis/make_figures_validation.py results/track_validation` redraw the gate and validation figures from the committed results (run from the repository root; both need matplotlib, and the second also needs Pillow). Output file names do not follow the paper's figure numbers. They write a `fig/` folder and `val_tables.json` in the current folder; do not commit those.

## Limitations

- The reproduction and instrumentation results use one clip, one animal. Nothing there shows that any filter rule generalizes.
- The track-validation evidence is small: four end-to-end clips and nine offline clips, several with only one or two sharks. The released-mask test may be optimistic, and the pad-to-square variant is post hoc and untested end-to-end.
- Videos 2, 5 and 6 were inspected in our saved-mask failure analysis before the multi-clip validator evaluation, and the white shark clip had also been inspected, so none of them is a pristine holdout. `PROTOCOL.md` is our own record, not an independently timestamped preregistration. The validator's results are mixed.
- Candidate labels in the instrumentation results come from our own `KEEP_KEYS` choice. In the track-validation results, track labels (shark-associated or not) come from ground-truth masks.
- The temporal candidate corroboration (TCC) gate is an offline replay on one clip (blacktip). It has not been run inside the pipeline, it does not measure mask quality (Dice), it can reject a shark seen on only one sampled frame, and its workload reduction is measured in frame-passes, not runtime.
- Our end-to-end baselines differ from the released masks (different track counts), so results are relative to our own runs.
- Tracks that overlap the shark but were deleted count as "deleted" in the compute figures, not as false detections.
- The reproduction check shows our cleaned notebook matches the original notebook's output. Our recomputed Dice values on the released masks are close to the published values (0.820 vs 0.821 mean on videos 3 to 7, 0.920 vs 0.919 on the white shark clip, 0.879 vs 0.881 on the blacktip clip) but lower on video 2 (0.795 vs 0.807). We have not checked video 1 against the supplementary table, so we do not claim to reproduce the paper's Dice exactly.

## Future work

If we had four more months, we would investigate three directions. They match Section VIII of the paper. None has been implemented or tested.

- **Hybrid CLIP and geometry/contrast track classifier.** Replace the single median-CLIP rule with a small interpretable classifier (for example logistic regression or a shallow decision tree) that reads CLIP scores together with shape (elongation, relative area, area stability), persistence and mask-to-water contrast, tested by holding out one whole video at a time. Limits: only 43 labeled tracks (14 shark, 29 extra, most extras from one video).
- **Adaptive candidate detection for higher recall.** First trace where unmatched ground-truth shark observations (for example, the 20 of 86 annotated shark observations across 66 frames that are unmatched in the end-to-end video 6 baseline; the ground truth does not establish individual shark identities) drop out of the pipeline, then test denser sampling or a targeted rescue pass with looser filters near uncertain or disappearing detections. Extra candidates would need stronger pruning, such as the classifier above, or a person. This differs from the TCC gate, which is intended to reduce propagation workload.
- **FLAIR-assisted lightweight supervised model.** Use FLAIR to propose masks on representative footage, have a person verify or correct them, train a small supervised model, and compare it with FLAIR on similar and on changed footage (a new site, species, water conditions or camera).

## Related work that motivated this

- Lalgudi et al. (2025), FLAIR, Methods in Ecology and Evolution (doi:10.1111/2041-210X.70116).
- DiGiacomo et al. (2026), PLOS ONE, white shark aerial morphometrics (altitude-aware cropping and mask-quality ideas).
- Delgado-Garcia et al. (2026), Journal of Fish Biology, whale shark detection (aggregating predictions over several frames to reduce false positives).
- Bewley et al. (2016), SORT, and Zhang et al. (2022), ByteTrack: tracking-by-detection methods that associate detections across frames, the idea behind the TCC gate's neighbor check.

## License and credits

This repository's code is released under the MIT License (see `LICENSE`). It builds on the MIT-licensed FLAIR code by Conservation Technology Group; the dataset is CC BY 4.0 and credited above. SAM2 and CLIP are used under their own licenses.
