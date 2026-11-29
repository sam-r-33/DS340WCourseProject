# Evaluation Protocol: automatic track-level CLIP validation

DS340W Group 7 (Sam Ruch, Shawn Agaon). Reproduction of FLAIR (Lalgudi et al. 2025).

**Final-report clarification (November 29, 2026):** The validator rule and pass criteria were specified following preliminary analysis of per-track CLIP scores on the blacktip clip and saved-mask failure analysis on videos 2, 5, and 6, but before the multi-clip validator evaluation. This file is our own record of the experimental protocol, not an independently timestamped preregistration. The documentation has been clarified for consistency with the final report; the experimental rules, thresholds, pass criteria, and numerical results remain unchanged.

## Purpose of this file

This file records, in one place, the rule we specified before the multi-clip validator evaluation, how we score it, and what we count as success. It exists so that the numbers in the paper can be checked against a fixed evaluation protocol, and so that anything we tried afterwards is clearly labeled as exploratory.

## The modified block

FLAIR optionally removes false tracks by hand: after propagation, a person inspects each track and lists the ones to keep (`KEEP_KEYS`). We replace that manual step with an automatic, track-level CLIP check.

## Frozen rule

- Sample up to 10 evenly spaced frames per track in which the track's mask is non-empty.
- Crop each frame exactly as FLAIR does (mask bounding box + 25 px padding).
- Score the crop with FLAIR's own CLIP model, prompts and preprocessing.
- Aggregate per track: `median_clip` (primary) is the median of the frame scores; `q25_clip` (secondary) is the 25th percentile.
- Keep a track if its aggregate is >= 0.95.
- The 0.95 threshold is inherited from FLAIR's candidate filter. The primary track-level threshold remained fixed across all reported validator evaluations and was not retrospectively retuned in response to the multi-clip results.

## Exploratory variant (NOT pre-specified)

A pad-to-square variant (pad the crop to a square before CLIP's center crop) was added after inspecting results and identifying center-cropping as a possible contributor to poor CLIP scores on elongated sharks. It was designed after inspecting videos 2, 3, 5, and 6, so it is reported only as post hoc and exploratory.

## Metrics

- **Best-match Dice** (as implemented in the authors' released scoring code): takes the maximum Dice overlap with any retained predicted track for each ground-truth shark observation, averages over sharks within each scored frame, and then averages over frames. It does not penalize unmatched extra tracks.
- **Union Dice** (ours): compares the union of retained predicted masks with the union of ground-truth masks in each scored frame, then averages over frames. It penalizes false-positive area as well as missing ground-truth coverage.
- **Recall**: the proportion of ground-truth shark observations (frame–shark pairs, not unique individual animals) for which any retained predicted mask has Dice >= 0.5.
- **Shark-associated track**: at least 50% of the predicted mask area overlaps the union of ground-truth shark masks in at least 50% of scored annotated frames where the track has a non-empty mask.
- **Oracle**: keeps exactly the shark-associated tracks. It provides a ground-truth-informed reference for assessing pruning, but does not optimize any evaluation metric, is not a guaranteed performance upper bound, and is not deployable.

For a fixed set of predicted masks, pruning cannot increase best-match Dice or observation-level recall. Union Dice can increase or decrease depending on the balance between removed false-positive area and removed true-positive coverage.

## Two kinds of test

1. **Offline gate** on the released masks (9 clips), referred to as the *released-mask test* in the final paper. Scores tracks on annotated frames only, where the shark is likely visible, so it may be optimistic.
2. **End-to-end** run of notebook 04 on raw video. Scores each track on up to 10 evenly spaced non-empty frames across the whole track. This provides a more realistic test of the validator.

The term "offline gate" in this protocol and the associated repository files refers to the released-mask validator evaluation, not the separate temporal candidate corroboration (TCC) gate evaluated through replay.

## Pass criteria (gate)

- Extra tracks removed: at least 50%.
- Recall: not below the unfiltered baseline.
- Best-match Dice drop: at most 0.01.
- The primary gate requires `median_clip` to pass on videos 5 and 2.

## Rules we hold ourselves to

- Report failures. A harmed clip stays in the tables.
- Do not retune the threshold or aggregation to fix videos 5 or 6.
- Any rule chosen using these clips needs a separate no-harm check on clips not used to choose it.
- Released-mask results are relative to the corresponding unpruned released predictions. End-to-end results are relative to our own unpruned baseline run on each clip, which may differ from the released predictions (our run produced fewer tracks than the released masks on video 2).

## Final evaluation results

Released-mask test, frozen scorer: **the pre-specified pass criteria were not met**. Videos 2 and 6 pass; video 5 fails (shark-associated track scores 0.916, below two extra tracks); video 3 is harmed (a shark-associated track scoring 0.871 is deleted); white1's only shark-associated track is deleted by the raw median rule (0.937).

End-to-end, frozen scorer: helped 1 of 4 clips (video 2, union 0.142 -> 0.686, recall unchanged), harmed 2 (videos 5 and 6: the only shark-associated track is deleted, Dice -> 0), neutral 1 (blacktip, 8 s clip).

Post hoc padded median: no shark-associated track deleted on any of the 9 released-mask clips, but only videos 1, 4 and 7 are clean no-harm evidence, and margins are thin. This variant has not been evaluated end-to-end.

## Reproduction

See `code/README_gate.txt` for the offline gate and `notebooks/04_FLAIR_track_validation.ipynb` for end-to-end runs.

Tests: `python code/test_modules.py` and `python code/test_gate_runner.py`.
