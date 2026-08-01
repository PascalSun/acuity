# Archived experiments

Every experiment we ran is preserved; this directory holds runs that a later, larger, or corrected run **superseded**. Nothing in the paper cites these files — the current backing for every printed number is in `results/` (see `results/README.md`). They are kept because they document the path to the final protocol.

| File | What it was | Superseded by | Why |
|---|---|---|---|
| `e2_pilot_spider.json` | First E2 pilot, 5 models on a 605-question human slice (includes a Gemini 2.5 Pro run that appears nowhere else) | `e2_FINAL_spider.json` + `e2_setsem_spider_std.json` | Pilot slice, small n, pre-set-semantics scoring |
| `e2_pilot_spider_4model.json` | Pilot on a 2,192-question human slice: Sonnet 4.5, GPT-4.1, GPT-4.1-mini, Gemini Flash | full-set runs above | Per-question records for this slice were never exported; the paper does not cite it |
| `e2_pilot_spider_stratified.json`, `e2_pilot_spider_clustered.json` | Same pilot under alternative sampling/bootstrap variants | full-set runs | Protocol exploration |
| `e2_pilot_bird_final.json`, `e2_pilot_bird_stratified.json`, `e2_pilot_bird_clustered.json` | BIRD-side pilots | `e2_FINAL_bird.json`, `e2_std_bird_rescored_full.json` | Same |
| `contamination_probe.json` | First memorization-probe run | `contamination_probe_full.json` | Smaller sample, Spider only |
| `naturalness.json` | First naturalness scoring | `naturalness_fixed.json` | Scoring fix |
| `htier_rewrite_control.json` | Register control at n=91 | `register_control_scaled.json` (n=709) | Underpowered; scaled version is what the paper reports |
| `human_audit_30.json` | First 30-pair hand audit | `annotation/` v2 study (κ=0.975, 125 pairs, planted negatives) | Replaced by the blinded protocol |
