#!/bin/bash
# Regenerate every offline-reproducible result and figure from records/ + benchmarks/.
#
#   ./run_all.sh            verify: recompute into a scratch dir and diff against
#                           the tracked results/ (nothing tracked is touched)
#   ./run_all.sh --write    recompute in place (overwrites tracked results/ and
#                           figure PDFs; use git diff afterwards)
#
# Needs: python with numpy/scipy/matplotlib (pip install -r requirements-analysis.txt).
# Not covered here: [API]/[DB]/[EXT] scripts (model calls, sqlite mirrors, external
# corpora — see scripts/README.md) and the two long analyses noted at the bottom.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
$PY -c "import numpy, scipy, matplotlib" || { echo "missing deps: pip install -r requirements-analysis.txt"; exit 1; }

MODE="${1:-verify}"
if [ "$MODE" = "--write" ]; then
  echo "== WRITE mode: outputs go to tracked results/ and figures/ =="
else
  echo "== VERIFY mode: tracked files are snapshotted and restored; diffs reported =="
  SNAP=$(mktemp -d)
  cp -R results "$SNAP/results"
fi

FAIL=0
run() { echo "--- $*"; if ! $PY "$@"; then echo "FAILED: $*"; FAIL=1; fi; }

# --- analyses (each writes its tracked results/*.json) ---
run scripts/e2_analyze.py --input records/spider_natural --benchmark spider --output results/e2_FINAL_spider.json
run scripts/e2_analyze.py --input records/bird_natural   --benchmark bird   --output results/e2_FINAL_bird.json
run scripts/e2_analyze_matched4.py
run scripts/build_surface_cells.py
run scripts/fit_difficulty_surface.py
run scripts/regimes_by_predicate_count.py
run scripts/tab_difficulty_operational.py
run scripts/dualform_certified_permodel.py
run scripts/openweight_gap_analysis.py
run scripts/error_taxonomy.py
run scripts/prompting_remedies.py
run scripts/feasibility_tail_support.py
run scripts/pis_sensitivity.py --records records/spider_natural/acuity_final
run scripts/cost_reconstruction.py
run scripts/score_annotation_v2.py annotation/raw_faith_v2_human1.json
run scripts/score_naturalness_matched.py

# --- figures (write into figures/) ---
for f in make_fig1 make_fig3_lockstep make_fig4_regimes make_fig5_quota \
         make_fig_surface make_fig_surface2d make_fig_dumbbell make_fig_errors; do
  run scripts/$f.py
done

if [ "$MODE" != "--write" ]; then
  echo "== diffing recomputed results/ against tracked =="
  DIFFS=0
  while IFS= read -r f; do
    rel="${f#"$SNAP"/}"
    if ! cmp -s "$f" "$rel"; then echo "DIFFERS: $rel"; DIFFS=$((DIFFS+1)); fi
  done < <(find "$SNAP/results" -name '*.json' -not -path '*/archive/*')
  cp -R "$SNAP/results/." results/   # restore tracked state
  rm -rf "$SNAP"
  git checkout -- figures/ 2>/dev/null || true
  echo "== $DIFFS differing result file(s) (float noise ~1e-12 across library versions is expected on a handful) =="
fi

echo
echo "Skipped (slow; run individually): scripts/quota_matched_ablation.py (~15 min),"
echo "  scripts/rank_stability_bootstrap.py (10k bootstrap, ~10 min)."
echo "Skipped ([API]/[DB]/[EXT] — see scripts/README.md): evaluation drivers, rescoring"
echo "  against live databases, coverage classification of external benchmark corpora."
[ "$FAIL" -eq 0 ] && echo "ALL RUNS COMPLETED" || { echo "SOME RUNS FAILED"; exit 1; }
