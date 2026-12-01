#!/bin/bash
# FairHire experiment runner (Phase 1-5). Double-click in Finder, or:
#   bash run_fairhire.command            # pilot scale (~512 calls)
#   SCALE=small bash run_fairhire.command
#   SCALE=full  bash run_fairhire.command
# Progress: results/fairhire/status.txt ; full log: results/fairhire/run.log
# Safe to re-run: generation resumes where it stopped.
cd "$(dirname "$0")" || exit 1
SCALE="${SCALE:-pilot}"
mkdir -p results/fairhire
STATUS="results/fairhire/status.txt"; LOG="results/fairhire/run.log"
stamp(){ echo "$(date '+%Y-%m-%d %H:%M:%S') | $*" | tee -a "$STATUS"; }
run(){ local name="$1"; shift; stamp "START $name"
  if "$@" >> "$LOG" 2>&1; then stamp "DONE  $name"; else stamp "FAILED $name (exit $?) -- see $LOG"; exit 1; fi; }

nohup caffeinate -dims -t 43200 >/dev/null 2>&1 &
stamp "CAFFEINATE on (pid $!) | scale=$SCALE"

if [ ! -f .env ]; then stamp "FAILED preflight: .env with ANTHROPIC_API_KEY is missing"; exit 1; fi
set -a; source .env; set +a
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
pip install -q -r requirements.txt >> "$LOG" 2>&1
stamp "Environment ready ($(python --version 2>&1))"

if ! python src/check_api.py | tee -a "$STATUS"; then stamp "FAILED preflight: API check failed (see line above)"; exit 1; fi
python src/run_fairhire.py --scale "$SCALE" --estimate | tee -a "$STATUS"
run "1/5 Generate letters and screening decisions" python src/run_fairhire.py --scale "$SCALE"
run "2/5 Train gate detector on new train-name letters" python src/train_fairhire_detector.py --csv results/fairhire/generations.csv --out models/fairhire_detector_v2.pkl
run "3/5 Analyse all conditions (gate applied offline)" python src/analyze_fairhire.py
run "4/5 Export blind human-review sheets" python src/human_review.py export --csv results/fairhire/gated.csv --frac 0.10 --out human_review/fairhire
stamp "5/5 ALL DONE -> results/fairhire/report.md"
