#!/usr/bin/env bash
set -euo pipefail
cp /solution/plate_potency.py /app/plate_potency.py
python /app/plate_potency.py --indir /app/data --outdir /app/out
