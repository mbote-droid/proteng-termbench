#!/usr/bin/env bash
set -euo pipefail
cp /solution/lattice_contacts.py /app/lattice_contacts.py
python /app/lattice_contacts.py --indir /app/data --outdir /app/out
