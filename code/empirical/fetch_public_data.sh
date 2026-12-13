#!/usr/bin/env bash
# Download the public files used by the survey test and the cross-country filter.
# Usage: bash code/empirical/fetch_public_data.sh <dir>
# Creates <dir>/spf, <dir>/mich and <dir>/intl. Nothing here needs an API key.
# The Michigan distribution table (Table 32, monthly) has a per-download key:
# get it by hand from https://data.sca.isr.umich.edu/tables.php and save it as
# <dir>/mich/t32_RB.xls.
set -euo pipefail
d="${1:?target directory}"
mkdir -p "$d/spf" "$d/mich" "$d/intl"
ua="Mozilla/5.0 (research script)"
spf="https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/data-files/files"
for f in individual_cpi median_cpi_level median_cpi10_level; do
  curl -sS -L -A "$ua" -o "$d/spf/$f.xlsx" "$spf/$f.xlsx"
done
curl -sS -L -A "$ua" -o "$d/mich/tbmpx1px5.csv" "https://www.sca.isr.umich.edu/files/tbmpx1px5.csv"
for c in US JP DE GB IT KR IL CL MX BR TR AR; do
  curl -sS -L -A "$ua" -o "$d/intl/bis_$c.csv" \
    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_LONG_CPI/1.0/M.$c.628?format=csv"
done
