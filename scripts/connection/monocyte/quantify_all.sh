#!/usr/bin/env bash
# Quantify all monocyte samples with salmon k=31, driven by the manifest.
#
# WHY salmon k=31 AND NOT THE ALTERNATIVES (D590, measured on 5 samples spanning both batches):
#   salmon k=31   374s/sample   6.3 MB out    <- chosen
#   salmon k=23   429s/sample   6.3 MB out    slower AND maps worse
#   kallisto      900s/sample    20 MB out
#   STAR+fc       953s/sample   2.8 GB out    -> 1.7 TB across 615 samples, for alignments
#                                                this analysis never uses
# k=31 also maps BETTER than k=23 on every test sample, and the gap is FIVE TIMES LARGER on the 50 bp
# reads (+2.16 vs +0.43 points). The intuition that shorter reads need a shorter k is wrong here: a
# shorter k yields more spurious multi-mapping which selective alignment then discards.
#
# WHY THE MANIFEST DRIVES THIS AND NOT A GLOB. Four facts about this dataset are invisible from the
# file listing and each one silently corrupts a naive run:
#   - one sample spans up to 3 file pairs across flowcells and lanes, so all pairs go to salmon TOGETHER
#     (317 samples have 1 pair, 71 have 2, 227 have 3)
#   - two sequencing batches with different read lengths, 50 bp NovaSeq and 76 bp HiSeq
#   - Sample_615 (BC15_Control) is a TECHNICAL CONTROL, not a donor
#   - batch is confounded with cohort membership, cognition, alive/deceased status and even mapping
#     rate, which is why every design is single-platform
#
# OUTPUT LOCATION. `outputs/` is this project's convention for derived artifacts and is persistent,
# unlike a scratch directory. It is gitignored by design. The INDEX is a different matter: it is a
# durable reference artifact built from GENCODE v44 plus GRCh38 and should be published to
# `__datasets/__processed/_reference` via castore before any production run scores against it (D573).
#
# RESUMABLE. A sample whose `quant.sf` already exists is skipped, so an interrupted run resumes without
# recomputing. Nothing is overwritten silently.
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

IDX="${IDX:-.scratchpad/monocyte/bench/idx/salmon_k31}"
MANIFEST="${MANIFEST:-outputs/canonical/monocyte/sample_manifest.csv}"
FQ=/host/milan/tank/Joon/__datasets/ROSMAP/blood_monocyte_rnaseq/dejager_cd14_fastq
OUT="${OUT:-outputs/monocyte_quant}"
SALMON=/host/milan/tank/Joon/__external_programs/rnaseq_quant/salmon-latest_linux_x86_64/bin/salmon
THREADS="${THREADS:-12}"
JOBS="${JOBS:-4}"                 # 4 x 12 = 48 of 64 cores, leaving headroom for the GPU chain
LOG="$OUT/_logs"
mkdir -p "$OUT" "$LOG"
say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

[ -d "$IDX" ]      || { say "FATAL: index not found at $IDX"; exit 1; }
[ -f "$MANIFEST" ] || { say "FATAL: manifest not found at $MANIFEST"; exit 1; }
[ -x "$SALMON" ]   || { say "FATAL: salmon not executable at $SALMON"; exit 1; }

# ---- build the work list: QUANTIFY EVERY SAMPLE THAT HAS A USABLE FILE PAIR.
#
# QUANTIFICATION IS NOT AN ANALYSIS DECISION, and conflating the two was the error in this script's
# first draft, which skipped every `excluded_*` role. That would have made two kinds of data
# permanently unavailable to buy about twelve minutes of compute:
#   - the 6 batch-A in-cohort samples, legitimate donor data held out of the PRIMARY design only to
#     keep the platform confound out of it, and exactly what a sensitivity analysis would ask for
#   - Sample_615, the technical control, whose quantification is a USEFUL QC reference precisely
#     BECAUSE it is not a donor: it is the one sample whose expression profile has no biology to
#     explain, so it bounds what the pipeline produces from a non-donor input
# `analysis_role` governs which ARM a sample enters. It does not govern whether it gets counted.
# Filtering happens at analysis time, off the manifest, where it is visible and reversible.
#
# The only exclusion applied here is a missing or unpaired FASTQ, which is a fact about the data
# rather than a choice about the design.
WORK="$LOG/worklist.tsv"
/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python - "$MANIFEST" > "$WORK" <<'PY'
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    if not r["r1_files"] or not r["r2_files"]:
        continue                    # no usable pair: a data fact, not a design choice
    print(f"{r['sample']}\t{r['batch']}\t{r['analysis_role']}\t{r['r1_files']}\t{r['r2_files']}")
PY
N=$(wc -l < "$WORK")
say "work list: $N samples (every sample with a usable pair; roles ride along for analysis-time filtering)"

quant_one(){
  local samp=$1 batch=$2 role=$3 r1csv=$4 r2csv=$5
  local dest="$OUT/$samp"
  if [ -s "$dest/quant.sf" ]; then echo "SKIP $samp (already quantified)"; return 0; fi
  local R1 R2
  R1=$(echo "$r1csv" | tr ';' '\n' | sed "s#^#$FQ/#" | tr '\n' ' ')
  R2=$(echo "$r2csv" | tr ';' '\n' | sed "s#^#$FQ/#" | tr '\n' ' ')
  # -l A lets salmon infer the library type per sample, which matters because the two batches differ.
  # --validateMappings is selective alignment, the mode the decoy-aware index is built for.
  "$SALMON" quant -i "$IDX" -l A -1 $R1 -2 $R2 --validateMappings \
      -p "$THREADS" -o "$dest" > "$LOG/$samp.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -s "$dest/quant.sf" ]; then
    echo "FAIL $samp rc=$rc (see $LOG/$samp.log)"; return 1
  fi
  local pm
  pm=$(grep -o '"percent_mapped": [0-9.]*' "$dest/aux_info/meta_info.json" 2>/dev/null | head -1 | awk '{print $2}')
  # Mapping rate is recorded per sample rather than only echoed, because it is confounded with batch
  # (50 bp vs 76 bp) and is therefore a QC covariate the analysis needs, not just progress output.
  printf '%s\t%s\t%s\t%s\n' "$samp" "$batch" "$role" "${pm:-NA}" >> "$LOG/mapping_rates.tsv"
  echo "OK   $samp batch=$batch role=$role mapped=${pm:-NA}%"
}
export -f quant_one; export IDX OUT FQ SALMON THREADS LOG

# GUARD: EVERY VARIABLE quant_one READS MUST SURVIVE INTO A CHILD SHELL.
#
# This exists because of a real failure, not a hypothetical one. The first production launch failed
# 345 samples in twenty seconds, every one of them with `### [ index ] => {  }` in its salmon log:
# `IDX` was read inside quant_one and missing from the export list above. It did not raise an
# unbound-variable error even though this script sets `-u`, because `xargs ... bash -c` starts a
# FRESH shell that does not inherit `-u`, so `-i "$IDX"` quietly became `-i ""`.
#
# The defect therefore lives ONLY in the child environment, which is why the check runs in a child
# shell rather than testing these names here: testing them in THIS shell would pass whether or not
# they were exported, so it would be a guard that cannot fail on its own defect. `env -i` strips the
# environment down to exactly what was exported, which is what xargs' children actually get.
REQUIRED_IN_CHILD="IDX OUT FQ SALMON THREADS LOG"
for v in $REQUIRED_IN_CHILD; do
  env | grep -q "^${v}=" || { say "FATAL: \$$v is used by quant_one but never exported."; exit 1; }
  val=$(bash -c "printf '%s' \"\${$v:-}\"")
  [ -n "$val" ] || { say "FATAL: \$$v reaches a child shell EMPTY, so salmon would be run with a blank argument."; exit 1; }
done
say "child-env guard: all of [$REQUIRED_IN_CHILD] survive into a subshell"

# One header, written once. Each worker appends a single short line, and a write under 4096 bytes to
# a file opened O_APPEND is atomic on Linux, so concurrent workers cannot interleave a row.
[ -s "$LOG/mapping_rates.tsv" ] || printf 'sample\tbatch\tanalysis_role\tpercent_mapped\n' > "$LOG/mapping_rates.tsv"

say "quantifying with $JOBS concurrent jobs x $THREADS threads"
# xargs rather than GNU parallel: it is present everywhere and the concurrency cap is explicit.
tr '\t' ' ' < "$WORK" | xargs -P "$JOBS" -L1 bash -c 'quant_one "$@"' _ | tee "$LOG/progress.log"

# `grep -c` PRINTS 0 and EXITS 1 when there are no matches, so the common `|| echo 0` idiom appends a
# SECOND zero and the variable becomes the two-line string "0\n0". That then fails `[ "$bad" -gt 0 ]`
# with "integer expression expected", which is what this script did on its own successful completion.
# Capturing first and defaulting handles both no-match (grep prints 0) and missing-file (prints nothing).
count_lines(){ local n; n=$(grep -c "$1" "$LOG/progress.log" 2>/dev/null); printf '%s' "${n:-0}"; }
ok=$(count_lines '^OK')
sk=$(count_lines '^SKIP')
bad=$(count_lines '^FAIL')
say "DONE  ok=$ok skipped=$sk FAILED=$bad  of $N"
[ "$bad" -gt 0 ] && { say "failures:"; grep '^FAIL' "$LOG/progress.log"; }
say "outputs in $OUT ; per-sample quant.sf plus aux_info/meta_info.json carrying percent_mapped"
