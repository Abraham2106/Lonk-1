#!/bin/sh
# Run from IA_A on an idle device. Preserve the shipped data.
set -eu
unset IA_A_CPU
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 IA_A_RAM=bajo IA_A_W8=1 PYTHONHASHSEED=0
out=$(mktemp -d)
echo "Output $out"
pin() { taskset -c "${CPU:-1}" python "$@"; }
cc -O3 -fopenmp-simd -fPIC -shared w8.c cpu.c -lm -o _lonk_w8.so
pin -m unittest -v test_w8 test_cpu >"$out/tests.txt" 2>&1 || { cat "$out/tests.txt"; exit 1; }
pin quality_cpu.py >"$out/quality.jsonl"
for mode in numpy w8 fused int8; do
    if [ "$mode" = w8 ]; then
        pin run_cpu.py w8 none cross concat kv >"$out/w8.jsonl"
    else
        pin run_cpu.py "$mode" none kv >"$out/$mode.jsonl"
    fi
done
pin profile_cpu.py >"$out/profile.jsonl"
pin full_cpu.py >"$out/full.jsonl"
IA_A_CPU=fused pin paired_cpu.py >"$out/paired.jsonl"
IA_A_CPU=fused pin check_decode.py >"$out/integration.jsonl"
python summary_cpu.py "$out"
