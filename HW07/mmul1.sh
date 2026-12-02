#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_mmul1
#SBATCH -o mmul1.out
#SBATCH -e mmul1.err
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 0-00:25:00

# 1f: HW02 serial mmul1. Small sizes first (to extrapolate), then n = 2^14
# with a 10-minute cap.
HW02=../HW02
g++ -O3 -std=c++17 -I$HW02 mmul1_run.cpp $HW02/matmul.cpp -o mmul1_run

for n in 1024 2048; do
  ./mmul1_run $n
done

timeout 600 ./mmul1_run 16384
if [ $? -eq 124 ]; then
  echo "n=16384: did not finish within 10 minutes (killed at 600 s)"
fi