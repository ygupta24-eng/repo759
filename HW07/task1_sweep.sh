#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_task1
#SBATCH -o task1_sweep.out
#SBATCH -e task1_sweep.err
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -t 0-00:30:00

# 1b: time vs n for n = 2^5 .. 2^14, block_dim 16.
# Writes task1_times.csv: n, int_ms, float_ms, double_ms
module load nvidia/cuda
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task1

echo "n,int_ms,float_ms,double_ms" > task1_times.csv
for p in $(seq 5 14); do
  n=$((2**p))
  out=$(./task1 $n 16)
  t=$(echo "$out" | sed -n '3p;6p;9p' | paste -sd, -)
  echo "$n,$t" >> task1_times.csv
  echo "n=$n done: $t"
done