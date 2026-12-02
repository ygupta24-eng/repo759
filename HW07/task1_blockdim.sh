#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_bd
#SBATCH -o task1_blockdim.out
#SBATCH -e task1_blockdim.err
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -t 0-00:30:00

# 1c: which block_dim is fastest at n = 2^14.
# Writes task1_blockdim.csv: block_dim, int_ms, float_ms, double_ms
module load nvidia/cuda
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task1

echo "block_dim,int_ms,float_ms,double_ms" > task1_blockdim.csv
for bd in 4 8 16 32; do
  out=$(./task1 16384 $bd)
  t=$(echo "$out" | sed -n '3p;6p;9p' | paste -sd, -)
  echo "$bd,$t" >> task1_blockdim.csv
  echo "block_dim=$bd done: $t"
done