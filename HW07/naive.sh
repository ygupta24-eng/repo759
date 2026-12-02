#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_naive
#SBATCH -o naive.out
#SBATCH -e naive.err
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -t 0-00:20:00

# 1e: naive (non-tiled) float matmul at n = 2^14, block_dim 8, 16, 32.
module load nvidia/cuda
nvcc naive.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o naive
for bd in 8 16 32; do
  echo "block_dim=$bd ms=$(./naive 16384 $bd | sed -n '3p')"
done