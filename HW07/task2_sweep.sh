#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_task2
#SBATCH -o task2_sweep.out
#SBATCH -e task2_sweep.err
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH -t 0-00:30:00

# 2b: time vs N for N = 2^10 .. 2^30, threads_per_block 1024 and 256.
# Writes task2_times.csv: N, ms_1024, ms_256
module load nvidia/cuda
nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task2

echo "N,ms_1024,ms_256" > task2_times.csv
for p in $(seq 10 30); do
  N=$((2**p))
  t1=$(./task2 $N 1024 | sed -n '2p')
  t2=$(./task2 $N 256 | sed -n '2p')
  echo "$N,$t1,$t2" >> task2_times.csv
  echo "N=2^$p done: $t1 $t2"
done

