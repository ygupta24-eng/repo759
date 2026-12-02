#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_t2test
#SBATCH -o task2_test.out
#SBATCH -e task2_test.err
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 0-00:05:00

module load nvidia/cuda
nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task2
./task2 1000000 1024
./task2 1000003 1000