#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J hw07_test
#SBATCH -o task1_test.out
#SBATCH -e task1_test.err
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH -t 0-00:05:00

module load nvidia/cuda
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std c++17 -o task1
./task1 1025 16