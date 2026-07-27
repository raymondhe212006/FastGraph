#!/bin/bash
#SBATCH --job-name=gpu_bench
#SBATCH --partition=work
#SBATCH --gres=mps:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=7:00:00
#SBATCH --output=logs/gpu_bench_%j.out
#SBATCH --error=logs/gpu_bench_%j.err

set -eo pipefail

cd ~/private/FGTest/FastGraph-Plotting/Performance-Files

export CLIC_DATA_DIR=~/private/FGTest/FastGraph-Plotting/workspace/data

set +u
source /home/export/rhe2/miniconda3/etc/profile.d/conda.sh
conda activate fast
set -u

python generate_gpu_performance_data.py