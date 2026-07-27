#!/bin/bash
#SBATCH --job-name=build_env
#SBATCH --partition=work
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/build_env_%j.out
#SBATCH --error=logs/build_env_%j.err

set -euo pipefail

cd ~/private/FGTest/FastGraph-Plotting
source /home/export/rhe2/miniconda3/etc/profile.d/conda.sh
conda env create -f environmentGPU.yml