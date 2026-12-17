#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=l40s:1
#SBATCH --mem-per-gpu=16GB
#SBATCH --cpus-per-task=4
# #SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=jobs_log/downsampling/downsampling_job_%j.out
#SBATCH --error=jobs_log/downsampling/downsampling_job_%j.err

# Exit on error
set -e

# Echo time and hostname into log
echo "Date:     $(date)"
echo "Hostname: $(hostname)"
python train_safety_classifier.py --split_dir splits --resume --train_file $1
