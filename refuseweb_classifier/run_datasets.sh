#!/bin/bash
DATASETS=(
  data/n_k_13_003.parquet
  data/n_k_13_005.parquet
  data/n_k_13_TVD_01.parquet
  data/n_k_65_003.parquet
  data/n_k_65_005.parquet
  data/n_k_65_TVD_01.parquet
)

for ds in "${DATASETS[@]}"; do
  if [[ ! -f "$ds" ]]; then
    echo "Missing, skipped: $ds"
    continue
  fi
  echo "=== Training on $ds ==="
  sbatch run_sbatch.sh "$ds" 
#   bash run_sbatch.sh "$ds" 
#   echo "run_sbatch.sh $ds" 
done