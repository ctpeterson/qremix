#!/bin/bash
# Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE.
#
# Run the benchmarks on nodes with GPUs, after building them. From the top of
# the repository, with the options that your cluster wants:
#
#   sbatch --account=PROJECT --partition=NAME benchmarks/machines/local/cluster-gpu.sh
#   sbatch ... benchmarks/machines/local/cluster-gpu.sh 32.32.32.64 1.1.1.2
#
# The arguments are lattices and a grid of ranks, one for each GPU.

#SBATCH --job-name=qremix-benchmarks
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00

cd "${SLURM_SUBMIT_DIR:-.}" || exit

# The modules and paths that the programs were built with
source "${BENCHMARK_ENVIRONMENT:-$HOME/benchmarks/environment.sh}" || exit

lattices=${1:-16.16.16.16 32.32.32.32}
ranks=${2:-1.1.1.1 1.1.2.2}
python3 benchmarks/run.py benchmarks/machines/local/cluster-gpu.ini run --backend gpu \
  --lattice $lattices --ranks $ranks --threads "${SLURM_CPUS_PER_TASK:-8}" \
  --results "build/cluster-gpu/results-${SLURM_JOB_ID:-0}.jsonl"
