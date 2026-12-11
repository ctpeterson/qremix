#!/bin/bash
# Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE.
#
# Run the benchmarks on CPU nodes, after building them. From the top of the
# repository, with the options that your cluster wants:
#
#   sbatch --account=PROJECT --partition=NAME benchmarks/machines/local/cluster-cpu.sh
#   sbatch ... --nodes=4 benchmarks/machines/local/cluster-cpu.sh \
#     "16.32.32.32 32.32.32.32" 1.2.2.2
#
# The arguments are lattices and a grid of ranks, two for each node.

#SBATCH --job-name=qremix-benchmarks
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --time=04:00:00

cd "${SLURM_SUBMIT_DIR:-.}" || exit

# The modules and paths that the programs were built with
source "${BENCHMARK_ENVIRONMENT:-$HOME/benchmarks/environment.sh}" || exit

lattices=${1:-16.16.16.32 32.32.32.32}
ranks=${2:-1.1.1.2}
python3 benchmarks/run.py benchmarks/machines/local/cluster-cpu.ini run \
  --lattice $lattices --ranks $ranks --threads "${SLURM_CPUS_PER_TASK:-16}" \
  --results "build/cluster-cpu/results-${SLURM_JOB_ID:-0}.jsonl"
