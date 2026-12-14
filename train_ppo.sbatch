#!/bin/bash
# Train PPO on one GPU.
#
#   sbatch train_ppo.sbatch curriculum            # levels 1 -> 6
#   sbatch train_ppo.sbatch level6                # level 6 only
#   sbatch train_ppo.sbatch curriculum --seed 1 --total-steps 3000000
#
# Submit from the repository folder. Results go to runs/<mode>_seed<seed>/.
#SBATCH --job-name=stealth-ppo
#SBATCH --partition=teaching
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
MODE=${1:?usage: sbatch train_ppo.sbatch <curriculum|level6> [train options]}
shift

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
.venv/bin/python -m ppo.train --mode "$MODE" "$@"
