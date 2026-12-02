# Edit for your cluster, then `source slurm/env.sh` is called by every job script.
# VENV: a Python >=3.10 environment with requirements.txt and `pip install -e .` done.
export VENV=${VENV:-$HOME/venvs/lgordnet}
export CSV=${CSV:-data/master_clean.csv}      # output of make_splits + check_leakage --write-clean
export RUNS=${RUNS:-runs}
export RES=${RES:-results}
source "$VENV/bin/activate"
