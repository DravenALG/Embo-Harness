#!/usr/bin/env bash
# Install the simulator separately from the harness server. Run once per benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
runtime="$PWD/outputs/else/embo-harness/bench_setup"
data="${EMBO_BENCH_DATA:-/data/NTU_slab/draven/data}"
export HF_HOME="${HF_HOME:-/data/NTU_slab/draven/huggingface}"
mkdir -p "$runtime" "$data"
data=$(realpath "$data")

download() {
    local repo=$1 revision=$2 dest=$3
    shift 3
    uvx --from huggingface_hub hf download "$repo" --repo-type dataset --revision "$revision" \
        --local-dir "$data/$dest" --include "$@"
}

case "${1:-}" in
    libero|libero_pro)
        git submodule update --init third_party/LIBERO-PRO
        python_bin="${LIBERO_PYTHON:-$runtime/libero/bin/python}"
        if [[ ! -x "$python_bin" && -z "${LIBERO_PYTHON:-}" ]]; then
            uv venv --python 3.10 "$runtime/libero"
        fi
        uv pip install --python "$python_bin" 'numpy==1.26.4' 'robosuite==1.4.0' 'mujoco==3.2.3' \
            'opencv-python==4.11.0.86' 'bddl==1.0.1' 'gym==0.26.2' future easydict 'numba==0.61.2' \
            'scipy<1.16' matplotlib cloudpickle 'websockets>=15' msgpack pyyaml termcolor h5py imageio tqdm 'setuptools<81'
        uv pip install --python "$python_bin" --torch-backend cpu 'torch==2.6.0'
        if [[ "$1" == libero_pro ]]; then
            git submodule update --init third_party/pear
            download zhouxueyang/LIBERO-Pro c86fc3b8293185a6f373677018ff3e37f8391602 LIBERO-PRO \
                'bddl_files/libero_*/*' 'init_files/libero_*/*'
            checksums="$PWD/third_party/pear/scripts/install/sim/libero_pro/tasks.sha256"
            (cd "$data/LIBERO-PRO" && sha256sum --quiet --check "$checksums")
        fi
        ;;
    robodojo)
        git submodule update --init --recursive third_party/RoboDojo
        # The fork supplies the Isaac Sim environment. Keep its assets on the shared volume.
        download RoboDojo-Benchmark/RoboDojo 7289160159f99f9a65d3dc56921b053e14676326 RoboDojo 'Assets/**'
        x5="$data/RoboDojo/Assets/Robots/x5"
        python - "$data/RoboDojo" "$x5" <<'PY'
from pathlib import Path
import sys

root, robot = map(Path, sys.argv[1:])
target = robot / "curobo.yml"
target.write_text((robot / "curobo_tmp.yml").read_text().replace("${ASSETS_PATH}", str(root)))
assets = Path("third_party/RoboDojo/Assets")
if not assets.exists() and not assets.is_symlink():
    assets.symlink_to(root / "Assets", target_is_directory=True)
if assets.resolve() != root / "Assets":
    raise SystemExit(f"{assets} already points to another dataset")
PY
        ;;
    *) echo "Usage: bash scripts/prepare_benchmarks.sh libero|libero_pro|robodojo" >&2; exit 2 ;;
esac
