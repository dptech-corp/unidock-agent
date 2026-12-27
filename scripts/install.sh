#!/usr/bin/env bash
# Create a conda env with unidock-agent installed (README installation steps 1-3), then check it starts.
#
#   bash scripts/install.sh [--name NAME] [--profile cpu|gpu|rtx4090]
#
#   --name NAME      new conda env (default unidock-agent, or ud2-4090 for rtx4090)
#   --profile cpu    CPU engine (default)
#   --profile gpu    CUDA engine (Linux, NVIDIA GPU)
#   --profile rtx4090  sm_89 engine with system nvcc 12.0 and CUDA molgrid for CNN rescoring
#
# UD2_CHANNEL selects the Uni-Dock2 package channel (rtx4090 defaults to Baymax).
set -euo pipefail

NAME=
PROFILE=cpu
while [ $# -gt 0 ]; do
    case $1 in
        --name) NAME=$2; shift 2 ;;
        --profile) PROFILE=$2; shift 2 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
case "$PROFILE" in
    rtx4090)
        NAME=${NAME:-ud2-4090}
        UD2_CHANNEL=${UD2_CHANNEL:-http://quetz.dp.tech:8088/get/baymax}
        [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || die "rtx4090 requires Linux x86-64"
        NVCC=${CUDACXX:-/usr/bin/nvcc}
        [ -x "$NVCC" ] && "$NVCC" --version | grep -q 'release 12\.0,' \
            || die "rtx4090 requires the CUDA 12.0 toolkit; set CUDACXX to its nvcc executable"
        ;;
    cpu|gpu) NAME=${NAME:-unidock-agent} ;;
    *) die "--profile must be cpu, gpu or rtx4090" ;;
esac
[ -n "${UD2_CHANNEL:-}" ] || die "set UD2_CHANNEL to the Uni-Dock2 conda channel"
command -v conda >/dev/null || die "conda not found on PATH"
if conda env list | awk '{print $1}' | grep -qx "$NAME"; then die "conda env $NAME already exists; pick another --name"; fi
SRC=$(cd "$(dirname "$0")/.." && pwd)

PKGS=(python=3.10 pyyaml pydantic pathos numpy scipy pandas networkx rdkit mdanalysis pdbfixer openmm
      msys_viparr_lpsolve55 ambertools_stable cmake scikit-build-core pybind11 setuptools-scm pip)
ENGINE_FLAGS=()
CHANNELS=(-c "$UD2_CHANNEL" -c conda-forge)
if [ "$PROFILE" = rtx4090 ]; then
    CHANNELS=(-c conda-forge -c "$UD2_CHANNEL" -c anaconda --no-channel-priority)
    PKGS+=(cuda-version=12.8 'pytorch=2.9.1=gpu_cuda128*' 'libtorch=2.9.1=gpu_cuda128*'
           '_openmp_mutex=5.1=1_gnu' 'molgrid=0.5.5=cuda*' openbabel=3.1 triton cuda-cudart-dev=12.8)
    ENGINE_FLAGS+=(-C cmake.define.USE_CUDA=ON -C cmake.define.CMAKE_CUDA_ARCHITECTURES=89
                   -C "cmake.define.CMAKE_CUDA_COMPILER=$NVCC" -C cmake.define.BUILD_TEST=OFF)
elif [ "$PROFILE" = gpu ]; then
    PKGS+=(pytorch cuda-version=12.9 cuda-nvcc cuda-cudart-dev libcurand-dev)
    ENGINE_FLAGS+=(-C cmake.define.USE_CUDA=ON)
elif [ "$(uname -s)" = Linux ]; then
    PKGS+=("pytorch=*=cpu*")
else
    PKGS+=(pytorch)
fi
# the bundled SQLite calls dlclose, and libdl is a separate library before glibc 2.34
GLIBC=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)
if [ -n "$GLIBC" ] && [ "$(printf '%s\n' 2.34 "$GLIBC" | sort -V | head -1)" != 2.34 ]; then
    ENGINE_FLAGS+=(-C cmake.define.CMAKE_CXX_STANDARD_LIBRARIES=-ldl)
fi

in_env() { conda run -n "$NAME" --no-capture-output "$@"; }

echo "[1/4] conda create -n $NAME (profile $PROFILE)"
conda create -y -n "$NAME" --override-channels "${CHANNELS[@]}" --no-repodata-use-zst "${PKGS[@]}"

echo "[2/4] build and install the engine"
if [ "$PROFILE" = rtx4090 ]; then
    # The 12.8 runtime also installs CUDA tools. Keep them out of the 12.0 compiler's PATH.
    ENV_PYTHON=$(in_env python -c 'import sys; print(sys.executable)')
    ENGINE_PIP=(env -i "HOME=$HOME" PATH=/usr/bin:/bin "$ENV_PYTHON" -m pip)
else
    ENGINE_PIP=(in_env pip)
fi
"${ENGINE_PIP[@]}" install --no-deps --no-build-isolation "$SRC/unidock/unidock_engine" "${ENGINE_FLAGS[@]+"${ENGINE_FLAGS[@]}"}"

echo "[3/4] install unidock_processing"
in_env pip install --no-deps --no-build-isolation "$SRC"

echo "[4/4] check"
if [ "$PROFILE" = rtx4090 ]; then
    in_env python -I - <<'PY'
import os, sys, sysconfig
from pathlib import Path
packages = Path(sysconfig.get_path("purelib"))
bin_dir = Path(sys.prefix) / "bin"
engine = packages / "unidock_engine/api/python/bin/ud2"
(bin_dir / "ud2").symlink_to(os.path.relpath(engine, bin_dir))
sys.path.insert(0, str(packages / "unidock_processing/cnn_rescore"))
from rescore import Scorer
scorer = Scorer("cuda:0")
score = scorer.score([(2., 0., 0.)], [2], [([(0., 0., 0.)], [2])]).item()
assert 0 <= score <= 1, score
print(f"Five-model CNN smoke test passed (gridder={scorer.gridder_name}, backend={scorer.backend})")
PY
    in_env ud2 --version
else
    UD2BIN=$(in_env python -c "import sysconfig, os; print(os.path.join(sysconfig.get_paths()['purelib'], 'unidock_engine/api/python/bin'))")
    in_env "$UD2BIN/ud2" --version
fi
in_env unidock2 docking --help >/dev/null

echo
echo "Installed. To use it:"
echo "  conda activate $NAME"
if [ "$PROFILE" = rtx4090 ]; then
    echo "  unidock2 docking -cf config.yaml --cnn_rescore"
else
    echo "  export PATH=\"$UD2BIN:\$PATH\""
fi
