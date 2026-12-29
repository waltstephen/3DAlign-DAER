#!/usr/bin/env bash
# OpenShape-PointBERT, OpenShape-SparseConv and ULIP-2: zero-shot classification (Table 1) with the official model
# code and checkpoints, then the few-shot linear probe (fixed queries, 10 seeds) on their Objaverse-LVIS embeddings.
#   bash baselines/openshape_ulip2/run.sh setup        # environment $DAER_WORK/envs/openshape, code, weights
#   bash baselines/openshape_ulip2/run.sh openshape_pointbert|openshape_sparseconv|ulip2 [zeroshot] [fewshot]
# -> $DAER_RESULTS/baselines/<tag>/{zeroshot,fewshot}/
# Environment: Python 3.10, torch 2.4.1 + CUDA 12.4 (newest torch with a DGL build), DGL 2.4.0 (OpenShape's FPS),
# pointnet2_ops (ULIP-2 FPS) and MinkowskiEngine 0.5.4 (OpenShape-SparseConv), both compiled here
# (CUDA_HOME, TORCH_CUDA_ARCH_LIST; default 8.0 = A100).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
E=$ENVS/openshape
BL=$ENVS/openshape_blas
GC=$ENVS/openshape_gcc10
P=$E/bin/python
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0}
OPENSHAPE_COMMIT=abe5aa42b7c99c037c286ad54313f695a114bf0d
ULIP_COMMIT=95d480fe2b16c06d0558c60b5cfea981b4cdc8eb
P2OPS_COMMIT=b5ceb6d9ca0467ea34beb81023f96ee82228f626
ME_COMMIT=02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
W=$BW/openshape_ulip2
CLIP=$W/openclip-bigg/open_clip_pytorch_model.bin
declare -A CKPT=([openshape_pointbert]=$W/openshape-pointbert-vitg14-rgb/model.pt
                 [openshape_sparseconv]=$W/openshape-spconv-all/model.pt
                 [ulip2]=$W/ulip2/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt)
declare -A REPO=([openshape_pointbert]=OpenShape_code [openshape_sparseconv]=OpenShape_code [ulip2]=ULIP)

setup_env() {
  [ -e "$E/.ok" ] && return 0
  [ -x "$P" ] || micromamba create -q -y -p "$E" -c conda-forge python=3.10 pip
  "$P" -m pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  "$P" -m pip install -q torch==2.4.1 torchvision==0.19.1 -r "$ROOT/requirements.txt" "numpy<2" open_clip_torch \
    timm einops torch_redstone omegaconf easydict pyyaml ninja pytorch-lightning==2.4.0 termcolor scipy setuptools \
    wheel torchdata==0.8.0 pydantic pandas networkx psutil requests tqdm   # the last six: DGL's dependencies
  # DGL for torch 2.4 / CUDA 12.4 / Python 3.10: the dglteam conda build, package files copied into the env
  local dg=$ENVS/openshape_dgl
  fetch https://conda.anaconda.org/dglteam/label/th24_cu124/linux-64/dgl-2.4.0.th24.cu124-py310_0.tar.bz2 "$dg/dgl.tar.bz2"
  "$P" -c "import sys, tarfile; t = tarfile.open(sys.argv[1]); t.extractall(sys.argv[2], members=[m for m in t.getmembers() if m.name.startswith('lib/python3.10/site-packages/')])" \
    "$dg/dgl.tar.bz2" "$dg"
  cp -r "$dg"/lib/python3.10/site-packages/* "$E/lib/python3.10/site-packages/"
  "$P" -c "import torch, dgl, open_clip; print(torch.__version__, dgl.__version__, open_clip.__version__)"
  touch "$E/.ok"
}

setup_pointnet2_ops() {
  "$P" -c "import pointnet2_ops" 2>/dev/null && return 0
  local d=$REPOS/Pointnet2_PyTorch
  clone_at erikwijmans/Pointnet2_PyTorch $P2OPS_COMMIT "$d"
  sed -i "s/os.environ\[\"TORCH_CUDA_ARCH_LIST\"\] = .*/os.environ[\"TORCH_CUDA_ARCH_LIST\"] = \"$TORCH_CUDA_ARCH_LIST\"/" \
    "$d/pointnet2_ops_lib/setup.py"
  PATH=$E/bin:$CUDA_HOME/bin:$PATH "$P" -m pip install --no-build-isolation "$d/pointnet2_ops_lib"
}

setup_minkowski() {
  LD_LIBRARY_PATH=$BL/lib "$P" -c "import MinkowskiEngine" 2>/dev/null && return 0
  # OpenBLAS (CPU kernels) and a gcc 10 host compiler from conda-forge in private prefixes
  [ -e "$BL/include/cblas.h" ] || micromamba create -y -q -p "$BL" -c conda-forge openblas
  [ -e "$BL/lib/libopenblas.so" ] || ln -sf "$(ls "$BL"/lib/libopenblas*.so.* | head -1)" "$BL/lib/libopenblas.so"
  [ -x "$GC/bin/x86_64-conda-linux-gnu-g++" ] || micromamba create -y -q -p "$GC" -c conda-forge gcc_linux-64=10 gxx_linux-64=10
  # nvcc + libstdc++: the unqualified __to_address(...) of shared_ptr_base.h also finds cuda::std::__to_address
  sed -i 's/auto __raw = __to_address(__r.get());/auto __raw = std::__to_address(__r.get());/' \
    "$GC"/x86_64-conda-linux-gnu/include/c++/10.*/bits/shared_ptr_base.h
  local d=$REPOS/MinkowskiEngine
  rm -rf "$d"
  clone_at NVIDIA/MinkowskiEngine $ME_COMMIT "$d"
  # CUDA 12 / thrust 2: explicit thrust includes
  sed -i '1i #include <thrust/execution_policy.h>' "$d/src/3rdparty/concurrent_unordered_map.cuh" "$d/src/convolution_kernel.cuh"
  sed -i '1i #include <thrust/execution_policy.h>\n#include <thrust/unique.h>\n#include <thrust/remove.h>' "$d/src/coordinate_map_gpu.cu"
  sed -i '1i #include <thrust/execution_policy.h>\n#include <thrust/reduce.h>\n#include <thrust/sort.h>' "$d/src/spmm.cu"
  # the bundled cudf nvtx3.hpp clashes with CUDA 12's nvtx3; its only use is one NVTX profiling range marker
  sed -i 's|#include <cudf/detail/nvtx/ranges.hpp>|#define CUDF_FUNC_RANGE() /* NVTX profiling marker */|' \
    "$d/src/3rdparty/concurrent_unordered_map.cuh"
  sed -i 's/-std=c++14/-std=c++17/g' "$d/setup.py"          # torch >= 2.1 headers need C++17
  (cd "$d" && CC=$GC/bin/x86_64-conda-linux-gnu-gcc CXX=$GC/bin/x86_64-conda-linux-gnu-g++ \
    LIBRARY_PATH=$BL/lib LDFLAGS="-L$BL/lib -Wl,-rpath,$BL/lib" \
    NVCC_PREPEND_FLAGS="-ccbin $GC/bin/x86_64-conda-linux-gnu-g++" PATH=$E/bin:$CUDA_HOME/bin:$PATH \
    "$P" setup.py bdist_wheel -d "$d/dist" --blas=openblas --blas_include_dirs="$BL/include" \
    --blas_library_dirs="$BL/lib" --force_cuda > "$ENVS/openshape_me_build.log" 2>&1)
  "$P" -m pip install "$d"/dist/[Mm]inkowski[Ee]ngine-*.whl
  LD_LIBRARY_PATH=$BL/lib "$P" -c "import MinkowskiEngine as ME; print('MinkowskiEngine', ME.__version__)"
}

setup() {
  setup_env
  setup_pointnet2_ops
  setup_minkowski
  clone_at Colin97/OpenShape_code $OPENSHAPE_COMMIT "$REPOS/OpenShape_code"
  clone_at salesforce/ULIP $ULIP_COMMIT "$REPOS/ULIP"
  hf_file OpenShape/openshape-pointbert-vitg14-rgb model.pt "${CKPT[openshape_pointbert]}"
  hf_file OpenShape/openshape-spconv-all model.pt "${CKPT[openshape_sparseconv]}"
  hf_file SFXX/ulip "ULIP-2/pretrained_models/$(basename "${CKPT[ulip2]}")" "${CKPT[ulip2]}" dataset
  hf_file laion/CLIP-ViT-bigG-14-laion2B-39B-b160k open_clip_pytorch_model.bin "$CLIP"
  log "setup done"
}

ARG=${1:?setup | openshape_pointbert | openshape_sparseconv | ulip2}
shift
if [ "$ARG" = setup ]; then
  setup
  exit 0
fi
[ -n "${CKPT[$ARG]:-}" ] || { echo "unknown model $ARG" >&2; exit 2; }
O=$DAER_RESULTS/baselines/$ARG
EMB=$DAER_WORK/emb/$ARG/zeroshot
cd "$ROOT"
for st in ${*:-zeroshot fewshot}; do
  log "$ARG $st"
  case $st in
    zeroshot)
      LD_LIBRARY_PATH=$BL/lib:${LD_LIBRARY_PATH:-} "$P" "$HERE/zeroshot.py" --model "$ARG" --repo "$REPOS/${REPO[$ARG]}" \
        --ckpt "${CKPT[$ARG]}" --clip-weights "$CLIP" --data-root "$TEST_SETS" --out-dir "$O/zeroshot" --emb-dir "$EMB" ;;
    fewshot)
      "$PY" scripts/eval_fewshot.py --emb "$EMB/lvis.npy" --labels "$O/zeroshot/lvis.labels.npy" \
        --out "$O/fewshot/fewshot.json" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
