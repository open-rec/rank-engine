#!/usr/bin/env bash
# Run the current rank-engine and rec-algorithm sources with isolated test dependencies.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

mode=${RANK_TEST_DEVICE:-auto}
gpu=${CUDA_VISIBLE_DEVICES-0}
gpu=${gpu%%,*}
if [[ "$mode" == auto ]]; then
  mode=cpu
  if [[ -n "$gpu" && "$gpu" != -1 ]] &&
     indices=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null) &&
     [[ "$indices" =~ ^[0-9]+ ]]; then
    mode=cuda
    if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then gpu=${BASH_REMATCH[0]}; fi
  fi
fi

case "$mode" in
  cuda)
    if [[ -z "$gpu" || "$gpu" == -1 ]]; then
      echo 'CUDA was requested but CUDA_VISIBLE_DEVICES hides all GPUs.' >&2
      exit 2
    fi
    device=(--gpus "device=$gpu")
    image=openrec/rank-engine:test-cuda
    ;;
  cpu)
    device=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=)
    image=openrec/rank-engine:test
    ;;
  *)
    echo 'RANK_TEST_DEVICE must be auto, cpu or cuda.' >&2
    exit 2
    ;;
esac

# Keep the test build separate from the serving image used by a running cluster.
if [[ "${1:-}" == --build ]] || ! docker image inspect "$image" >/dev/null 2>&1; then
  if [[ "${1:-}" == --build ]]; then shift; fi
  # Match deploy/start.sh cluster --local on developer hosts and use PyPI in CI.
  case "${CI:-}" in
    true|1) index=https://pypi.org/simple ;;
    *) index=https://pypi.tuna.tsinghua.edu.cn/simple ;;
  esac
  index=${RANK_PIP_INDEX_URL:-$index}
  base=${RANK_TEST_BASE_IMAGE:-}
  if [[ -z "$base" ]]; then
    base=openrec/rank-engine:test-base
    args=(--build-context algorithm=../rec-algorithm --build-arg "PIP_INDEX_URL=$index")
    if [[ -n "${RANK_BASE_IMAGE:-}" ]]; then args+=(--build-arg RANK_BASE_IMAGE); fi
    docker build -f docker/Dockerfile "${args[@]}" -t "$base" .
  fi
  docker build -f docker/Dockerfile.test --build-arg "RANK_TEST_BASE_IMAGE=$base" \
    --build-arg "RANK_PIP_INDEX_URL=$index" -t "$image" .
fi

if [[ $# == 0 ]]; then set -- test; fi
printf 'Testing rank-engine with %s (%s)\n' "$mode" "$image"
if [[ "$mode" == cuda ]]; then printf 'Mounting host GPU %s\n' "$gpu"; fi
exec docker run --rm --network none "${device[@]}" \
  -e "RANK_TEST_DEVICE=$mode" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work:/rec-algorithm \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
  --mount "type=bind,src=$PWD,dst=/work,readonly" -w /work \
  --mount "type=bind,src=$PWD/../rec-algorithm,dst=/rec-algorithm,readonly" \
  --entrypoint python "$image" -m pytest -q -rs -p no:cacheprovider "$@"
