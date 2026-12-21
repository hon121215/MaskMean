#!/usr/bin/env bash
# Select the appropriate interpreter for each stage. All outputs belong to one run ID.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1
unset PYTHONHOME PYTHONPATH
action=${1:-first}
id=${2:-$action}
case "$action" in
  first|full|generate|evaluate|controls|measure|tables|audit) ;;
  *) echo "Usage: bash $0 first|full|generate|evaluate|controls|measure|tables|audit RUN_ID" >&2; exit 2 ;;
esac
if [[ ! $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || $# -gt 2 ]]; then
  echo "Use a simple run ID (letters, digits, dash, underscore)." >&2; exit 2
fi
out="$PWD/runs/$id"
root="$out/inputs"
vendor="$PWD/vendor"
py() {
  local envname=$1
  shift
  local interpreter="$vendor/env/$envname/bin/python"
  if [[ ! -x $interpreter ]]; then echo "Missing $interpreter. See scripts/setup.sh." >&2; exit 2; fi
  if [[ $envname == uem ]]; then
    TORCH_HOME="$vendor/torchcache-ue" "$interpreter" -m "$@"
  else
    "$interpreter" -m "$@"
  fi
}
stage() {
  local envname=$1
  shift
  py "$envname" paper.pipeline "$@" --root "$root" --vendor "$vendor" --out "$out"
}
# Keep input directories and generated scores separate. Never reuse the source caches.
begin() {
  local scope=$1
  if [[ -e $out || -L $out ]]; then
    echo "Run $id exists. Use a new ID or a stage command from docs/repeat.md." >&2; exit 2
  fi
  test -x "$vendor/env/rba/bin/python" || { echo "Missing RbA. Run setup.sh first." >&2; exit 2; }
  local envname
  local folders=(RoadAnomaly21)
  if [[ $scope == full ]]; then
    folders+=(RoadObsticle21 fs_static RoadAnomaly street_obstacle_sequences)
    for envname in uem pos flow; do
      test -x "$vendor/env/$envname/bin/python" || { echo "Missing $envname. Run setup.sh full." >&2; exit 2; }
    done
  fi
  if [[ $scope == full && ! -e $vendor/weights/open_clip_init.pt &&
        -f $vendor/weights/open_clip_model.safetensors ]]; then
    py pos paper.prepare_pos
  fi
  py sam paper.preflight "$scope"
  mkdir -p runs
  mkdir "$out" "$root"
  for folder in "${folders[@]}"; do ln -s "$PWD/data/$folder" "$root/$folder"; done
  echo "$scope" > "$out/scope.txt"
}
first() {
  begin first
  local at=(--root "$root" --dataset SMIYC_AT)
  py sam maskmean masks "${at[@]}" --weights "$vendor/weights" --masks h32
  py sam paper.check_masks "${at[@]}" --out "$out/masks.csv"
  py sam maskmean geometry "${at[@]}" --out "$out/geometry"
  py rba maskmean infer "${at[@]}" --vendor "$vendor" --provider rba
  py sam maskmean evaluate "${at[@]}" --provider rba --attribution --out "$out"
  cat "$out/metrics.csv"
}
generate() {
  begin full
  stage sam masks
  stage sam extra-masks
  stage rba mobile
  for model in m2a rba uno; do stage rba scores --provider "$model"; done
  stage uem scores --provider uem_dd
  stage rba guided
  stage pos transfer-scores --provider pos
  stage flow transfer-scores --provider flowclas
}
evaluate() {
  for task in primary sos distance risk figures; do stage sam "$task"; done
}
controls() {
  for task in controls intervals diagnostics; do stage sam "$task"; done
}
measure() {
  for model in m2a rba uno; do stage rba measure --provider "$model"; done
  stage uem measure --provider uem_dd
  stage rba measure-guided
}
if [[ $action != first && $action != generate && $action != full ]]; then
  if [[ ! -f $out/scope.txt || $(cat "$out/scope.txt") != full ]]; then
    echo "Expected an existing full run. Start with generate or full." >&2; exit 2
  fi
fi
case "$action" in
  first|generate|evaluate|controls|measure) "$action" ;;
  tables|audit) stage sam "$action" ;;
  full)
    generate
    evaluate
    controls
    measure
    stage sam tables
    # Audit last. Strict numerical differences do not prevent tables from being written.
    stage sam audit ;;
esac
echo "Completed $action in $out"
