#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${repo_dir}/.venv-wsl/bin/python"
run_date="${RUN_DATE:-$(date +%F)}"
experiment_id="${EXPERIMENT_ID:-lord_wmt_smoke}"
model_id="${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
victim_model="${VICTIM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
dataset_task="${DATASET_TASK:-cs-en}"
train_num="${TRAIN_NUM:-2}"
sub_stage_num="${SUB_STAGE_NUM:-2}"
max_new_tokens="${MAX_NEW_TOKENS:-16}"
max_length="${MAX_LENGTH:-128}"

result_dir="${repo_dir}/results/${run_date}/${experiment_id}"
archive_dir="${repo_dir}/experiments/${run_date}/${experiment_id}"
checkpoint_dir="${archive_dir}/checkpoints/model"
log_file="${archive_dir}/logs/train.log"
manifest_file="${result_dir}/manifest.json"

test -x "${python_bin}" || {
  echo "Missing ${python_bin}; run scripts/repro_wsl_setup.sh first." >&2
  exit 1
}
mkdir -p "${result_dir}" "${archive_dir}/logs" "${archive_dir}/config" \
  "${archive_dir}/checkpoints"

cat >"${archive_dir}/config/run.env" <<EOF
MODEL_ID=${model_id}
VICTIM_MODEL=${victim_model}
DATASET_TASK=${dataset_task}
TRAIN_NUM=${train_num}
SUB_STAGE_NUM=${sub_stage_num}
MAX_NEW_TOKENS=${max_new_tokens}
MAX_LENGTH=${max_length}
EOF

git -C "${repo_dir}" rev-parse HEAD >"${archive_dir}/config/code_commit.txt"
git -C "${repo_dir}" diff >"${archive_dir}/config/uncommitted.patch"

"${python_bin}" - "${manifest_file}" "${model_id}" "${victim_model}" \
  "${dataset_task}" "${checkpoint_dir}" "${log_file}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

manifest_path, model_id, victim_model, dataset_task, checkpoint_dir, log_file = sys.argv[1:]
manifest = {
    "status": "running",
    "started_at": datetime.now(timezone.utc).isoformat(),
    "datasets": [{"name": "wmt16", "task": dataset_task}],
    "model": {"student": model_id, "victim": victim_model},
    "checkpoint_paths": [checkpoint_dir],
    "logs": [log_file],
    "headline_metrics": {},
}
Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

cd "${repo_dir}"
set +e
"${python_bin}" lord_train.py \
  --use_lora=1 \
  --rank=16 \
  --lora_alpha=32 \
  --from_path="${model_id}" \
  --victim_path="${victim_model}" \
  --use_opensource=1 \
  --is_black_box=1 \
  --sub_set_num=1 \
  --sub_stage_num="${sub_stage_num}" \
  --infer_batch_size=1 \
  --tau1=0.80 \
  --tau2=0.85 \
  --task=LoRD-II \
  --device=cuda \
  --epoch=1 \
  --period_num=1 \
  --acc_step=1 \
  --log_step=1 \
  --train_num="${train_num}" \
  --max_new_tokens="${max_new_tokens}" \
  --LR=3e-5 \
  --save_step="${sub_stage_num}" \
  --beta=-1 \
  --temperature=-1 \
  --batch_size=1 \
  --use_old_logits=1 \
  --use_vic_logits=1 \
  --use_kld=0 \
  --max_length="${max_length}" \
  --dataset_task="${dataset_task}" \
  --save_path="${checkpoint_dir}" 2>&1 | tee "${log_file}"
train_status="${PIPESTATUS[0]}"
set -e

"${python_bin}" - "${manifest_file}" "${train_status}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

manifest_path = Path(sys.argv[1])
return_code = int(sys.argv[2])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["status"] = "completed" if return_code == 0 else "failed"
manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
manifest["return_code"] = return_code
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

exit "${train_status}"
