#!/usr/bin/env bash
# AsymLLM local benchmark harness (single machine = master + worker).
# Produces real tokens/s for equal vs asymmetric head splits, in a
# homogeneous case (both nodes idle) and a heterogeneous case (worker
# pinned to a CPU-contended core, which is the scenario AsymLLM targets).
set -u
cd "$(dirname "$0")"

MODEL=../models/qwen3_0.6b_q40/dllama_model_qwen3_0.6b_q40.m
TOK=../models/qwen3_0.6b_q40/dllama_tokenizer_qwen3_0.6b_q40.t
PROMPT="The future of distributed computing is"
STEPS=48
MAXSEQ=1024
PORT=9999

cleanup() { pkill -9 -f 'dllama worker' 2>/dev/null; pkill -9 -f 'asym_hog' 2>/dev/null; sleep 1; }
hog() { for i in $(seq 1 "$2"); do taskset -c "$1" bash -c 'export PS1=asym_hog; while :; do :; done' & done; }

wait_port() { for _ in $(seq 1 20); do ss -tlnp 2>/dev/null | grep -q ":$PORT "; if [ $? -eq 0 ]; then return 0; fi; sleep 0.3; done; return 1; }

run() {
  # $1 label  $2 worker_taskset(or "")  $3 root_taskset(or "")  $4 worker_threads  $5 root_threads  $6 extra_root_args
  local label="$1" wcpu="$2" rcpu="$3" wt="$4" rt="$5" extra="$6"
  cleanup
  if [ -n "$wcpu" ]; then taskset -c "$wcpu" ./dllama worker --port $PORT --nthreads "$wt" >/tmp/bw.log 2>&1 &
  else ./dllama worker --port $PORT --nthreads "$wt" >/tmp/bw.log 2>&1 & fi
  wait_port || { echo "$label: worker failed"; return 1; }
  local rcmd=(./dllama inference --model "$MODEL" --tokenizer "$TOK" --buffer-float-type q80 \
    --workers 127.0.0.1:$PORT --nthreads "$rt" --steps "$STEPS" --temperature 0.0 --max-seq-len "$MAXSEQ" --prompt "$PROMPT")
  [ -n "$extra" ] && rcmd+=($extra)
  local out
  if [ -n "$rcpu" ]; then out=$(taskset -c "$rcpu" "${rcmd[@]}" 2>&1); else out=$("${rcmd[@]}" 2>&1); fi
  local assign=$(echo "$out" | grep -E "assigned" | sed 's/^/    /')
  local bench=$(echo "$out" | grep -E "🧮 Node" | sed 's/^/    /')
  local pred=$(echo "$out" | awk '/Prediction/{f=1} f&&/tokens\/s/{print; exit}')
  echo "=== $label ==="
  [ -n "$bench" ] && echo "$bench"
  echo "$assign"
  echo "    Pred: $pred"
  echo
}

echo "################ HOMOGENEOUS (both nodes idle) ################"
run "Equal split (8/8)"      "" "" 6 6 "--equal-heads"
run "Asymmetric (benchmark)" "" "" 6 6 ""

echo "################ HETEROGENEOUS (worker core contended) ################"
echo "(starting sustained load on core 1 for the heterogeneous runs)"
hog 1 4
sleep 1
run "Equal split (8/8) [slow worker]"      "1" "6,7,8,9" 2 4 "--equal-heads"
run "Asymmetric (benchmark) [slow worker]" "1" "6,7,8,9" 2 4 ""
pkill -9 -f 'asym_hog' 2>/dev/null
cleanup
echo "done."
