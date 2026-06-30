#!/usr/bin/env bash
# Clean homogeneous benchmark: 1 warmup + 3 measured trials each for
# equal vs asymmetric head split, both nodes idle (identical hardware).
set -u
cd "$(dirname "$0")"
MODEL=../models/qwen3_0.6b_q40/dllama_model_qwen3_0.6b_q40.m
TOK=../models/qwen3_0.6b_q40/dllama_tokenizer_qwen3_0.6b_q40.t
PROMPT="The future of distributed computing is"
STEPS=64; MAXSEQ=1024; PORT=9999

start_worker() { ./dllama worker --port $PORT --nthreads 6 >/tmp/bw.log 2>&1 & for _ in $(seq 1 20); do ss -tlnp 2>/dev/null | grep -q ":$PORT " && return 0; sleep 0.3; done; return 1; }
stop_worker()  { pkill -9 -f 'dllama worker' 2>/dev/null; sleep 1; }

measure() { # $1 extra args -> prints tok/s number only
  ./dllama inference --model "$MODEL" --tokenizer "$TOK" --buffer-float-type q80 \
    --workers 127.0.0.1:$PORT --nthreads 6 --steps "$STEPS" --temperature 0.0 \
    --max-seq-len "$MAXSEQ" --prompt "$PROMPT" $1 2>&1 \
    | awk '/Prediction/{f=1} f&&/tokens\/s/{print $2; exit}'
}

bench_mode() { # $1 label  $2 extra
  echo "=== $1 ==="
  stop_worker; start_worker || { echo "worker failed"; return; }
  echo -n "  warmup: "; measure "$2"
  local sum=0 n=3
  for t in $(seq 1 $n); do
    v=$(measure "$2"); echo "  trial $t: $v tok/s"; sum=$(awk -v s="$sum" -v v="$v" 'BEGIN{print s+v}')
  done
  echo "  AVG: $(awk -v s="$sum" -v n="$n" 'BEGIN{printf "%.2f", s/n}') tok/s"
  echo
}

bench_mode "EQUAL split (8/8), 2 nodes, idle"        "--equal-heads"
bench_mode "ASYMMETRIC (benchmark), 2 nodes, idle"   ""
stop_worker
echo "done."
