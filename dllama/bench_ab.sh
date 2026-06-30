#!/usr/bin/env bash
# Interleaved A/B to cancel thermal/ordering bias: E,A,E,A,E,A with cooldowns.
set -u
cd "$(dirname "$0")"
MODEL=../models/qwen3_0.6b_q40/dllama_model_qwen3_0.6b_q40.m
TOK=../models/qwen3_0.6b_q40/dllama_tokenizer_qwen3_0.6b_q40.t
PROMPT="The future of distributed computing is"
STEPS=48; MAXSEQ=1024; PORT=9999

start_worker(){ ./dllama worker --port $PORT --nthreads 6 >/tmp/bw.log 2>&1 & for _ in $(seq 1 20); do ss -tlnp 2>/dev/null|grep -q ":$PORT " && return 0; sleep 0.3; done; return 1; }
stop_worker(){ pkill -9 -f 'dllama worker' 2>/dev/null; sleep 1; }
measure(){ ./dllama inference --model "$MODEL" --tokenizer "$TOK" --buffer-float-type q80 \
  --workers 127.0.0.1:$PORT --nthreads 6 --steps "$STEPS" --temperature 0.0 --max-seq-len "$MAXSEQ" \
  --prompt "$PROMPT" $1 2>&1 | awk '/Prediction/{f=1} f&&/tokens\/s/{print $2; exit}'; }

esum=0; asum=0; n=4
echo "warmup..."; stop_worker; start_worker; measure "--equal-heads" >/dev/null; stop_worker
for t in $(seq 1 $n); do
  sleep 6; stop_worker; start_worker; e=$(measure "--equal-heads"); stop_worker
  sleep 6; stop_worker; start_worker; a=$(measure ""); stop_worker
  echo "round $t:  equal=$e  asym=$a tok/s"
  esum=$(awk -v s=$esum -v v=$e 'BEGIN{print s+v}'); asum=$(awk -v s=$asum -v v=$a 'BEGIN{print s+v}')
done
echo "-----------------------------------------"
echo "EQUAL avg:      $(awk -v s=$esum -v n=$n 'BEGIN{printf "%.2f", s/n}') tok/s"
echo "ASYMMETRIC avg: $(awk -v s=$asum -v n=$n 'BEGIN{printf "%.2f", s/n}') tok/s"
stop_worker
