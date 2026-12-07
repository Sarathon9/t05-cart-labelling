#!/usr/bin/env bash
# 断点续传的分段下载器：对每个分片循环补齐，直到字节数正好等于应有长度。
# 用法: bash pget.sh <url> <输出文件> <总字节数> [并发数] [每轮最多尝试次数]

set -u
URL="$1"
OUT="$2"
TOTAL="$3"
N="${4:-8}"
MAX_TRY="${5:-40}"

DIR="$(dirname "$OUT")"
BASE="$(basename "$OUT")"
mkdir -p "$DIR/chunks"

CHUNK=$(( (TOTAL + N - 1) / N ))
echo "总大小 $TOTAL 字节 / $N 段 / 每段 $CHUNK 字节"

seg_start() { echo $(( $1 * CHUNK )); }
seg_end()   { local s=$(( $1 * CHUNK )); local e=$(( s + CHUNK - 1 )); [ "$e" -ge "$TOTAL" ] && e=$((TOTAL-1)); echo "$e"; }
seg_want()  { local s=$(seg_start "$1"); local e=$(seg_end "$1"); echo $(( e - s + 1 )); }

fetch_seg() {
  local i=$1
  local part="$DIR/chunks/part_$(printf '%03d' "$i")"
  local s=$(seg_start "$i")
  local want=$(seg_want "$i")
  local try=0
  while [ "$try" -lt "$MAX_TRY" ]; do
    local have=0
    [ -f "$part" ] && have=$(stat -c%s "$part")
    if [ "$have" -ge "$want" ]; then return 0; fi
    # 补齐剩余区间
    local from=$(( s + have ))
    local to=$(( s + want - 1 ))
    curl -s -m 300 --ssl-no-revoke --retry 3 --retry-delay 2 \
         --speed-time 30 --speed-limit 1024 \
         -r "${from}-${to}" "$URL" >> "$part"
    try=$((try+1))
    have=0
    [ -f "$part" ] && have=$(stat -c%s "$part")
    if [ "$have" -ge "$want" ]; then return 0; fi
    sleep 1
  done
  return 1
}

# 并发跑，但每段自带重试循环
pids=()
for i in $(seq 0 $((N-1))); do
  fetch_seg "$i" &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "未补齐的段数: $fail"

: > "$DIR/$BASE.part"
ok=1
for i in $(seq 0 $((N-1))); do
  part="$DIR/chunks/part_$(printf '%03d' "$i")"
  want=$(seg_want "$i")
  got=$(stat -c%s "$part" 2>/dev/null || echo 0)
  if [ "$got" -ne "$want" ]; then
    echo "段 $i 长度不符: $got / $want"; ok=0
  fi
  cat "$part" >> "$DIR/$BASE.part"
done

if [ "$ok" -ne 1 ]; then
  echo "仍有不完整分片，未生成 $OUT；重跑本脚本会继续补齐。"
  exit 1
fi

FINAL=$(stat -c%s "$DIR/$BASE.part")
if [ "$FINAL" -eq "$TOTAL" ]; then
  mv -f "$DIR/$BASE.part" "$OUT"
  echo "完成：$OUT ($FINAL 字节)"
  echo "分片目录 $DIR/chunks 可手动删除"
else
  echo "拼接后大小不符：$FINAL / $TOTAL"
  exit 1
fi
