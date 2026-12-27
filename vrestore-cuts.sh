#!/usr/bin/env bash
# Restore every cut of one video:
#   ./vrestore-cuts.sh [--max-size MB] NAME [extra vrestore options]
#   e.g. ./vrestore-cuts.sh DDOB-126
#        ./vrestore-cuts.sh --max-size 300 DDOB-126 --detection-model v4-accurate
#
# Runs vrestore on each NAME.cut*.mp4 in the current directory. A cut is skipped when its
# NAME.cutN.restored.mp4 already exists, or when NAME.cutN.mp4 itself is not in the folder.
#
# A cut bigger than --max-size MB (default 350) is split into parts of about that size
# (stream copy, no re-encode), each part is restored on its own, and the restored parts are
# joined back into NAME.cutN.restored.mp4 with vconcat. Parts live in .vrestore-parts/NAME.cutN/
# and are deleted on success; after a failure they are kept, and a rerun skips finished parts.
set -u

MAX_SIZE_MB=350
usage() {
  echo "Usage: $0 [--max-size MB] NAME [extra vrestore options]   e.g. $0 DDOB-126" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-size)   [[ $# -ge 2 ]] || usage; MAX_SIZE_MB="$2"; shift 2 ;;
    --max-size=*) MAX_SIZE_MB="${1#*=}"; shift ;;
    -h|--help)    usage ;;
    *)            break ;;
  esac
done
[[ $# -ge 1 ]] || usage
[[ "$MAX_SIZE_MB" =~ ^[0-9]+$ && "$MAX_SIZE_MB" -gt 0 ]] || { echo "--max-size must be a positive whole number of MB" >&2; exit 1; }
NAME="$1"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAX_BYTES=$((MAX_SIZE_MB * 1000 * 1000))   # MB as Finder shows it (1 MB = 1,000,000 bytes)

ENCODE=(--encoder libx265 --encoder-options "-crf 26 -preset medium")

restore() {  # restore INPUT OUTPUT [extra options]
  local in="$1" out="$2"; shift 2
  "$ROOT/vrestore" "$in" -o "$out" "${ENCODE[@]}" "$@"
}

# Split a big cut into parts, restore each, and join them into OUT.
restore_split() {  # restore_split INPUT OUTPUT SIZE_BYTES [extra options]
  local in="$1" out="$2" size="$3"; shift 3
  local work=".vrestore-parts/${in%.mp4}"
  local parts=$(( (size + MAX_BYTES - 1) / MAX_BYTES ))

  if [[ ! -e "$work/part000.mp4" ]]; then
    local duration seg
    duration=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$in") || return 1
    seg=$(awk -v d="$duration" -v n="$parts" 'BEGIN { printf "%.3f", d / n }')
    echo "   $(( size / 1000000 )) MB > $MAX_SIZE_MB MB: splitting into ~$parts parts of ${seg}s"
    rm -rf "$work.splitting"; mkdir -p "$work.splitting"
    # Cuts land on keyframes, so part sizes and lengths are approximate.
    ffmpeg -hide_banner -v error -i "$in" -map 0:v:0 -map '0:a?' -c copy \
      -f segment -segment_time "$seg" -reset_timestamps 1 "$work.splitting/part%03d.mp4" || return 1
    rm -rf "$work"; mv "$work.splitting" "$work"
  else
    echo "   Resuming from existing parts in $work"
  fi

  local p restored=()
  for p in "$work"/part*.mp4; do
    [[ "$p" == *.restored.mp4 ]] && continue
    local pout="${p%.mp4}.restored.mp4"
    if [[ -e "$pout" ]]; then
      echo "   -- $p already restored"
    else
      echo "   -- Restoring $p"
      # Write to a temp name so an interrupted part is never mistaken for a finished one.
      restore "$p" "${pout%.mp4}.partial.mp4" "$@" || return 1
      mv "${pout%.mp4}.partial.mp4" "$pout"
    fi
    restored+=("$pout")
  done

  if [[ ${#restored[@]} -eq 0 ]]; then
    echo "   No parts found in $work" >&2
    return 1
  elif [[ ${#restored[@]} -eq 1 ]]; then
    mv "${restored[0]}" "$out"
  else
    echo "   Joining ${#restored[@]} restored parts -> $out"
    "$ROOT/vconcat" "${restored[@]}" -o "$out" -y || return 1
  fi
  rm -rf "$work"
  rmdir .vrestore-parts 2>/dev/null
  return 0
}

shopt -s nullglob
cuts=()
for f in "$NAME".cut*.mp4; do
  [[ "$f" == *.restored* ]] && continue
  cuts+=("$f")
done
# Restored cuts whose source is gone: nothing to do, just say so.
for r in "$NAME".cut*.restored.mp4; do
  src="${r%.restored.mp4}.mp4"
  [[ -e "$src" ]] || echo "== Skipping ${src} (not in folder; $r exists)"
done
if [[ ${#cuts[@]} -eq 0 ]]; then
  echo "No $NAME.cut*.mp4 source files to restore in $(pwd)"
  exit 0
fi

failed=()
for f in "${cuts[@]}"; do
  out="${f%.mp4}.restored.mp4"
  if [[ -e "$out" ]]; then
    echo "== Skipping $f ($out exists)"
    continue
  fi
  echo "== Restoring $f -> $out"
  size=$(wc -c < "$f" | tr -d ' ')
  if [[ "$size" -gt "$MAX_BYTES" ]]; then
    restore_split "$f" "$out" "$size" "$@" || failed+=("$f")
  else
    restore "$f" "${out%.mp4}.partial.mp4" "$@" && mv "${out%.mp4}.partial.mp4" "$out" || failed+=("$f")
  fi
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed: ${failed[*]}" >&2
  exit 1
fi
echo "All cuts of $NAME done."
