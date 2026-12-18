#!/bin/bash
# The human motions of BONES-SEED (BVH files, every actor's own skeleton) for canonmimic's online retargeting:
#   tools/bones_seed.sh [--clips LIST.json]... [FOLDER]
# FOLDER defaults to where canonmimic looks: $BONES_SEED_DIR, else $CANONMIMIC_DATA/bones-seed, else data/bones-seed in
# this repository. Set BONES_SEED_DIR when you choose another folder.
# Extracts the 120,700 training clips of configs/train_clips.json and the 9,049 held-out clips of
# configs/heldout_clips.json. To extract fewer, name your lists (JSON lists of clip names), before FOLDER:
#   tools/bones_seed.sh --clips configs/heldout_512.json
# A later call adds the clips that are not there yet. BONES-SEED is gated on Hugging Face: accept its terms at
# https://huggingface.co/datasets/bones-studio/seed, then `uvx --from huggingface_hub hf auth login` or set HF_TOKEN.
# Disk: a 45.5 GB archive, which can be deleted afterwards, and 2.1 MB per clip on average: 274 GB for all 129,749.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
LISTS=()
while [ "${1:-}" = --clips ]; do LISTS+=("$(realpath "$2")"); shift 2; done
[ ${#LISTS[@]} -gt 0 ] || LISTS=("$REPO/configs/train_clips.json" "$REPO/configs/heldout_clips.json")
OUT=$(realpath -m "${1:-${BONES_SEED_DIR:-${CANONMIMIC_DATA:-$REPO/data}/bones-seed}}")
cd "$REPO"
PY=${PYTHON:-uv run python}
META=metadata/seed_metadata_v004.csv
ARCHIVE=$OUT/soma_proportional.tar.gz
missing() {  # the archive paths of the listed clips that are not extracted yet
  $PY - "$OUT/$META" "$OUT/extracted" "${LISTS[@]}" <<'EOF'
import csv, json, os, sys
keep = {name for part in sys.argv[3:] for name in json.load(open(part))}
have = set(open(sys.argv[2]).read().split("\n")) if os.path.exists(sys.argv[2]) else set()
rows = {row["filename"]: row["move_soma_proportional_path"] for row in csv.DictReader(open(sys.argv[1]))}
unknown = sorted(keep - set(rows))
if unknown:
    sys.exit(f"{len(unknown)} clips are not in BONES-SEED, for example {unknown[0]}")
print("\n".join(sorted(rows[name] for name in keep if rows[name] not in have)), end="")
EOF
}
mkdir -p "$OUT"
if [ -f "$OUT/extracted" ] && [ -f "$OUT/$META" ]; then
  missing > "$OUT/clips.txt"
  [ -s "$OUT/clips.txt" ] || { rm "$OUT/clips.txt"; echo "$OUT is complete"; exit 0; }
fi
uvx --from huggingface_hub hf download --repo-type dataset bones-studio/seed --local-dir "$OUT" \
  --revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66 \
  $META soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh soma_proportional.tar.gz
missing > "$OUT/clips.txt"
[ -s "$OUT/clips.txt" ] || { rm "$OUT/clips.txt"; echo "$OUT is complete"; exit 0; }
echo "extracting $(grep -c . "$OUT/clips.txt") clips: 25 minutes or more"
tar --checkpoint=2000000 --checkpoint-action='echo=  %{read}T' -xzf "$ARCHIVE" -C "$OUT" -T "$OUT/clips.txt"
[ ! -s "$OUT/extracted" ] || echo >> "$OUT/extracted"
cat "$OUT/clips.txt" >> "$OUT/extracted"
rm "$OUT/clips.txt"
echo "$OUT is complete; $ARCHIVE can be deleted if you need no more clips from it"
