#!/usr/bin/env bash
# Fetch exactly the pinned commits into ./src, verifying tree hashes.
# Downloads source code only: no model weights, no prepared cores, no releases.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
pins="${1:-$here/pins.json}"
dest="${2:-$here/src}"
mkdir -p "$dest"
n=$(jq '.components | length' "$pins")
for i in $(seq 0 $((n - 1))); do
  name=$(jq -r ".components[$i].name" "$pins")
  repo=$(jq -r ".components[$i].repo" "$pins")
  commit=$(jq -r ".components[$i].commit" "$pins")
  tree=$(jq -r ".components[$i].tree" "$pins")
  dir="$dest/$name"
  if [ ! -d "$dir/.git" ]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$repo.git"
  fi
  echo "fetching $name $repo@${commit:0:12}"
  git -C "$dir" fetch -q --depth 1 origin "$commit"
  git -C "$dir" checkout -q --detach FETCH_HEAD
  got=$(git -C "$dir" rev-parse 'HEAD^{tree}')
  if [ "$got" != "$tree" ]; then
    echo "FAIL $name tree $got != pinned $tree" >&2; exit 1
  fi
  echo "ok   $name tree ${got:0:12}"
done
