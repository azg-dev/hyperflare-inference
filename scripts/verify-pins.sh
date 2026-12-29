#!/usr/bin/env bash
# Verify the fork still builds against exactly what pins.json says.
# Read-only: calls the GitHub API, downloads nothing, needs no credentials.
# Exit 0 = every pinned tree matches. Exit 1 = a pin moved or was rewritten.
set -uo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
pins="${1:-$here/pins.json}"
command -v jq >/dev/null || { echo "jq is required" >&2; exit 2; }
fail=0
n=$(jq '.components | length' "$pins")
for i in $(seq 0 $((n - 1))); do
  name=$(jq -r ".components[$i].name" "$pins")
  repo=$(jq -r ".components[$i].repo" "$pins")
  want_c=$(jq -r ".components[$i].commit" "$pins")
  want_t=$(jq -r ".components[$i].tree" "$pins")
  got=$(curl -fsSL "https://api.github.com/repos/$repo/commits/$want_c" 2>/dev/null | jq -r '[.sha, .commit.tree.sha] | @tsv')
  if [ -z "$got" ]; then
    echo "FAIL $name: $repo@$want_c does not resolve (force-push or deletion?)"; fail=1; continue
  fi
  got_c=${got%%$'\t'*}; got_t=${got##*$'\t'}
  if [ "$got_c" != "$want_c" ] || [ "$got_t" != "$want_t" ]; then
    echo "FAIL $name: pin $want_c/$want_t now resolves to $got_c/$got_t"; fail=1
  else
    echo "ok   $name: $repo@${want_c:0:12} tree ${want_t:0:12}"
  fi
done
echo
echo "branch heads (informational, drift is expected):"
for repo in $(jq -r '.components[] | select(.branch != null) | .repo' "$pins" | sort -u); do
  for b in $(jq -r --arg r "$repo" '.components[] | select(.repo == $r and .branch != null) | .branch' "$pins" | sort -u); do
    head=$(curl -fsSL "https://api.github.com/repos/$repo/branches/$b" 2>/dev/null | jq -r '.commit.sha // "?"')
    printf '  %s %s -> %s\n' "$repo" "$b" "${head:0:12}"
  done
done
exit "$fail"
