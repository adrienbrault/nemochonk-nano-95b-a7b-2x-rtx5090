#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Fails when the staged diff (default) or the whole checkout (--tree) contains something that must not reach
# the repository: private or Tailscale addresses, local machine paths, session identifiers, credential-shaped
# strings, and the private list of names read from $PUBLIC_HYGIENE_PATTERNS (default ~/.config/public-hygiene/patterns).
# Set PUBLIC_HYGIENE_PATTERNS=none to apply the built-in patterns only. Run before every commit.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
SELF=scripts/check-public-hygiene.sh
PRIVATE="${PUBLIC_HYGIENE_PATTERNS:-$HOME/.config/public-hygiene/patterns}"
if [ "$PRIVATE" = none ]; then
  echo "check-public-hygiene: built-in patterns only (PUBLIC_HYGIENE_PATTERNS=none)"
elif [ ! -r "$PRIVATE" ] || ! grep -qvE '^[[:space:]]*(#|$)' "$PRIVATE"; then
  echo "check-public-hygiene: FAIL: no private pattern list at $PRIVATE" \
    "(set PUBLIC_HYGIENE_PATTERNS, or PUBLIC_HYGIENE_PATTERNS=none for the built-in patterns only)"; exit 2
fi
PATS=(
  '(^|[^0-9.])10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}'
  '(^|[^0-9.])192\.168\.[0-9]{1,3}\.[0-9]{1,3}'
  '(^|[^0-9.])172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}'
  '(^|[^0-9.])100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}'
  '/Users/[A-Za-z]'
  '/Volumes/'
  '/home/[a-z]'
  '/private/tmp/'
  'GPU-[0-9a-f]{8}-[0-9a-f]{4}-'
  '(^|[^A-Za-z0-9])ghp_[A-Za-z0-9]{30,}'
  '(^|[^A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}'
  '(^|[^A-Za-z0-9])gho_[A-Za-z0-9]{30,}'
  '(^|[^A-Za-z0-9])hf_[A-Za-z0-9]{30,}'
  '(^|[^A-Za-z0-9])sk-[A-Za-z0-9_-]{30,}'
  'AKIA[0-9A-Z]{16}'
  'BEGIN [A-Z ]*PRIVATE KEY'
  'xox[bpa]-[A-Za-z0-9-]{20,}'
)
if [ "$PRIVATE" != none ]; then
  while IFS= read -r l; do PATS+=("$l"); done < <(grep -vE '^[[:space:]]*(#|$)' "$PRIVATE")
fi
RE=$(IFS='|'; echo "${PATS[*]}")
# The measurement host's alias and paths, permitted only where bytes are archived verbatim from measured builds:
#   bench/results/        archived qualification receipts (sanitized of host IPs/serials);
#   docker/csrc/          CUDA kernel sources kept byte-identical to measured builds (checked by docker/SHA256SUMS);
#   docker/patches/       overlay patch scripts kept byte-identical to measured builds;
#   docker/flan_ml5_1m.py runtime module kept byte-identical to measured builds.
HOST_ONLY='(^|[^A-Za-z0-9_-])flan([^A-Za-z0-9_-]|$)|/srv/qwen5090'
ARCHIVE='^(bench/results|docker/csrc|docker/patches|docker/flan_ml5_1m\.py)'
EXEMPT='(^|[^0-9.])172\.17\.0\.[0-9]{1,3}([^0-9]|$)|hygiene-ok'
hits=0
if [ "${1:-}" = "--history" ]; then
  out=$(git log --all -p -U0 --format='COMMIT %H' -- . ':(exclude)scripts/check-public-hygiene.sh' ':(exclude)CLAUDE.md' \
    | grep -aE "$RE" | grep -avE "$EXEMPT" | head -200)
  [ -n "$out" ] && { echo "$out"; hits=1; }
elif [ "${1:-}" = "--tree" ]; then
  while IFS= read -r -d '' f; do
    [[ $f == "$SELF" || ! -f $f ]] && continue
    pattern=$RE
    [[ $f =~ $ARCHIVE ]] || pattern="$pattern|$HOST_ONLY"
    grep -aInE "$pattern" -- "$f" | grep -avE "$EXEMPT" | sed "s|^|$f:|" | grep -a . && hits=1
  done < <(git ls-files --cached --others --exclude-standard -z)
else
  added=$(git diff --cached -U0 --diff-filter=AM -- . ":!$SELF" \
    | awk '/^\+\+\+ b\//{f=substr($0,7); next} /^\+/ && !/^\+\+\+/{print f": "substr($0,2)}')
  out=$( { printf '%s\n' "$added" | grep -aE "$RE"
           printf '%s\n' "$added" | grep -avE "${ARCHIVE}[^:]*: " | grep -aE "$HOST_ONLY"; } \
         | grep -avE "$EXEMPT" | sort -u)
  [ -n "$out" ] && { echo "$out"; hits=1; }
fi
if [ "$hits" = 1 ]; then echo "check-public-hygiene: FAIL (see lines above)"; exit 1; fi
echo "check-public-hygiene: OK"
