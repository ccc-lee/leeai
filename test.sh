#!/bin/sh
# leeai's tests: `lee test` runs every tests/**/*.lee (its `-- expect:` lines; a file starting with `-- error: …`,
# as in tests/reject/, must fail to compile with that message), then every
# examples/*.lee is built natively (`lee build`, the VM is too slow for training) and must print its
# `-- expect:` lines.
# An example marked `-- leeai: slow` runs only with --all; one marked `-- needs: DIR` is skipped when DIR
# is missing (data/ is downloaded by scripts/, not committed). `-- args: …` gives the example's command-line
# arguments for the test run; with `-- leeai: expect-subset` the expected lines must appear in order in its
# output (which may print more), otherwise the output must be exactly the expected lines.
# LEE: the lee executable (default: lee on PATH; Lee 2.52.0 or newer: FloatArray, IO.Process.spawn).
# Memory (8 GB machine): every step runs under scripts/memcap.sh, which kills it when it and its children
# use more than LEEAI_MEM_MB megabytes (default 3000); `lee test` runs LEEAI_JOBS files at a time (default 2).
set -e
cd "$(dirname "$0")"
LEE="${LEE:-lee}"
case "$LEE" in /*) ;; */*) LEE="$(cd "$(dirname "$LEE")" && pwd)/$(basename "$LEE")";; esac
export LEE
MEM="${LEEAI_MEM_MB:-3000}"
JOBS="${LEEAI_JOBS:-2}"
cap() { scripts/memcap.sh "$MEM" "$@"; }
# the lines of $1 appear in $2 in order
subset() { awk 'NR==FNR { w[++n] = $0; next } i < n && $0 == w[i + 1] { i++ } END { exit (i < n) }' "$1" "$2"; }
all=0; [ "$1" = "--all" ] && { all=1; shift; }
ver=$("$LEE" --version)
echo "using $ver"
# Lee 2.52 or newer
echo "$ver" | awk '{ split($2, v, "."); exit !(v[1] > 2 || (v[1] == 2 && v[2] >= 52)) }' ||
  { echo "leeai needs Lee 2.52.0 or newer (cargo install lee)" >&2; exit 1; }
cap "$LEE" check
cap "$LEE" test -j "$JOBS" "$@"
fail=0
mkdir -p build/test
for f in examples/*.lee; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .lee)
  [ -n "$1" ] && case "$n" in *"$1"*) ;; *) continue;; esac
  if [ $all = 0 ] && grep -q '^-- leeai: slow' "$f"; then echo "example $n skipped (slow; --all)"; continue; fi
  need=$(sed -n 's/^-- needs: \([^ ]*\).*/\1/p' "$f")
  if [ -n "$need" ] && [ ! -e "$need" ]; then echo "example $n skipped (needs $need)"; continue; fi
  grep '^-- expect: ' "$f" | sed 's/^-- expect: //' > "build/test/$n.want"
  args=$(sed -n 's/^-- args: //p' "$f")
  check=diff; grep -q '^-- leeai: expect-subset' "$f" && check=subset
  # shellcheck disable=SC2086
  if cap "$LEE" build -o "build/test/$n" "$f" > "build/test/$n.out" 2>&1 &&
     cap "build/test/$n" $args > "build/test/$n.out" 2> "build/test/$n.err" &&
     $check "build/test/$n.want" "build/test/$n.out" > /dev/null; then
    echo "example $n ok"
  else
    echo "example $n FAILED"; diff "build/test/$n.want" "build/test/$n.out" | head -10; fail=1
  fi
done
exit $fail
