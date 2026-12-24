#!/bin/sh
# leeai's tests: `lee test` runs every tests/**/*.lee (its `-- expect:` lines), then every
# examples/*.lee is built natively (`lee build`, the VM is too slow for training) and must print its
# `-- expect:` lines.
# LEE: the lee executable (default: the Lee 1.2 build in ../lee, else lee on PATH).
set -e
cd "$(dirname "$0")"
if [ -z "$LEE" ]; then
  if [ -x ../lee/target/debug/lee ]; then LEE=../lee/target/debug/lee; else LEE=lee; fi
fi
case "$LEE" in /*) ;; */*) LEE="$(cd "$(dirname "$LEE")" && pwd)/$(basename "$LEE")";; esac
export LEE
echo "using $("$LEE" --version)"
"$LEE" check
"$LEE" test "$@"
fail=0
mkdir -p build/test
for f in examples/*.lee; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .lee)
  [ -n "$1" ] && case "$n" in *"$1"*) ;; *) continue;; esac
  grep '^-- expect: ' "$f" | sed 's/^-- expect: //' > "build/test/$n.want"
  if "$LEE" build -o "build/test/$n" "$f" > "build/test/$n.out" 2>&1 &&
     "build/test/$n" > "build/test/$n.out" 2>&1 && diff "build/test/$n.want" "build/test/$n.out" > /dev/null; then
    echo "example $n ok"
  else
    echo "example $n FAILED"; diff "build/test/$n.want" "build/test/$n.out" | head -10; fail=1
  fi
done
exit $fail
