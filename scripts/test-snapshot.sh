#!/bin/sh
# Run ./test.sh on a snapshot of HEAD (in build/snapshot), so the working tree can change meanwhile.
# The log goes to build/snapshot-<commit>.log; data/ is linked, not copied.
set -e
cd "$(dirname "$0")/.."
root=$(pwd)
rev=$(git rev-parse --short HEAD)
dir="$root/build/snapshot"
rm -rf "$dir" && mkdir -p "$dir"
git archive HEAD | tar -x -C "$dir" && mkdir -p "$dir/build"
[ -d "$root/data" ] && ln -s "$root/data" "$dir/data"
cd "$dir" && LEEAI_HOME="$dir" ./test.sh "$@" > "$root/build/snapshot-$rev.log" 2>&1; status=$?
echo "exit $status" >> "$root/build/snapshot-$rev.log"
exit $status
