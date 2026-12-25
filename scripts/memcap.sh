#!/bin/sh
# memcap.sh MB CMD [ARGS…]: run CMD, and kill it with all its descendants as soon as their total resident
# memory exceeds MB megabytes (macOS has no working `ulimit -v`, so this polls `ps` twice a second).
# Exit status: CMD's, or 137 after a kill (with a message on stderr). MEMCAP_REPORT=1 prints the peak.
limit_kb=$(( $1 * 1024 )); shift
"$@" &
root=$!
peak=0
tree_rss() {
  ps -axo pid=,ppid=,rss= | awk -v root="$root" '
    { pid[NR]=$1; ppid[NR]=$2; rss[NR]=$3; n=NR }
    END {
      inside[root]=1; changed=1
      while (changed) { changed=0
        for (i=1;i<=n;i++) if (!(pid[i] in inside) && (ppid[i] in inside)) { inside[pid[i]]=1; changed=1 } }
      t=0; for (i=1;i<=n;i++) if (pid[i] in inside) t+=rss[i]
      printf "%d\n", t
    }'
}
tree_pids() {
  ps -axo pid=,ppid= | awk -v root="$root" '
    { pid[NR]=$1; ppid[NR]=$2; n=NR }
    END {
      inside[root]=1; changed=1
      while (changed) { changed=0
        for (i=1;i<=n;i++) if (!(pid[i] in inside) && (ppid[i] in inside)) { inside[pid[i]]=1; changed=1 } }
      for (p in inside) print p
    }'
}
while kill -0 "$root" 2>/dev/null; do
  used=$(tree_rss)
  [ "$used" -gt "$peak" ] && peak=$used
  if [ "$used" -gt "$limit_kb" ]; then
    echo "memcap: $* used $((used / 1024)) MB > $((limit_kb / 1024)) MB, killed" >&2
    kill -9 $(tree_pids) 2>/dev/null
    wait "$root" 2>/dev/null
    exit 137
  fi
  sleep 0.5
done
wait "$root"
status=$?
[ -n "$MEMCAP_REPORT" ] && echo "memcap: peak $((peak / 1024)) MB: $*" >&2
exit $status
