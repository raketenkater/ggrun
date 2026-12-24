#!/usr/bin/env bash
# Dry run of the AMD temperature stop's watchdog in a built ggrun binary, against fake amdgpu sysfs trees.
# No GPU and no network: each case watches a `sleep` stand-in, breaks one fake sensor, and checks the exit code,
# the stop, the trip file and that a bystander process survives. A pid whose start time is not the one given
# (a reused pid) is refused without a stop.
# Usage: scripts/amd-watchdog-dryrun.sh <ggrun binary>
# Prints one line per check and a total; exits 0 only if every check passed.
set -u
BIN=${1:?usage: $0 <ggrun binary>}
W=$(mktemp -d)
BY=
trap '[ -n "$BY" ] && kill "$BY" 2>/dev/null; rm -rf "$W"' EXIT
PASS=0
BAD=0
ok() { if eval "$2" >/dev/null 2>&1; then PASS=$((PASS + 1)); echo "  ok    $1"; else BAD=$((BAD + 1)); echo "  FAIL  $1"; fi; }
A=0000:0d:00.0
B=0000:0e:00.0
starttime() { sed 's/.*) //' "/proc/$1/stat" | cut -d' ' -f20; }  # field 22 of /proc/<pid>/stat
card() { # root pci critJ
  local h=$1/sys/bus/pci/devices/$2/hwmon/hwmon3
  mkdir -p "$h"
  echo 45000 > "$h/temp2_input"; echo 42000 > "$h/temp3_input"
  echo $(($3 * 1000)) > "$h/temp2_crit"; echo 95000 > "$h/temp3_crit"; echo 90000000 > "$h/power1_cap"
}
sleep 60 & BY=$!   # bystander: must survive every case
scenario() { # name action expect-code expect-text
  local name=$1 action=$2 code=$3 text=$4 R=$W/$1
  card "$R" $A 110; card "$R" $B 100
  sleep 60 & local T=$!
  "$BIN" __amd-watchdog --pid $T --start "$(starttime $T)" --card $A --card $B --junction-stop 90 --junction-crit-margin 15 --mem-stop 80 \
    --max-cap-w 100 --sysfs-root "$R" --interval 200ms --grace 1s --log "$R.log" --trip-file "$R.trip" > "$R.out" & local WD=$!
  for _ in $(seq 50); do grep -q armed "$R.out" 2>/dev/null && break; sleep 0.1; done
  sleep 0.5; eval "$action"
  wait $WD; local rc=$?
  echo "[$name] exit $rc"
  ok "$name: exit code $code" "[ $rc = $code ]"
  if [ "$name" = normal ]; then
    ok "$name: no trip file" "[ ! -e $R.trip ]"
  else
    ok "$name: backend stopped" "! kill -0 $T"
    ok "$name: log names the stop '$text'" "grep -q -F 'STOP: ' $R.log && grep -q -F '$text' $R.log"
    ok "$name: trip file written" "grep -q -F '$text' $R.trip"
    local kind=temperature
    case $code in 8) kind=unreadable ;; 9) kind='power cap' ;; esac
    ok "$name: trip file names the kind '$kind'" "head -n 1 $R.trip | grep -q -x 'kind: $kind'"
  fi
  ok "$name: bystander alive" "kill -0 $BY"
  kill $T 2>/dev/null; wait $T 2>/dev/null
}
echo "== $BIN"
scenario normal     'kill $T' 0 ""
scenario hot        'echo 85000 > $R/sys/bus/pci/devices/$B/hwmon/hwmon3/temp2_input' 6 "$B junction 85 C >= stop 85 C"
scenario memory     'echo 81000 > $R/sys/bus/pci/devices/$A/hwmon/hwmon3/temp3_input' 6 "$A memory 81 C >= stop 80 C"
scenario missing    'rm -rf $R/sys/bus/pci/devices/$A' 8 "sensors unreadable: $A"
scenario unreadable 'echo garbage > $R/sys/bus/pci/devices/$A/hwmon/hwmon3/temp3_input' 8 "$A temp3_input unreadable"
scenario hung       'rm $R/sys/bus/pci/devices/$B/hwmon/hwmon3/temp2_input; mkfifo $R/sys/bus/pci/devices/$B/hwmon/hwmon3/temp2_input' 8 "no answer within 3s"
# A suspended card refuses its sensor reads and is no trip; once awake the same failure is one.
scenario suspended  'mkdir $R/sys/bus/pci/devices/$A/power; echo suspended > $R/sys/bus/pci/devices/$A/power/runtime_status
  rm $R/sys/bus/pci/devices/$A/hwmon/hwmon3/temp2_input; sleep 1; ok "suspended: backend kept" "kill -0 $T && grep -q -F \"$A suspended: true\" $R.log"
  echo active > $R/sys/bus/pci/devices/$A/power/runtime_status' 8 "$A temp2_input unreadable"
scenario cap        'echo 180000000 > $R/sys/bus/pci/devices/$A/hwmon/hwmon3/power1_cap' 9 "power cap 180 W > 100 W"
# No configured limit: 10 C below each card's critical junction temperature. A margin of 0: the critical value.
limits() { # name stopA stopB [watchdog flags]
  local name=$1 a=$2 b=$3; shift 3
  R=$W/$name
  card "$R" $A 110; card "$R" $B 100
  sleep 60 & T=$!
  echo $(((a - 1) * 1000)) > "$R/sys/bus/pci/devices/$A/hwmon/hwmon3/temp2_input"
  echo $(((b - 1) * 1000)) > "$R/sys/bus/pci/devices/$B/hwmon/hwmon3/temp2_input"
  "$BIN" __amd-watchdog --pid $T --card $A --card $B "$@" --sysfs-root "$R" --interval 200ms --grace 1s --log "$R.log" > "$R.out" & WD=$!
  for _ in $(seq 50); do grep -q armed "$R.out" 2>/dev/null && break; sleep 0.1; done
  sleep 0.5
  ok "$name: 1 C below $a and $b C is no trip" "kill -0 $T"
  echo $((b * 1000)) > "$R/sys/bus/pci/devices/$B/hwmon/hwmon3/temp2_input"
  wait $WD; rc=$?
  ok "$name: stops at $b C on a critical 100 C (exit 6)" "[ $rc = 6 ] && grep -q -F '$B junction $b C >= stop $b C' $R.log"
  ok "$name: backend stopped" "! kill -0 $T"
  wait $T 2>/dev/null
}
limits defaults 100 90
limits margin-0 110 100 --junction-crit-margin 0
# No card: the watchdog refuses to run.
sleep 60 & T=$!
"$BIN" __amd-watchdog --pid $T --sysfs-root "$W/normal" > /dev/null; rc=$?
ok "no card: refuses (exit 2)" "[ $rc = 2 ]"
ok "no card: backend untouched" "kill -0 $T"
kill $T 2>/dev/null; wait $T 2>/dev/null
# A reused pid (its start time is not the given one): refused, nothing stopped.
sleep 60 & T=$!
"$BIN" __amd-watchdog --pid $T --start 1 --card $A --mem-stop 80 --sysfs-root "$W/normal" --log "$W/reused.log" > /dev/null; rc=$?
ok "reused pid: refuses (exit 2)" "[ $rc = 2 ]"
ok "reused pid: process untouched" "kill -0 $T"
ok "reused pid: log says nothing is stopped" "grep -q 'nothing is stopped' $W/reused.log"
kill $T 2>/dev/null; wait $T 2>/dev/null
echo "total: $PASS passed, $BAD failed"
[ $BAD = 0 ]
