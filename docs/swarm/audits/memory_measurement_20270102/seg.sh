#!/bin/bash
# usage: seg.sh name restart_step last_step [VAR=value ...] : resume m/full checkpoint with the stage probe
name=$1; from=$2; to=$3; shift 3
W=/home/user/work; d=$W/s/$name; rm -rf $d; mkdir -p $d/out
cp $W/run16/d.param.txt $W/run16/cosmo_cube_ics.hdf5 $d/; cp -r $W/run16/chui_data $d/
for s in $W/m/full/out/cube_run0_v01*; do t=$d/out/$(basename $s); mkdir -p $t; for f in $s/*$from* $s/normalized_config.param.txt $s/ic_manifest.json; do [ -e $f ] && cp -r $f $t/; done; done
cp $W/harness.probe2 $d/h; cd $d
x=""; for v in "$@" MEMPROBE_DIR=$d; do x="$x -x ${v%%=*}"; done
env "$@" MEMPROBE_DIR=$d mpiexec --bind-to none $x -n 4 ./h d.param.txt --status-every 1 --resume out/cube_run0_v01/restart_$from.complete > run.log 2>&1 &
mp=$!
while kill -0 $mp 2>/dev/null; do grep -aq "STEP\] step=$to " run.log && break; sleep 5; done
sleep 2
for p in $(pgrep -x h); do [ "$(readlink /proc/$p/cwd)" = "$d" ] && kill $p; done
wait $mp 2>/dev/null; echo done > finished
