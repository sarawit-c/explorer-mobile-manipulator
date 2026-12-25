#!/bin/bash
# Headless mission trials with an independent referee:  ./run_trials.sh "1 2 3"  -> reports/runs/site<seed>_n<noise>/
cd "$(dirname "$0")"; source env.sh; export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42} RCUTILS_LOGGING_BUFFERED_STREAM=0 PYTHONUNBUFFERED=1
noise=${2:-0}
for s in $1; do
  d=reports/runs/site${s}_n$noise; mkdir -p $d; rm -f $d/*.json; ./stop.sh
  setsid ros2 launch explorer_bringup bringup.launch.py seed:=$s noise_seed:=$noise gui:=false rviz:=false mission:=true report:=$PWD/$d/mission.json > $d/launch.log 2>&1 &
  timeout ${LIMIT:-2400} ros2 run explorer_bringup score_run.py --truth src/explorer_gazebo/config/site_${s}_truth.yaml --out $d/score.json > $d/score.log 2>&1
  tail -1 $d/score.log; ./stop.sh
done
