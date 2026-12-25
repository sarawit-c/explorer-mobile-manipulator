#!/bin/bash
# Stop every process of the explorer simulation (only those started from this workspace's launch files).
me="$$|$PPID"
list() { ps -eo pid,args | grep -E 'explorer_ws/install|gz sim .*explorer|/opt/ros/jazzy/lib/(ros_gz_bridge|robot_localization|nav2_|moveit_ros_move_group|robot_state_publisher|controller_manager)|rviz2.*explorer|ros2 launch explorer' | grep -vE "grep|stop\.sh" | awk '{print $1}' | grep -vwE "$me"; }
p=$(list); [ -n "$p" ] && kill -INT $p 2>/dev/null; sleep 2
p=$(list); [ -n "$p" ] && kill -KILL $p 2>/dev/null; true
