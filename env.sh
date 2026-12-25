# source this: clean ROS 2 Jazzy environment that never mixes with other workspaces
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH ROS_PACKAGE_PATH GZ_SIM_RESOURCE_PATH GZ_SIM_SYSTEM_PLUGIN_PATH
export PYTHONPATH=
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '_ws/' | paste -sd:)
source /opt/ros/jazzy/setup.bash
export EXPLORER_WS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$EXPLORER_WS/install/local_setup.bash" ] && source "$EXPLORER_WS/install/local_setup.bash"
# GPU rendering under WSL; harmless elsewhere
if grep -qi microsoft /proc/version; then export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA; fi
export FASTRTPS_DEFAULT_PROFILES_FILE=$EXPLORER_WS/fastdds.xml      # camera images fit in shared memory
