# Explorer AMM: an outdoor mobile manipulator that finds and brings back samples

A ROS 2 Jazzy + Gazebo Harmonic simulation of an Autonomous Mobile Manipulator (AMM), a mobile robot with an arm.
Starting without a map, the robot explores an outdoor site, recognises the objects it sees, picks up a sample container and carries it back to where it started.

![The robot in Gazebo with the sample container in its tray](docs/images/gazebo_sample_in_tray.png)

**Result:** 10 of 10 simulated sites completed, one run per site. Seven of those sites were never used during tuning. See the [test report](reports/2026-12-24_sample_return_10_sites.md) (in Thai).
This is simulation only; nothing has been tested on a real robot.

## The robot

| Part | Model | Used for |
|---|---|---|
| Base | Clearpath Husky A300 | Driving on rough ground |
| Arm | Kinova Gen3 6DoF | Reaching and lifting |
| Gripper | Robotiq 2F-85 | Grasping the container |
| GNSS | 2 × u-blox ZED-F9P | Position and heading |
| LiDAR | Livox Mid-360 | Obstacle detection |
| Depth camera | Orbbec Gemini 345Lg | Object recognition and distance |

## How it works

1. **Explore.** The robot drives to the viewpoint that shows the most uninspected ground for the travel time. It is not a random walk.
2. **Identify.** A detector (Faster R-CNN, MobileNetV3) recognises 7 classes: sample container, plastic bottle, soda can, traffic cone, wooden crate, rock and tree. A likely container is checked again from close by before the robot tries to pick it up.
3. **Pick and store.** MoveIt 2 moves the arm. The robot checks that it is holding the container, retries if it is not, and places it in the tray.
4. **Return.** Nav2 drives the robot back to its starting point.

## Installation

You need Ubuntu 24.04 and ROS 2 Jazzy with Nav2, MoveIt 2, robot_localization, ros_gz, gz_ros2_control and vision_msgs.

```bash
git clone https://github.com/sarawit-c/explorer-mobile-manipulator.git ~/explorer_ws
cd ~/explorer_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
python3 -m venv --system-site-packages .venv
.venv/bin/pip install onnxruntime==1.32.0
source env.sh && colcon build --symlink-install
```

These steps have not yet been tried on a clean machine, so you may need extra packages. Development was done on WSL2 with an NVIDIA GPU.

## Run the mission

Run `source env.sh` in every new terminal first.

```bash
cd ~/explorer_ws && source env.sh
ros2 launch explorer_bringup bringup.launch.py mission:=true seed:=3
```

This opens Gazebo and RViz and starts the mission. To stop everything, run `./stop.sh`.

| Option | Default | Meaning |
|---|---|---|
| `mission:=true` | `false` | Start the mission immediately. Without it, drive the robot with **2D Goal Pose** in RViz |
| `seed:=1` … `10` | `1` | Choose the site. The same seed always gives the same site |
| `gui:=false`, `rviz:=false` | `true` | Run without the Gazebo or RViz window |
| `noise_seed:=N` | `0` | Use a different set of GNSS/IMU errors |

The Gazebo camera follows the robot. To release it, run this about 20 seconds after launch:

```bash
gz topic -t /gui/track -m gz.msgs.CameraTrack -p 'track_mode: NONE'
```

### Create a new site

```bash
python3 src/explorer_gazebo/scripts/generate_site.py --seed 11 && colcon build --symlink-install
```

### Run automated trials

```bash
./run_trials.sh "1 2 3"
```

Trials run without windows. A separate referee scores each one from the simulator's ground truth, not from what the robot reports. Results go to `reports/runs/` and replace earlier results for the same site and noise seed.

## What you see in RViz

![RViz during exploration](docs/images/rviz.png)

- **Camera image:** boxes with class, confidence and distance
- **Labels on the map:** recognised objects; the target is orange
- **White / black / grey ground:** free / occupied / unknown
- **Light purple ground:** already inspected by the camera
- **Red and purple points:** obstacles from the LiDAR and the depth camera
- **Green and blue lines:** planned path and path driven
- **Text above the robot:** current mission step

## Packages

| Package in `src/` | Contents |
|---|---|
| `explorer_description` | Robot model, sensors and ros2_control setup |
| `explorer_gazebo` | Site generator, ROS–Gazebo bridge and GNSS/IMU error simulation |
| `explorer_navigation` | Localization, terrain segmentation, mapping and Nav2 |
| `explorer_perception` | Object detector, object map and training scripts |
| `explorer_manipulation` | MoveIt 2 setup, picking and storing |
| `explorer_bringup` | Main launch file, RViz layout, mission and referee |
| `third_party` | Vendor robot models; sources and local changes are in `SOURCES.txt` |

## Retrain the detector

Install the training packages, capture images from the simulator, then train. Training replaces the current model.

```bash
.venv/bin/pip install torch torchvision onnx onnxscript
for s in 101 102 103 104; do python3 src/explorer_perception/training/capture.py --seed $s --n 425 --out data/train; done
python3 src/explorer_perception/training/capture.py --seed 105 --n 200 --out data/val
.venv/bin/python src/explorer_perception/training/train.py --epochs 12
```

## Limitations

- The detector was trained only on simulated images. It needs real images before use on a real robot.
- Localization relies on GNSS. There is no LiDAR-based fallback if the signal is lost for long.
- Only upright containers can be picked up, and the finger control is specific to the simulation.
- The referee checks collisions for the base only, not for the arm.

## More documentation (in Thai)

- [Project report](docs/project_report.md), including more terminal commands
- [Design document](docs/design.md)

## Licence

The `explorer_*` packages declare BSD-3-Clause. Vendor models in `src/third_party/` keep their own licences.
