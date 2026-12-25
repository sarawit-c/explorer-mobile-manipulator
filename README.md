# Explorer AMM: หุ่นสำรวจกลางแจ้งพร้อมแขนกล

Husky A300 + Kinova Gen3 6DoF + Robotiq 2F-85 ออกสำรวจพื้นที่ที่ไม่มีแผนที่ จำแนกวัตถุ หยิบกระบอกตัวอย่าง แล้วนำกลับจุดเริ่ม
(ROS 2 Jazzy + Gazebo Harmonic) แยกขาดจาก `~/ros2_ws`

## ติดตั้งบนเครื่องใหม่
ต้องมี Ubuntu 24.04, ROS 2 Jazzy (รวม Nav2, MoveIt 2, robot_localization, ros_gz, gz_ros2_control) แล้ว clone มาไว้ที่ `~/explorer_ws`
```bash
cd ~/explorer_ws && python3 -m venv --system-site-packages .venv && .venv/bin/pip install onnxruntime==1.32.0
```
ถ้าจะฝึกตัวจำแนกใหม่ ติดตั้ง `torch torchvision onnx onnxscript` เพิ่มใน `.venv` ด้วย

## เริ่มใช้งาน
```bash
cd ~/explorer_ws && source env.sh && colcon build --symlink-install && source env.sh
ros2 launch explorer_bringup bringup.launch.py mission:=true
```
เปิดทั้ง Gazebo และ RViz แล้วเริ่มภารกิจเอง ไม่ใส่ `mission:=true` = เปิดระบบเฉยๆ สั่งเดินด้วยปุ่ม **2D Goal Pose** ใน RViz ได้
หยุดทุกอย่าง: `./stop.sh`

| ตัวเลือก | ความหมาย |
|---|---|
| `seed:=1` ถึง `10` | สนามคนละแบบ (วัตถุ ต้นไม้ เนิน ต่างกัน) |
| `gui:=false` `rviz:=false` | ปิดหน้าต่าง เพื่อให้เร็วขึ้น |
| `noise_seed:=N` | สุ่มความคลาดเคลื่อน GNSS/IMU อีกชุด |

สร้างสนามใหม่: `python3 src/explorer_gazebo/scripts/generate_site.py --seed 11` แล้ว `colcon build --symlink-install`
ทดสอบอัตโนมัติพร้อมกรรมการอิสระ: `./run_trials.sh "1 2 3"` ผลอยู่ใน `reports/runs/`

กล้องใน Gazebo ตามหุ่นให้อัตโนมัติ ![Gazebo](docs/images/gazebo_sample_in_tray.png)

## สิ่งที่เห็นใน RViz
![RViz](docs/images/rviz.png)

- **ภาพกล้อง** มีกรอบ ชื่อชนิด ความมั่นใจ และระยะของวัตถุ
- **ป้ายชื่อบนแผนที่** วัตถุที่จำแนกได้แล้ว (สีส้ม = เป้าหมาย)
- **ขาว/ดำ** แผนที่ที่สร้างสด, **แดง** สิ่งกีดขวางจาก Mid-360, **ม่วง** สิ่งกีดขวางจากกล้อง depth
- **เส้นเขียว** ทางที่วางแผน, **เส้นฟ้า** ทางที่วิ่งจริง, **ข้อความเหนือหุ่น** ขั้นของภารกิจ

## โครงสร้าง
| แพ็กเกจ | หน้าที่ |
|---|---|
| `explorer_description` | โมเดลหุ่น แขน เซ็นเซอร์ ros2_control |
| `explorer_gazebo` | ตัวสร้างสนาม, bridge, ตัวจำลองความคลาดเคลื่อน GNSS (sim เท่านั้น) |
| `explorer_navigation` | EKF + GNSS, แยกพื้น/สิ่งกีดขวางบนเนิน, ทำแผนที่สด, Nav2 |
| `explorer_perception` | จำแนกวัตถุ (ONNX) + วัดระยะ, รายการวัตถุบนแผนที่, `training/` |
| `explorer_manipulation` | MoveIt 2 และขั้นตอนหยิบ/เก็บ |
| `explorer_bringup` | launch รวม, RViz, `mission.py`, `score_run.py` |
| `third_party` | โมเดลจากผู้ผลิต + รายการแก้ไขใน `SOURCES.txt` |

## ฝึกตัวจำแนกใหม่
```bash
python3 src/explorer_perception/training/capture.py --seed 101 --n 425 --out data/train
.venv/bin/python src/explorer_perception/training/train.py --epochs 12
```
ฝึกจากภาพจำลองล้วน ก่อนใช้กับหุ่นจริงต้องเก็บภาพจริงมาฝึกเพิ่ม
