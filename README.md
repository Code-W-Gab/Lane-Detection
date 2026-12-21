# Camera-Based Lane Detection and Autonomous Navigation for a 2WD Mobile Robot

**Team Pokdet · BS Computer Science · Lane Detection**  
Group members — add the final roster before submission.

The robot follows a single strip of black tape on an indoor floor. A mounted phone sends live images to a laptop over Wi-Fi. The laptop identifies the path, measures its position and requests a short wheel movement. Each subsequent movement requires fresh visual evidence.

## Submission index

- [Project report](docs/Team_Pokdet_Final_Report.pdf)
- [Dataset and splits](lane-detection-dataset/README.md) · [Model and threshold](models/README.md)
- [Training and evaluation](lane_train.py)
- [Vision and steering](lane_robot_option_b.py) · [ESP32 firmware](firmware/LaneRobotController/LaneRobotController.ino)
- [Evaluation records](results/evaluation/) · [Development video and log](results/development/)
- [Robot photos and demonstration index](demo/README.md)

## System

Infinix Note 40 Pro with IP Webcam → OpenCV on Windows → Ultralytics YOLO26n-seg on CPU → mask position and confidence checks → HTTP over Wi-Fi → ESP32 DevKit → L298N → two 6 V geared motors and a caster. A battery, switch and LM2596 supply the mobile assembly. The laptop remains connected wirelessly throughout.

The model predicts four mask classes. A missing or low-confidence prediction yields a fifth scene outcome, no visible path. At a 0.70 cutoff, the controller checks the near and far tape offsets, confirms consistent decisions on distinct frames and stops between pulses. Intersection handling defaults to STOP. The optional --cross-straight mode is for a clear through route only.

## Setup and operation

1. Unzip or clone the whole project. Open PowerShell in the folder containing this README. Use Python 3.11. The training environment is recorded in results/evaluation/training_info.json. For GPU retraining install a compatible CUDA build of PyTorch first.
2. Create the environment and check the data.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python lane_train.py check
```

3. Copy the firmware folder outside Git before entering local Wi-Fi credentials. Use Arduino IDE with ESP32 board support, select the correct DevKit and port, upload with motor power disconnected, and read the IP address in Serial Monitor at 115200 baud. The sketch maps ENA/IN1/IN2 to GPIO 25/26/27 and ENB/IN3/IN4 to 33/18/19. Remove the ENA/ENB jumper caps for PWM. Verify common ground and the physical channel order. Keep the HTTP controller on a trusted private network.
4. Secure the rear camera facing the track in landscape mode. Start IP Webcam at 640 × 480. Use the same network for all devices. Replace both example addresses below. Preview first with motors off.

```powershell
$phone = "http://192.168.254.150:8080/video"
$board = "192.168.254.100"
python lane_robot_option_b.py --source $phone --device cpu
curl.exe "http://$board/status"
```

5. Secure the robot with wheels raised and keep the switch accessible. Confirm the board is disarmed and the wheels stop automatically. Check each physical side before a floor trial. The tested wiring uses swapped channels. If wiring differs, verify the order before driving.

```powershell
python lane_robot_option_b.py --esp32 $board --execute --wheel-test left --motor-order swapped
python lane_robot_option_b.py --esp32 $board --execute --wheel-test right --motor-order swapped
python lane_robot_option_b.py --source $phone --esp32 $board --device cpu --execute --motor-order swapped --pwm 170 --pulse-ms 250 --turn-pulse-ms 150 --settle 0.60 --save-video
```

A starts autonomous operation. Space pauses and requests STOP. Q or Esc exits. Cut physical power if STOP fails. Recheck on a clear level course before the final test. No manual steering during assessment. Save the CSV and MP4 from results under the relevant test folder.

## Evaluation

All 350 held-out scene labels matched. Mask mAP50–95 was 0.8952. Observation 184 in the development log shows a straight path at 0.9211 confidence and a 250 ms forward command. Observation 61 shows partial obstruction and a 0.0448 score while paused. Neither measurement establishes course completion.

![Straight detection](results/development/24.875.png)

For a separate GPU experiment, review the generated overlays and original recording groups before confirming. Run validation before the single final evaluation. Never select settings on the held-out test set.

```powershell
python lane_train.py gpu
python lane_train.py train --batch 8 --epochs 50 --confirm-provenance --confirm-annotations
python lane_train.py validate --batch 8
python lane_train.py test --batch 8 --confirm-final
```

The initial training weights may need to download. New runs go under runs/. Leave the submitted model intact. The optional lane_delay_test.py imports lane_robot_crossing.py for the earlier timing experiment. Use lane_robot_option_b.py for robot operation.
