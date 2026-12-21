# Development of a Vision-Based Autonomous Lane-Following Robot Using YOLO26 Instance Segmentation

**Team Pokdet · BSCS-4B · CSEC 5 Computer Vision · Lane Detection**  
- Bañares, John Kenneth M.
- Concepcion, Gabriel S.
- Recierdo, Ma. Francheska R.
- Sarcauga, Justine Aaron F.
- Sael, Marc Dexter S.
- Verga, Francisco S. III
 
Course instructor — Elena Clarexe Gulane

![Approved 2WD platform](demonstration/side.jpg)

The robot follows a single strip of black tape on an indoor floor. A mounted phone sends live images to a laptop over Wi-Fi. The laptop identifies the path, measures its position and requests a short wheel movement. Each subsequent movement requires fresh visual evidence.

## Submission index

- [Project report](docs/Team_Pokdet_Final_Report_v3.pdf) · [Activity 7](docs/Team_Pokdet_Activity_7_v3.pdf)
- [Dataset and splits](lane-detection-dataset/README.md) · [Model and threshold](models/README.md)
- [Training and evaluation](lane_train.py) · [Dataset preparation](merge_datasets_fixed.py)
- [Vision and steering](lane_robot_intersection_forward.py) · [ESP32 firmware](firmware/LaneRobotController/LaneRobotController.ino)
- [Evaluation records](results/evaluation/) · [Development video and log](results/development/)
- [Robot photos and demonstration index](demonstration/README.md) · [Test 1](results/test_1/) · [Test 2](results/test_2/)

## System

Infinix Note 40 Pro with IP Webcam → OpenCV on Windows → Ultralytics YOLO26n-seg on CPU → mask position and confidence checks → HTTP over Wi-Fi → ESP32 DevKit → L298N → two 6 V geared motors and a caster. A battery, switch and LM2596 supply the mobile assembly. The laptop remains connected wirelessly throughout.

The model predicts four mask classes. A missing or low-confidence prediction yields a fifth scene outcome, no visible path. At a 0.70 cutoff, the controller checks the near and far tape offsets, confirms consistent decisions on distinct frames and stops between pulses. The laptop uses a ±0.12 steering tolerance. With a valid near target, straight lanes use 65% near and 35% far offset. Curves use equal weights. When the far sample is missing, the near sample alone guides steering.

| Scene | Action in the submitted configuration |
|---|---|
| Straight | Move forward if centered, otherwise correct the lateral offset. |
| Left or right curve | Follow the measured path. Power the right wheel to turn left and the left wheel to turn right. A centered curve receives a short forward pulse. |
| Intersection | Use a 250 ms forward pulse at PWM 170 on each wheel if the near offset is within ±0.45. The usual settling wait remains. Only use this on a clear track with a straight exit. |
| No visible path | Withhold movement and look for a reliable path while stationary for up to two seconds. Pause if recovery fails. |

The default is straight-through crossing. Use `--stop-at-intersection` if the assessment requires a terminal stop. The legacy `--cross-straight` option adds a two-second hold and a separate exit check. Select only one mode.

## Dataset and training

The team selected 500 original smartphone frames from Floor A and added 200 each from Floors B, C and D. Roboflow polygon annotations cover four lane classes. Empty labels represent no visible path. Each of the five conditions contributes 220 images. [Split details](lane-detection-dataset/README.md) cover 600 training, 150 validation and 350 test images, including 200 test-only Floor D images.

The team fine-tuned YOLO26n-seg on an RTX 3050 Laptop GPU for 50 epochs with batch size 8 and input size 640. [Weights](models/best.pt) and [threshold configuration](models/scene_threshold.json) must stay together. The script checks the model digest and class order. The ESP32 uses a separate USB power bank. The LM2596 supplies the motor driver from the battery.

## Setup and operation

1. Unzip or clone the whole project. Open PowerShell in the folder containing this README. Use Python 3.11. The training environment is recorded in results/evaluation/training_info.json. For GPU retraining install a compatible CUDA build of PyTorch first.
2. Create the environment and check the data.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python lane_train.py check
python verify_submission.py
```

3. Copy the firmware folder outside Git before entering local Wi-Fi credentials. Use Arduino IDE with ESP32 board support, select the correct DevKit and port, upload with motor power disconnected, and read the IP address in Serial Monitor at 115200 baud. The sketch maps ENA/IN1/IN2 to GPIO 25/26/27 and ENB/IN3/IN4 to 33/18/19. Remove the ENA/ENB jumper caps for PWM. Verify common ground and the physical channel order. Keep the HTTP controller on a trusted private network.
4. Secure the rear camera facing the track in landscape mode. Start IP Webcam at 640 × 480. Use the same network for all devices. Replace both example addresses below. Preview first with motors off.

```powershell
$phone = "http://192.168.254.150:8080/video"
$board = "192.168.254.100"
python lane_robot_intersection_forward.py --source $phone --device cpu
curl.exe "http://$board/status"
```

5. Secure the robot with wheels raised and keep the switch accessible. Confirm the board is disarmed and the wheels stop automatically. Check each physical side before a floor trial. The tested wiring uses swapped channels. If wiring differs, verify the order before driving.

```powershell
python lane_robot_intersection_forward.py --esp32 $board --execute --wheel-test left --motor-order swapped
python lane_robot_intersection_forward.py --esp32 $board --execute --wheel-test right --motor-order swapped
```

6. After the wheel checks, place the robot on a clear floor track. Keep the power switch accessible.

```powershell
python lane_robot_intersection_forward.py --source $phone --esp32 $board --device cpu --execute --motor-order swapped --pwm 170 --pulse-ms 250 --inner-pwm 0 --curve-pulse-ms 220 --turn-pulse-ms 250 --early-turn-ms 220 --deadband 0.12 --settle 0.60 --recovery-s 2 --save-video
```

A starts autonomous operation. Space pauses and requests STOP. Q or Esc exits. Cut physical power if STOP fails. Recheck on a clear level course before the final test. No manual steering during assessment. Save the CSV and MP4 from results under the relevant test folder.

## Live tests

- [Test 1 · Figure-8](results/test_1/README.md) contains the test protocol and practice layout. Continuous course evidence is outstanding.
- [Test 2 · Lane detection](results/test_2/README.md) contains seven log/video pairs and seven external clips across five conditions. Across 2,550 observations, the controller logged 123 movement pulses and 17 model stops. The 14 intersection pulses span multiple attempts. No full-course success rate can be calculated.
- [Example forward decision](demonstration/cross.jpg) and [later alignment stop](demonstration/offset.jpg) come from the same run. The team recorded the no-path scene while paused.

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

The initial training weights may need to download. New runs go under runs/. Leave the submitted model intact. The optional [delay test](lane_delay_test.py) imports the same controller and uses no motor client. Run `python lane_delay_test.py --source $phone --device cpu` with the camera pointed at the test display.
