# Test 2 · Lane detection

These individual trials document five conditions. Matching MP4 and CSV stems identify the same controller session. External clips are grouped by scene because their exact synchronization with each log has not been established.

| Condition | Annotated video | Log | Observations | Pulses | Crossing pulses | Model stops |
|---|---|---|---:|---:|---:|---:|
| straight | [092453](straight/robot_pulses_20261221_092453.mp4) | [CSV](straight/robot_pulses_20261221_092453.csv) | 288 | 26 | 0 | 1 |
| right curve | [101655](right_curve/robot_pulses_20261221_101655.mp4) | [CSV](right_curve/robot_pulses_20261221_101655.csv) | 776 | 27 | 0 | 4 |
| left curve | [102358](left_curve/robot_pulses_20261221_102358.mp4) | [CSV](left_curve/robot_pulses_20261221_102358.csv) | 299 | 30 | 0 | 1 |
| left curve | [102547](left_curve/robot_pulses_20261221_102547.mp4) | [CSV](left_curve/robot_pulses_20261221_102547.csv) | 186 | 17 | 0 | 1 |
| intersection | [104253](intersection/robot_pulses_20261221_104253.mp4) | [CSV](intersection/robot_pulses_20261221_104253.csv) | 561 | 13 | 8 | 5 |
| intersection | [104434](intersection/robot_pulses_20261221_104434.mp4) | [CSV](intersection/robot_pulses_20261221_104434.csv) | 350 | 10 | 6 | 5 |
| no visible path | [104717](no_visible_path/robot_pulses_20261221_104717.mp4) | [CSV](no_visible_path/robot_pulses_20261221_104717.csv) | 90 | 0 | 0 | 0 |
| Total | | | 2,550 | 123 | 14 | 17 |

A completed pulse is a command followed by a STOP acknowledgment. Model stops exclude ordinary pulse endings. Paused observations remain in the totals. All 90 no-path observations were paused. The clips cannot establish active braking distance or an uninterrupted lap.

## External robot views

- [intersection · 731d7944](intersection/731d7944-9485-403a-9e70-e3920c0c5906.mp4)
- [intersection · a4d5a308](intersection/a4d5a308-9566-43ca-9d5c-daa1dc134341.mp4)
- [left curve · b627a2a4](left_curve/b627a2a4-f83f-4e16-ae7a-ca4e96ec881a.mp4)
- [no visible path · a4649f71](no_visible_path/a4649f71-fb26-4d5a-b038-2aac9bdbcbcf.mp4)
- [right curve · 2d83d8dc](right_curve/2d83d8dc-b3dc-41a9-8326-522d1d2262c6.mp4)
- [right curve · d54c875e](right_curve/d54c875e-ff8f-4871-aeca-5f0fb3c39b75.mp4)
- [straight · 15b655f1](straight/15b655f1-87d5-4018-bd33-a150855f5509.mp4)

## Observations

- The straight session logged 15 forward pulses and 11 corrections.
- The left-curve sessions logged 27 forward pulses and 20 corrections. The right-curve session logged 13 forward pulses and 14 corrections. A correction follows mask position, so its direction can differ from the scene name.
- At observation 70 in run 104434 the tape offset exceeded the alignment limit despite high confidence. [Compare the two frames](../../demonstration/README.md).
- For a full specialization assessment, include the complete external run with the corresponding live output and identify any interventions.
