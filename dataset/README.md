# Team Pokdet indoor tape dataset

Team-collected smartphone frames from four floor environments, annotated in Roboflow. See data.yaml, split_summary.csv and merge_report.csv. The merged data are included directly. Original exports are only needed to repeat the merge using merge_datasets_fixed.py in a separate directory.

|Floor|Train|Validation|Test|
|---|---:|---:|---:|
|A|300|100|100|
|B|150|50|0|
|C|150|0|50|
|D|0|0|200|
|Total|600|150|350|

Each of straight, left curve, right curve, intersection and no visible path has 120/30/70 images. Four polygon IDs follow data.yaml order. Empty labels represent background. Keep frames from the same recording together. Audited IDs cannot exclude edited copies with different names. Keep original footage and provenance records for review.
