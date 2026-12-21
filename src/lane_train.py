"""Windows/VS Code YOLO26n-seg training and evaluation for the merged lane dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent
DEFAULT_DATA = BASE / "lane-detection-dataset"
DEFAULT_RUN = BASE / "runs" / "lane_yolo26n_seg_v1"
NAMES = ["straight", "left_curve", "right_curve", "intersection"]
SCENES = NAMES + ["no_visible_path"]
COUNTS = {"train": 600, "valid": 150, "test": 350}
PER_SCENE = {"train": 120, "valid": 30, "test": 70}
FLOOR_COUNTS = {
    ("floor_a", "train"): 300, ("floor_a", "valid"): 100, ("floor_a", "test"): 100,
    ("floor_b", "train"): 150, ("floor_b", "valid"): 50,
    ("floor_c", "train"): 150, ("floor_c", "test"): 50,
    ("floor_d", "test"): 200,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, records):
    if not records:
        raise ValueError(f"No records for {path}")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def audit(root):
    """Verify the exact 1100-image merged dataset without changing any source files."""
    root = root.resolve()
    yaml_path = root / "data.yaml"
    require(yaml_path.is_file(), f"Missing {yaml_path}. Extract the merged dataset first.")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    require(cfg.get("names") == NAMES and cfg.get("nc") == 4, "Incorrect class ordering or nc.")
    require([cfg.get(k) for k in ("train", "val", "test")] ==
            ["train/images", "valid/images", "test/images"], "Unexpected data.yaml split paths.")
    manifest_path = root / "merge_report.csv"
    rows = read_csv(manifest_path)
    require(len(rows) == 1100, "Expected 1100 manifest entries.")
    keys = [(r["final_split"], r["merged_filename"]) for r in rows]
    require(len(keys) == len(set(keys)), "Duplicate manifest entries.")
    groups = defaultdict(set)
    for r in rows:
        groups[r["original_recording_id"]].add(r["final_split"])
    require(all(len(s) == 1 for s in groups.values()), "A recording ID crosses dataset splits.")
    floors = Counter((r["environment"], r["final_split"]) for r in rows)
    require(dict(floors) == FLOOR_COUNTS, "Unexpected floor/split distribution.")
    hashes = {}
    fingerprint = hashlib.sha256()

    def add_hash(relative, digest):
        fingerprint.update(relative.encode("utf-8") + b"\0" + digest.encode("ascii") + b"\n")

    for path in (yaml_path, manifest_path, root / "annotation_review.csv"):
        add_hash(path.relative_to(root).as_posix(), sha256(path))
    print("Split      Images   Polygon images   Empty labels")
    for split, total in COUNTS.items():
        imdir, lbdir = root / split / "images", root / split / "labels"
        images = {p.stem: p for p in imdir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        labels = {p.stem: p for p in lbdir.glob("*.txt")}
        part = {r["merged_filename"]: r for r in rows if r["final_split"] == split}
        require(len(images) == len(labels) == len(part) == total, f"{split}: wrong image, label or manifest count.")
        require(images.keys() == labels.keys(), f"{split}: image/label filename mismatch.")
        require(set(part) == {p.name for p in images.values()}, f"{split}: manifest mismatch.")
        dist = Counter(r["scene_category"] for r in part.values())
        require(dict(dist) == dict.fromkeys(SCENES, PER_SCENE[split]), f"{split}: unexpected class distribution.")
        empty = 0
        for stem, image_path in sorted(images.items()):
            raw = image_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            require(digest not in hashes, f"Duplicate bytes: {image_path} and {hashes.get(digest)}")
            hashes[digest] = image_path
            with Image.open(io.BytesIO(raw)) as im:
                require(im.size == (640, 640), f"Wrong image resolution: {image_path}")
                im.verify()
            label_path = labels[stem]
            lines = label_path.read_text(encoding="utf-8").strip().splitlines()
            category = part[image_path.name]["scene_category"]
            require(bool(lines) == (category != "no_visible_path"), f"Foreground/background mismatch: {label_path}")
            if not lines:
                empty += 1
            for line in lines:
                fields = line.split()
                cls = int(fields[0])
                coords = list(map(float, fields[1:]))
                require(0 <= cls < 4 and len(coords) >= 6 and len(coords) % 2 == 0,
                        f"Bad polygon format: {label_path}")
                require(all(math.isfinite(v) and 0 <= v <= 1 for v in coords),
                        f"Invalid normalized polygon coordinates: {label_path}")
                pts = list(zip(coords[::2], coords[1::2]))
                area = abs(sum(x*y2-y*x2 for (x,y),(x2,y2) in zip(pts,pts[1:]+pts[:1]))) / 2
                require(area > 0, f"Degenerate polygon: {label_path}")
            add_hash(image_path.relative_to(root).as_posix(), digest)
            add_hash(label_path.relative_to(root).as_posix(), sha256(label_path))
        require(empty == PER_SCENE[split], f"Unexpected empty-label count: {split}")
        print(f"{split:<10} {total:>6} {total-empty:>16} {empty:>14}")
    print(f"PASS: 1100 image-label pairs, {len(groups)} source IDs, no exact duplicates or shared IDs across splits.")
    print("Note: filename IDs and hashes do not prove independence of edited or near-duplicate footage.")
    return rows, fingerprint.hexdigest()


def review_annotations(root, rows, output):
    output.mkdir(parents=True, exist_ok=True)
    review = read_csv(root / "annotation_review.csv")
    print(f"Flagged annotation records: {len(review)}")
    colors = ["lime", "cyan", "orange", "magenta"]
    for i, flag in enumerate(review, 1):
        matches = [r for r in rows if r["environment"] == flag["environment"]
                   and r["source_filename"] == flag["source_filename"]]
        require(len(matches) == 1, f"Cannot resolve review record: {flag}")
        row = matches[0]
        image_path = root / row["final_split"] / "images" / row["merged_filename"]
        label_path = root / row["final_split"] / "labels" / (image_path.stem + ".txt")
        with Image.open(image_path) as source:
            im = source.convert("RGB")
        draw = ImageDraw.Draw(im)
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            cls = int(fields[0])
            coords = list(map(float, fields[1:]))
            pts = [(x * im.width, y * im.height) for x, y in zip(coords[::2], coords[1::2])]
            draw.line(pts + [pts[0]], fill=colors[cls], width=3)
            draw.text(pts[0], NAMES[cls], fill=colors[cls], stroke_width=1, stroke_fill="black")
        dest = output / f"review_{i:02d}.png"
        im.save(dest)
        print(f"{flag['clip_majority_scene']} / {flag['polygon_classes_in_image']} -> {dest}")


def gpu_info(device=0):
    import torch
    import ultralytics
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__} | Ultralytics: {ultralytics.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA. Install the correct NVIDIA CUDA-enabled PyTorch wheel; see README.")
    require(0 <= device < torch.cuda.device_count(), f"GPU index {device} not available.")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU {device}: {props.name} ({props.total_memory / 2**30:.1f} GiB VRAM)")
    # Verify the GPU can execute a small operation, not only that it is enumerated.
    value = (torch.ones(1, device=f"cuda:{device}") + 1).item()
    require(value == 2, "CUDA computation check failed.")
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
            "gpu": props.name, "vram_gib": round(props.total_memory / 2**30, 2)}


def data_config(root, run):
    """Create a working YAML with absolute paths, without touching the uploaded YAML."""
    configuration = {
        "path": root.resolve().as_posix(), "train": "train/images",
        "val": "valid/images", "test": "test/images", "nc": 4, "names": NAMES,
    }
    path = run / "data_local.yaml"
    path.write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
    return path


def train(args):
    from ultralytics import YOLO
    require(args.confirm_provenance, "Confirm independent recording sources with --confirm-provenance. See README.")
    require(args.confirm_annotations, "Review flagged ground-truth masks with check, then use --confirm-annotations.")
    _, digest = audit(args.data)
    info = gpu_info(args.device)
    run = args.run.resolve()
    require(not run.exists(), f"Run already exists: {run}. Choose a new --run folder.")
    # Store the absolute YAML outside the yet-to-be-created run folder so Ultralytics
    # does not rename the requested run due to an already-existing directory.
    run.parent.mkdir(parents=True, exist_ok=True)
    config = run.parent / (run.name + "_data.yaml")
    cfg = dict(path=args.data.resolve().as_posix(), train="train/images",
               val="valid/images", test="test/images", nc=4, names=NAMES)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    model = YOLO("yolo26n-seg.pt")
    model.train(
        data=str(config), epochs=args.epochs, imgsz=640, batch=args.batch,
        optimizer="AdamW", lr0=0.001, patience=15, seed=42, deterministic=True,
        device=args.device, workers=args.workers, pretrained=True, amp=True, plots=True,
        fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
        hsv_h=0.0, hsv_s=0.10, hsv_v=0.20,
        project=str(run.parent), name=run.name, exist_ok=False,
    )
    actual = Path(model.trainer.save_dir).resolve()
    require(actual == run, f"Run saved unexpectedly to {actual}; refer to that directory.")
    best = run / "weights" / "best.pt"
    require(best.is_file(), "Training did not create best.pt.")
    info.update(dataset_sha256=digest, best_sha256=sha256(best),
                provenance_confirmed=True, annotations_confirmed=True,
                epochs_requested=args.epochs, batch=args.batch, seed=42)
    write_json(run / "training_info.json", info)
    data_config(args.data, run)
    print(f"Training completed. Best weights: {best}")
    print("Next: python lane_train.py validate (use the same --run and --data arguments if changed).")


def load_run(args):
    from ultralytics import YOLO
    rows, digest = audit(args.data)
    gpu_info(args.device)
    run = args.run.resolve()
    best_path = run / "weights" / "best.pt"
    require(best_path.is_file(), f"Missing {best_path}. Complete training first.")
    info = read_json(run / "training_info.json")
    require(info["dataset_sha256"] == digest, "Dataset changed since training. Start a new experiment.")
    require(info["best_sha256"] == sha256(best_path), "Best model changed since training.")
    model = YOLO(str(best_path))
    actual_names = [model.names[i] for i in range(len(model.names))]
    require(actual_names == NAMES, f"Unexpected checkpoint classes: {actual_names}")
    return run, best_path, model, rows, digest, data_config(args.data, run)


def segmentation_metrics(model, config, split, args, run):
    val = model.val(data=str(config), split=split, imgsz=640, batch=args.batch,
                    device=args.device, workers=args.workers, plots=True,
                    project=str(run), name="validation" if split == "val" else "test",
                    exist_ok=True)
    out = {"box_mAP50": float(val.box.map50), "box_mAP50_95": float(val.box.map),
           "mask_mAP50": float(val.seg.map50), "mask_mAP50_95": float(val.seg.map)}
    print(json.dumps(out, indent=2))
    write_json(run / ("validation_segmentation_metrics.json" if split == "val" else
                      "test_segmentation_metrics.json"), out)


def top_predictions(model, root, rows, split, args):
    part = [dict(r) for r in rows if r["final_split"] == split]
    paths = [str(root / split / "images" / r["merged_filename"]) for r in part]
    detected = {}
    # Chunk paths explicitly. List-based inference can otherwise load a whole
    # list as one batch even when stream=True is specified.
    for start in range(0, len(paths), args.batch):
        chunk = paths[start:start + args.batch]
        for res in model.predict(source=chunk, imgsz=640, conf=0.01, batch=args.batch,
                                 device=args.device, stream=True, verbose=False):
            if res.boxes is None or len(res.boxes) == 0:
                value = ("no_visible_path", 0.0)
            else:
                j = int(res.boxes.conf.argmax().item())
                value = (NAMES[int(res.boxes.cls[j].item())], float(res.boxes.conf[j].item()))
            detected[Path(res.path).name] = value
    require(set(detected) == {r["merged_filename"] for r in part}, "Missing or unexpected predictions.")
    for row in part:
        row["highest_class"], row["confidence"] = detected[row["merged_filename"]]
    return part


def chosen_scenes(rows, threshold):
    return [r["highest_class"] if r["confidence"] >= threshold else "no_visible_path" for r in rows]


def report(rows, threshold, output, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    true = [r["scene_category"] for r in rows]
    pred = chosen_scenes(rows, threshold)
    info = classification_report(true, pred, labels=SCENES, zero_division=0, output_dict=True)
    print(f"{name}: n={len(rows)}, accuracy={accuracy_score(true, pred):.4f}")
    print(classification_report(true, pred, labels=SCENES, zero_division=0))
    write_json(output / f"{name}_scene_report.json", info)
    records = []
    for label, scores in info.items():
        record = {"category": label, "precision": "", "recall": "", "f1-score": "", "support": "", "accuracy": ""}
        if isinstance(scores, dict):
            record.update(scores)
        else:
            record["accuracy"] = scores
        records.append(record)
    write_csv(output / f"{name}_scene_report.csv", records)
    write_csv(output / f"{name}_scene_predictions.csv", [
        dict(r, prediction=p) for r, p in zip(rows, pred)
    ])
    cm = confusion_matrix(true, pred, labels=SCENES)
    with (output / f"{name}_scene_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true / predicted", *SCENES])
        writer.writerows([[label, *line] for label, line in zip(SCENES, cm.tolist())])
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.colorbar(ax.imshow(cm, cmap="Blues"), ax=ax)
    ax.set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=SCENES, yticklabels=SCENES,
           xlabel="Predicted category", ylabel="Ground truth", title=f"{name} (n={len(rows)})")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(output / f"{name}_scene_confusion_matrix.png", dpi=160)
    plt.close(fig)


def validate(args):
    from sklearn.metrics import f1_score
    run, best, model, rows, digest, config = load_run(args)
    require(not (run / "test_started.json").exists(), "Test has already been started. Do not retune this experiment.")
    segmentation_metrics(model, config, "val", args, run)
    predictions = top_predictions(model, args.data, rows, "valid", args)
    true = [r["scene_category"] for r in predictions]
    scores = [
        {"threshold": t, "macro_f1": float(f1_score(true, chosen_scenes(predictions, t),
                                                  labels=SCENES, average="macro", zero_division=0))}
        for t in (0.30, 0.40, 0.50, 0.60, 0.70)
    ]
    selected = max(scores, key=lambda r: (r["macro_f1"], r["threshold"]))
    threshold = selected["threshold"]
    write_csv(run / "validation_thresholds.csv", scores)
    report(predictions, threshold, run, "validation")
    write_json(run / "scene_threshold.json", {
        "threshold": threshold, "selection": "validation_macro_f1",
        "validation_macro_f1": selected["macro_f1"], "dataset_sha256": digest,
        "best_sha256": sha256(best),
    })
    print(f"Selected scene confidence threshold: {threshold:.2f} (validation only)")


def test(args):
    require(args.confirm_final, "Freeze your model and threshold using validation before final test; use --confirm-final.")
    run, best, model, rows, digest, config = load_run(args)
    require(not (run / "test_started.json").exists(),
            "Final test already started for this run. Do not retune based on the test set.")
    frozen = read_json(run / "scene_threshold.json")
    require(frozen["dataset_sha256"] == digest and frozen["best_sha256"] == sha256(best),
            "Dataset or weights changed after validation.")
    threshold = float(frozen["threshold"])
    # Mark the test before viewing any results. If execution fails mid-test, inspect
    # the failure rather than choosing/tuning a new model based on partial results.
    write_json(run / "test_started.json", frozen)
    segmentation_metrics(model, config, "test", args, run)
    predictions = top_predictions(model, args.data, rows, "test", args)
    report(predictions, threshold, run, "all_test")
    report([r for r in predictions if r["environment"] == "floor_d"], threshold, run, "floor_d")
    report([r for r in predictions if r["environment"] != "floor_d"], threshold, run, "floors_a_c")
    write_json(run / "test_completed.json", {"completed": True, "threshold": threshold})
    print(f"Final evaluation saved in {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gpu = commands.add_parser("gpu", help="Check that CUDA works")
    gpu.add_argument("--device", type=int, default=0)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Directory containing data.yaml and train/valid/test")
    run_options = argparse.ArgumentParser(add_help=False, parents=[common])
    run_options.add_argument("--run", type=Path, default=DEFAULT_RUN)
    run_options.add_argument("--device", type=int, default=0)
    run_options.add_argument("--batch", type=int, default=16)
    run_options.add_argument("--workers", type=int, default=0, help="0 is a reliable Windows starting point")
    check = commands.add_parser("check", parents=[common], help="Validate dataset and export review overlay")
    check.add_argument("--review-dir", type=Path, default=BASE / "annotation_review")
    tr = commands.add_parser("train", parents=[run_options], help="Train YOLO26n-seg")
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument("--confirm-provenance", action="store_true")
    tr.add_argument("--confirm-annotations", action="store_true")
    commands.add_parser("validate", parents=[run_options], help="Evaluate validation and select threshold")
    te = commands.add_parser("test", parents=[run_options], help="Evaluate final frozen model on the test set")
    te.add_argument("--confirm-final", action="store_true")
    args = parser.parse_args()
    if hasattr(args, "batch") and args.batch <= 0:
        parser.error("--batch must be a positive integer.")
    if hasattr(args, "epochs") and args.epochs <= 0:
        parser.error("--epochs must be a positive integer.")
    if args.command == "gpu":
        gpu_info(args.device)
    elif args.command == "check":
        rows, digest = audit(args.data)
        review_annotations(args.data, rows, args.review_dir)
        print(f"Dataset fingerprint: {digest}")
    elif args.command == "train":
        train(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "test":
        test(args)


if __name__ == "__main__":
    # The main guard is essential for Windows multiprocessing.
    import multiprocessing
    multiprocessing.freeze_support()
    main()
