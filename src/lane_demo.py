"""Phase 6: vision-only lane segmentation and steering preview.

This program does not connect to a motor controller or send robot commands.
The checkpoint and the confidence threshold are the frozen evaluation pair.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
NAMES = ["straight", "left_curve", "right_curve", "intersection"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def frozen_model(weights: Path, config: Path) -> float:
    saved = json.loads(config.read_text(encoding="utf-8"))
    threshold = float(saved["threshold"])
    if not 0 < threshold <= 1:
        raise ValueError("Invalid frozen confidence threshold.")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != saved["best_sha256"]:
        raise ValueError("Checkpoint hash differs from scene_threshold.json. Use the matched evaluation files.")
    return threshold


def choose_scene(scores, classes, threshold):
    """Reproduce the evaluated scene rule: select the top candidate, then threshold."""
    scores = np.asarray(scores, dtype=float)
    classes = np.asarray(classes, dtype=int)
    if len(scores) != len(classes):
        raise ValueError("Detection class and confidence arrays differ in length.")
    if len(scores) == 0:
        return "no_visible_path", None, 0.0
    idx = int(np.argmax(scores))
    score = float(scores[idx])
    if not math.isfinite(score) or score < threshold:
        return "no_visible_path", None, score
    cid = int(classes[idx])
    if not 0 <= cid < len(NAMES):
        raise ValueError(f"Unexpected class ID: {cid}")
    return NAMES[cid], idx, score


def locate_tape(mask: np.ndarray):
    """Sample an approximate target on the predicted mask near the robot.

    Accept a single contiguous, supported run in the lower image. No image
    thresholding is used to find tape: the input is the learned segmentation
    mask. Multiple runs / inadequate support are ambiguous and return None.
    """
    if mask.ndim != 2:
        return None
    h, w = mask.shape
    if h < 20 or w < 20:
        return None
    for fraction in (.80, .72, .64):
        y = int((h - 1) * fraction)
        radius = max(2, round(h * .015))
        band = mask[max(0, y-radius):min(h, y+radius+1)] > .5
        active = np.flatnonzero(band.mean(axis=0) >= .35)
        if not len(active):
            continue
        chunks = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
        chunks = [c for c in chunks if len(c) >= max(2, round(w * .003))]
        if len(chunks) != 1:
            return None
        run = chunks[0]
        x = float((run[0] + run[-1]) / 2)
        center = (w - 1) / 2
        return (x, y, (x - center) / max(center, 1))
    return None


def preview(scene: str, target):
    # This is only a visualization, never a physical motor command.
    if scene == "no_visible_path":
        return "STOP - no confident lane"
    if scene == "intersection":
        return "HOLD - intersection route pending"
    if target is None:
        return "HOLD - path geometry uncertain"
    offset = target[2]
    if offset < -.06:
        return "STEER LEFT (preview)"
    if offset > .06:
        return "STEER RIGHT (preview)"
    return "FORWARD (preview)"


def analyze(model, frame, threshold, device):
    start = time.perf_counter()
    res = model.predict(source=frame, imgsz=640, conf=.01,
                        retina_masks=True, device=device, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        scene, idx, score = "no_visible_path", None, 0.0
    else:
        scene, idx, score = choose_scene(res.boxes.conf.detach().cpu().numpy(),
                                         res.boxes.cls.detach().cpu().numpy(), threshold)
    mask, target = None, None
    if idx is not None and res.masks is not None and idx < len(res.masks.data):
        raw = res.masks.data[idx].detach().cpu().numpy()
        if raw.shape == frame.shape[:2]:
            mask = raw > .5
            if scene != "intersection":
                target = locate_tape(mask)
    ms = (time.perf_counter() - start) * 1000
    return scene, score, mask, target, preview(scene, target), ms


def render(cv2, frame, scene, score, threshold, mask, target, decision, ms):
    img = frame.copy()
    h, w = img.shape[:2]
    if mask is not None:
        # Draw the selected model-predicted mask, not unrelated candidates.
        img[mask] = (.55 * img[mask] + .45 * np.array([50, 210, 80])).astype(np.uint8)
    center = int((w - 1) / 2)
    cv2.line(img, (center,h//2), (center,h-1), (255,255,255), 1)
    if target is not None:
        x,y,offset = target
        p = (round(x), int(y))
        cv2.circle(img,p,6,(0,255,255),-1)
        cv2.line(img,(center,int(y)),p,(0,255,255),2)
        offset_text = f"Offset: {offset:+.3f} ({offset*100:+.1f}% of half width)"
    else:
        offset_text = "Offset: unavailable"
    # Use a separate info strip to avoid obscuring tape in the image.
    scale = max(.42, min(.8, w / 800))
    line_height = max(20, int(30*scale/.8))
    lines = [
        f"Scene: {scene.upper()} | Top score: {score:.3f} | Gate: {threshold:.2f}",
        offset_text,
        decision,
        f"Prediction + mask processing: {ms:.1f} ms | {1000/max(ms,.001):.1f} processing FPS",
        "VISION PREVIEW ONLY - motors disabled"
    ]
    canvas = np.zeros((h+line_height*len(lines)+10,w,3),dtype=np.uint8)
    canvas[:h] = img
    for i,line in enumerate(lines):
        # Fit text even with low-resolution ESP32-CAM sources.
        font=cv2.FONT_HERSHEY_SIMPLEX
        text_w=cv2.getTextSize(line,font,scale,1)[0][0]
        fitted=scale*min(1,(w-12)/max(text_w,1))
        cv2.putText(canvas,line,(6,h+(i+1)*line_height),font,fitted,
                    (50,235,110) if i==0 and scene!="no_visible_path" else (235,235,235),
                    1,cv2.LINE_AA)
    return canvas


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,help="Image/video path, webcam index (0), or camera URL")
    p.add_argument("--weights",type=Path,default=BASE/"models"/"best.pt")
    p.add_argument("--threshold-file",type=Path,default=BASE/"models"/"scene_threshold.json")
    p.add_argument("--device",default="auto",help="auto, cpu, or CUDA index such as 0")
    p.add_argument("--output",type=Path,help="Optional .jpg/.png for images, .mp4 for video")
    p.add_argument("--log",type=Path,help="Optional CSV log of scenes, scores, offsets and processing times")
    p.add_argument("--no-show",action="store_true",help="Do not open the OpenCV preview window")
    p.add_argument("--max-frames",type=int,default=0,help="Stop after N frames (0 = unlimited)")
    args=p.parse_args()
    if args.max_frames<0: p.error("--max-frames must be nonnegative")
    threshold=frozen_model(args.weights,args.threshold_file)
    import cv2
    import torch
    from ultralytics import YOLO
    device=("0" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    model=YOLO(str(args.weights))
    if model.task!="segment" or [model.names[i] for i in range(len(model.names))]!=NAMES:
        raise ValueError("Unexpected model task or class mapping.")
    print(f"Model: {args.weights}; confidence: {threshold:.2f}; device: {device}")
    print("Vision preview only. Press Q or Esc to quit. No motor communication.")
    src=args.source
    local=Path(src)
    is_image=local.is_file() and local.suffix.lower() in IMAGE_SUFFIXES
    if not is_image and not local.is_file() and not src.isdigit() and not src.startswith(("http://","https://","rtsp://")):
        raise FileNotFoundError(src)
    if args.output:
        suffix=args.output.suffix.lower()
        if is_image and suffix not in {".jpg",".jpeg",".png"}:
            p.error("Image output must end in .jpg or .png.")
        if not is_image and suffix!=".mp4": p.error("Video output must end in .mp4.")
        args.output.parent.mkdir(parents=True,exist_ok=True)
    cap=writer=log_file=None
    frame_num=0
    try:
        if args.log:
            args.log.parent.mkdir(parents=True,exist_ok=True)
            log_file=args.log.open("w",encoding="utf-8",newline="")
            log=csv.writer(log_file)
            log.writerow(["frame","scene","top_score","threshold","target_x","target_y","normalized_offset","decision_preview","processing_ms"])
        if is_image:
            frame=cv2.imread(str(local))
            if frame is None: raise RuntimeError(f"Cannot read {local}")
        else:
            cap=cv2.VideoCapture(int(src) if src.isdigit() else src)
            if not cap.isOpened(): raise RuntimeError("Cannot open camera/video. Check the source, camera access or stream URL.")
            fps=cap.get(cv2.CAP_PROP_FPS)
            fps=fps if math.isfinite(fps) and 1<=fps<=240 else 20.0
        while True:
            if not is_image:
                ok,frame=cap.read()
                if not ok or frame is None:
                    print("Source ended or frame unavailable. Preview stopped.")
                    break
            frame_num+=1
            scene,score,mask,target,decision,ms=analyze(model,frame,threshold,device)
            canvas=render(cv2,frame,scene,score,threshold,mask,target,decision,ms)
            if log_file:
                x,y,offset=target if target is not None else ("","","")
                log.writerow([frame_num,scene,f"{score:.6f}",threshold,x,y,offset,decision,f"{ms:.3f}"])
            if args.output:
                if is_image:
                    if not cv2.imwrite(str(args.output),canvas):
                        raise RuntimeError("Failed to save output image.")
                else:
                    if writer is None:
                        hh,ww=canvas.shape[:2]
                        # Some MP4 encoders require both dimensions to be even.
                        out_w=ww+ww%2
                        out_h=hh+hh%2
                        writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*"mp4v"),fps,(out_w,out_h))
                        if not writer.isOpened():
                            raise RuntimeError("Cannot create output video.")
                    hh,ww=canvas.shape[:2]
                    canvas_save=cv2.copyMakeBorder(canvas,0,hh%2,0,ww%2,cv2.BORDER_CONSTANT,value=(0,0,0))
                    writer.write(canvas_save)
            if is_image or frame_num%30==1:
                print(f"{frame_num}: {scene} | {score:.3f} | {decision} | {ms:.1f}ms")
            if not args.no_show:
                cv2.imshow("Lane vision demo (no motor control)",canvas)
                if cv2.waitKey(0 if is_image else 1)&0xFF in (ord("q"),27):
                    break
            if is_image or (args.max_frames and frame_num>=args.max_frames):
                break
        if frame_num==0: raise RuntimeError("No frames processed.")
    finally:
        if cap is not None: cap.release()
        if writer is not None: writer.release()
        if log_file is not None: log_file.close()
        if not args.no_show: cv2.destroyAllWindows()
    print(f"Processed {frame_num} frame(s).")


if __name__=="__main__":
    main()
