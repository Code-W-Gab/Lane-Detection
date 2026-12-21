"""Stable lane robot. Preview by default. Supervised, bounded pulses.
No motor motion on a prediction below the validated confidence threshold.
Intersection-forward mode is for a clear course with straight-through intersections.
Use --stop-at-intersection for the original terminal stop, or --cross-straight for a timed hold.
The camera cannot verify obstacle clearance or measure wheel rotation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import threading
import urllib.request
import urllib.parse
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
            target = locate_tape(mask)
    ms = (time.perf_counter() - start) * 1000
    return scene, score, mask, target, ms


def render(cv2, frame, scene, score, threshold, mask, target, decision, ms, mode,
           center_offset=0., deadband=.15, error=None):
    img = frame.copy()
    h, w = img.shape[:2]
    if mask is not None:
        # Draw the selected model-predicted mask, not unrelated candidates.
        img[mask] = (.55 * img[mask] + .45 * np.array([50, 210, 80])).astype(np.uint8)
    half = (w - 1) / 2
    center = round(half * (1 + center_offset))
    cv2.line(img, (center,h//2), (center,h-1), (255,255,255), 1)
    for boundary in (-deadband, deadband):
        x = round(half * (1 + center_offset + boundary))
        cv2.line(img, (x,h//2), (x,h-1), (150,150,150), 1)
    if target is not None:
        x,y,offset = target
        p = (round(x), int(y))
        cv2.circle(img,p,6,(0,255,255),-1)
        cv2.line(img,(center,int(y)),p,(0,255,255),2)
        offset_text = f"Near: {offset:+.3f} | Steering error: {error:+.3f}" if error is not None else f"Near: {offset:+.3f} | Error unavailable"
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
        mode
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


def recording_canvas(cv2, canvas, observation_id, elapsed, frame_event,
                     sent_left, sent_right, sent_pulse, age_ms, esp_left, esp_right):
    """Append evidence of the outcome (not just the proposed command)."""
    h, w = canvas.shape[:2]
    scale = max(.42, min(.8, w / 800))
    line_height = max(20, int(30 * scale / .8))
    lines = [
        f"OBS {observation_id:06d} | elapsed {elapsed:.2f}s | local frame age {age_ms:.0f}ms",
        f"EVENT: {frame_event} | physical L={sent_left} R={sent_right} | pulse={sent_pulse}ms",
        f"ESP32 channels: left={esp_left} right={esp_right} (last sent values)",
    ]
    # Use even dimensions for common MP4 encoders.
    out_h = h + line_height * len(lines) + 8
    out = np.zeros((out_h + out_h % 2, w + w % 2, 3), dtype=np.uint8)
    out[:h, :w] = canvas
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, line in enumerate(lines):
        text_width = cv2.getTextSize(line, font, scale, 1)[0][0]
        fitted = scale * min(1, (w - 12) / max(text_width, 1))
        cv2.putText(out, line, (6, h + (i + 1) * line_height),
                    font, fitted, (80, 220, 255) if i == 0 else (235, 235, 235),
                    1, cv2.LINE_AA)
    return out


class DiagnosticRecorder:
    """Record processed views at a modest constant output FPS.

    Hold the last processed observation between model updates so slow CPU
    inference and motor settling do not make the exported video fast-forward.
    Recording happens after the bounded movement and STOP, not while driving.
    """
    def __init__(self, cv2, path, fps=8.0):
        self.cv2 = cv2
        self.path = path
        self.fps = fps
        self.writer = None
        self.size = None
        self.origin = None
        self.previous = None
        self.frames = 0

    def write(self, canvas, now, important=False):
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = canvas.shape[:2]
            # Cap video dimensions for modest CPU and file-size overhead.
            shrink = min(1., 1280 / max(w, h))
            self.size = (max(2, int(w * shrink) // 2 * 2),
                         max(2, int(h * shrink) // 2 * 2))
            self.writer = self.cv2.VideoWriter(
                str(self.path), self.cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps, self.size)
            if not self.writer.isOpened():
                self.writer.release()
                self.writer = None
                raise RuntimeError(f"Cannot open MP4 video writer: {self.path}")
            self.origin = now
        if (canvas.shape[1], canvas.shape[0]) != self.size:
            canvas = self.cv2.resize(canvas, self.size, interpolation=self.cv2.INTER_AREA)
        desired = max(1, int((now - self.origin) * self.fps) + 1)
        # Preserve each confirmed motion/stop event even if two observations
        # happen within the same recording frame interval.
        if important:
            desired = max(desired, self.frames + 1)
        while self.previous is not None and self.frames < desired - 1:
            self.writer.write(self.previous)
            self.frames += 1
        if self.frames < desired:
            self.writer.write(canvas)
            self.frames += 1
        self.previous = canvas

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print(f"Saved annotated video: {self.path} ({self.frames} frames)")


class LatestCapture:
    """Drain decoder frames continuously; keep the most recent arrival."""
    def __init__(self, capture):
        self.capture = capture
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.pending = None
        self.done = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                if not ok or frame is None:
                    break
                with self.condition:
                    self.pending = (frame, time.monotonic())
                    self.condition.notify_all()
        finally:
            with self.condition:
                self.done = True
                self.condition.notify_all()
            self.capture.release()

    def read(self):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.done or self.pending is not None, timeout=2.0)
            if not ready or self.done:
                raise RuntimeError("Camera stream ended or stopped delivering frames.")
            frame = self.pending
            self.pending = None
            return frame

    def release(self):
        self.stop.set()
        self.thread.join(timeout=1)


def lookahead(mask):
    """Find one supported mask run farther from the vehicle."""
    if mask is None or mask.ndim != 2:
        return None
    h, w = mask.shape
    for fraction in (.54, .60, .48):
        y = int((h - 1) * fraction)
        r = max(2, round(h * .015))
        band = mask[max(0, y-r):min(h, y+r+1)] > .5
        indices = np.flatnonzero(band.mean(axis=0) >= .35)
        if not len(indices):
            continue
        runs = [c for c in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)
                if len(c) >= max(2, round(w*.003))]
        if len(runs) != 1:
            return None
        center = (w - 1) / 2
        return (float((runs[0][0] + runs[0][-1])/2) - center) / max(center, 1)
    return None


def steering_geometry(mask, target, center_offset=0.):
    """Steering position comes from the learned mask, not the class alone.

    center_offset is the observed normalized horizontal offset of correctly
    aligned tape; positive values correspond to tape right of image center.
    """
    if mask is None or target is None:
        return None, None
    near = float(target[2])
    if not math.isfinite(near):
        return None, None
    far = lookahead(mask)
    if far is not None and not math.isfinite(far):
        return None, None
    error = (near if far is None else .65 * near + .35 * far) - center_offset
    return far, error


def anticipate_curve(scene, near, far, center_offset, deadband):
    """Experimental early turn only when class and mask direction agree."""
    if far is None or not math.isfinite(far) or abs(near-center_offset) > deadband:
        return False
    sign = {"left_curve": -1, "right_curve": 1}.get(scene, 0)
    return sign * (far - near) >= .10 and sign * (far - center_offset) >= .08


def stable_geometry(scene, mask, target, center_offset=0.):
    """Use greater lookahead on curves without using class alone to turn."""
    if mask is None or target is None:
        return None, None
    near = float(target[2])
    far = lookahead(mask)
    if not math.isfinite(near) or (far is not None and not math.isfinite(far)):
        return None, None
    blend = .50 if scene in ("left_curve", "right_curve") else .35
    error = (near if far is None else (1-blend)*near + blend*far) - center_offset
    return far, error


def guidance(scene, score, threshold, near, far, pwm, *, deadband=.12,
             center_offset=0., inner_pwm=0, left_trim=0, right_trim=0):
    """All commands derive from an accepted model mask.

    Near-centered curves get a short forward pulse. A shallow anticipatory
    arc requires a physically verified nonzero inner-wheel command.
    """
    if scene not in {"straight", "left_curve", "right_curve"}:
        return "STOP - intersection" if scene == "intersection" else "STOP - below confidence gate", 0, 0
    if not math.isfinite(score) or score < threshold or near is None or not math.isfinite(near):
        return "STOP - uncertain lane", 0, 0
    if far is not None and not math.isfinite(far):
        return "STOP - uncertain lane", 0, 0
    blend = .50 if scene in ("left_curve", "right_curve") else .35
    err = (near if far is None else (1-blend)*near + blend*far) - center_offset
    if abs(err) <= deadband:
        # With a stationary inner wheel, repeated early pivots caused stalls.
        # Advance carefully until measured geometry calls for a correction.
        sign = {"left_curve": -1, "right_curve": 1}.get(scene, 0)
        if (inner_pwm > 0 and far is not None and sign != 0
                and sign*(far-near) >= .14 and sign*(far-center_offset) >= .16
                and sign*err >= .04):
            return ("EARLY LEFT", inner_pwm, pwm) if sign < 0 else ("EARLY RIGHT", pwm, inner_pwm)
        return "FORWARD", pwm-left_trim, pwm-right_trim
    # Keep both wheels powered for every turn when an under-load verified
    # inner PWM was supplied: do not silently fall back to the stalled pivot.
    return ("STEER LEFT", inner_pwm, pwm) if err < 0 else ("STEER RIGHT", pwm, inner_pwm)


def decide(scene, score, threshold, mask, target, pwm, *, deadband=.12,
           center_offset=0., inner_pwm=0, left_trim=0, right_trim=0):
    near = None if mask is None or target is None else float(target[2])
    far = lookahead(mask) if near is not None else None
    return guidance(scene, score, threshold, near, far, pwm, deadband=deadband,
                    center_offset=center_offset, inner_pwm=inner_pwm,
                    left_trim=left_trim, right_trim=right_trim)


def direct_intersection(score, threshold, mask, target, pwm, *,
                        center_offset=0., left_trim=0, right_trim=0):
    """Forward only at a confident, reasonably aligned model-detected crossing.

    Do not require a single far mask run: a crossing naturally branches.
    Use the near approach, not the crossbar, for the alignment check.
    """
    near = None if mask is None or target is None else float(target[2])
    if (not math.isfinite(score) or score < threshold or near is None
            or not math.isfinite(near) or abs(near-center_offset) > .45):
        return "STOP - uncertain intersection", 0, 0, None
    return "CROSS STRAIGHT", pwm-left_trim, pwm-right_trim, near-center_offset


def is_turn(decision):
    return decision.startswith(("STEER ", "EARLY "))


def select_pulse(decision, scene, error, score, args):
    if decision == "CROSS STRAIGHT":
        return args.pulse_ms if args.intersection_forward else min(args.pulse_ms, args.curve_pulse_ms)
    if is_turn(decision):
        if decision.startswith("EARLY ") or (error is not None and abs(error) <= .25):
            return args.early_turn_ms
        return args.turn_pulse_ms
    if scene in ("left_curve", "right_curve") or score < .85 or error is None or abs(error) > .08:
        return min(args.curve_pulse_ms, args.pulse_ms)
    return args.pulse_ms


def map_motor_channels(physical_left, physical_right, motor_order):
    """Convert physical wheel commands into the verified ESP32 channel order."""
    if motor_order == "swapped":
        return physical_right, physical_left
    if motor_order == "normal":
        return physical_left, physical_right
    raise ValueError("Unknown motor order.")


class Controller:
    """Client for the uploaded LaneRobotController firmware."""
    def __init__(self, host):
        base = host if "://" in host else "http://" + host
        parsed = urllib.parse.urlsplit(base)
        if (parsed.scheme != "http" or not parsed.hostname or
            parsed.username or parsed.password or parsed.query or parsed.fragment or
            parsed.path not in ("", "/")):
            raise ValueError("Use the ESP32's local HTTP IP address without /status.")
        self.base = base.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.timeout_ms = 400

    def request(self, path, method="GET"):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=b"" if method == "POST" else None)
        with self.opener.open(req, timeout=.6) as response:
            data = json.loads(response.read(8192))
        if data.get("connected") is not True or not isinstance(data.get("armed"), bool):
            raise RuntimeError("ESP32 did not return a valid connected status.")
        return data

    def stop(self):
        data = self.request("/stop", "POST")
        if data.get("armed") is not False or data.get("left") != 0 or data.get("right") != 0:
            raise RuntimeError("STOP was not confirmed by ESP32.")

    def check(self, pwm, pulse_ms):
        status = self.request("/status")
        if status.get("timeout_ms") != 400 or status.get("max_pwm") != 170:
            raise RuntimeError("Unexpected firmware limits. Use the tested LaneRobotController.")
        if pwm > status["max_pwm"] or pulse_ms >= status["timeout_ms"]:
            raise RuntimeError("Requested pulse exceeds firmware limits.")
        self.stop()

    def pulse(self, left, right, pulse_ms, latest_drive=None):
        # Exactly one nonzero request per observation. Never refresh it blindly.
        if not (0 <= left <= 170 and 0 <= right <= 170 and
                0 < pulse_ms < 400 and (left or right)):
            raise ValueError("Unsafe or invalid pulse requested.")
        try:
            armed = self.request("/arm", "POST")
            if not (armed.get("armed") is True and armed.get("left") == 0 and
                    armed.get("right") == 0):
                raise RuntimeError("ARM was not confirmed.")
            if latest_drive is not None and time.monotonic() > latest_drive:
                raise RuntimeError("Frame too old after ARM. Drive cancelled. Check Wi-Fi and CPU load.")
            accepted = self.request(f"/drive?left={left}&right={right}", "POST")
            if not (accepted.get("armed") is True and
                    accepted.get("left") == left and accepted.get("right") == right):
                raise RuntimeError("Drive request was not confirmed.")
            time.sleep(pulse_ms / 1000.)
        finally:
            # The ESP32 lease also disarms independently if this request fails.
            self.stop()


def through_error(mask, center_offset):
    """Confirm a centered through lane in an accepted intersection mask.

    Handles a visible horizontal or diagonal branch, but declines truncated or
    ambiguous paths. Assumes a deliberately clear, approved through route.
    """
    if mask is None or mask.ndim != 2 or min(mask.shape) < 40:
        return None
    h, w = mask.shape
    cx = (w-1)/2 * (1+center_offset)
    half = (w-1)/2
    lo, hi = max(0, int(cx-.15*half)), min(w, int(cx+.15*half)+1)
    rows = mask > .5
    corridor = rows[:,lo:hi]
    occupied = corridor.sum(axis=1) >= 2
    # A centered, connected strip must be present near, far, and across the
    # visible crossing. In particular, no extrapolation beyond the mask.
    y0, y1 = int(.12*h), int(.90*h)
    if occupied[y0:y1].mean() < .90 or occupied[int(.14*h):int(.37*h)].mean() < .85 or occupied[int(.68*h):y1].mean() < .90:
        return None
    gaps = np.flatnonzero(~occupied[y0:y1])
    if len(gaps) and max(map(len,np.split(gaps,np.flatnonzero(np.diff(gaps)>1)+1))) > .035*h:
        return None
    widths = rows.sum(axis=1)
    branches = np.count_nonzero(rows[:,1:] & ~rows[:,:-1],axis=1) + rows[:,0]
    crossing_rows = np.flatnonzero((widths > .20*w) | (branches >= 2))
    crossing_rows = crossing_rows[(crossing_rows >= int(.18*h)) & (crossing_rows <= int(.76*h))]
    if len(crossing_rows) < max(3,int(.015*h)):
        return None
    # Validate centers in two distant, narrow bands. Match only the run in the
    # corridor and reject cases with no unique centered tape support.
    refs=[]
    for begin,end in ((.14,.32),(.69,.88)):
        offsets=[]
        for y in range(int(h*begin),int(h*end)):
            xs=np.flatnonzero(rows[y])
            runs=[r for r in np.split(xs,np.flatnonzero(np.diff(xs)>1)+1)
                  if 2 <= len(r) <= .20*w]
            centers=[(float((r[0]+r[-1])/2)-cx)/half for r in runs]
            centered=[v for v in centers if abs(v)<=.15]
            if len(centered)==1:
                offsets.append(centered[0])
        if len(offsets) < .65*(int(h*end)-int(h*begin)):
            return None
        refs.append(float(np.median(offsets)))
    if abs(refs[0]-refs[1]) > .12:
        return None
    return float(np.mean(refs))


def bench(args):
    """One explicitly confirmed command; no automatic retry."""
    ctrl = Controller(args.esp32)
    try:
        ctrl.check(args.pwm, args.turn_pulse_ms)
        if args.wheel_test:
            physical = (args.pwm,0) if args.wheel_test=="left" else (0,args.pwm)
            prompt = "Secure robot with wheels lifted. Type TEST to pulse: "
        else:
            physical = {"forward": (args.pwm-args.left_trim,args.pwm-args.right_trim),
                        "left": (args.inner_pwm,args.pwm),
                        "right": (args.pwm,args.inner_pwm)}[args.motion_test]
            prompt = "Clear, level floor, accessible power switch, stand clear. Type TEST for ONE pulse: "
        channels = map_motor_channels(*physical,args.motor_order)
        print(f"ONE {args.turn_pulse_ms} ms pulse: physical L={physical[0]} R={physical[1]}")
        if input(prompt).strip()=="TEST":
            ctrl.pulse(*channels,args.turn_pulse_ms)
            print("Command and STOP acknowledged. Check whether each requested wheel actually moved.")
    finally:
        ctrl.stop()


def wait_after_stop(base, crossing, scene, decision, score, error, local_age_ms, intersection_forward=False):
    """Test schedule for 640x480 / 15 FPS. Base is a floor, never a ceiling."""
    if intersection_forward and scene == "intersection" and decision == "CROSS STRAIGHT":
        return base
    if crossing or scene == "intersection":
        return max(base, 1.5)
    if score < .85 or error is None or abs(error) > .35 or local_age_ms > 220:
        return max(base, 1.25)
    if decision == "FORWARD" and scene == "straight" and abs(error) <= .10:
        return base
    return max(base, .80)


class FastCheck:
    """Check decoded frames locally. This cannot measure upstream camera lag."""
    def reset(self, deadline):
        self.deadline = deadline
        self.previous = None
        self.sample = None
        self.changed_at = None

    def observe(self, frame, received, decision, error=None, adaptive=False):
        sample = frame[::6, ::6]
        if self.sample is None or not np.array_equal(self.sample, sample):
            self.sample = sample.copy()
            self.changed_at = received
        if received < self.deadline:
            return "wait"
        if received - self.changed_at >= .65:
            return "freeze"
        if received - self.deadline > .75:
            return "unstable"
        if self.previous is not None:
            last_time, last_decision, last_error, last_sample = self.previous
            if adaptive and (self.changed_at <= last_time or np.array_equal(last_sample, sample)):
                return "wait"
            steady = not adaptive or (last_error is not None and error is not None and
                                      abs(error - last_error) <= .04)
            if steady and last_decision == decision and .055 <= received - last_time <= .35:
                return "ready"
            if last_decision == decision and received - last_time < .055:
                return "wait"
        self.previous = (received, decision, error, self.sample)
        return "wait"



class MotionProgress:
    """Conservative image-change check, including forward commands.

    Similar floor images and near-identical tape position can mean a stall
    or a textureless surface. This is a warning, not wheel-speed measurement.
    """
    def reset(self):
        self.previous = None
        self.count = 0
        self.mean_change = None

    def check(self, frame, scene, near, far):
        h, w = frame.shape[:2]
        sample = frame[int(.35*h):int(.95*h):6, int(.08*w):int(.92*w):6].astype(np.float32)
        self.mean_change = None
        if self.previous is not None:
            old_sample, old_scene, old_near, old_far = self.previous
            if old_sample.shape == sample.shape:
                self.mean_change = float(np.abs(sample-old_sample).mean())
            close = lambda a,b: (a is None and b is None) or (a is not None and b is not None and abs(a-b)<.025)
            same = (self.mean_change is not None and self.mean_change < 1.5
                    and scene == old_scene and close(near,old_near) and close(far,old_far))
            self.count = self.count+1 if same else 0
        # Only called when a new command would be sent, after confirmation.
        self.previous=(sample,scene,near,far)
        return self.count < 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=False, help="Phone's live HTTP /video URL")
    p.add_argument("--weights", type=Path, default=BASE/"models"/"best.pt")
    p.add_argument("--threshold-file", type=Path, default=BASE/"models"/"scene_threshold.json")
    p.add_argument("--device", default="auto", help="auto, cpu, or CUDA index")
    p.add_argument("--esp32", help="ESP32 local IP, e.g. 192.168.254.100")
    p.add_argument("--execute", action="store_true",
                   help="Permit motor actuation after pressing A in the preview")
    p.add_argument("--motor-order", choices=("swapped", "normal"), default="swapped",
                   help="Verified wiring: swapped (default) or normal after a physical correction")
    p.add_argument("--pwm", type=int, default=170, help="Tested forward PWM (1–170)")
    p.add_argument("--inner-pwm", type=int, default=0,
                   help="Motor PWM for gentle steering; use nonzero only after manual testing")
    p.add_argument("--deadband", type=float, default=.12,
                   help="Normalized central steering tolerance (.05–.30)")
    p.add_argument("--center-offset", type=float, default=0.,
                   help="Calibrated normalized tape offset at correct alignment (-.30 to .30)")
    p.add_argument("--early-turn-ms", type=int, default=220,
                   help="Shallow steering when curve class and tape direction agree")
    p.add_argument("--turn-pulse-ms", type=int, default=250,
                   help="Firm steering pulse length (100–250 ms)")
    p.add_argument("--pulse-ms", type=int, default=250, help="Motor pulse length (100–250 ms)")
    p.add_argument("--curve-pulse-ms", type=int, default=220, help="Short forward pulse near a curve or uncertainty")
    p.add_argument("--left-trim", type=int, default=0, help="Subtract PWM from physical left wheel on forward only; calibrate first")
    p.add_argument("--right-trim", type=int, default=0, help="Subtract PWM from physical right wheel on forward only; calibrate first")
    p.add_argument("--recovery-s", type=float, default=2., help="Stationary reacquisition deadline (0 disables)")
    p.add_argument("--settle", type=float, default=.60,
                   help="Minimum stationary wait after confirmed STOP (0.60 s or higher)")
    p.add_argument("--log", type=Path, default=BASE/"results"/f"robot_pulses_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    p.add_argument("--save-video", action="store_true",
                   help="Save annotated MP4 beside the matching CSV log")
    p.add_argument("--wheel-test", choices=("left","right"), help="Test a single physical wheel, then exit")
    p.add_argument("--motion-test", choices=("forward","left","right"), help="One supervised floor pulse")
    intersection_mode = p.add_mutually_exclusive_group()
    intersection_mode.add_argument("--intersection-forward", action="store_true",
                                   help="Drive straight at confidently detected, aligned intersections (default)")
    intersection_mode.add_argument("--stop-at-intersection", action="store_true",
                                   help="Original terminal stop at intersection")
    intersection_mode.add_argument("--cross-straight", action="store_true",
                                   help="Original two-second hold, then confirm a through path")
    args = p.parse_args()
    args.intersection_forward = not (args.stop_at_intersection or args.cross_straight)
    minimum_wait = .60
    bench_mode = args.wheel_test or args.motion_test
    if args.wheel_test and args.motion_test:
        p.error("Select just one test.")
    if not (0 <= args.left_trim <= 30 and 0 <= args.right_trim <= 30
            and args.left_trim < args.pwm and args.right_trim < args.pwm
            and 100 <= args.curve_pulse_ms <= 250 and 0 <= args.recovery_s <= 4):
        p.error("Invalid trim, curve pulse or recovery interval.")
    if not bench_mode and not (args.source or "").startswith(("http://", "https://", "rtsp://")):
        p.error("Use a live phone camera URL.")
    if bench_mode and not args.execute:
        p.error("Motion test needs --execute and --esp32.")
    if args.turn_pulse_ms > 250 or args.pulse_ms > 250:
        p.error("Limit test pulses to 250 ms.")
    if not (1 <= args.pwm <= 170 and 100 <= args.pulse_ms <= 350
            and math.isfinite(args.settle) and args.settle >= minimum_wait):
        p.error(f"PWM must be 1–170, pulse 100–250 ms, and settle at least {minimum_wait} s.")
    if not (0 <= args.inner_pwm < args.pwm and
            .05 <= args.deadband <= .30 and -.30 <= args.center_offset <= .30 and
            100 <= args.turn_pulse_ms <= 350):
        p.error("Require 0 <= inner PWM < PWM, deadband .05–.30, center offset -.30–.30, and turn pulse 100–250 ms.")
    if not 100 <= args.early_turn_ms <= args.turn_pulse_ms:
        p.error("Early turn must be 100 ms or longer and no longer than a regular turn.")
    if args.execute and not args.esp32:
        p.error("--execute requires --esp32.")
    if bench_mode:
        return bench(args)
    threshold = frozen_model(args.weights, args.threshold_file)
    import cv2
    import torch
    from ultralytics import YOLO
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = YOLO(str(args.weights))
    if model.task != "segment" or [model.names[i] for i in range(len(model.names))] != NAMES:
        raise ValueError("Model class/task mismatch.")
    ctrl = Controller(args.esp32) if args.execute else None
    cap = None
    log_file = None
    recorder = None
    guard = FastCheck()
    crossing = False
    clear_count = 0
    last_turn = None
    unchanged = 0
    recovery_until = None
    progress = MotionProgress()
    progress.reset()
    print(f"Stable controller: wait at least {args.settle}s after STOP, then confirm two frames. Intersection mode: {'FORWARD without special hold' if args.intersection_forward else 'timed hold' if args.cross_straight else 'terminal STOP'}")
    observation_id = 0
    session_start = None
    active, next_allowed = False, float("inf")
    event = "Preview only - no motor requests" if ctrl is None else "Paused. Press A to start."
    try:
        if ctrl:
            ctrl.check(args.pwm, max(args.pulse_ms, args.turn_pulse_ms, args.curve_pulse_ms))
            print("Controller connected and STOP confirmed. Motors paused.")
        raw = cv2.VideoCapture(args.source)
        if not raw.isOpened():
            raw.release()
            raise RuntimeError("Cannot open phone camera stream.")
        cap = LatestCapture(raw)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log_file = args.log.open("w", encoding="utf-8", newline="")
        log = csv.writer(log_file)
        log.writerow(["observation_id", "elapsed_s", "time", "scene", "score", "threshold", "near_offset",
                      "decision", "proposed_left", "proposed_right", "processing_ms",
                      "far_offset", "steering_error", "actual_pulse_ms",
                       "local_frame_age_ms", "event", "actual_command_left", "actual_command_right",
                      "physical_command_left", "physical_command_right", "motor_order", "wait_after_stop_s", "arm_to_stop_ms", "frame_change_mean", "unchanged_motion_count"])
        if args.save_video:
            recorder = DiagnosticRecorder(cv2, args.log.with_suffix(".mp4"))
            print(f"Recording annotated video to: {recorder.path}")
        print(f"Saving CSV log to: {args.log}")
        print("A: start (execute mode only) | SPACE: pause/STOP | Q or Esc: quit")
        print(f"Model threshold {threshold:.2f}; continuous preview, bounded motor pulses.")
        print(f"2WD: forward PWM={args.pwm}, inner PWM={args.inner_pwm}, "
              f"deadband={args.deadband:.2f}, center offset={args.center_offset:+.2f}, "
              f"forward pulse={args.pulse_ms}ms, turn pulse={args.turn_pulse_ms}ms.")
        if args.motor_order == "swapped":
            print("Motor mapping: SWAPPED. ESP32 left controls physical RIGHT; ESP32 right controls physical LEFT.")
        else:
            print("Motor mapping: NORMAL. ESP32 channels match the physical wheel sides.")
        cv2.namedWindow("Lane robot", cv2.WINDOW_NORMAL)
        while True:
            frame, received = cap.read()
            scene, score, mask, target, ms = analyze(model, frame, threshold, device)
            far, error = stable_geometry(scene, mask, target, args.center_offset)
            decision, left, right = decide(scene, score, threshold, mask, target, args.pwm,
                                           deadband=args.deadband, center_offset=args.center_offset,
                                           inner_pwm=args.inner_pwm, left_trim=args.left_trim, right_trim=args.right_trim)
            if args.intersection_forward and scene == "intersection":
                decision, left, right, error = direct_intersection(
                    score, threshold, mask, target, args.pwm,
                    center_offset=args.center_offset,
                    left_trim=args.left_trim, right_trim=args.right_trim)
            elif args.cross_straight and scene == "intersection":
                error = through_error(mask,args.center_offset)
                if error is not None and score >= threshold:
                    decision,left,right = "CROSS STRAIGHT",args.pwm-args.left_trim,args.pwm-args.right_trim
                else:
                    decision,left,right = "STOP - verify straight exit",0,0
            age_ms = (time.monotonic() - received) * 1000
            # Only local decode age is known, so the settling interval is essential.
            if age_ms > 1500:
                decision, left, right = "STOP - slow processing", 0, 0
            mode = ("PREVIEW - NOT MOVING" if ctrl is None else
                    f"{'ACTIVE' if active else 'PAUSED'} | A start / SPACE stop / Q quit")
            if active and received < next_allowed:
                event = f"Stopped, recheck in {next_allowed-received:.1f}s"
            label = f"{decision} | Physical L {left} R {right} | {event}"
            canvas = render(cv2, frame, scene, score, threshold, mask, target, label, ms, mode,
                            center_offset=args.center_offset, deadband=args.deadband, error=error)
            cv2.imshow("Lane robot", canvas)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty("Lane robot", cv2.WND_PROP_VISIBLE) < 1:
                break
            frame_event = "preview" if ctrl is None else ("settling" if active else "paused")
            wait_s, command_ms = "", ""
            sent_left, sent_right, sent_pulse = 0, 0, 0
            esp_left, esp_right = 0, 0
            if key == 32:
                active, next_allowed = False, float("inf")
                recovery_until = None
                if ctrl:
                    ctrl.stop()
                event = "User paused"
                frame_event = "user_stop"
            elif key in (ord("a"), ord("A")) and ctrl and not active:
                ctrl.stop()
                active = True
                crossing,clear_count,last_turn,unchanged = False,0,None,0
                recovery_until = None
                progress.reset()
                next_allowed = time.monotonic() + max(1.5, args.settle)
                if guard:
                    guard.reset(next_allowed)
                event = "Waiting for fresh view"
                frame_event = "start_requested"
            elif active:
                now = time.monotonic()
                # In the specialization test, a recognized intersection is a
                # terminal STOP. Do not automatically resume from that state.
                if scene=="intersection" and args.stop_at_intersection:
                    ctrl.stop()
                    active, next_allowed, recovery_until = False, float("inf"), None
                    event = "Intersection reached | STOP"
                    frame_event = "intersection_stop"
                    decision,left,right = "STOP - intersection",0,0
                    print(event)
                else:
                    if args.cross_straight and scene=="intersection" and not crossing:
                        ctrl.stop()
                        crossing, clear_count = True, 0
                        recovery_until = None
                        next_allowed = max(next_allowed,now+2.)
                        guard.reset(next_allowed)
                        event = "Intersection: stopped for at least 2 seconds"
                        frame_event = "intersection_hold"
                    if crossing:
                        if scene == "intersection":
                            clear_count = 0
                        elif scene != "straight" or decision != "FORWARD" or far is None or target is None or abs(float(target[2])-args.center_offset) > .13 or abs(far-args.center_offset) > .13:
                            decision,left,right = "STOP - crossing uncertain",0,0
                        else:
                            decision,left,right = "CROSS STRAIGHT",args.pwm-args.left_trim,args.pwm-args.right_trim
                    if received < next_allowed:
                        pass
                    else:
                        now = time.monotonic()
                        hard_reason = None
                        if now-received > .35:
                            hard_reason = "STOP - slow frame"
                        if recovery_until is not None and now >= recovery_until:
                            hard_reason = "STOP - path not recovered"
                        if hard_reason is None and not (left or right):
                            if recovery_until is None:
                                ctrl.stop()
                                recovery_until = now+args.recovery_s
                            if args.recovery_s == 0 or now >= recovery_until:
                                hard_reason = "STOP - path not recovered"
                            else:
                                # Remain disarmed while waiting. Reset just the
                                # two-frame confirmation, never extend the deadline.
                                guard.reset(received)
                                event = f"Stopped; reacquiring ({recovery_until-now:.1f}s)"
                                frame_event = "reacquiring"
                        elif hard_reason is None:
                            check = guard.observe(frame, received, decision, error, True)
                            if check in ("freeze","unstable"):
                                hard_reason = "STOP - "+check
                            elif check != "ready":
                                event = "Confirming fresh decision"
                                frame_event = "confirming"
                            else:
                                if is_turn(decision):
                                    side = left > right
                                    # Similar near AND far measurements after
                                    # previous turns can indicate a stalled motor.
                                    geom = (error,far)
                                    same = last_turn and side == last_turn[0] and all(
                                        (x is None and y is None) or (x is not None and y is not None and abs(x-y)<.035)
                                        for x,y in zip(geom,last_turn[1]))
                                    unchanged = unchanged+1 if same else 0
                                    if unchanged >= 2:
                                        hard_reason = "STOP - check wheel movement"
                                    last_turn = (side,geom)
                                else:
                                    last_turn,unchanged = None,0
                                if hard_reason is None and not progress.check(frame,scene,None if target is None else float(target[2]),far):
                                    hard_reason = "STOP - no visible motion; inspect wheels"
                                if hard_reason is None:
                                    recovery_until = None
                                    sent_pulse = select_pulse(decision,scene,error,score,args)
                                    esp_left,esp_right = map_motor_channels(left,right,args.motor_order)
                                    before_arm = time.monotonic()
                                    ctrl.pulse(esp_left,esp_right,sent_pulse,latest_drive=received+.45)
                                    command_ms = round(1000*(time.monotonic()-before_arm),1)
                                    if crossing and scene == "straight":
                                        clear_count += 1
                                        if clear_count >= 2:
                                            crossing = False
                                    wait_s = wait_after_stop(args.settle,crossing,scene,decision,score,error,age_ms,args.intersection_forward)
                                    next_allowed = time.monotonic()+wait_s
                                    guard.reset(next_allowed)
                                    event = "Pulse sent; stopped; settling"
                                    frame_event = "pulse_sent_and_stopped"
                                    sent_left,sent_right = left,right
                                    print(f"{scene} {score:.3f}: {decision} physical L={left} R={right} error={error:+.3f} pulse={sent_pulse}ms; stop; wait={wait_s:.2f}s")
                        if hard_reason is not None:
                            ctrl.stop()
                            active,next_allowed,recovery_until = False,float("inf"),None
                            decision,left,right = hard_reason,0,0
                            event = decision+" | A to resume"
                            frame_event = "model_stop"
                            print(f"{scene} {score:.3f}: {decision}; paused")
            # Log the completed decision and command outcome. At this point
            # the bounded motor pulse has ended and STOP was confirmed.
            now = time.monotonic()
            if session_start is None:
                session_start = now
            elapsed = now - session_start
            observation_id += 1
            log.writerow([observation_id, f"{elapsed:.3f}",
                          time.strftime("%Y-%m-%d %H:%M:%S"), scene, f"{score:.4f}",
                          threshold, "" if target is None else f"{target[2]:.4f}",
                          decision, left, right, f"{ms:.1f}",
                          "" if far is None else f"{far:.4f}",
                          "" if error is None else f"{error:.4f}", sent_pulse,
                          f"{age_ms:.1f}", frame_event, esp_left, esp_right,
                          sent_left, sent_right, args.motor_order, wait_s, command_ms,
                          "" if progress.mean_change is None else f"{progress.mean_change:.3f}", progress.count])
            log_file.flush()
            if recorder:
                recorded_mode = ("PREVIEW - NOT MOVING" if ctrl is None else f"{'ACTIVE' if active else 'PAUSED'} | A start / SPACE stop / Q quit")
                canvas = render(cv2, frame, scene, score, threshold, mask, target, f"{decision} | L {left} R {right} | {event}", ms, recorded_mode, center_offset=args.center_offset, deadband=args.deadband, error=error)
                recorded = recording_canvas(cv2, canvas, observation_id, elapsed,
                                             frame_event, sent_left, sent_right,
                                             sent_pulse, age_ms, esp_left, esp_right)
                recorder.write(recorded, now, important=frame_event in {
                    "pulse_sent_and_stopped", "model_stop", "user_stop", "start_requested", "intersection_stop", "intersection_hold"})
    except KeyboardInterrupt:
        print("Stopped by keyboard.")
    finally:
        if ctrl:
            try:
                ctrl.stop()
                print("ESP32 STOP confirmed.")
            except Exception as exc:
                print(f"STOP response unavailable: {exc}. Use the physical power switch; firmware timeout limits a drive request.")
        if recorder:
            recorder.close()
        if cap:
            cap.release()
        if log_file:
            log_file.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
