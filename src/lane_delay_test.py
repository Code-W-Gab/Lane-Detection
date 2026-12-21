"""Compare phone-stream response with CPU model response. No motor client is created."""
import argparse
import time
from statistics import median
from pathlib import Path
import numpy as np

def contrast(frame):
    h,w=frame.shape[:2]
    a=frame[int(.42*h):int(.58*h)]
    return float(a[:,int(.30*w):int(.44*w)].mean()-a[:,int(.56*w):int(.70*w)].mean())

def measure(cv,cam,net,threshold,device,count):
    title="Phone delay test"
    cv.namedWindow(title,cv.WINDOW_NORMAL)
    cv.setWindowProperty(title,cv.WND_PROP_FULLSCREEN,cv.WINDOW_FULLSCREEN)
    def draw(sign,text,small=None):
        panel=np.full((720,1280,3),100,np.uint8)
        panel[100:620,50:640]=220 if sign>0 else 30
        panel[100:620,640:1230]=30 if sign>0 else 220
        cv.putText(panel,text,(24,56),cv.FONT_HERSHEY_SIMPLEX,.78,(255,255,255),2)
        if small is not None:
            panel[625:715,560:720]=cv.resize(small,(160,90))
        cv.imshow(title,panel)
    def key():
        k=cv.waitKey(1)&255
        if k in [27,ord('q'),ord('Q')]: raise KeyboardInterrupt
        return k
    draw(1,"Aim the phone at this display. Center the divider. Loading model...")
    key()
    from lane_robot_intersection_forward import analyze
    frame,_=cam.read()
    analyze(net,frame,threshold,device)
    while True:
        frame,_=cam.read()
        delta=contrast(frame)
        draw(1,f"Center divider in camera thumbnail. Contrast {delta:.0f} (need > 40). SPACE starts. Esc exits.",frame)
        if key()==32 and delta>40: break
    sign=1
    results=[]
    for i in range(count):
        # Drain the stream and verify the previous pattern is still visible.
        end=time.monotonic()+1.2
        while True:
            frame,_=cam.read()
            analyze(net,frame,threshold,device)
            key()
            if time.monotonic()>=end: break
        if sign*contrast(frame)<35:
            raise RuntimeError("Lost pattern. Center the phone and hold it steady, then retry.")
        sign=-sign
        start=time.monotonic()
        draw(sign,f"Keep phone still. Trial {i+1} of {count}. Esc exits.")
        key()
        while True:
            frame,received=cam.read()
            key()
            if received<=start: continue
            matched=sign*contrast(frame)>35
            analyze(net,frame,threshold,device)
            done=time.monotonic()
            if matched:
                row=tuple(round(1000*t) for t in (received-start,done-received,done-start))
                results.append(row)
                print("Trial %d: frame %d ms, processing %d ms, total %d ms"%((i+1,)+row),flush=True)
                break
            if done-start>5:
                raise RuntimeError("No pattern change received within 5 s. Check stream and alignment.")
    print("Median frame arrival / processing / total (ms):",*[median(col) for col in zip(*results)])
    print("Worst total (ms):",max(row[2] for row in results))
    print("Approximate display-to-model timing. Excludes motor communication and recording.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    import cv2
    from lane_robot_intersection_forward import LatestCapture,frozen_model
    from ultralytics import YOLO
    base=Path(__file__).resolve().parent/'models'
    threshold=frozen_model(base/'best.pt',base/'scene_threshold.json')
    net=YOLO(str(base/'best.pt'))
    raw=cv2.VideoCapture(args.source)
    if not raw.isOpened():
        raw.release()
        raise RuntimeError('Cannot open stream.')
    cam=LatestCapture(raw)
    try:
        measure(cv2,cam,net,threshold,args.device,8)
    except KeyboardInterrupt:
        print('Test cancelled.')
    finally:
        cam.release()
        cv2.destroyAllWindows()
if __name__=='__main__': main()
