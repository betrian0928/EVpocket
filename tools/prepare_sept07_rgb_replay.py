"""Fixed RGB inputs for timing only; no calibration or detection-accuracy ground truth."""
import hashlib
import json
import pathlib
import sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".dagr-runs/research-python"))
import cv2
for session in ("20260907_175621","20260907_175739"):
    folder=ROOT/".dagr-runs/user-recordings-sept07"/session
    cap=cv2.VideoCapture(str(folder/"rgb.mp4")); pts=[]
    target=folder/"rgb-timing-input.u8"
    # Inspected screen rectangle in the upright MP4. This removes the room border;
    # it is not claimed to be the event-camera projection or a calibrated common ROI.
    crop=(185,55,738,535)
    with target.open("wb") as f:
        while True:
            ok,frame=cap.read()
            if not ok: break
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            frame=cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
            x1,y1,x2,y2=crop
            image=cv2.resize(frame[y1:y2,x1:x2],(320,215),interpolation=cv2.INTER_LINEAR)
            f.write(image.tobytes())
    cap.release()
    report={"session":session,"pts_ms":pts,"format":"BGR HWC uint8 215x320",
            "screen_crop_upright":crop,"estimated_event_minus_rgb_ms":200,
            "scope":"fixed phone inference timing; manually inspected visible-screen crop, uncalibrated spatial pairing; no AP claim",
            "source_mp4_sha256":hashlib.file_digest((folder/"rgb.mp4").open("rb"),"sha256").hexdigest(),
            "input_sha256":hashlib.file_digest(target.open("rb"),"sha256").hexdigest()}
    (folder/"rgb-timing-index.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(session,len(pts),target.stat().st_size,flush=True)
