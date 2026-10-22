"""Exploratory content alignment, with offset curves and disjoint time-segment checks."""
import json
import pathlib
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".dagr-runs/research-python"))
import cv2

for session in ("20260907_175621", "20260907_175739"):
    folder = ROOT / ".dagr-runs/user-recordings-sept07" / session / "analysis"
    candidates = []
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=.015)
    for i in range(5):
        event = cv2.imread(str(folder / f"event-{i}.png"), 0)
        rgb = cv2.imread(str(folder / f"rgb-{i}.jpg"), 0)
        if event is None or rgb is None: continue
        rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
        event = cv2.resize(event, (640, 360))
        event = cv2.GaussianBlur(event, (3, 3), .6)
        for mode in ("gray", "edges"):
            ref = rgb if mode == "gray" else cv2.GaussianBlur(cv2.Canny(rgb, 40, 100), (3, 3), .7)
            k1, d1 = sift.detectAndCompute(event, None); k2, d2 = sift.detectAndCompute(ref, None)
            pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
            good = [a for a,b in pairs if a.distance < .78*b.distance]
            if len(good) < 8: continue
            src = np.float32([k1[m.queryIdx].pt for m in good])
            dst = np.float32([k2[m.trainIdx].pt for m in good])
            h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3)
            if h is None or int(mask.sum()) < 8: continue
            corners = cv2.perspectiveTransform(np.float32([[[0,0],[639,0],[639,359],[0,359]]]), h)[0]
            area = abs(cv2.contourArea(corners))
            if not np.isfinite(corners).all() or area < .05*rgb.size or area > 8*rgb.size:
                continue  # Reject collapsed/near-singular fits despite nominal RANSAC inliers.
            points = src[mask.ravel() != 0]
            span = np.ptp(points, axis=0)
            if span[0] < 180 or span[1] < 80: continue
            row = {"snapshot": i, "mode": mode, "matches": len(good), "inliers": int(mask.sum()), "H_event640_to_rgb_upright": h.tolist(), "span": span.tolist()}
            candidates.append(row)
            cv2.imwrite(str(folder / f"matches-{i}-{mode}.jpg"), cv2.drawMatches(event,k1,ref,k2,good,None,matchesMask=mask.ravel().tolist()))
    report = {"session": session, "spatial_candidates": sorted(candidates, key=lambda r:-r["inliers"]),
              "status": "spatial fit only; must inspect geometry and time-offset consistency before claiming synchronization"}
    (folder / "content-sync-exploration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
