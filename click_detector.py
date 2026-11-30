"""Find where a finger clicks (taps) on an object you select: phone, desk, notebook...

You mark the object's 4 corners once. The finger is detected automatically, and a
click is counted when the fingertip moves down, stops and comes back up inside the
object. One camera cannot see real contact, so check the result and fix it by hand.

Install:  pip install mediapipe opencv-python numpy pandas matplotlib
Run:      python finger_clicks.py video.mp4 --name phone --width 70 --height 150
          python finger_clicks.py video.mp4 --name desk --width 120 --height 60 --finger index

Corners:  top-left, top-right, bottom-right, bottom-left, then Enter
          u undo | n next frame | q quit
Playing:  t = add a click here (if one was missed) | z = remove your last added click
          p = pause | q = finish and save
Review:   after the video, left click a numbered circle to remove a wrong click,
          then press Enter to save

The object and the camera must stay still.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # save the PNG without opening a second window
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd

# ---------- File paths & options ----------
VIDEO_PATH = "input_videos/test_clik.mp4"
HAND_MODEL_PATH = "models/hand_landmarker.task"
CONFIDENCE = 0.4      # lower = detects the hand more often, with more mistakes
TAP_DEPTH = 0.08      # downward move needed, as a fraction of hand size (lower = more clicks)
TAP_TIME = 0.25       # seconds in which the finger goes down
MAX_GAP = 3           # missed frames that are filled in

# MediaPipe landmark numbers of the fingertips
FINGERS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

OUTPUT_DIR = Path("output")
OUTPUT_CSV = OUTPUT_DIR / "clicks.csv"
OUTPUT_PNG = OUTPUT_DIR / "clicks.png"
OUTPUT_VIDEO = OUTPUT_DIR / "clicks.mp4"
WIN = "clicks"


def put_text(view, text, y, color=(0, 255, 255)):
    cv2.putText(view, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(view, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def inside(point, quad):
    return cv2.pointPolygonTest(quad, (float(point[0]), float(point[1])), False) >= 0


def select_object(cap, name):
    """Click the 4 corners. Return (corners, frame number), or (None, 0) on quit."""
    clicks = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))

    cv2.setMouseCallback(WIN, on_mouse)
    ok, frame = cap.read()
    number = 0
    while ok:
        view = frame.copy()
        for point in clicks:
            cv2.circle(view, point, 4, (0, 255, 255), -1)
        if len(clicks) > 1:
            cv2.polylines(view, [np.int32(clicks)], len(clicks) == 4, (0, 0, 255), 2)
        put_text(view, f"Select the {name}: TL, TR, BR, BL, then Enter", 30)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(20) & 0xFF
        if key in (10, 13) and len(clicks) == 4:
            return np.float32(clicks), number
        if key == ord("u") and clicks:
            clicks.pop()
        if key == ord("n"):
            ok, frame = cap.read()
            number += 1
            clicks.clear()
        if key == ord("q"):
            break
    return None, 0


def track_finger(cap, detector, quad, finger, fps, size, start):
    """Detect the fingertip on every frame.

    Return ({frame: (x, y, hand size)}, frames where you pressed t).
    """
    track, added, last = {}, [], None
    n, paused = start, False
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    cv2.setMouseCallback(WIN, lambda *_: None)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(n * 1000 / fps))
        found = []
        for hand in result.hand_landmarks:
            pts = np.array([(p.x * size[0], p.y * size[1]) for p in hand], np.float32)
            hand_size = float(np.linalg.norm(pts[9] - pts[0]))  # wrist to middle knuckle
            found.append((float(pts[FINGERS[finger]][0]), float(pts[FINGERS[finger]][1]),
                          hand_size))
        if found:
            # Prefer a finger over the object, then the one nearest the last position
            found.sort(key=lambda f: (not inside(f[:2], quad),
                                      0 if last is None else np.hypot(f[0] - last[0],
                                                                      f[1] - last[1])))
            track[n] = last = found[0]

        view = frame.copy()
        cv2.polylines(view, [np.int32(quad)], True, (0, 0, 255), 2)
        if n in track:
            cv2.circle(view, (int(track[n][0]), int(track[n][1])), 6, (0, 255, 0), -1)
        put_text(view, f"{finger}: {'found' if n in track else 'NOT FOUND'} | "
                       "t: add click | p: pause | q: finish", 30)
        cv2.imshow(WIN, view)

        while True:
            key = cv2.waitKey(0 if paused else 20) & 0xFF
            if key == ord("t") and n in track and inside(track[n][:2], quad):
                if n not in added:
                    added.append(n)
                    print("Click added at frame", n)
            elif key == ord("z") and added:
                print("Removed added click at frame", added.pop())
            elif key == ord("p"):
                paused = not paused
            if not paused or key == ord("q"):
                break
        if key == ord("q"):
            break
        n += 1
    return track, added


def find_clicks(track, fps):
    """Frames where the fingertip goes down, stops, then comes back up."""
    if not track:
        return []
    frames = np.arange(min(track), max(track) + 1)
    known = np.array(sorted(track))
    y = np.interp(frames, known, [track[n][1] for n in known])
    # Frames inside a long gap are unknown and cannot be part of a click
    for a, b in zip(known[:-1], known[1:]):
        if b - a - 1 > MAX_GAP:
            y[a - frames[0] + 1:b - frames[0]] = np.nan
    depth = TAP_DEPTH * np.median([v[2] for v in track.values()])
    before = max(2, int(round(TAP_TIME * fps)))
    after = 2 * before

    clicks = []
    for i in range(1, len(y) - 1):
        n = int(frames[i])
        left = y[max(0, i - before):i]
        right = y[i + 1:i + 1 + after]
        if n not in track or np.isnan(left).any():
            continue
        right = right[:np.argmax(np.isnan(right))] if np.isnan(right).any() else right
        if len(right) == 0:
            continue
        lowest_point = y[i] > left.max() and y[i] >= right[:before].max(initial=-np.inf)
        if lowest_point and y[i] - left.min() >= depth and y[i] - right.min() >= depth:
            if not clicks or n - clicks[-1] > before:
                clicks.append(n)
    return clicks


def review(cap, quad, track, clicks):
    """Show every click on one frame. Click a circle to remove it."""
    picked = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            picked.append((x, y))

    cap.set(cv2.CAP_PROP_POS_FRAMES, min(track) if track else 0)
    ok, frame = cap.read()
    if not ok:
        return clicks
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        view = frame.copy()
        cv2.polylines(view, [np.int32(quad)], True, (0, 0, 255), 2)
        draw_clicks(view, track, clicks)
        put_text(view, "Click a wrong circle to remove it | Enter: save", 30)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(20) & 0xFF
        if picked and clicks:
            point = picked.pop()
            nearest = min(clicks, key=lambda n: np.hypot(track[n][0] - point[0],
                                                         track[n][1] - point[1]))
            if np.hypot(track[nearest][0] - point[0], track[nearest][1] - point[1]) < 15:
                clicks.remove(nearest)
        picked.clear()
        if key in (10, 13, ord("q")):
            return clicks


def draw_clicks(view, track, clicks):
    for i, n in enumerate(clicks, 1):
        x, y = int(track[n][0]), int(track[n][1])
        cv2.circle(view, (x, y), 8, (0, 255, 255), 2)
        cv2.putText(view, str(i), (x + 9, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)


def build_table(track, clicks, added, quad, flat, fps):
    """Click positions measured on the object itself."""
    width, height = flat
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv2.getPerspectiveTransform(quad, target)
    rows = []
    for i, n in enumerate(clicks, 1):
        x, y = cv2.perspectiveTransform(np.float32([[track[n][:2]]]), H)[0, 0]
        rows.append((i, n, int(n * 1000 / fps), round(float(x), 2), round(float(y), 2),
                     round(float(x) / width, 4), round(float(y) / height, 4),
                     "manual" if n in added else "auto"))
    return pd.DataFrame(rows, columns=[
        "click", "frame", "timestamp_ms", "x", "y", "x_norm", "y_norm", "source"])


def draw_png(df, flat, name, out_path):
    """The object seen from the front, with every click numbered."""
    width, height = flat
    scale = 8 / max(width, height)
    fig, ax = plt.subplots(figsize=(max(4, width * scale), max(4, height * scale)))
    ax.add_patch(plt.Rectangle((0, 0), width, height, fill=False, linewidth=2))
    ax.scatter(df["x"], df["y"], s=140, c="#0077CC", alpha=0.7, zorder=3)
    for row in df.itertuples():
        ax.annotate(str(row.click), (row.x, row.y), xytext=(7, 7),
                    textcoords="offset points", color="darkred", fontsize=10)
    ax.set_xlim(-0.05 * width, 1.05 * width)
    ax.set_ylim(1.05 * height, -0.05 * height)
    ax.set_aspect("equal")
    ax.set_title(f"Clicks on {name}: {len(df)}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_video(video, quad, track, clicks, fps, size):
    cap = cv2.VideoCapture(video)
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.polylines(frame, [np.int32(quad)], True, (0, 0, 255), 2)
            if n in track:
                cv2.circle(frame, (int(track[n][0]), int(track[n][1])), 5, (0, 255, 0), -1)
            draw_clicks(frame, track, [c for c in clicks if c <= n])
            writer.write(frame)
            n += 1
    finally:
        cap.release()
        writer.release()


def main():
    parser = argparse.ArgumentParser(description="Find finger clicks on a selected object.")
    parser.add_argument("video", nargs="?", default=VIDEO_PATH)
    parser.add_argument("--name", default="object", help="phone, desk, notebook...")
    parser.add_argument("--width", type=float, default=100, help="real width of the object")
    parser.add_argument("--height", type=float, default=100, help="real height of the object")
    parser.add_argument("--finger", choices=FINGERS, default="index", type=str.lower)
    args = parser.parse_args()
    flat = (args.width, args.height)

    if not Path(HAND_MODEL_PATH).exists():
        raise SystemExit(f"Hand model not found: {HAND_MODEL_PATH}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=CONFIDENCE,
        min_hand_presence_confidence=CONFIDENCE,
        min_tracking_confidence=CONFIDENCE,
    )
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        quad, start = select_object(cap, args.name)
        if quad is None:
            return
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            track, added = track_finger(cap, detector, quad, args.finger, fps, size, start)
        near = int(TAP_TIME * fps)
        auto = [n for n in find_clicks(track, fps) if inside(track[n][:2], quad)
                and all(abs(n - a) > near for a in added)]
        clicks = review(cap, quad, track, sorted(auto + added))
    finally:
        cap.release()
        cv2.destroyAllWindows()

    df = build_table(track, clicks, added, quad, flat, fps)
    df.to_csv(OUTPUT_CSV, index=False)
    draw_png(df, flat, args.name, OUTPUT_PNG)
    write_video(args.video, quad, track, clicks, fps, size)
    print(df.to_string(index=False) if len(df) else "No clicks found.")
    print("Saved:", OUTPUT_CSV, OUTPUT_PNG, OUTPUT_VIDEO, sep="\n  ")


if __name__ == "__main__":
    main()