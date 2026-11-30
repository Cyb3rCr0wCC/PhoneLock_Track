"""Click the fingertip once, and the script follows it and draws its movement.

No corners to mark. The fingertip is followed with optical flow, so no hand model
is needed. If it slips, click the fingertip again to correct it.

left click = start, or correct the fingertip
space = drawing / not drawing    p = pause or resume    b = step back
n = skip frame (while paused)    q = finish and save

Positions are video pixels, so camera shake shows up in the path.

Install:  pip install opencv-python numpy pandas matplotlib
Run:      python finger_draw.py
or:       python finger_draw.py path/to/video.mp4
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # save the PNG without opening a second window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- File paths & options ----------
VIDEO_PATH = "input_videos/test_video_3.mp4"
PLAY_DELAY_MS = 120            # pause between frames; raise it to watch more closely
HISTORY = 90                   # how many frames you can step back
PATCH = 10                     # half size (pixels) of the area followed around the tip
MIN_SIMILARITY = 0.4           # lower = keeps following longer, higher = asks sooner

OUTPUT_DIR = Path("output")
OUTPUT_CSV = OUTPUT_DIR / "finger_trajectory.csv"
OUTPUT_PNG = OUTPUT_DIR / "finger_trajectory.png"
OUTPUT_VIDEO = OUTPUT_DIR / "finger_trajectory.mp4"
WIN = "finger"


def put_text(view, text, y, color=(0, 255, 255)):
    cv2.putText(view, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(view, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def draw_stroke(view, trail):
    """Draw the current stroke on the video frame."""
    if len(trail) > 1:
        cv2.polylines(view, [np.int32(trail)], False, (255, 255, 0), 3)


def current_stroke(marks, before):
    """Points of the stroke still open just before frame number `before`."""
    trail = []
    for n in sorted(k for k in marks if k < before):
        if marks[n] is None:
            trail = []
        else:
            trail.append(marks[n])
    return trail


def similarity(gray_a, a, gray_b, b):
    """How alike the areas around two points are (1 = identical)."""
    size = (2 * PATCH + 1, 2 * PATCH + 1)
    pa = cv2.getRectSubPix(gray_a, size, (float(a[0]), float(a[1])))
    pb = cv2.getRectSubPix(gray_b, size, (float(b[0]), float(b[1])))
    return float(cv2.matchTemplate(pa, pb, cv2.TM_CCOEFF_NORMED)[0, 0])


def follow_finger(prev, gray, point, key_gray, key_point):
    """Move the fingertip from the previous frame to this one. None if lost.

    key_gray, key_point: the frame and position of your last click.
    """
    offsets = np.float32([(dx, dy) for dx in (-4, 0, 4) for dy in (-4, 0, 4)])
    pts = (np.float32(point) + offsets).reshape(-1, 1, 2)
    lk = dict(winSize=(2 * PATCH + 1, 2 * PATCH + 1), maxLevel=3)
    new, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, new, None, **lk)
    # Keep only points that return to where they started
    keep = (ok1.ravel() == 1) & (ok2.ravel() == 1) & \
           (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.5)
    if keep.sum() < 4:
        return None
    x, y = np.float32(point) + np.median((new - pts).reshape(-1, 2)[keep], axis=0)
    height, width = gray.shape
    if not (0 <= x < width and 0 <= y < height):
        return None
    if similarity(key_gray, key_point, gray, (x, y)) < MIN_SIMILARITY:
        return None
    return float(x), float(y)


def annotate(cap):
    """Follow the fingertip through the video. Return (marks, frames read).

    marks[frame] is the (x, y) pixel position, or None when not drawing.
    """
    frames, points, keys, marks = {}, {}, {}, {}
    clicks = []
    drawing, paused, n, read = True, True, 0, 0

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    def gray_of(i):
        return cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)

    while True:
        ended = False
        if n == read:
            ok, frame = cap.read()
            if ok:
                frames[n] = frame
                frames.pop(n - HISTORY, None)
                read += 1
            elif n == 0:
                break
            else:
                ended, paused, n = True, True, n - 1

        cv2.setMouseCallback(WIN, on_mouse)

        # Follow the finger from the previous frame
        if n not in points:
            points[n] = None
            if points.get(n - 1) is not None and n - 1 in frames:
                key_gray, key_point = keys[n - 1]
                points[n] = follow_finger(gray_of(n - 1), gray_of(n), points[n - 1],
                                          key_gray, key_point)
                keys[n] = keys[n - 1]
                if points[n] is None:
                    paused = True
        point = points[n]
        if point is None:
            paused = True

        view = frames[n].copy()
        trail = current_stroke(marks, n)
        draw_stroke(view, trail + ([point] if point and drawing else []))
        if point is not None:
            color = (0, 255, 0) if drawing else (160, 160, 160)
            cv2.circle(view, (int(point[0]), int(point[1])), 6, color, -1)
        if ended:
            status = "End of video: q = save | b = back"
        elif point is None:
            status = "Click the fingertip"
        else:
            status = "PAUSED - p to resume" if paused else "Following - click to correct"
        put_text(view, f"Frame {n}: {status}", 30)
        put_text(view, "DRAWING (space)" if drawing else "NOT DRAWING (space)", 60,
                 (0, 255, 0) if drawing else (160, 160, 160))
        cv2.imshow(WIN, view)
        key = cv2.waitKey(20 if paused else PLAY_DELAY_MS) & 0xFF

        marks[n] = point if drawing else None
        if clicks:  # new or corrected position: use it and carry on
            points[n] = clicks[-1]
            keys[n] = (gray_of(n), clicks[-1])
            clicks.clear()
            paused = False
        elif key == ord("q"):
            break
        elif key == ord(" "):
            drawing = not drawing
        elif key == ord("p"):
            paused = not paused
        elif key == ord("b") and n - 1 in frames:
            for store in (points, keys, marks):  # redo everything after
                for i in [i for i in store if i >= n]:
                    del store[i]
            n -= 1
            paused = True
        elif not ended and (not paused or key == ord("n")):
            n += 1

    return marks, read


def build_records(marks, fps, size):
    """One row per frame drawn. A new stroke starts after every break."""
    records, segment, drawing = [], 0, False
    for n in sorted(marks):
        if marks[n] is None:
            drawing = False
            continue
        if not drawing:
            segment += 1
            drawing = True
        x, y = marks[n]
        records.append((n, int(n * 1000 / fps), segment, x, y, x / size[0], y / size[1]))
    return pd.DataFrame(records, columns=[
        "frame", "timestamp_ms", "segment", "x", "y", "x_norm", "y_norm"])


def write_video(marks, count, fps, size):
    """Second pass over the video: draw the finger movement."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    trail = []
    try:
        for n in range(count):
            ok, frame = cap.read()
            if not ok:
                break
            if n in marks:
                trail = [] if marks[n] is None else trail + [marks[n]]
            draw_stroke(frame, trail)
            if marks.get(n) is not None:
                cv2.circle(frame, (int(trail[-1][0]), int(trail[-1][1])), 6, (0, 255, 0), -1)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def segment_path(points, corner_frac=0.08, min_len_frac=0.15):
    """Break one continuous stroke into straight segments: length + direction.

    corner_frac: how sharply the path can bend before a point counts as a turn,
        as a fraction of the path's own size (smaller = more, shorter segments).
    min_len_frac: segments shorter than this fraction of the longest one are
        dropped (jitter at a turn, not a real stroke).
    """
    pts = np.float32(points)
    if len(pts) < 2:
        return []
    size = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1e-6)
    corners = cv2.approxPolyDP(pts.reshape(-1, 1, 2), corner_frac * size, False).reshape(-1, 2)
    lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    keep = lengths >= min_len_frac * lengths.max() if len(lengths) else []
    corners = corners[np.r_[True, keep]] if len(keep) else corners
    segments = []
    for (x1, y1), (x2, y2) in zip(corners[:-1], corners[1:]):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 1e-6:
            continue
        angle = (np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 360) % 360
        direction16 = int(round(angle / 22.5)) % 16  # 0 = right, 4 = down, 8 = left, 12 = up
        segments.append({"from": (x1, y1), "to": (x2, y2), "length": length,
                         "angle_deg": angle, "direction16": direction16})
    if segments:
        shortest = min(s["length"] for s in segments)
        for s in segments:
            s["relative_length"] = s["length"] / shortest
    return segments


def draw_trajectory(df, out_path):
    """Top: the raw path per stroke. Bottom: each stroke straightened into segments."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 12))
    for ax, title in ((ax1, "Raw finger movement"), (ax2, "Straightened into segments")):
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.1)
        ax.set_title(title)

    all_segments = {}
    if df.empty:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No finger points", ha="center", transform=ax.transAxes)
    else:
        for stroke_id, seg in df.groupby("segment"):
            ax1.plot(seg["x"], seg["y"], ".-", color="#0077CC", linewidth=2, markersize=4)
            segments = segment_path(list(zip(seg["x"], seg["y"])))
            all_segments[stroke_id] = segments
            for i, s in enumerate(segments):
                (x1, y1), (x2, y2) = s["from"], s["to"]
                ax2.plot([x1, x2], [y1, y2], "o-", color="#0077CC", linewidth=2, markersize=5)
                ax2.annotate(f"{i}: {s['relative_length']:.2f}x, dir {s['direction16']}",
                             ((x1 + x2) / 2, (y1 + y2) / 2), fontsize=7, color="darkred")
        ax1.scatter(df["x"].iloc[0], df["y"].iloc[0], c="green", s=70, label="start", zorder=3)
        ax1.scatter(df["x"].iloc[-1], df["y"].iloc[-1], c="red", s=70, marker="X",
                    label="end", zorder=3)
        ax1.legend(loc="upper right")
    for ax in (ax1, ax2):
        ax.invert_yaxis()  # video coordinates: y grows downward
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return all_segments


def main():
    global VIDEO_PATH
    if len(sys.argv) > 1:
        VIDEO_PATH = sys.argv[1]
    OUTPUT_DIR.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        marks, count = annotate(cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    df = build_records(marks, fps, size)
    df.to_csv(OUTPUT_CSV, index=False)
    all_segments = draw_trajectory(df, OUTPUT_PNG)
    write_video(marks, count, fps, size)
    for stroke_id, segments in all_segments.items():
        print(f"Stroke {stroke_id}:")
        for i, s in enumerate(segments):
            print(f"  segment {i}: relative length {s['relative_length']:.2f}, "
                  f"direction {s['direction16']} (16-point grid, 0=right 4=down 8=left 12=up)")
    print("Done. Points:", len(df))
    print("Saved:", OUTPUT_CSV, OUTPUT_PNG, OUTPUT_VIDEO, sep="\n  ")


if __name__ == "__main__":
    main()