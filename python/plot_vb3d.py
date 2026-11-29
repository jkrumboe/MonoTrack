#!/usr/bin/env python3
"""
Plot a vb3d result (npm run vb3d): the court in 3D with the fitted ball path,
and the path reprojected over a video frame next to the detections it used.

    python python/plot_vb3d.py result.json --out result.png
    python python/plot_vb3d.py result.json --video match.mp4 --out result.png [--rally 1] [--frame N]

The overlay frame defaults to the camera's reference frame for a moving
camera (everything is in that image's coordinates), else the rally's first
frame. Without --video the overlay is drawn on a blank image of the video's size.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NET_TOP = 2.43


def court_lines(net_top: float = NET_TOP):
    """Line segments of the court, net and antennas (vb3d frame: x along, y across, z up)."""
    L, W = 9.0, 4.5
    segs = [
        [(-L, -W, 0), (L, -W, 0)], [(-L, W, 0), (L, W, 0)],
        [(-L, -W, 0), (-L, W, 0)], [(L, -W, 0), (L, W, 0)],
        [(0, -W, 0), (0, W, 0)],
        [(-3, -W, 0), (-3, W, 0)], [(3, -W, 0), (3, W, 0)],
        # Net band: top and bottom tape, and the antennas above the sidelines.
        [(0, -W, net_top), (0, W, net_top)], [(0, -W, net_top - 1), (0, W, net_top - 1)],
        [(0, -W, net_top - 1), (0, -W, net_top + 0.8)], [(0, W, net_top - 1), (0, W, net_top + 0.8)],
    ]
    return [np.array(s, dtype=float) for s in segs]


def project(cam, X):
    """World points (n, 3) -> pixels (n, 2); NaN behind the camera."""
    K, R, t, k1 = np.array(cam["K"]), np.array(cam["R"]), np.array(cam["t"]), cam.get("k1", 0.0)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
    d = 1 + k1 * (x * x + y * y)
    uv = np.stack([K[0, 0] * x * d + K[0, 2], K[1, 1] * y * d + K[1, 2]], axis=1)
    uv[z <= 1e-6] = np.nan
    return uv


def read_frame(video: str, index: int):
    import cv2
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, img = cap.read()
    cap.release()
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--video")
    ap.add_argument("--rally", type=int, help="rally id (default: all)")
    ap.add_argument("--frame", type=int, help="video frame for the overlay")
    ap.add_argument("--net-top", type=float, default=NET_TOP)
    ap.add_argument("--out", default="vb3d.png")
    args = ap.parse_args()

    with open(args.result, encoding="utf8") as f:
        res = json.load(f)
    cam = res["camera"]
    rallies = [r for r in res["rallies"] if args.rally is None or r["id"] == args.rally]
    colors = plt.get_cmap("tab10")

    fig = plt.figure(figsize=(17, 7))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    for s in court_lines(args.net_top):
        ax3.plot(s[:, 0], s[:, 1], s[:, 2], color="0.4", lw=1)
    C = np.array(cam["center"])
    ax3.scatter(*C, color="k", marker="^", s=40, label="camera")

    ax2 = fig.add_subplot(1, 2, 2)
    frame_idx = args.frame
    if frame_idx is None:
        frame_idx = cam.get("ref_frame", rallies[0]["frames"][0]["frame"] if rallies and rallies[0]["frames"] else 0)
    img = read_frame(args.video, frame_idx) if args.video else None
    if img is None:
        img = np.full((cam["height"], cam["width"], 3), 235, dtype=np.uint8)
    ax2.imshow(img)
    for s in court_lines(args.net_top):
        uv = project(cam, s)
        ax2.plot(uv[:, 0], uv[:, 1], color="w", lw=0.8, alpha=0.8)

    n_flight = 0
    for r in rallies:
        frames = r["frames"]
        for fl in r["flights"]:
            pts = [f for f in frames if fl["start_frame"] <= f["frame"] <= fl["end_frame"]]
            if not pts:
                continue
            X = np.array([f["xyz"] for f in pts])
            c = colors(n_flight % 10)
            n_flight += 1
            tag = f"r{r['id']} {fl['start_contact'] or '?'} ({fl['rmse_px']:.1f} px, sigma {fl['depth_sigma_m']:.2f} m){' FLAG' if fl['flagged'] else ''}"
            ax3.plot(X[:, 0], X[:, 1], X[:, 2], color=c, lw=2, label=tag)
            uv = project(cam, X)
            ax2.plot(uv[:, 0], uv[:, 1], color=c, lw=1.5)
            obs = np.array([f["uv"] for f in pts if f.get("uv")])
            if len(obs):
                ax2.scatter(obs[:, 0], obs[:, 1], s=10, facecolors="none", edgecolors=c, lw=0.8)

    ax3.set_xlabel("x (m, along)")
    ax3.set_ylabel("y (m, across)")
    ax3.set_zlabel("z (m)")
    ax3.set_xlim(-12, 12)
    ax3.set_ylim(-8, 8)
    ax3.set_zlim(0, 8)
    ax3.set_box_aspect((24, 16, 8))
    ax3.legend(fontsize=7, loc="upper left")
    ax3.set_title(f"vb3d: drag k {res['drag_k']:.4f} 1/m")
    ax2.set_title(f"reprojection on frame {frame_idx} ({cam['mode']}): line = fit, circles = detections used")
    ax2.set_xlim(0, cam["width"])
    ax2.set_ylim(cam["height"], 0)
    ax2.axis("off")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
