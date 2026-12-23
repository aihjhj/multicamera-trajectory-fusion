"""Fuse synchronized video observations in a shared pixel coordinate system."""
import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from fusion import Stabilizer, Tracker, fuse
from video_io import (Detector, capture, color, finish, homography, label,
                      new_run, panel, project, size, write_png, writer)


def geometry(cameras):
    transforms = {}
    width = height = 0
    for key, cam in cameras.items():
        ox, oy = cam["origin"]
        if any(type(n) is not int or n < 0 for n in (ox, oy, cam["start_frame"])):
            raise ValueError("Origins and start frames must be nonnegative integers")
        w, h = size(cam["plane_size"])
        local = homography(cam["corners"], (w, h))
        transforms[key] = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]]) @ local
        width, height = max(width, ox+w), max(height, oy+h)
    return transforms, (width, height)


def mosaic(frames, cameras, matrices, bounds):
    # Project only the calibrated tile; average overlapping pixels.
    image = np.zeros((bounds[1], bounds[0], 3), np.float32)
    counts = np.zeros(image.shape[:2], np.float32)
    for k, frame in frames.items():
        cam = cameras[k]
        x, y = cam["origin"]
        w, h = cam["plane_size"]
        local = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ matrices[k]
        tile = cv2.warpPerspective(frame, local, (w, h))
        valid = cv2.warpPerspective(np.ones(frame.shape[:2], np.uint8), local,
                                    (w, h), flags=cv2.INTER_NEAREST)
        image[y:y+h, x:x+w] += tile * valid[:, :, None]
        counts[y:y+h, x:x+w] += valid
    return (image / np.maximum(1, counts[:, :, None])).astype(np.uint8)


def simulation():
    cams = {}
    for key, (x, y) in zip("ABCD", [(0, 0), (370, 0), (0, 160), (370, 160)]):
        cams[key] = dict(origin=[x, y], plane_size=[530, 300], frame_size=[530, 300],
                         corners=[[0, 0], [529, 0], [529, 299], [0, 299]],
                         start_frame=0, stabilize=False)
    return dict(cameras=cams, merge_radius=16, match_radius=45, alpha=.55, max_missed=8)


def synthetic(cameras):
    for i in range(101):
        frames, observations = {}, []
        t = i/100
        for j, (key, cam) in enumerate(cameras.items()):
            ox, oy = cam["origin"]
            frame = np.full((300, 530, 3), (72+5*j, 53+3*j, 35), np.uint8)
            for x in range((-ox) % 50, 530, 50):
                cv2.line(frame, (x, 0), (x, 299), (94, 75, 55), 1)
            for y in range((-oy) % 50, 300, 50):
                cv2.line(frame, (0, y), (529, y), (94, 75, 55), 1)
            frames[key] = frame
            for x, y in [(65+770*t, 88+148*t), (785-655*t, 365-96*t*t)]:
                u, v = round(x-ox+j-1), round(y-oy-j+1)
                if 0 <= u < 530 and 0 <= v < 300:
                    observations.append((key, (u, v)))
        yield frames, observations


def same_fps(rates):
    if max(rates)-min(rates) > .001:
        raise ValueError("Frame rates differ. Resample all sources to a common constant FPS")
    return rates[0]


def streams(args, cams, stack):
    sources, rates, models, stabilizers = {}, [], {}, {}
    for key, cam in cams.items():
        cap, fps = stack.enter_context(capture(args.input / (key+".mp4"), cam["frame_size"]))
        sources[key] = cap
        rates.append(fps)
        for _ in range(cam["start_frame"]):
            if not cap.grab():
                raise ValueError(f"Start offset exceeds stream {key}")
    rate = same_fps(rates)
    for key in cams:
        models[key] = Detector(args.weights, args.device, .30)

    def frames():
        while True:
            images, observations = {}, []
            for key, cap in sources.items():
                ok, frame = cap.read()
                if not ok:
                    return
                if cams[key]["stabilize"]:
                    if key not in stabilizers:
                        stabilizers[key] = Stabilizer(frame)
                    else:
                        frame = stabilizers[key](frame)
                images[key] = frame
            for key, image in images.items():
                for _, (x1, y1, x2, y2) in models[key](image):
                    observations.append((key, ((x1+x2)/2, y2)))
            yield images, observations
    return frames(), rate


def pixel(pt):
    return tuple(map(round, pt))


def run(args):
    cfg = simulation() if args.demo else json.loads(args.config.read_text(encoding="utf-8"))
    cams = cfg["cameras"]
    if set(cams) != set("ABCD") or args.limit < 0 or cfg["merge_radius"] <= 0:
        raise ValueError("Expected cameras A-D, nonnegative limit and positive merge radius")
    matrices, bounds = geometry(cams)
    tracker = Tracker(cfg["match_radius"], cfg["max_missed"], cfg["alpha"])
    out = new_run(args.output)
    with ExitStack() as stack:
        frames, fps = (synthetic(cams), 25.) if args.demo else streams(args, cams, stack)
        video = stack.enter_context(writer(out/"preview.mp4", fps, (1280, 600)))
        log = csv.writer(stack.enter_context((out/"tracks.csv").open("w", newline="")))
        log.writerow(["frame", "seconds", "global_id", "map_x", "map_y", "sources"])
        n = raw = accepted = fused = 0
        for images, samples in frames:
            if n == 0:
                background = mosaic(images, cams, matrices, bounds)
                layer = np.zeros_like(background)
            candidates = []
            raw += len(samples)
            for k, pt in samples:
                xy = project(matrices[k], pt, bounds)
                if xy is not None:
                    candidates.append((k, xy))
                cv2.circle(images[k], pixel(pt), 8, (62, 207, 250), -1, cv2.LINE_AA)
            accepted += len(candidates)
            merged = fuse(candidates, cfg["merge_radius"])
            fused += len(merged)
            updates = tracker.update(merged)
            for key, pt, sources, old in updates:
                if old is not None:
                    cv2.line(layer, pixel(old), pixel(pt), color(key), 5, cv2.LINE_AA)
                cv2.circle(layer, pixel(pt), 3, color(key), -1)
                log.writerow([n, round(n/fps, 6), key, *np.round(pt, 2), "+".join(sources)])
            rendered = cv2.addWeighted(background, .82, layer, 1., 0)
            for key, pt, sources, _ in updates:
                x, y = pixel(pt)
                cv2.circle(rendered, (x, y), 9, color(key), -1, cv2.LINE_AA)
                label(rendered, f"#{key}", (x+10, y-10), color(key), .7)
            preview = np.full((600, 1280, 3), (33, 26, 19), np.uint8)
            label(preview, "GLOBAL MAP   /   " + ("SIMULATED" if args.demo else "LIVE INPUT"),
                  (28, 43))
            preview[65:535, 18:918] = panel(rendered, 900, 470)
            for j, key in enumerate("ABCD"):
                thumb = panel(images[key], 272, 148)
                label(thumb, key, (10, 24))
                preview[2+j*149:150+j*149, 978:1250] = thumb
            label(preview, f"FRAME {n:04d}     PROJECTED {len(candidates)}     FUSED {len(merged)}",
                  (28, 572))
            video.write(preview)
            n += 1
            if n == args.limit:
                break
        if n == 0:
            raise ValueError("No common decodable frames")
    write_png(out/"preview.png", preview)
    write_png(out/"trajectories.png", layer)
    finish(out, frames=n, raw=raw, projected=accepted, fused=fused, ids=tracker.next_id-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--input", type=Path, help="Directory containing A.mp4 through D.mp4")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("cameras.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--limit", type=int, default=0, help="Maximum frames, 0 for all")
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
