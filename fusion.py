"""Spatial fusion and short-lived, anonymous map tracks."""
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np


def fuse(samples, radius):
    """Merge only when all members are near and from distinct cameras."""
    groups = []
    for camera, point in sorted(samples):
        choices = []
        for index, group in enumerate(groups):
            if camera not in group:
                spread = max(dist(point, other) for other in group.values())
                if spread < radius:
                    choices.append((spread, index))
        if choices:
            groups[min(choices)[1]][camera] = point
        else:
            groups.append({camera: point})
    return [(tuple(np.mean(list(group.values()), axis=0)), tuple(sorted(group)))
            for group in groups]


@dataclass
class Track:
    xy: tuple
    missed: int = 0


class Tracker:
    def __init__(self, match_radius, max_missed, alpha):
        if not (0 < alpha <= 1 and match_radius > 0 and max_missed >= 0):
            raise ValueError("Invalid association parameters")
        self.radius, self.timeout, self.alpha = match_radius, max_missed, alpha
        self.tracks = {}
        self.next_id = 1

    def update(self, observations):
        edges = sorted((dist(track.xy, xy), key, i)
                       for key, track in self.tracks.items()
                       for i, (xy, _) in enumerate(observations))
        seen, used, result = set(), set(), []
        for distance, key, index in edges:
            if distance >= self.radius:
                break
            if key in seen or index in used:
                continue
            track = self.tracks[key]
            point, sources = observations[index]
            old = track.xy
            track.xy = tuple(a+self.alpha*(b-a) for a, b in zip(old, point))
            result.append((key, track.xy, sources, old if track.missed == 0 else None))
            track.missed = 0
            seen.add(key)
            used.add(index)
        for key in list(self.tracks):
            if key not in seen:
                self.tracks[key].missed += 1
                if self.tracks[key].missed > self.timeout:
                    del self.tracks[key]
        for i, (xy, sources) in enumerate(observations):
            if i not in used:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(xy)
                result.append((key, xy, sources, None))
        return result


class Stabilizer:
    """Estimate translation against the first frame using ORB and a ratio test."""

    def __init__(self, reference):
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.points, self.desc = self.features(reference)
        self.shift = np.zeros(2)

    def features(self, frame):
        return self.orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)

    def __call__(self, frame):
        points, desc = self.features(frame)
        if self.desc is not None and desc is not None and len(desc) >= 2:
            pairs = self.matcher.knnMatch(self.desc, desc, k=2)
            shifts = [np.subtract(points[p[0].trainIdx].pt, self.points[p[0].queryIdx].pt)
                      for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance]
            if len(shifts) >= 4:
                self.shift = np.median(shifts, axis=0)
        dx, dy = self.shift
        return cv2.warpAffine(frame, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                              frame.shape[1::-1])
