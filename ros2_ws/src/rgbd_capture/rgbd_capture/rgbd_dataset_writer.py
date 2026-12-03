"""Decode ROS image byte strides and write a dataset with per-frame commit markers."""

import contextlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def packed_pixels(msg, dtype, channels):
    item = np.dtype(dtype)
    row_bytes = msg.width * channels * item.itemsize
    if msg.width <= 0 or msg.height <= 0 or msg.step < row_bytes or len(msg.data) < msg.step * msg.height:
        raise ValueError("Invalid image shape, stride or byte length")
    rows = np.frombuffer(msg.data, dtype=np.uint8, count=msg.height * msg.step).reshape(msg.height, msg.step)
    copy = np.ascontiguousarray(rows[:, :row_bytes])
    return copy.view(item).reshape(msg.height, msg.width, channels)


def rgb_pixels(msg):
    encoding = msg.encoding.lower()
    if encoding not in ("rgb8", "bgr8", "rgba8", "bgra8"):
        raise ValueError(f"Unsupported RGB encoding {msg.encoding}")
    channels = 4 if "a8" in encoding else 3
    pixels = packed_pixels(msg, "u1", channels)
    color = pixels[:, :, :3]
    return np.ascontiguousarray(color if encoding.startswith("rgb") else color[:, :, ::-1])


def depth_meters(msg):
    endianness = ">" if msg.is_bigendian else "<"
    if msg.encoding == "32FC1":
        return packed_pixels(msg, endianness + "f4", 1)[:, :, 0].astype(np.float32, copy=False)
    if msg.encoding == "16UC1":
        return packed_pixels(msg, endianness + "u2", 1)[:, :, 0].astype(np.float32) * np.float32(0.001)
    raise ValueError(f"Unsupported metric depth encoding {msg.encoding}")


def depth_mask(depth, clip):
    low, high = clip
    return np.isfinite(depth) & (depth >= low) & (depth <= high)


def json_contents(record):
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def atomic_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json_contents(record), encoding="utf-8")
    temp.replace(path)


class DatasetWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        for sub in ("rgb", "depth", "poses", "intrinsics", "preview"):
            (self.directory / sub).mkdir()
        self.index = (self.directory / "frames.jsonl").open("x", encoding="utf-8")
        self.count = 0
        self.cameras = {}

    def camera_id(self, intrinsics):
        key = json.dumps(intrinsics, sort_keys=True)
        if key not in self.cameras:
            identifier = f"camera_{len(self.cameras):02d}"
            atomic_json(self.directory / f"intrinsics/{identifier}.json", intrinsics)
            self.cameras[key] = identifier
        return self.cameras[key]

    def write(self, rgb, depth, pose, intrinsics, fields):
        frame_id = f"{self.count:06d}"
        record = dict(fields, frame_id=frame_id, camera_id=self.camera_id(intrinsics),
                      rgb=f"rgb/{frame_id}.png", depth=f"depth/{frame_id}.npy", pose=f"poses/{frame_id}.json")
        frame = dict(pose, frame_id=frame_id, timestamp_ns=record["rgb_timestamp_ns"])
        rgb_path, depth_path, pose_path = (self.directory / record[k] for k in ("rgb", "depth", "pose"))
        temps = [p.with_suffix(".tmp") for p in (rgb_path, depth_path, pose_path)]
        published = []
        try:
            Image.fromarray(rgb).save(temps[0], format="PNG", compress_level=2)
            with temps[1].open("wb") as output:
                np.save(output, depth, allow_pickle=False)
            temps[2].write_text(json_contents(frame), encoding="utf-8")
            line = json.dumps(record, allow_nan=False)
            for temporary, final in zip(temps, (rgb_path, depth_path, pose_path)):
                temporary.replace(final)
                published.append(final)
            self.index.write(line + "\n")
            self.index.flush()
        except Exception:
            for file in temps + published:
                with contextlib.suppress(OSError):
                    file.unlink()
            raise
        self.count += 1

    def close(self, manifest):
        self.index.close()
        atomic_json(self.directory / "manifest.json", dict(
            manifest, frame_count=self.count, camera_ids=list(self.cameras.values()),
        ))
