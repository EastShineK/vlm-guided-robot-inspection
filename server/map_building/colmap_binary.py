"""Write little-endian COLMAP binaries for the verified VRI PINHOLE text model."""

import argparse
from pathlib import Path
import struct


def camera_records(source):
    for line in source:
        identifier, model, width, height, *params = line.split()
        if model != "PINHOLE" or len(params) != 4:
            raise ValueError("Expected a COLMAP PINHOLE camera")
        yield struct.pack("<iiQQ4d", int(identifier), 1, int(width), int(height), *map(float, params))


def image_records(source):
    for line in source:
        identifier, *values, camera, name = line.split()
        if len(values) != 7 or Path(name).name != name or "\x00" in name:
            raise ValueError("Invalid COLMAP image pose or filename")
        observations = next(source).split()
        if len(observations) % 3:
            raise ValueError("Expected x, y and point ID for every observation")
        header = struct.pack("<i7di", int(identifier), *map(float, values), int(camera))
        data = bytearray(header + name.encode("utf-8") + b"\0")
        data.extend(struct.pack("<Q", len(observations) // 3))
        for index in range(0, len(observations), 3):
            x, y, point = observations[index:index + 3]
            data.extend(struct.pack("<ddq", float(x), float(y), int(point)))
        yield data


def point_records(source):
    for line in source:
        identifier, x, y, z, red, green, blue, error, *track = line.split()
        if len(track) % 2:
            raise ValueError("Expected image and observation index for every track entry")
        header = struct.pack("<Q3d3BdQ", int(identifier), float(x), float(y), float(z),
                             int(red), int(green), int(blue), float(error), len(track) // 2)
        yield header + struct.pack(f"<{len(track)}i", *map(int, track))


def write_binary_model(directory):
    counts = {}
    for name, records in (("cameras", camera_records), ("images", image_records), ("points3D", point_records)):
        final = directory / f"{name}.bin"
        temporary = final.with_suffix(".tmp")
        with (directory / f"{name}.txt").open(encoding="utf-8") as source, temporary.open("wb") as output:
            output.write(struct.pack("<Q", 0))
            count = 0
            for count, record in enumerate(records(source), start=1):
                output.write(record)
            if count == 0:
                raise ValueError(f"Empty COLMAP model component: {name}")
            output.seek(0)
            output.write(struct.pack("<Q", count))
        temporary.replace(final)
        counts[name] = count
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(write_binary_model(parser.parse_args().model))
