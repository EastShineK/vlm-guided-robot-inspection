"""Read standard survey frames and materialize one auditable robot dataset."""

import json
import os
import re

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def intrinsics(k):
    if 'K_row_major' in k:
        focal = k['K_row_major']
        k = {**k, 'fx': focal[0], 'fy': focal[4], 'cx': focal[2], 'cy': focal[5]}
    return {key: k[key] for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy')}


def survey_frames(folder):
    if not read(folder / 'manifest.json')['collection_complete']:
        raise ValueError('The source robot survey did not complete')
    scene = read(folder / 'scene.json')
    if not scene['camera_prim'].startswith('/World/Nova_Carter_ROS/chassis_link/'):
        raise ValueError('The survey camera must be mounted on Nova Carter')
    for line in (folder / 'frames.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        k = intrinsics(read(folder / 'intrinsics' / f"{row['camera_id']}.json"))
        if (k['width'], k['height']) != (1280, 960):
            raise ValueError('Expected native 1280×960 robot RGB-D')
        yield {'id': 'survey_' + row['frame_id'], 'zone': 'baseline', 'source': str(folder / row['pose']),
               'intrinsics': k, 'T_world_camera': read(folder / row['pose'])['matrix'],
               'rgb': folder / row['rgb'], 'depth': folder / row['depth']}


def arrived_frame(folder, metadata, name, zone):
    k = intrinsics(metadata['intrinsics'])
    if (k['width'], k['height']) != (1280, 960):
        raise ValueError('The robot did not capture at native 1280×960')
    if not metadata['rgb_timestamp_ns'] == metadata['depth_timestamp_ns'] > metadata['request_timestamp_ns']:
        raise ValueError('The camera frame did not meet the RGB-D synchronization requirement')
    return {'id': name, 'zone': zone, 'source': str(folder / 'capture.json'), 'intrinsics': k,
            'T_world_camera': metadata['T_world_camera'], 'rgb': folder / 'live_rgb.png', 'depth': folder / 'depth.npy'}


def save_manifest(folder, records):
    manifest = {'coordinate_frame': 'Isaac Sim world', 'depth_convention': 'optical z',
                'length_unit': 'm', 'camera_provenance': 'Nova Carter ROS live RGB-D', 'frames': []}
    for row in records:
        target = folder / 'frames' / row['id']
        target.mkdir(parents=True)
        os.link(row['rgb'], target / 'rgb.png')
        os.link(row['depth'], target / 'depth.npy')
        manifest['frames'].append({key: value for key, value in row.items() if key not in ('rgb', 'depth')}
                                  | {'case': 'reference', 'split': 'test' if row['zone'] == 'holdout' else 'train'})
    (folder / 'sensor_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def load_manifest(folder):
    manifest = read(folder / 'sensor_manifest.json')
    if (manifest['camera_provenance'], manifest['coordinate_frame'], manifest['depth_convention'],
            manifest['length_unit']) != ('Nova Carter ROS live RGB-D', 'Isaac Sim world', 'optical z', 'm'):
        raise ValueError('Expected registered metric Nova Carter RGB-D')
    records = []
    identifiers = set()
    for row in manifest['frames']:
        name, zone = row['id'], row['zone']
        if (not re.fullmatch(r'[A-Za-z0-9_]+', name) or name in identifiers
                or zone not in ('baseline', 'fixed', 'active', 'holdout', 'residual')
                or row['split'] != ('test' if zone == 'holdout' else 'train')
                or (row['intrinsics']['width'], row['intrinsics']['height']) != (1280, 960)):
            raise ValueError(f'Invalid saved sensor row: {name}')
        identifiers.add(name)
        source = folder / 'frames' / name
        rgb, depth = source / 'rgb.png', source / 'depth.npy'
        if not rgb.is_file() or not depth.is_file():
            raise FileNotFoundError(f'Incomplete saved sensor frame: {name}')
        records.append({**row, 'rgb': rgb, 'depth': depth})
    return records


def observation(row):
    return np.load(row['depth'], allow_pickle=False), np.asarray(row['T_world_camera']), row['intrinsics']
