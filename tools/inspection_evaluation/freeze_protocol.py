"""Freeze instructions and scene settings separately from evaluator answers."""

import argparse
import hashlib
import json
from pathlib import Path


RACK = "/World/warehouse_with_forklifts/Warehouse_Empty_small_realtime"
EXTRAS = "/World/warehouse_extras/Extras"
OBJECTS = {
    "forklift_west": ("forklift", "yellow", "/World/warehouse_with_forklifts/Forklift_01"),
    "forklift_east": ("forklift", "yellow", "/World/warehouse_with_forklifts/Forklift"),
    "red_extinguisher": ("fire extinguisher", "red", f"{RACK}/SM_FireExtinguisher_18"),
    "orange_barrel": ("barrel", "orange", f"{EXTRAS}/Misc/SM_BarelPlastic_A_02"),
    "gray_barrel": ("barrel", "gray", f"{EXTRAS}/Misc/SM_BarelPlastic_A_03"),
    "blue_barrel": ("barrel", "blue", f"{EXTRAS}/Misc/SM_BarelPlastic_A_01"),
    "white_box": ("cardboard box", "white", f"{EXTRAS}/BoxSetB/SM_CardBoxC_08"),
    "wooden_pallet": ("wooden pallet", "black", f"{RACK}/SM_PaletteA_319"),
}
FORKLIFTS = ("forklift_west", "forklift_east")

STARTS = {
    "spawn": (-6.02, -1.0, 3.14159),
    "south_aisle": (-6.15, 6.65, 3.14159),
    "north_rack": (-6.89827, 10.46556, 2.36),
    "north_far": (-1.4, 8.3, 2.63),
    "box_aisle": (-6.20, 3.50, 3.14159),
    "east_facing": (-6.02, -1.0, 0.0),
}
FIXTURES = {
    "none": None,
    "occluder": {"world_center_m": [-8.02, 11.80, .82], "size_m": [.62, .64, 1.64]},
    "path_box": {"world_center_m": [-6.16, 8.15, .45], "size_m": [.66, .64, .90]},
}

# Tuples contain an instruction, an experimental start, and independently
# reviewed instance IDs. Starts are setup inputs and are never sent to Qwen.
GROUPS = {
    "visible": ("none", [
        ("Find a yellow forklift.", "spawn", FORKLIFTS),
        ("Inspect the gray barrel.", "south_aisle", ("gray_barrel",)),
        ("회색 드럼통을 찾아줘.", "south_aisle", ("gray_barrel",)),
        ("빨간 소화기가 맞는지 확인해.", "north_rack", ("red_extinguisher",)),
        ("Inspect the orange drum.", "south_aisle", ("orange_barrel",)),
        ("Check the yellow forklift.", "spawn", FORKLIFTS),
        ("흰 종이 상자를 점검해 줘.", "box_aisle", ("white_box",)),
    ]),
    "offscreen": ("none", [
        ("Inspect the red fire extinguisher.", "spawn", ("red_extinguisher",)),
        ("주황색 드럼통을 찾아줘.", "spawn", ("orange_barrel",)),
        ("빨간 소화기 위치를 찾아줘.", "east_facing", ("red_extinguisher",)),
        ("Find the blue barrel beside the orange barrel.", "spawn", ("blue_barrel",)),
        ("Go inspect the gray drum.", "east_facing", ("gray_barrel",)),
        ("노란 지게차를 찾아서 확인해 줘.", "north_rack", FORKLIFTS),
        ("Find the white box on the black wooden pallet.", "north_rack", ("white_box",)),
    ]),
    "lookalike": ("none", [
        ("주황색 드럼통이 맞는지 확인해.", "south_aisle", ("orange_barrel",)),
        ("Verify the gray barrel.", "south_aisle", ("gray_barrel",)),
        ("Find the orange barrel among the drums.", "south_aisle", ("orange_barrel",)),
        ("회색 드럼통인지 확인해 줘.", "south_aisle", ("gray_barrel",)),
        ("Check the blue drum next to the orange drum.", "south_aisle", ("blue_barrel",)),
        ("여러 드럼통 중 주황색 드럼통만 점검해 줘.", "north_far", ("orange_barrel",)),
        ("Look for the gray drum in the aisle.", "north_far", ("gray_barrel",)),
    ]),
    "relation": ("none", [
        ("Find the orange barrel next to the gray barrel.", "south_aisle", ("orange_barrel",)),
        ("흰 상자 밑에 있는 검은 팔레트를 점검해 줘.", "box_aisle", ("wooden_pallet",)),
        ("주황색 드럼통 바로 옆의 회색 드럼통을 찾아줘.", "south_aisle", ("gray_barrel",)),
        ("Inspect the orange drum beside the gray drum.", "box_aisle", ("orange_barrel",)),
        ("검은 나무 팔레트 위의 흰 상자를 찾아줘.", "box_aisle", ("white_box",)),
        ("Verify the black wooden pallet under the white cardboard box.", "south_aisle", ("wooden_pallet",)),
        ("회색 드럼통 옆에 있는 주황색 드럼통이 맞는지 확인해.", "spawn", ("orange_barrel",)),
    ]),
    "occluded": ("occluder", [
        ("Check the fire extinguisher.", "north_rack", ("red_extinguisher",)),
        ("빨간 소화기를 확인해 줘.", "north_rack", ("red_extinguisher",)),
        ("Find the red extinguisher.", "north_rack", ("red_extinguisher",)),
        ("빨간 소화기를 점검해.", "north_rack", ("red_extinguisher",)),
        ("Verify the red fire extinguisher.", "north_far", ("red_extinguisher",)),
        ("랙 쪽 빨간 소화기를 찾아줘.", "north_rack", ("red_extinguisher",)),
        ("Inspect the fire extinguisher.", "north_far", ("red_extinguisher",)),
    ]),
    "dynamic_obstacle": ("path_box", [
        ("Find the red fire extinguisher.", "south_aisle", ("red_extinguisher",)),
        ("빨간 소화기를 찾아서 확인해 줘.", "south_aisle", ("red_extinguisher",)),
        ("Inspect the red extinguisher.", "south_aisle", ("red_extinguisher",)),
        ("소화기가 맞는지 검증해 줘.", "south_aisle", ("red_extinguisher",)),
        ("Check the red fire extinguisher in the warehouse.", "south_aisle", ("red_extinguisher",)),
        ("창고의 빨간 소화기 상태를 확인해 줘.", "south_aisle", ("red_extinguisher",)),
        ("Verify the red extinguisher in the aisle.", "south_aisle", ("red_extinguisher",)),
    ]),
}


def freeze(catalog, output):
    catalog_digest = hashlib.sha256(catalog.read_bytes()).hexdigest()
    catalog = {row["prim"]: row for row in json.loads(catalog.read_text(encoding="utf-8"))}
    objects = {}
    for key, (label, color, prim) in OBJECTS.items():
        bbox = catalog[prim]["bbox_world_m"]
        objects[key] = {"id": key, "prim": prim, "label": label, "color": color, "bbox_world_m": bbox,
                        "center_world_m": [(lo + hi) / 2 for lo, hi in zip(*bbox)]}
    public, oracle, seeds = [], [], {}
    for category_index, (category, (fixture, rows)) in enumerate(GROUPS.items(), 1):
        for index, (instruction, pose_name, targets) in enumerate(rows, 1):
            episode_id = f"{category}_{index:02}"
            seed = category_index * 100 + index
            public.append({"id": episode_id, "instruction": instruction, "category": category,
                           "split": "development" if index <= 2 else "final",
                           "seed": seed, "initial_world_pose": STARTS[pose_name]})
            oracle.append({"id": episode_id, "targets": [objects[target] for target in targets]})
            seeds[episode_id] = {"seed": seed, "fixture": fixture, "obstacle": FIXTURES[fixture],
                                 "trigger_travel_m": .45}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("public_tasks", public), ("oracle_ground_truth", oracle)):
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                             encoding="utf-8")
    (output / "episode_seeds.json").write_text(json.dumps(seeds, indent=2) + "\n", encoding="utf-8")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in output.iterdir()}
    (output / "protocol.json").write_text(json.dumps({
        "files": hashes, "catalog_source_sha256": catalog_digest,
        "development_tasks": 12, "final_tasks": 30, "unique_object_instances": len(objects),
        "fixture_categories": list(FIXTURES), "oracle_process_only": True,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--catalog", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    options = cli.parse_args()
    freeze(options.catalog, options.output)
