# VLM-Guided Robot Inspection

A robotics project using NVIDIA Isaac Sim, ROS 2, autonomous navigation,
VLM-based target verification, and 3D Gaussian Splatting (3DGS) memory.

The [digital twin update](tools/twin_update/README.md) uses robot RGB-D observations
to add or remove objects in the 3DGS scene and its semantic map. It includes a
warehouse change-detection experiment, RGB-D refinement on held-out views,
multi-scene evaluation using Isaac Sim assets, and a Nav2-driven camera-view comparison.

[Coverage-guided 3DGS refinement](tools/scene_coverage/README.md) selects new robot
viewpoints based on observed surface coverage and rendering errors. It compares
fixed and active routes on independent RGB-D views, then evaluates adaptive
density control and targeted cart and floor captures.
