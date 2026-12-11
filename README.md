# VLM-Guided Robot Inspection

A robotics project using NVIDIA Isaac Sim, ROS 2, autonomous navigation,
VLM-based target verification, and 3D Gaussian Splatting (3DGS) memory.

The [digital twin update](tools/twin_update/README.md) uses robot RGB-D observations
to add or remove objects in the 3DGS scene and its semantic map. It includes a
warehouse change-detection experiment, RGB-D refinement on held-out views,
multi-scene evaluation using Isaac Sim assets, and a Nav2-driven camera-view comparison.
