from setuptools import setup


setup(
    name="rgbd_capture",
    version="0.1.0",
    packages=["rgbd_capture"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rgbd_capture"]),
        ("share/rgbd_capture", ["package.xml"]),
        ("share/rgbd_capture/launch", ["launch/capture_rgbd_map.launch.py"]),
    ],
    install_requires=["setuptools"],
    maintainer="EastShineK",
    maintainer_email="80032329+EastShineK@users.noreply.github.com",
    description="Capture synchronized RGB-D and camera poses for robot inspection.",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "capture_rgbd_map = rgbd_capture.rgbd_capture_node:main",
        "validate_rgbd_dataset = rgbd_capture.validate_rgbd_dataset:main",
    ]},
)
