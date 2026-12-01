from setuptools import find_packages, setup


package_name = "inspection_navigation"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="EastShineK",
    maintainer_email="80032329+EastShineK@users.noreply.github.com",
    description="Navigation action client and runtime health checks for robot inspection.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "navigation_health_check = inspection_navigation.navigation_health_check:main",
            "navigate_to_pose_client = inspection_navigation.navigate_to_pose_client:main",
            "navigate_goal_batch = inspection_navigation.navigate_goal_batch:main",
            "strict_navigation_trials = inspection_navigation.strict_navigation_trials:main",
            "navigation_soak_test = inspection_navigation.navigation_soak_test:main",
        ],
    },
)
