from glob import glob

from setuptools import find_packages, setup

package_name = "arm_simid_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="ROS2 wrapper for the armsimid pipeline",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sim_node = arm_simid_ros.sim_node:main",
            "controller_node = arm_simid_ros.controller_node:main",
            "logger_node = arm_simid_ros.logger_node:main",
        ],
    },
)
