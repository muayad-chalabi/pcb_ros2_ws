from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'wpg_zed'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
        # Install executable scripts to lib/<package>/ for ros2 run
        (os.path.join('lib', package_name), glob('scripts/*')),
    ],
    install_requires=[
        'setuptools',
        'opencv-python>=4.8.0',
        'numpy>=1.24.0',  # Allow NumPy 2.x for pyzed compatibility
        'ultralytics>=8.0.0',
        # Note: pyzed requires ZED SDK to be installed first
        # Install from: https://www.stereolabs.com/developers/release/
    ],
    zip_safe=True,
    maintainer='roboter',
    maintainer_email='user@todo.com',
    description='ZED camera integration with YOLO object detection',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
