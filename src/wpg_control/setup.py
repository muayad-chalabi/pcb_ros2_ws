from setuptools import find_packages, setup

package_name = 'wpg_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/system.launch.py', 'launch/camera_system.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='roboter',
    maintainer_email='x@gmx.de',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'state_machine = wpg_control.state_machine:main',
            'camera_state_machine = wpg_control.camera_state_machine:main',
        ],
    },
)
