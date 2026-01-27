from setuptools import find_packages, setup

package_name = 'wpg_fri'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    package_data={
        package_name: ['robots/*.xacro'],
    },
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='roboter',
    maintainer_email='roboter@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'fri_node = wpg_fri.fri_node:main',
            'fri_standalone = wpg_fri.fri_standalone:main',
            'task_teleop = wpg_fri.task_teleop:main',
            'manual_sm_node = wpg_fri.manual_sm_node:main',
            'point_cloud_freezer = wpg_fri.point_cloud_freezer:main',
        ],
    },
)
