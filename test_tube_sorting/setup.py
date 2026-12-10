from glob import glob

from setuptools import find_packages, setup

package_name = 'test_tube_sorting'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/cache', glob('cache/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@todo.todo',
    description='Standalone rack localization, RGB-D tube grasping, barcode scanning and insertion.',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'barcode_scan_once = test_tube_sorting.barcode_scan_once:main',
            'barcode_step_scan = test_tube_sorting.barcode_step_scan:main',
            'rack_localization = test_tube_sorting.rack_localization:main',
            'tube_grasp = test_tube_sorting.tube_grasp:main',
            'grasp_monitor = test_tube_sorting.grasp_monitor:main',
            'insertion = test_tube_sorting.insertion:main',
        ],
    },
)
