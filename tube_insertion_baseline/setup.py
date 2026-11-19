from setuptools import setup

package_name = 'tube_insertion_baseline'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/rack_sim.launch.py', 'launch/random_rack_sim.launch.py']),
        ('share/' + package_name + '/config', ['config/slot_routing.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='R-Charan',
    maintainer_email='rcharanbhardhwaj@gmail.com',
    description='MoveIt + Gazebo open-loop baseline for test tube rack insertion.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'insert_demo = tube_insertion_baseline.cli:demo',
            'insert_trials = tube_insertion_baseline.cli:trials',
            'sort_tubes = tube_insertion_baseline.pipeline:sort_tubes',
        ],
    },
)
