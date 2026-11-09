cmake_minimum_required(VERSION 3.8)
project(kinova_gen3_lite_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf launch config rviz worlds models
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
