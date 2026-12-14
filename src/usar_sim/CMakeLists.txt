cmake_minimum_required(VERSION 3.8)
project(usar_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  worlds
  urdf
  launch
  config
  rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
