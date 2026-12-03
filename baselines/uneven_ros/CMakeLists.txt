cmake_minimum_required(VERSION 3.0.2)
project(uneven_baseline_cli)

add_compile_options(-std=c++14 -O3 -Wall)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  uneven_map
  front_end
  back_end
)

find_package(Eigen3 REQUIRED)

catkin_package()

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${Eigen3_INCLUDE_DIRS}
)

add_executable(uneven_plan_once src/uneven_plan_once.cpp)
target_link_libraries(uneven_plan_once ${catkin_LIBRARIES})
