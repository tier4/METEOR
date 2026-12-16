cmake_minimum_required(VERSION 3.14)
project(autoware_meteor)

find_package(autoware_cmake REQUIRED)
autoware_package()

# The TensorRT runtime and the decoders live in the METEOR repo (deploy/cpp);
# compile them from there so there is one copy of the runtime.
set(METEOR_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp" CACHE PATH "METEOR deploy/cpp directory")

find_package(CUDAToolkit)
find_library(NVINFER nvinfer)
find_library(NVINFER_PLUGIN nvinfer_plugin)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBAV REQUIRED IMPORTED_TARGET libavcodec libavutil libswscale)

if(NOT (CUDAToolkit_FOUND AND NVINFER))
  message(WARNING "CUDA or TensorRT not found: autoware_meteor is not built")
  ament_auto_package()
  return()
endif()

if(NOT NVINFER_PLUGIN)
  set(NVINFER_PLUGIN "")
endif()

# pure helpers: no CUDA / TensorRT / ROS, unit-tested on CPU
add_library(autoware_meteor_utils SHARED lib/utils.cpp)
target_include_directories(autoware_meteor_utils PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<BUILD_INTERFACE:${METEOR_CPP_DIR}>)

# FFMPEGPacket decoding (libavcodec) + undistortion maps: no CUDA / TensorRT / ROS, unit-tested on CPU
add_library(autoware_meteor_ffmpeg SHARED lib/ffmpeg_decoder.cpp)
target_include_directories(autoware_meteor_ffmpeg PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> ${OpenCV_INCLUDE_DIRS})
target_link_libraries(autoware_meteor_ffmpeg PkgConfig::LIBAV ${OpenCV_LIBRARIES})

ament_auto_add_library(autoware_meteor_lib SHARED
  ${METEOR_CPP_DIR}/meteor_rt.cpp
  ${METEOR_CPP_DIR}/decode.cpp
)
target_include_directories(autoware_meteor_lib PUBLIC ${METEOR_CPP_DIR})
target_link_libraries(autoware_meteor_lib
  ${NVINFER} ${NVINFER_PLUGIN} CUDA::cudart ${CMAKE_DL_LIBS})

ament_auto_add_library(autoware_meteor_component SHARED src/meteor_node.cpp)
target_include_directories(autoware_meteor_component PRIVATE ${METEOR_CPP_DIR})
target_link_libraries(autoware_meteor_component
  autoware_meteor_lib autoware_meteor_utils autoware_meteor_ffmpeg ${OpenCV_LIBRARIES} CUDA::cudart)

rclcpp_components_register_node(autoware_meteor_component
  PLUGIN "autoware::meteor::MeteorNode"
  EXECUTABLE autoware_meteor_node
  EXECUTOR MultiThreadedExecutor  # per-camera callback groups decode FFMPEGPacket streams in parallel
)

install(TARGETS autoware_meteor_utils autoware_meteor_ffmpeg LIBRARY DESTINATION lib)

if(BUILD_TESTING)
  ament_add_gtest(test_meteor_utils test/test_utils.cpp)
  target_link_libraries(test_meteor_utils autoware_meteor_utils)
  ament_add_gtest(test_meteor_ffmpeg_decoder test/test_ffmpeg_decoder.cpp)
  target_link_libraries(test_meteor_ffmpeg_decoder autoware_meteor_ffmpeg)
endif()

install(PROGRAMS scripts/scene_player.py scripts/scene_to_bag.py DESTINATION lib/${PROJECT_NAME})

ament_auto_package(INSTALL_TO_SHARE config launch)
