cmake_minimum_required(VERSION 3.10)
project(Practica1C)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV package
find_package(OpenCV REQUIRED)

# Output OpenCV information
message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")

# Include OpenCV directories
include_directories(${OpenCV_INCLUDE_DIRS})

# Create the executable
add_executable(main main.cpp)

# Link the executable with OpenCV libraries
target_link_libraries(main ${OpenCV_LIBS})
