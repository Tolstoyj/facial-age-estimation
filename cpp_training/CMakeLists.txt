cmake_minimum_required(VERSION 3.18)
project(AgeEstimationTraining)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Try to find LibTorch from Python installation first
execute_process(
    COMMAND python3 -c "import torch; import os; print(os.path.dirname(torch.__file__))"
    OUTPUT_VARIABLE PYTHON_TORCH_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Find LibTorch (try standard, then Python installation)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libtorch/libtorch")
    set(TORCH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/libtorch/libtorch")
    message(STATUS "Using LibTorch from libtorch/libtorch")
elseif(EXISTS "${PYTHON_TORCH_PATH}")
    set(TORCH_ROOT "${PYTHON_TORCH_PATH}")
    message(STATUS "Using PyTorch from Python installation: ${TORCH_ROOT}")
    # Set include and lib paths for Python PyTorch
    set(TORCH_INCLUDE_DIRS "${PYTHON_TORCH_PATH}/include/torch/csrc/api/include")
    set(TORCH_LIBRARIES "${PYTHON_TORCH_PATH}/lib")
else()
    find_package(Torch REQUIRED)
    set(TORCH_ROOT ${TORCH_INSTALL_PREFIX})
endif()

# Find OpenCV (for image loading) - make it optional for now
find_package(OpenCV QUIET)
if(NOT OpenCV_FOUND)
    message(WARNING "OpenCV not found. Install with: brew install opencv")
    message(WARNING "For now, we'll create a stub implementation")
    add_definitions(-DNO_OPENCV)
endif()

# Include directories
if(TORCH_INCLUDE_DIRS)
    include_directories(${TORCH_INCLUDE_DIRS})
else()
    include_directories(${TORCH_ROOT}/include)
    include_directories(${TORCH_ROOT}/include/torch/csrc/api/include)
endif()
include_directories(${TORCH_ROOT}/include)
if(OpenCV_FOUND)
    include_directories(${OpenCV_INCLUDE_DIRS})
endif()
include_directories(include)

# Source files
file(GLOB_RECURSE SOURCES "src/*.cpp")
file(GLOB_RECURSE HEADERS "include/*.h")

# Executable
add_executable(train_age_estimation ${SOURCES} ${HEADERS})

# Link libraries - find all LibTorch libraries
file(GLOB TORCH_LIBS "${TORCH_ROOT}/lib/*.dylib" "${TORCH_ROOT}/lib/*.a")
message(STATUS "Found ${TORCH_ROOT}/lib/libtorch*.dylib libraries")

target_link_directories(train_age_estimation PRIVATE ${TORCH_ROOT}/lib)

# Link specific LibTorch libraries (exclude libtorch_python - that's for Python bindings)
target_link_libraries(train_age_estimation 
    ${TORCH_ROOT}/lib/libtorch.dylib
    ${TORCH_ROOT}/lib/libtorch_cpu.dylib
    ${TORCH_ROOT}/lib/libc10.dylib
    # Note: libtorch_python.dylib requires Python, skip it for pure C++ usage
)

# Also link any other required libraries
if(EXISTS "${TORCH_ROOT}/lib/libtorch_global_deps.dylib")
    target_link_libraries(train_age_estimation ${TORCH_ROOT}/lib/libtorch_global_deps.dylib)
endif()

# Link Python if using Python PyTorch installation
if(TORCH_ROOT MATCHES "site-packages")
    # Find Python libraries
    execute_process(
        COMMAND python3-config --ldflags
        OUTPUT_VARIABLE PYTHON_LDFLAGS
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    execute_process(
        COMMAND python3-config --libs
        OUTPUT_VARIABLE PYTHON_LIBS
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    target_link_libraries(train_age_estimation ${PYTHON_LIBS})
    message(STATUS "Linking with Python libraries for PyTorch compatibility")
endif()

if(OpenCV_FOUND)
    target_link_libraries(train_age_estimation ${OpenCV_LIBS})
endif()

# Set properties
set_property(TARGET train_age_estimation PROPERTY CXX_STANDARD 17)

# Print configuration
message(STATUS "Torch version: ${TORCH_VERSION}")
message(STATUS "Torch libraries: ${TORCH_LIBRARIES}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
