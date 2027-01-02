cmake_minimum_required(VERSION 3.18...3.30)
project(pecos_ldpc_v3 LANGUAGES CXX)

add_subdirectory("${LDPC_SOURCE}" ldpc)
add_library(pecos_ldpc_v3 STATIC bridge.cpp)
target_link_libraries(pecos_ldpc_v3 PRIVATE ldpc::core)
target_include_directories(pecos_ldpc_v3 PRIVATE "${BRIDGE_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(pecos_ldpc_v3 PROPERTIES POSITION_INDEPENDENT_CODE ON)
install(TARGETS pecos_ldpc_v3 ldpc_cpu_kernels ARCHIVE DESTINATION lib)
