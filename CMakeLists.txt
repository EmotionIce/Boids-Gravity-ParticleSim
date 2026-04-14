cmake_minimum_required(VERSION 3.16)
project(Project)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


function(add_shader TARGET SHADER)
    find_program(GLSLC glslc)

    set(current-shader-path ${CMAKE_CURRENT_SOURCE_DIR}/${SHADER})
    set(current-output-path ${CMAKE_CURRENT_SOURCE_DIR}/build/${SHADER}.spv)

    file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build)
    get_filename_component(current-output-dir ${current-output-path} DIRECTORY)
    file(MAKE_DIRECTORY ${current-output-dir})

    add_custom_command(
           OUTPUT ${current-output-path}
           COMMAND ${GLSLC} --target-env=vulkan1.1 -o ${current-output-path} ${current-shader-path}
           DEPENDS ${current-shader-path}
           IMPLICIT_DEPENDS CXX ${current-shader-path}
           VERBATIM)

    # Make sure our build depends on this output.
    set_source_files_properties(${current-output-path} PROPERTIES GENERATED TRUE)
    target_sources(${TARGET} PRIVATE ${current-output-path})
endfunction(add_shader)

add_subdirectory(libs)
find_package(Vulkan REQUIRED)

if(DEFINED ENV{RENDERDOC_PATH})
    set(RENDERDOC_PATH ENV{RENDERDOC_PATH})
elseif(WIN32)
    if(EXISTS "C:\\Program Files\\RenderDoc")
        set(RENDERDOC_PATH "C:\\Program Files\\RenderDoc")
    endif()
endif() # Linux: set RENDERDOC_PATH here if you want RenderDoc auto-detection.

set(IMGUI_DIR libs/imgui)
set(PROJECT_INCLUDE_DIRS
        include
        ${Vulkan_INCLUDE_DIRS}
        ${GLM_INCLUDE}
        ${GLFW_INCLUDE}
        ${IMGUI_DIR}
        ${IMGUI_DIR}/backends
)

set(SOURCES_IMGUI
        ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
        ${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp
        ${IMGUI_DIR}/imgui.cpp
        ${IMGUI_DIR}/imgui_draw.cpp
        ${IMGUI_DIR}/imgui_demo.cpp
        ${IMGUI_DIR}/imgui_tables.cpp
        ${IMGUI_DIR}/imgui_widgets.cpp)

set(SOURCES
        ${SOURCES_IMGUI}
        src/main.cpp
        src/initialization.cpp
        src/utils.cpp
        src/task_common.cpp
        src/host_timer.cpp
        src/project.cpp
        src/particles.cpp
        src/obj.cpp
        src/stb.cpp
        src/renderdoc.cpp
)

add_compile_definitions(WORKING_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(${PROJECT_NAME} ${SOURCES})
add_shader(${PROJECT_NAME} shaders/white.frag)
add_shader(${PROJECT_NAME} shaders/soup.vert)
add_shader(${PROJECT_NAME} shaders/phong.frag)
add_shader(${PROJECT_NAME} shaders/lines.vert)
add_shader(${PROJECT_NAME} shaders/particle.vert)
add_shader(${PROJECT_NAME} shaders/count.comp)
add_shader(${PROJECT_NAME} shaders/scan.comp)
add_shader(${PROJECT_NAME} shaders/scan_blocks.comp)
add_shader(${PROJECT_NAME} shaders/scan_add.comp)
add_shader(${PROJECT_NAME} shaders/reorder.comp)
add_shader(${PROJECT_NAME} shaders/reorder_hist.comp)
add_shader(${PROJECT_NAME} shaders/reorder_groupscan.comp)
add_shader(${PROJECT_NAME} shaders/cellcom.comp)
add_shader(${PROJECT_NAME} shaders/prepare_chunks.comp)
add_shader(${PROJECT_NAME} shaders/interact.comp)
add_shader(${PROJECT_NAME} shaders/copy.comp)
target_include_directories(${PROJECT_NAME} PUBLIC ${PROJECT_INCLUDE_DIRS})
target_link_libraries(${PROJECT_NAME} PUBLIC Vulkan::Vulkan stb glfw tinyobj)

if(RENDERDOC_PATH)
    target_include_directories(${PROJECT_NAME} PRIVATE ${RENDERDOC_PATH})
    target_compile_definitions(${PROJECT_NAME} PRIVATE ENABLE_RENDERDOC)
endif()
