# Removed template-only content

This archive keeps the project in a normal repository layout, but only includes files that were changed or added in the authored project.

## Kept as full files
- `CMakeLists.txt`
- `Readme.md`
- `include/project.h`
- `shaders/cellcom.comp`
- `shaders/copy.comp`
- `shaders/count.comp`
- `shaders/interact.comp`
- `shaders/particle.vert`
- `shaders/prepare_chunks.comp`
- `shaders/reorder.comp`
- `shaders/reorder_groupscan.comp`
- `shaders/reorder_hist.comp`
- `shaders/scan.comp`
- `shaders/scan_add.comp`
- `shaders/scan_blocks.comp`
- `src/particles.cpp`
- `src/project.cpp`
## Removed unchanged top-level template files
- `Assets/cubeJump.obj`
- `Assets/cubeMonkey.obj`
- `Assets/helix_float.raw`
- `include/helper.h`
- `include/host_timer.h`
- `include/initialization.h`
- `include/render.h`
- `include/renderdoc.h`
- `include/task_common.h`
- `include/utils.h`
- `shaders/lines.vert`
- `shaders/particles.comp`
- `shaders/phong.frag`
- `shaders/soup.vert`
- `shaders/white.frag`
- `src/host_timer.cpp`
- `src/initialization.cpp`
- `src/main.cpp`
- `src/obj.cpp`
- `src/renderdoc.cpp`
- `src/stb.cpp`
- `src/task_common.cpp`
- `src/utils.cpp`
## Removed without full per-file listing
- `template/` (entire original template copy)
- `build/` (generated build output)
- `libs/` (unchanged vendored/template dependency tree)

Notes:
- Unchanged files copied directly from the template were removed.
- Modified files were kept as full files, as requested.
