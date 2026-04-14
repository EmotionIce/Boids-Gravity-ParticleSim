# Particle Simulation (Vulkan Compute + Render)

**Author:** Etienne Izoard (uhkep, 2356505)

This project implements a Vulkan-based particle simulation. A compute pipeline performs spatial hashing, neighbour search and particle interaction, while a separate graphics pipeline renders the particles. The underlying techniques follow the GPU computing assignments from the course, but extend them with additional optimisations and debugging features.

## Build & Run

### Requirements

- **CMake >= 3.16** (tested with `3.16` and `4.2.0-rc3`)
- **C++17 compiler** (MSVC, clang or gcc)
- **Vulkan SDK** (headers and loader) and a Vulkan-capable GPU
- `glslc` available on your `PATH` for shader compilation

### Windows (Visual Studio)

- Create folder \build in Project.
- In \build run:

```bash
cmake ..
cmake --build .
```

Run the resulting executable from the `Debug` directory (Visual Studio can run it directly).

## Rendering

Note: `particles.comp` is part of the original template and is not used by the final pipeline.

Particles are rendered as point sprites. The vertex shader (`shaders/particle.vert`) assigns a colour based on the particle's species ID (0..3), which makes it easier to visually distinguish different behaviour groups.

## Compute pipeline overview

Each simulation step runs a sequence of compute shaders (see `src/particles.cpp`). Pipeline barriers with appropriate access masks are inserted between these passes to ensure correct memory visibility and ordering and to avoid read-after-write hazards.

1. **count** (`shaders/count.comp`)
   - Spatially hash particle positions into `GRID_DIM^3` bins using a workgroup-local hashed histogram (open addressing with bounded probing). When the local table overflows, a safe fallback atomically increments the global histogram. The result is `gCellCount`.
2. **scan** (`shaders/scan.comp`, `scan_blocks.comp`, `scan_add.comp`)
   - Compute an exclusive prefix sum of `gCellCount` using a Blelloch scan in shared memory. To avoid shared-memory bank conflicts, the kernels pad their arrays so that every 32 elements are followed by an extra element; the index is computed as `i + i/NUM_BANKS`, assuming 32 banks. The output is `gCellOffset`.
3. **reorder** (`shaders/reorder.comp`, `reorder_hist.comp`, `reorder_groupscan.comp`)
   - Using per-group histograms and scans, scatter particles into contiguous ranges per cell without global atomics. The sorted state is written to `gSortedPos`, `gSortedVel` and `gSortedSpecies`.
4. **cellcom** (`shaders/cellcom.comp`)
   - For each cell, accumulate positions and compute the centre of mass and mass (count) in shared memory. Writes the result into `gCellComMass`.
5. **prepare chunks** (`shaders/prepare_chunks.comp`)
   - Build a compact work list for the interaction pass: for each cell compute how many output chunks of size `OUT_WG` are needed, write the exclusive prefix sum into `gCellChunkOffset`, fill a lookup table `gChunkToCell`, and emit an indirect dispatch command `gInteractDispatch`. This avoids launching one workgroup per cell when many cells are empty.
6. **interact** (`shaders/interact.comp`)
   - Apply Boids forces, gravity, species-dependent swirl, optional 3D force-field noise, friction, obstacle collisions and boundary handling. Neighbour particles are staged through shared memory in tiles, and the kernel is invoked indirectly with one workgroup per non-empty output chunk.
7. **copy** (`shaders/copy.comp`)
   - Copy the sorted state back into the unsorted buffers used for rendering.

## Runtime modes

### Gravity modes

- **Centre pull** - particles accelerate towards the centre of the unit cube.
- **Mutual cell gravity** - approximate attraction using per-cell centre-of-mass data from `cellcom.comp` with a configurable radius.

### Boundary modes

- **Bounce** - reflect particles at the boundary of the unit cube.
- **Wrap** - toroidal boundary conditions.
- **Soft clamp** - apply damping near the boundary.

## Implemented improvements

These optimisations build upon the framework provided in the course template.

### (A2) Bank-conflict padding for scans

- The Blelloch scan kernels in `scan.comp` and `scan_blocks.comp` use conflict-free addressing macros. By adding one element of padding after every 32 data elements, threads reading a column of the shared array are mapped to different banks, eliminating bank conflicts.

### (A3) Generalised count histogram

- The naive per-particle global atomic in the histogram stage has been replaced by a workgroup-local hashed histogram in `count.comp`. Only one global atomic is performed per unique bin per workgroup. A debug sum-check validates that the sum of `gCellCount` equals the number of particles.

### (A3) Interaction optimisation: tiling and dynamic scheduling

The core of the simulation is the interaction pass. Several improvements were layered on top of the baseline template to both reduce memory traffic and improve GPU utilisation:

- **Neighbour tiling** - When computing Boids forces, the positions and species IDs of neighbouring particles are staged through shared memory in `MAX_TILE_K`-sized chunks. Only positions and species are cached; velocities are fetched on demand if a pair falls within the cohesion radius. This reduces redundant global reads while keeping shared-memory usage below 32 KB. A threshold (`SMALL_NEIGHBOR_THRESHOLD`) bypasses tiling for tiny neighbour cells to avoid barrier overhead.

- **Lazy velocity fetch** - Velocity data is only read when a neighbour falls within the cohesion radius and belongs to the same species. This avoids reading `gSortedVel` for pairs that ultimately do not contribute to alignment.

- **Dynamic work distribution** - A preparatory pass (`prepare_chunks.comp`) computes how many output chunks of size `OUT_WG` are required per cell. It then builds an exclusive prefix sum (`gCellChunkOffset`) and a lookup table (`gChunkToCell`), and writes a `vk::DispatchIndirectCommand` into `gInteractDispatch`. The interact kernel is launched indirectly with one workgroup per output chunk rather than per cell. This prevents load imbalance when some cells contain many particles and others are empty.

- **Chunk-to-cell lookup** - To map a workgroup chunk ID back to its corresponding cell, the preparatory pass fills `gChunkToCell[chunkId] = cellId`. The interaction kernel reads this table directly, eliminating the need for a per-workgroup binary search over the prefix sums.

Increasing the grid resolution beyond the current configuration may require adjusting the prepare_chunks.comp workgroup sizing/limits (currently designed for up to 1024 cells).

### GPU timing instrumentation

- Timestamp queries measure only the interact pass and periodically print a line of the form `[gpu] interact pass: <ms>`.

## Correctness checks

- **Count check**: verifies that the histogram counts sum to the particle count.
- **Scan check**: validates that `gCellOffset` is an exclusive prefix sum of `gCellCount` and checks invariants (non-decreasing offsets and matching totals).
- **Cellcom check**: compares per-cell centre-of-mass and mass against a CPU-computed reference.
- **NaN/Inf check**: every few frames, reads back a small sample of the sorted buffers and asserts that positions and velocities are finite.

## Credits

The base framework was provided as part of the GPU computing practical course template. This implementation builds upon that foundation and incorporates the optimisations described above.
