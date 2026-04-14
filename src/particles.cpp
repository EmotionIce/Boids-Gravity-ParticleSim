// Author: Etienne Izoard (2356505)
//
#include "project.h"
#include "host_timer.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cassert>
#include <stdexcept>

#ifndef NDEBUG
namespace
{
    // Debug readback helper.
    //
    // We intentionally submit the copy on the *compute queue* and insert a
    // device-side buffer barrier (ALL_COMMANDS -> TRANSFER) before copying.
    // This avoids stale reads that can happen when mixing queues or missing
    // memory dependencies.
    template <typename T>
    void readbackBufferCompute(AppResources &app, const Buffer &src, std::vector<T> &out, size_t srcElementOffset = 0)
    {
        const vk::DeviceSize byteSize = vk::DeviceSize(out.size() * sizeof(T));
        const vk::DeviceSize srcOffsetBytes = vk::DeviceSize(srcElementOffset * sizeof(T));

        vk::Buffer staging;
        vk::DeviceMemory stagingMem;
        createBuffer(app.pDevice, app.device, byteSize,
                     vk::BufferUsageFlagBits::eTransferDst,
                     vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostVisible,
                     "staging", staging, stagingMem);

        vk::CommandBuffer cmd = beginSingleTimeCommands(app.device, app.computeCommandPool);

        // Make prior writes to src visible to the transfer operation.
        vk::BufferMemoryBarrier bbar(
            vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eTransferRead,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            src.buf, 0, VK_WHOLE_SIZE);
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eAllCommands,
            vk::PipelineStageFlagBits::eTransfer,
            vk::DependencyFlags(),
            0, nullptr,
            1, &bbar,
            0, nullptr);

        vk::BufferCopy copyRegion(srcOffsetBytes, 0ULL, byteSize);
        cmd.copyBuffer(src.buf, staging, 1, &copyRegion);

        endSingleTimeCommands(app.device, app.computeQueue, app.computeCommandPool, cmd);

        fillHostBuffer<T>(app.device, stagingMem, out);

        app.device.destroyBuffer(staging);
        app.device.freeMemory(stagingMem);
    }
}
#endif

ProjectSolution::ProjectSolution(AppResources &app, ProjectData &datad, uint32_t workGroupSize_x,
                                 uint32_t triangleCacheSize) : app(app), data(datad), workGroupSize_x(workGroupSize_x), triangleCacheSize(triangleCacheSize)
{
    if (triangleCacheSize % 3 != 0)
        throw std::runtime_error("error: triangleCacheSize must be divisible by 3 or 0");

    // cellcom.comp uses a fixed-size shared scratch array (1024 entries).
    // Keep the specialised local_size_x within that limit.
    if (workGroupSize_x == 0 || workGroupSize_x > 1024u)
        throw std::runtime_error("error: workGroupSize_x must be in [1, 1024]");

    // ########## Setup compute pipelines for spatial hashing and interaction ##########
    // Grid dimension (must match allocation in Project constructor)
    const int numCells = NUM_CELLS;

    // Number of workgroups processing particles in count/reorder passes
    const uint32_t dx = (data.particleCount + workGroupSize_x - 1u) / workGroupSize_x;

    // Resize gCellCursor (binding 10) to serve as reorder scratch (counts+offsets).
    // Layout in bytes: 2 * dx * numCells * uint32.
    // This avoids introducing any new descriptor bindings.
    {
        const vk::DeviceSize scratchBytes = vk::DeviceSize(2ull) * vk::DeviceSize(dx) * vk::DeviceSize(numCells) * sizeof(uint32_t);

        // Replace the original small per-cell cursor buffer with the larger scratch buffer.
        // Safe here because this runs during initialization (no commands in flight).
        if (data.gCellCursor.buf)
        {
            app.device.destroyBuffer(data.gCellCursor.buf);
            app.device.freeMemory(data.gCellCursor.mem);
        }
        createBuffer(app.pDevice, app.device, scratchBytes,
                     vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
                     vk::MemoryPropertyFlagBits::eDeviceLocal,
                     "gReorderScratch",
                     data.gCellCursor.buf, data.gCellCursor.mem);

        // Re-bind descriptor set binding 10 to the new buffer.
        Cmn::bindBuffers(app.device, data.gCellCursor.buf, data.descriptorSet, 10);
    }

    // Destroy any previously existing shader modules and pipelines
    // (in case of multiple instantiations)
    auto destroyIfValid = [&](vk::ShaderModule &m)
    {
        if (m)
            app.device.destroyShaderModule(m);
    };
    auto destroyPipeIfValid = [&](vk::Pipeline &p)
    {
        if (p)
            app.device.destroyPipeline(p);
    };
    destroyIfValid(countShader);
    destroyIfValid(scanShader);
    destroyIfValid(scanBlocksShader);
    destroyIfValid(scanAddShader);
    destroyIfValid(reorderShader);
    destroyIfValid(reorderHistShader);
    destroyIfValid(reorderGroupScanShader);
    destroyIfValid(cellcomShader);
    destroyIfValid(prepareChunksShader);
    destroyIfValid(interactShader);
    destroyIfValid(copyShader);
    destroyPipeIfValid(countPipeline);
    destroyPipeIfValid(scanPipeline);
    destroyPipeIfValid(scanBlocksPipeline);
    destroyPipeIfValid(scanAddPipeline);
    destroyPipeIfValid(reorderPipeline);
    destroyPipeIfValid(reorderHistPipeline);
    destroyPipeIfValid(reorderGroupScanPipeline);
    destroyPipeIfValid(cellcomPipeline);
    destroyPipeIfValid(prepareChunksPipeline);
    destroyPipeIfValid(interactPipeline);
    destroyPipeIfValid(copyPipeline);

    // Compile all compute shaders.  Shaders are located in the build/shaders
    // directory and compiled from the corresponding .comp files by CMake.
    std::string basePath = workingDir + "build/shaders/";
    Cmn::createShader(app.device, countShader, basePath + "count.comp.spv");
    Cmn::createShader(app.device, scanShader, basePath + "scan.comp.spv");
    Cmn::createShader(app.device, scanBlocksShader, basePath + "scan_blocks.comp.spv");
    Cmn::createShader(app.device, scanAddShader, basePath + "scan_add.comp.spv");
    Cmn::createShader(app.device, reorderShader, basePath + "reorder.comp.spv");
    Cmn::createShader(app.device, reorderHistShader, basePath + "reorder_hist.comp.spv");
    Cmn::createShader(app.device, reorderGroupScanShader, basePath + "reorder_groupscan.comp.spv");
    Cmn::createShader(app.device, cellcomShader, basePath + "cellcom.comp.spv");
    Cmn::createShader(app.device, prepareChunksShader, basePath + "prepare_chunks.comp.spv");
    Cmn::createShader(app.device, interactShader, basePath + "interact.comp.spv");
    Cmn::createShader(app.device, copyShader, basePath + "copy.comp.spv");

    // Helper lambda to create a compute pipeline given a shader module and
    // specialisation info.  All pipelines share the same pipeline layout
    // (data.layout) defined in the Project constructor.  The specialisation
    // entries define local_size_x and other constants per shader.
    auto createPipeline = [&](vk::ShaderModule &shader,
                              const std::vector<vk::SpecializationMapEntry> &entries,
                              const std::vector<int> &values,
                              vk::Pipeline &pipeline)
    {
        vk::SpecializationInfo specInfo;
        if (!entries.empty())
        {
            specInfo = vk::SpecializationInfo(
                static_cast<uint32_t>(entries.size()), entries.data(),
                static_cast<uint32_t>(values.size()) * sizeof(int), values.data());
        }
        vk::PipelineShaderStageCreateInfo stage(
            vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eCompute, shader,
            "main", entries.empty() ? nullptr : &specInfo);
        vk::ComputePipelineCreateInfo ci(vk::PipelineCreateFlags(), stage, data.layout);
        pipeline = app.device.createComputePipeline(nullptr, ci, nullptr).value;
    };

    // Count pipeline: spec constants 0=local_size_x, 1=nParticles, 2=gridDim
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)},
            {2U, 2U * sizeof(int), sizeof(int)}};
        std::vector<int> values = {int(workGroupSize_x), int(data.particleCount), GRID_DIM};
        createPipeline(countShader, entries, values, countPipeline);
    }
    // Scan pipeline: spec constant 0=numCells
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)}};
        std::vector<int> values = {numCells};
        createPipeline(scanShader, entries, values, scanPipeline);
    }
    // Scan block-sums pipeline: spec constant 0=numBlocks
    // (numBlocks = ceil(numCells / (2*SCAN_WG))). This shader assumes numBlocks <= 512.
    {
        constexpr int SCAN_WG = 256;
        const int numBlocks = (numCells + (2 * SCAN_WG) - 1) / (2 * SCAN_WG);
        if (numBlocks > 2 * SCAN_WG)
        {
            throw std::runtime_error("scan_blocks.comp supports up to 512 blocks (increase SCAN_WG or add recursion)");
        }
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)}};
        std::vector<int> values = {numBlocks};
        createPipeline(scanBlocksShader, entries, values, scanBlocksPipeline);
    }
    // Scan add pipeline: spec constant 0=numCells
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)}};
        std::vector<int> values = {numCells};
        createPipeline(scanAddShader, entries, values, scanAddPipeline);
    }
    // Reorder pipeline: spec constants 0=local_size_x, 1=nParticles, 2=gridDim, 3=numGroups
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)},
            {2U, 2U * sizeof(int), sizeof(int)},
            {3U, 3U * sizeof(int), sizeof(int)}};
        std::vector<int> values = {int(workGroupSize_x), int(data.particleCount), GRID_DIM, int(dx)};
        createPipeline(reorderShader, entries, values, reorderPipeline);
    }

    // Reorder histogram pre-pass (per-workgroup, per-cell counts)
    // spec constants 0=local_size_x, 1=nParticles, 2=gridDim
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)},
            {2U, 2U * sizeof(int), sizeof(int)}};
        std::vector<int> values = {int(workGroupSize_x), int(data.particleCount), GRID_DIM};
        createPipeline(reorderHistShader, entries, values, reorderHistPipeline);
    }

    // Reorder group-scan pre-pass (per-cell exclusive scan over workgroups)
    // spec constants 0=local_size_x, 1=numGroups, 2=numCells
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)},
            {2U, 2U * sizeof(int), sizeof(int)}};
        std::vector<int> values = {256, int(dx), numCells};
        createPipeline(reorderGroupScanShader, entries, values, reorderGroupScanPipeline);
    }
    // Cell COM pipeline: spec constants 0=local_size_x, 1=numCells, 2=gridDim
    // Runs once per cell and outputs gCellComMass (binding 15).
    // IMPORTANT: cellcom.comp performs a tree reduction that assumes a power-of-two
    // workgroup size. The framework default workGroupSize_x is 192, so we pin this
    // stage to 256 to keep the reduction correct while leaving the other kernels
    // configurable.
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)},
            {2U, 2U * sizeof(int), sizeof(int)}};
        std::vector<int> values = {256, numCells, GRID_DIM};
        createPipeline(cellcomShader, entries, values, cellcomPipeline);
    }

    // Prepare-chunks pipeline: build gCellChunkOffset + gInteractDispatch for indirect interact dispatch.
    // spec constants: 0=local_size_x (power-of-two <= 1024), 1=numCells
    {
        if (numCells > 1024)
        {
            throw std::runtime_error("prepare_chunks.comp supports up to 1024 cells (adjust implementation if needed)");
        }
        int prepWg = (numCells > 512) ? 1024 : 512; // power-of-two >= numCells
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)}};
        std::vector<int> values = {prepWg, int(numCells)};
        createPipeline(prepareChunksShader, entries, values, prepareChunksPipeline);
    }

    // IMPORTANT: interact.comp tiles neighbour positions (and species IDs) into shared memory.
    // Velocities are fetched from global memory only when needed.
    // Using a conservative 256-thread workgroup size.
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)},
            {2U, 2U * sizeof(int), sizeof(int)}};
        std::vector<int> values = {256, int(data.particleCount), GRID_DIM};
        createPipeline(interactShader, entries, values, interactPipeline);
    }
    // Copy pipeline: spec constants 0=local_size_x, 1=nParticles
    {
        std::vector<vk::SpecializationMapEntry> entries = {
            {0U, 0U, sizeof(int)},
            {1U, sizeof(int), sizeof(int)}};
        std::vector<int> values = {int(workGroupSize_x), int(data.particleCount)};
        createPipeline(copyShader, entries, values, copyPipeline);
    }

    // Allocate a command buffer to record the compute passes
    vk::CommandBufferAllocateInfo allocInfo(
        app.computeCommandPool, vk::CommandBufferLevel::ePrimary, 1U);
    cb = app.device.allocateCommandBuffers(allocInfo)[0];
    setObjectName(app.device, cb, "particleComputeCommandBuffer");
}

void ProjectSolution::compute()
{
    // Compute the number of workgroups for particle-sized dispatches.
    uint32_t dx = (data.particleCount + workGroupSize_x - 1) / workGroupSize_x;

#ifndef NDEBUG
    // NOTE: interact.comp updates gSorted* in-place. The cellcom debug check compares
    // gCellComMass against a CPU reference computed from gSortedPos; therefore, that
    // check must read back gSortedPos BEFORE interact.comp runs.
    static bool didScanCheck = false;
    static bool didCountSumCheck = false;
    static bool didCellComCheck = false;
    const bool splitForCellComCheck = !didCellComCheck;

    // Snapshot readback captured in the SAME submission (no cross-submit visibility pitfalls).
    // We only need this once for the scan + cellcom validation run. interact.comp updates gSorted*
    // in-place, so we capture right after reorder/cellcom and before interact runs.
    struct StagingBuf
    {
        vk::Buffer buf{};
        vk::DeviceMemory mem{};
        vk::DeviceSize size{};
    };

    auto createStaging = [&](vk::DeviceSize bytes, const char *name) -> StagingBuf
    {
        StagingBuf s;
        s.size = bytes;
        createBuffer(app.pDevice, app.device, bytes,
                     vk::BufferUsageFlagBits::eTransferDst,
                     vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostVisible,
                     name, s.buf, s.mem);
        return s;
    };

    auto destroyStaging = [&](StagingBuf &s)
    {
        if (s.buf != vk::Buffer())
            app.device.destroyBuffer(s.buf);
        if (s.mem != vk::DeviceMemory())
            app.device.freeMemory(s.mem);
        s.buf = vk::Buffer();
        s.mem = vk::DeviceMemory();
        s.size = 0;
    };

    const bool wantSnapshot = splitForCellComCheck;
    StagingBuf stCounts{}, stOffsets{}, stSortedPos{}, stCellComMass{};
    std::vector<uint32_t> rbCounts;
    std::vector<uint32_t> rbOffsets;
    std::vector<std::array<float, 4>> rbSortedPos;
    std::vector<std::array<float, 4>> rbCellComMass;

    if (wantSnapshot)
    {
        rbCounts.resize(NUM_CELLS, 0u);
        rbOffsets.resize(NUM_CELLS, 0u);
        rbSortedPos.resize(data.particleCount);
        rbCellComMass.resize(NUM_CELLS);

        stCounts = createStaging(vk::DeviceSize(NUM_CELLS) * sizeof(uint32_t), "staging_counts");
        stOffsets = createStaging(vk::DeviceSize(NUM_CELLS) * sizeof(uint32_t), "staging_offsets");
        stSortedPos = createStaging(vk::DeviceSize(data.particleCount) * sizeof(std::array<float, 4>), "staging_sortedpos");
        stCellComMass = createStaging(vk::DeviceSize(NUM_CELLS) * sizeof(std::array<float, 4>), "staging_cellcommass");
    }
#else
    const bool splitForCellComCheck = false;
#endif

    // Record a sequence of compute passes implementing neighbour search + interaction.
    // GPU timestamps are used to measure the interact pass time (printed every ~120 frames).
    vk::CommandBufferBeginInfo beginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
    cb.begin(beginInfo);

    // Bind the descriptor set once for all compute passes.  All pipelines
    // share the same layout and descriptor set.
    cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute, data.layout, 0U, 1U, &data.descriptorSet, 0U, nullptr);

    // Helper to insert buffer-specific pipeline barriers.
    auto bufferBarrier = [&](vk::PipelineStageFlags srcStage, vk::PipelineStageFlags dstStage,
                             vk::Buffer buf, vk::AccessFlags srcAccess, vk::AccessFlags dstAccess)
    {
        vk::BufferMemoryBarrier b(srcAccess, dstAccess,
                                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                  buf, 0, VK_WHOLE_SIZE);
        cb.pipelineBarrier(srcStage, dstStage, vk::DependencyFlags(),
                           0, nullptr, 1, &b, 0, nullptr);
    };

    auto bufferBarriers = [&](vk::PipelineStageFlags srcStage, vk::PipelineStageFlags dstStage,
                              std::initializer_list<vk::BufferMemoryBarrier> bars)
    {
        cb.pipelineBarrier(srcStage, dstStage, vk::DependencyFlags(),
                           0, nullptr,
                           static_cast<uint32_t>(bars.size()), bars.begin(),
                           0, nullptr);
    };

    // ------------------------------------------------------------------
    // 1. Clear per-cell counts. The count buffer must be zeroed before
    // counting. The reorder scratch buffer (binding 10) is fully overwritten
    // by the reorder pre-passes, so it does not need to be cleared explicitly.
    // gCellOffset will be overwritten by the scan pass and therefore does not need a clear.
    const uint32_t numCells = uint32_t(NUM_CELLS);
    vk::DeviceSize cellBufSize = static_cast<vk::DeviceSize>(numCells * sizeof(uint32_t));
    cb.fillBuffer(data.gCellCount.buf, 0, cellBufSize, 0u);

    // Ensure the zeroing writes are visible to subsequent compute passes.
    bufferBarrier(vk::PipelineStageFlagBits::eTransfer,
                  vk::PipelineStageFlagBits::eComputeShader,
                  data.gCellCount.buf,
                  vk::AccessFlagBits::eTransferWrite,
                  vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);

    // Push constants will be updated for each dispatch.  We use the same
    // values for all passes.  These values are read by the shaders to
    // compute dt-correct friction, force scaling, attraction and
    // boundary handling.
    // Helper lambda to push the current simulation parameters into the
    // pipeline.  We use stageFlags = eAll because the push constant
    // range in the pipeline layout was defined for all stages.  Using
    // only eCompute would violate the Vulkan specification when the
    // layout's range includes additional stages (e.g. vertex/fragment).
    auto pushConstants = [&]()
    {
        cb.pushConstants(data.layout, vk::ShaderStageFlagBits::eAll,
                         0, sizeof(ProjectData::PushConstant), &data.push);
    };

    // 2. Count pass: compute gCellCount by hashing particle positions into
    // cells.  Each invocation increments the count of the cell that a
    // particle belongs to.  After this pass, gCellCount holds the
    // number of particles per cell.
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, countPipeline);
    pushConstants();
    cb.dispatch(dx, 1, 1);

    // Barrier: gCellCount written by count.comp must be visible to scan.comp.
    bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                  vk::PipelineStageFlagBits::eComputeShader,
                  data.gCellCount.buf,
                  vk::AccessFlagBits::eShaderWrite,
                  vk::AccessFlagBits::eShaderRead);

    // 3. Scan pass (parallel): compute exclusive prefix sum over gCellCount into
    // gCellOffset using shared-memory Blelloch scan.
    //
    // Phase A (scan.comp): per-workgroup scan over 2*SCAN_WG cells, writing
    //   - partial gCellOffset (exclusive within each block)
    //   - per-block sums to gScanBlockSums
    //
    // Phase B (scan_blocks.comp): scan the per-block sums into gScanBlockOffsets
    // (single workgroup; expects numBlocks <= 512).
    //
    // Phase C (scan_add.comp): add gScanBlockOffsets[block] to each element offset.
    constexpr uint32_t SCAN_WG = 256u;
    const uint32_t elemsPerBlock = 2u * SCAN_WG;
    const uint32_t numBlocks = (numCells + elemsPerBlock - 1u) / elemsPerBlock;

    cb.bindPipeline(vk::PipelineBindPoint::eCompute, scanPipeline);
    pushConstants();
    cb.dispatch(numBlocks, 1, 1);

    // Barrier: scan.comp writes gCellOffset and gScanBlockSums.
    bufferBarriers(vk::PipelineStageFlagBits::eComputeShader,
                   vk::PipelineStageFlagBits::eComputeShader,
                   {
                       vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                               vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                               data.gCellOffset.buf, 0, VK_WHOLE_SIZE),
                       vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                               vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                               data.gScanBlockSums.buf, 0, VK_WHOLE_SIZE),
                   });

    if (numBlocks > 1u)
    {
        // Phase B: scan block sums.
        cb.bindPipeline(vk::PipelineBindPoint::eCompute, scanBlocksPipeline);
        pushConstants();
        cb.dispatch(1, 1, 1);

        // Barrier: scan_blocks.comp writes gScanBlockOffsets.
        bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                      vk::PipelineStageFlagBits::eComputeShader,
                      data.gScanBlockOffsets.buf,
                      vk::AccessFlagBits::eShaderWrite,
                      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);

        // Phase C: add scanned block offsets to each element.
        cb.bindPipeline(vk::PipelineBindPoint::eCompute, scanAddPipeline);
        pushConstants();
        cb.dispatch(numBlocks, 1, 1);

        // Barrier: scan_add.comp completes gCellOffset.
        bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                      vk::PipelineStageFlagBits::eComputeShader,
                      data.gCellOffset.buf,
                      vk::AccessFlagBits::eShaderWrite,
                      vk::AccessFlagBits::eShaderRead);
    }
    else
    {
        // Single-block case: gCellOffset is already complete.
        bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                      vk::PipelineStageFlagBits::eComputeShader,
                      data.gCellOffset.buf,
                      vk::AccessFlagBits::eShaderWrite,
                      vk::AccessFlagBits::eShaderRead);
    }

    // 4. Reorder pre-pass A: per-workgroup, per-cell counts (no global atomics).
    // Writes groupCounts into the scratch buffer (binding 10).
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, reorderHistPipeline);
    pushConstants();
    cb.dispatch(dx, 1, 1);

    // Barrier: reorder_hist.comp writes scratch counts.
    bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                  vk::PipelineStageFlagBits::eComputeShader,
                  data.gCellCursor.buf,
                  vk::AccessFlagBits::eShaderWrite,
                  vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);

    // 5. Reorder pre-pass B: per-cell exclusive scan over workgroups.
    // Produces groupOffsets in the second half of the scratch buffer.
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, reorderGroupScanPipeline);
    pushConstants();
    cb.dispatch(numCells, 1, 1);

    // Barrier: reorder_groupscan.comp writes scratch offsets.
    bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                  vk::PipelineStageFlagBits::eComputeShader,
                  data.gCellCursor.buf,
                  vk::AccessFlagBits::eShaderWrite,
                  vk::AccessFlagBits::eShaderRead);

    // 6. Reorder pass: locally sort each workgroup's particles by cell id and
    // scatter using: gCellOffset[cell] + groupOffset[group,cell] + localOffset.
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, reorderPipeline);
    pushConstants();
    cb.dispatch(dx, 1, 1);

    // Barrier: reorder.comp writes gSorted* buffers, which are read by cellcom.comp/interact.comp.
    bufferBarriers(vk::PipelineStageFlagBits::eComputeShader,
                   vk::PipelineStageFlagBits::eComputeShader,
                   {
                       vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                               vk::AccessFlagBits::eShaderRead,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                               data.gSortedPos.buf, 0, VK_WHOLE_SIZE),
                       vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                               vk::AccessFlagBits::eShaderRead,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                               data.gSortedVel.buf, 0, VK_WHOLE_SIZE),
                       vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                               vk::AccessFlagBits::eShaderRead,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                               data.gSortedSpecies.buf, 0, VK_WHOLE_SIZE),
                   });

    // 7. Cell COM pass: parallel reduction per cell to compute centre-of-mass (COM).
    // One workgroup computes one cell (see shaders/cellcom.comp).
    // This produces gCellComMass which is later read by interact.comp when gravityMode = 1.
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, cellcomPipeline);
    pushConstants();
    cb.dispatch(numCells, 1, 1);

    // Barrier: cellcom.comp writes gCellComMass which is read by interact.comp (gravity mode).
    bufferBarrier(vk::PipelineStageFlagBits::eComputeShader,
                  vk::PipelineStageFlagBits::eComputeShader,
                  data.gCellComMass.buf,
                  vk::AccessFlagBits::eShaderWrite,
                  vk::AccessFlagBits::eShaderRead);

#ifndef NDEBUG
    if (wantSnapshot)
    {
        // Make compute accesses visible to transfer reads, then copy into host-visible staging buffers.
        std::array<vk::BufferMemoryBarrier, 4> bars = {
            vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead,
                                    vk::AccessFlagBits::eTransferRead,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    data.gCellCount.buf, 0, VK_WHOLE_SIZE),
            vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead,
                                    vk::AccessFlagBits::eTransferRead,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    data.gCellOffset.buf, 0, VK_WHOLE_SIZE),
            vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead,
                                    vk::AccessFlagBits::eTransferRead,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    data.gSortedPos.buf, 0, VK_WHOLE_SIZE),
            vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead,
                                    vk::AccessFlagBits::eTransferRead,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    data.gCellComMass.buf, 0, VK_WHOLE_SIZE),
        };

        cb.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                           vk::PipelineStageFlagBits::eTransfer,
                           vk::DependencyFlags(),
                           0, nullptr,
                           uint32_t(bars.size()), bars.data(),
                           0, nullptr);

        vk::BufferCopy c0(0ULL, 0ULL, stCounts.size);
        vk::BufferCopy c1(0ULL, 0ULL, stOffsets.size);
        vk::BufferCopy c2(0ULL, 0ULL, stSortedPos.size);
        vk::BufferCopy c3(0ULL, 0ULL, stCellComMass.size);

        cb.copyBuffer(data.gCellCount.buf, stCounts.buf, 1, &c0);
        cb.copyBuffer(data.gCellOffset.buf, stOffsets.buf, 1, &c1);
        cb.copyBuffer(data.gSortedPos.buf, stSortedPos.buf, 1, &c2);
        cb.copyBuffer(data.gCellComMass.buf, stCellComMass.buf, 1, &c3);
    }
#endif

    // Record the tail passes (prepare chunks -> interact -> copy) as a callable block. In debug builds, we may
    // split the frame into two submissions for a one-time cellcom validation.
    auto recordInteractAndCopy = [&]()
    {
        // 8. Prepare indirect work distribution: build per-cell chunk offsets and
        // an indirect dispatch command (x = totalChunks).
        cb.bindPipeline(vk::PipelineBindPoint::eCompute, prepareChunksPipeline);
        cb.dispatch(1, 1, 1);

        // Make the prepared buffers visible:
        // - gCellChunkOffset is read by interact.comp (compute shader read)
        // - gInteractDispatch is read by vkCmdDispatchIndirect (drawIndirect stage)
        bufferBarriers(vk::PipelineStageFlagBits::eComputeShader,
                       vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eDrawIndirect,
                       {
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gCellChunkOffset.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gChunkToCell.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eIndirectCommandRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gInteractDispatch.buf, 0, VK_WHOLE_SIZE),
                       });

        // 9. Interaction pass: iterate over neighbouring cells and update
        // particle velocities and positions using neighbour interactions,
        // force field, attraction, swirl, friction and boundary handling.
        cb.bindPipeline(vk::PipelineBindPoint::eCompute, interactPipeline);
        pushConstants();

        // GPU timing (timestamp queries): measure *only* the interact pass.
        // Query pool has 2 slots (0=start, 1=end) created in initialization.cpp.
        cb.resetQueryPool(app.queryPool, 0, 2);
        cb.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, app.queryPool, 0);

        // Indirect dispatch: one workgroup per non-empty output chunk.
        cb.dispatchIndirect(data.gInteractDispatch.buf, 0);

        cb.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, app.queryPool, 1);
        // Barrier: interact.comp updates gSorted* which are read by copy.comp.
        bufferBarriers(vk::PipelineStageFlagBits::eComputeShader,
                       vk::PipelineStageFlagBits::eComputeShader,
                       {
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gSortedPos.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gSortedVel.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gSortedSpecies.buf, 0, VK_WHOLE_SIZE),
                       });

        // 10. Copy pass: copy sorted state back into the unsorted buffers
        // (gPosLife, gVelMass, gSpecies) and mark all particles alive.
        cb.bindPipeline(vk::PipelineBindPoint::eCompute, copyPipeline);
        pushConstants();
        cb.dispatch(dx, 1, 1);

        // Final barrier: copy.comp writes the unsorted particle buffers used by the rest of the frame.
        bufferBarriers(vk::PipelineStageFlagBits::eComputeShader,
                       vk::PipelineStageFlagBits::eComputeShader,
                       {
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gPosLife.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gVelMass.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gSpecies.buf, 0, VK_WHOLE_SIZE),
                           vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                                   vk::AccessFlagBits::eShaderRead,
                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   data.gAlive.buf, 0, VK_WHOLE_SIZE),
                       });
    };

    if (!splitForCellComCheck)
    {
        recordInteractAndCopy();
    }
    cb.end();

    // Submit the command buffer to the compute queue and wait for it to
    // finish.  A fence is used so that the CPU does not return until
    // the GPU has completed the work.  The elapsed time is recorded in
    // mstime.
    HostTimer timer;
    auto submitAndWait = [&](vk::CommandBuffer &cmd)
    {
        vk::SubmitInfo submitInfo(0, nullptr, nullptr, 1, &cmd);
        vk::Fence fence = app.device.createFence(vk::FenceCreateInfo());
        app.computeQueue.submit({submitInfo}, fence);

        // Wait for the compute work to finish. Capture the return value to
        // avoid a [[nodiscard]] compiler warning. The result should normally
        // be vk::Result::eSuccess.
        vk::Result waitRes = app.device.waitForFences({fence}, true, uint64_t(-1));
        (void)waitRes;
        app.device.destroyFence(fence);
    };

    submitAndWait(cb);

    // Read back GPU timestamp queries for the interact pass (if it was recorded in this submission).
    // In the one-time debug split submission, interact runs in the *second* submission below.
    auto readInteractGpuMs = [&]() -> float
    {
        std::array<uint64_t, 2> ts{0ull, 0ull};
        vk::Result qr = app.device.getQueryPoolResults(
            app.queryPool,
            0, 2,
            sizeof(ts), ts.data(),
            sizeof(uint64_t),
            vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
        (void)qr;

        // Convert ticks to milliseconds.
        const float periodNs = app.pDevice.getProperties().limits.timestampPeriod;
        const uint64_t dt = (ts[1] > ts[0]) ? (ts[1] - ts[0]) : 0ull;
        return float(double(dt) * double(periodNs) * 1e-6);
    };

    auto maybeReportInteractGpuTime = [&]()
    {
    // When splitForCellComCheck is true, interact is not in the first submission.
#ifndef NDEBUG
        if (splitForCellComCheck)
            return;
#endif
        insideTime = readInteractGpuMs();
        static uint32_t frameNo = 0u;
        frameNo++;
        if ((frameNo % 120u) == 0u)
        {
            std::cerr << "[gpu] interact pass: " << insideTime << " ms" << std::endl;
        }
    };

    maybeReportInteractGpuTime();

#ifndef NDEBUG
    // One-time validation using the consistent pre-interact snapshot.
    if (wantSnapshot)
    {
        fillHostBuffer<uint32_t>(app.device, stCounts.mem, rbCounts);
        fillHostBuffer<uint32_t>(app.device, stOffsets.mem, rbOffsets);
        fillHostBuffer<std::array<float, 4>>(app.device, stSortedPos.mem, rbSortedPos);
        fillHostBuffer<std::array<float, 4>>(app.device, stCellComMass.mem, rbCellComMass);

        // Count validation: histogram must account for every particle.
        // (All particles are marked alive in copy.comp, so aliveCount == particleCount here.)
        if (!didCountSumCheck)
        {
            uint64_t total = 0ull;
            for (uint32_t i = 0u; i < uint32_t(NUM_CELLS); ++i)
            {
                total += uint64_t(rbCounts[i]);
            }
            if (total != uint64_t(data.particleCount))
            {
                std::cerr << "[count check] sum(gCellCount)=" << total
                          << " but particleCount=" << uint64_t(data.particleCount) << std::endl;
            }
            else
            {
                std::cerr << "[count check] ok (sum=" << total << ")" << std::endl;
            }
            didCountSumCheck = true;
        }

        // Scan validation.
        {
            // Required invariants:
            //  1) gCellOffset must be non-decreasing (exclusive scan).
            //  2) gCellOffset[last] + gCellCount[last] must equal particleCount.
            //
            // Stronger check (also enforced here): offset[i] == sum_{j<i} count[j].
            uint32_t sum = 0u;
            bool ok = true;

            // Exact exclusive scan property.
            for (uint32_t i = 0u; i < uint32_t(NUM_CELLS); ++i)
            {
                if (rbOffsets[i] != sum)
                {
                    ok = false;
                    std::cerr << "[scan check] mismatch at cell " << i
                              << ": got " << rbOffsets[i] << ", expected " << sum << std::endl;
                    break;
                }
                sum += rbCounts[i];
            }

            // Non-decreasing offsets.
            if (ok)
            {
                for (uint32_t i = 0u; i + 1u < uint32_t(NUM_CELLS); ++i)
                {
                    if (rbOffsets[i] > rbOffsets[i + 1u])
                    {
                        ok = false;
                        std::cerr << "[scan check] offsets not non-decreasing at cell " << i
                                  << ": " << rbOffsets[i] << " > " << rbOffsets[i + 1u] << std::endl;
                        break;
                    }
                }
            }

            // Total should match particleCount.
            if (sum != data.particleCount)
            {
                std::cerr << "[scan check] sum(gCellCount) = " << sum
                          << " but particleCount = " << data.particleCount << std::endl;
                ok = false;
            }

            // Last offset + last count should equal total.
            if (uint32_t(NUM_CELLS) > 0u)
            {
                const uint32_t last = uint32_t(NUM_CELLS) - 1u;
                const uint32_t end = rbOffsets[last] + rbCounts[last];
                if (end != data.particleCount)
                {
                    std::cerr << "[scan check] lastOffset+lastCount = " << end
                              << " but particleCount = " << data.particleCount << std::endl;
                    ok = false;
                }
            }

            assert(ok && "Scan validation failed (gCellOffset/gCellCount)");

            if (ok)
            {
                std::cerr << "[scan check] ok (numCells=" << uint32_t(NUM_CELLS) << ")" << std::endl;
            }
            didScanCheck = true;
        }

        // Cell COM/mass validation (small FP tolerance).
        {
            const float massTol = 0.25f;
            const float comTol = 1e-3f;
            bool ok = true;

            for (uint32_t cid = 0u; cid < uint32_t(NUM_CELLS); ++cid)
            {
                const uint32_t start = rbOffsets[cid];
                const uint32_t cnt = rbCounts[cid];

                double sx = 0.0, sy = 0.0, sz = 0.0;
                for (uint32_t i = 0u; i < cnt; ++i)
                {
                    const auto &p = rbSortedPos[start + i];
                    sx += double(p[0]);
                    sy += double(p[1]);
                    sz += double(p[2]);
                }

                float refW = float(cnt);
                float refX = (cnt > 0u) ? float(sx / double(cnt)) : 0.0f;
                float refY = (cnt > 0u) ? float(sy / double(cnt)) : 0.0f;
                float refZ = (cnt > 0u) ? float(sz / double(cnt)) : 0.0f;

                const auto &gpu = rbCellComMass[cid];
                float dw = std::abs(gpu[3] - refW);
                float dx = std::abs(gpu[0] - refX);
                float dy = std::abs(gpu[1] - refY);
                float dz = std::abs(gpu[2] - refZ);

                if (dw > massTol || dx > comTol || dy > comTol || dz > comTol)
                {
                    ok = false;
                    std::cerr << "[cellcom check] mismatch at cell " << cid
                              << ": GPU(com=" << gpu[0] << "," << gpu[1] << "," << gpu[2]
                              << "; m=" << gpu[3] << ")"
                              << " vs CPU(com=" << refX << "," << refY << "," << refZ
                              << "; m=" << refW << ")"
                              << " (|dcom|=" << dx << "," << dy << "," << dz
                              << "; dm=" << dw << ")" << std::endl;
                    break;
                }
            }
            if (ok)
            {
                std::cerr << "[cellcom check] ok (numCells=" << uint32_t(NUM_CELLS) << ")" << std::endl;
            }
            didCellComCheck = true;
        }

        destroyStaging(stCounts);
        destroyStaging(stOffsets);
        destroyStaging(stSortedPos);
        destroyStaging(stCellComMass);
    }

    // If this was the first debug validation run, interact+copy were not recorded
    // in the first submission. Record and submit them now so the simulation step
    // completes normally.
    if (splitForCellComCheck)
    {
        cb.begin(beginInfo);
        cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute, data.layout, 0U, 1U, &data.descriptorSet, 0U, nullptr);

        recordInteractAndCopy();

        cb.end();
        submitAndWait(cb);

        // In the debug split path, interact+copy run in this second submission.
        insideTime = readInteractGpuMs();
        std::cerr << "[gpu] interact pass: " << insideTime << " ms" << std::endl;
    }

#ifndef NDEBUG
    // Debug-only NaN/Inf check after interact: sample a small slice of sorted buffers.
    // This is intentionally not every frame to keep readback overhead manageable.
    static uint32_t nanCheckFrame = 0u;
    nanCheckFrame++;
    if ((nanCheckFrame % 120u) == 0u)
    {
        const size_t sampleN = std::min<size_t>(data.particleCount, 512u);
        std::vector<std::array<float, 4>> sPos(sampleN);
        std::vector<std::array<float, 4>> sVel(sampleN);

        readbackBufferCompute(app, data.gSortedPos, sPos, 0);
        readbackBufferCompute(app, data.gSortedVel, sVel, 0);

        for (size_t i = 0; i < sampleN; ++i)
        {
            for (int c = 0; c < 3; ++c)
            {
                if (!std::isfinite(sPos[i][c]) || !std::isfinite(sVel[i][c]))
                {
                    std::cerr << "[nan check] non-finite at i=" << i
                              << " pos=(" << sPos[i][0] << "," << sPos[i][1] << "," << sPos[i][2] << ")"
                              << " vel=(" << sVel[i][0] << "," << sVel[i][1] << "," << sVel[i][2] << ")" << std::endl;
                    assert(false && "NaN/Inf detected after interact pass");
                }
            }
        }
    }
#endif

#endif
    mstime = timer.elapsed() * 1000;
}

std::vector<float> ProjectSolution::result() const
{
    // std::cout<<w<<", "<<h<<std::endl;
    std::vector<float> resultPitched(1, 0.f);
    return resultPitched;
}

void ProjectSolution::cleanup()
{
    // Destroy all compute pipelines created for the neighbour search and
    // interaction system.  These were instantiated in the constructor
    // and must be released here.  Note: Vulkan allows destroying
    // pipelines and shader modules in any order as long as they are no
    // longer in use.
    app.device.destroyPipeline(countPipeline);
    app.device.destroyPipeline(scanPipeline);
    app.device.destroyPipeline(scanBlocksPipeline);
    app.device.destroyPipeline(scanAddPipeline);
    app.device.destroyPipeline(reorderPipeline);
    app.device.destroyPipeline(reorderHistPipeline);
    app.device.destroyPipeline(reorderGroupScanPipeline);
    app.device.destroyPipeline(cellcomPipeline);
    app.device.destroyPipeline(prepareChunksPipeline);
    app.device.destroyPipeline(interactPipeline);
    app.device.destroyPipeline(copyPipeline);

    // Destroy the shader modules associated with the above pipelines.
    app.device.destroyShaderModule(countShader);
    app.device.destroyShaderModule(scanShader);
    app.device.destroyShaderModule(scanBlocksShader);
    app.device.destroyShaderModule(scanAddShader);
    app.device.destroyShaderModule(reorderShader);
    app.device.destroyShaderModule(reorderHistShader);
    app.device.destroyShaderModule(reorderGroupScanShader);
    app.device.destroyShaderModule(cellcomShader);
    app.device.destroyShaderModule(prepareChunksShader);
    app.device.destroyShaderModule(interactShader);
    app.device.destroyShaderModule(copyShader);

    // Free the command buffer used for compute dispatches.
    app.device.freeCommandBuffers(app.computeCommandPool, 1U, &cb);
}
