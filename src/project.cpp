// Author: Etienne Izoard (2356505)
//
#include "project.h"

#include <iostream>
#include <cstdlib>
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1

#include <vulkan/vulkan.hpp>
#include <fstream>
#include <vector>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <cfloat>
#include "initialization.h"
#include "utils.h"
#include "task_common.h"
#include "host_timer.h"
#include "stb_image_write.h"
#include <utility>
#include <algorithm>
#include <cmath>

namespace
{
    inline float clampf(float x, float a, float b) { return std::max(a, std::min(b, x)); }

    // Distance from point p to triangle (a,b,c) in 3D
    float pointTriDist(const glm::vec3 &p, const glm::vec3 &a, const glm::vec3 &b, const glm::vec3 &c)
    {
        // From Real-Time Collision Detection (Christer Ericson)
        glm::vec3 ab = b - a;
        glm::vec3 ac = c - a;
        glm::vec3 ap = p - a;

        float d1 = glm::dot(ab, ap);
        float d2 = glm::dot(ac, ap);
        if (d1 <= 0.f && d2 <= 0.f)
            return glm::length(ap);

        glm::vec3 bp = p - b;
        float d3 = glm::dot(ab, bp);
        float d4 = glm::dot(ac, bp);
        if (d3 >= 0.f && d4 <= d3)
            return glm::length(bp);

        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f)
        {
            float v = d1 / (d1 - d3);
            glm::vec3 proj = a + v * ab;
            return glm::length(p - proj);
        }

        glm::vec3 cp = p - c;
        float d5 = glm::dot(ab, cp);
        float d6 = glm::dot(ac, cp);
        if (d6 >= 0.f && d5 <= d6)
            return glm::length(cp);

        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f)
        {
            float w = d2 / (d2 - d6);
            glm::vec3 proj = a + w * ac;
            return glm::length(p - proj);
        }

        float va = d3 * d6 - d5 * d4;
        if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f)
        {
            float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            glm::vec3 proj = b + w * (c - b);
            return glm::length(p - proj);
        }

        // Inside face region
        glm::vec3 n = glm::cross(ab, ac);
        float dist = std::abs(glm::dot(p - a, glm::normalize(n)));
        return dist;
    }

    // 1D squared distance transform (Felzenszwalb & Huttenlocher)
    void edt1d(const float *f, float *d, int n)
    {
        const float INF = 1e20f;
        std::vector<int> v(n);
        std::vector<float> z(n + 1);
        int k = 0;
        v[0] = 0;
        z[0] = -INF;
        z[1] = INF;

        auto sq = [](float x)
        { return x * x; };

        auto sep = [&](int i, int j)
        {
            // separation position
            return ((f[j] + sq((float)j)) - (f[i] + sq((float)i))) / (2.f * ((float)j - (float)i));
        };

        for (int q = 1; q < n; q++)
        {
            int pq = v[k];
            float s = sep(pq, q);
            while (k >= 0 && s <= z[k])
            {
                k--;
                if (k < 0)
                    break;
                pq = v[k];
                s = sep(pq, q);
            }
            k++;
            v[k] = q;
            z[k] = s;
            z[k + 1] = INF;
        }

        k = 0;
        for (int q = 0; q < n; q++)
        {
            while (z[k + 1] < (float)q)
                k++;
            int i = v[k];
            d[q] = sq((float)q - (float)i) + f[i];
        }
    }

    // Build signed SDF in [0,1]^3 on a res^3 grid. Output is in world units.
    std::vector<float> buildObstacleSdf(const std::vector<std::array<float, 4>> &obstacleSoup, int res)
    {
        const int N = res * res * res;
        const float voxel = 1.0f / float(res);
        const float halfDiag = 0.8660254f * voxel; // sqrt(3)/2 * voxel
        const float INF = 1e20f;

        // Surface mask
        std::vector<uint8_t> surf(N, 0);

        auto idx3 = [&](int x, int y, int z)
        { return x + res * (y + res * z); };

        // Mark surface voxels by triangle rasterization (bbox + center distance)
        const int triCount = int(obstacleSoup.size() / 3);
        for (int t = 0; t < triCount; t++)
        {
            glm::vec3 a(obstacleSoup[3 * t + 0][0], obstacleSoup[3 * t + 0][1], obstacleSoup[3 * t + 0][2]);
            glm::vec3 b(obstacleSoup[3 * t + 1][0], obstacleSoup[3 * t + 1][1], obstacleSoup[3 * t + 1][2]);
            glm::vec3 c(obstacleSoup[3 * t + 2][0], obstacleSoup[3 * t + 2][1], obstacleSoup[3 * t + 2][2]);

            glm::vec3 mn = glm::min(a, glm::min(b, c));
            glm::vec3 mx = glm::max(a, glm::max(b, c));

            int x0 = int(std::floor(clampf(mn.x, 0.f, 1.f) * res));
            int y0 = int(std::floor(clampf(mn.y, 0.f, 1.f) * res));
            int z0 = int(std::floor(clampf(mn.z, 0.f, 1.f) * res));
            int x1 = int(std::floor(clampf(mx.x, 0.f, 1.f) * res));
            int y1 = int(std::floor(clampf(mx.y, 0.f, 1.f) * res));
            int z1 = int(std::floor(clampf(mx.z, 0.f, 1.f) * res));
            x0 = std::max(0, std::min(res - 1, x0));
            x1 = std::max(0, std::min(res - 1, x1));
            y0 = std::max(0, std::min(res - 1, y0));
            y1 = std::max(0, std::min(res - 1, y1));
            z0 = std::max(0, std::min(res - 1, z0));
            z1 = std::max(0, std::min(res - 1, z1));

            for (int z = z0; z <= z1; z++)
                for (int y = y0; y <= y1; y++)
                    for (int x = x0; x <= x1; x++)
                    {
                        glm::vec3 p((x + 0.5f) / res, (y + 0.5f) / res, (z + 0.5f) / res);
                        float d = pointTriDist(p, a, b, c);
                        if (d <= halfDiag * 1.25f)
                        { // slightly generous
                            surf[idx3(x, y, z)] = 1;
                        }
                    }
        }

        // Dilate surface 1 voxel to improve watertightness
        std::vector<uint8_t> surf2 = surf;
        int dx[6] = {1, -1, 0, 0, 0, 0};
        int dy[6] = {0, 0, 1, -1, 0, 0};
        int dz[6] = {0, 0, 0, 0, 1, -1};
        for (int z = 0; z < res; z++)
            for (int y = 0; y < res; y++)
                for (int x = 0; x < res; x++)
                {
                    if (!surf[idx3(x, y, z)])
                        continue;
                    for (int k = 0; k < 6; k++)
                    {
                        int xn = x + dx[k], yn = y + dy[k], zn = z + dz[k];
                        if (xn < 0 || xn >= res || yn < 0 || yn >= res || zn < 0 || zn >= res)
                            continue;
                        surf2[idx3(xn, yn, zn)] = 1;
                    }
                }
        surf.swap(surf2);

        // Flood fill outside (cannot pass through surface voxels)
        std::vector<uint8_t> outside(N, 0);
        std::deque<int> q;
        auto push = [&](int x, int y, int z)
        {
            int id = idx3(x, y, z);
            if (outside[id] || surf[id])
                return;
            outside[id] = 1;
            q.push_back(id);
        };
        // Seed boundary
        for (int x = 0; x < res; x++)
            for (int y = 0; y < res; y++)
            {
                push(x, y, 0);
                push(x, y, res - 1);
            }
        for (int x = 0; x < res; x++)
            for (int z = 0; z < res; z++)
            {
                push(x, 0, z);
                push(x, res - 1, z);
            }
        for (int y = 0; y < res; y++)
            for (int z = 0; z < res; z++)
            {
                push(0, y, z);
                push(res - 1, y, z);
            }
        while (!q.empty())
        {
            int id = q.front();
            q.pop_front();
            int z = id / (res * res);
            int rem = id - z * res * res;
            int y = rem / res;
            int x = rem - y * res;
            for (int k = 0; k < 6; k++)
            {
                int xn = x + dx[k], yn = y + dy[k], zn = z + dz[k];
                if (xn < 0 || xn >= res || yn < 0 || yn >= res || zn < 0 || zn >= res)
                    continue;
                int nid = idx3(xn, yn, zn);
                if (outside[nid] || surf[nid])
                    continue;
                outside[nid] = 1;
                q.push_back(nid);
            }
        }

        // Build initial f arrays for EDT: surface voxels have 0, others INF
        std::vector<float> dist2(N, INF);
        for (int i = 0; i < N; i++)
        {
            if (surf[i])
                dist2[i] = 0.f;
        }

        // EDT along x, y, z
        std::vector<float> tmp(std::max(res, 1), 0.f);
        std::vector<float> out1(N, 0.f);

        // x pass
        for (int z = 0; z < res; z++)
            for (int y = 0; y < res; y++)
            {
                int base = res * (y + res * z);
                for (int x = 0; x < res; x++)
                    tmp[x] = dist2[base + x];
                std::vector<float> dline(res);
                edt1d(tmp.data(), dline.data(), res);
                for (int x = 0; x < res; x++)
                    out1[base + x] = dline[x];
            }
        // y pass
        dist2.assign(N, 0.f);
        for (int z = 0; z < res; z++)
            for (int x = 0; x < res; x++)
            {
                // gather column along y
                for (int y = 0; y < res; y++)
                    tmp[y] = out1[x + res * (y + res * z)];
                std::vector<float> dline(res);
                edt1d(tmp.data(), dline.data(), res);
                for (int y = 0; y < res; y++)
                    dist2[x + res * (y + res * z)] = dline[y];
            }
        // z pass
        out1.assign(N, 0.f);
        for (int y = 0; y < res; y++)
            for (int x = 0; x < res; x++)
            {
                for (int z = 0; z < res; z++)
                    tmp[z] = dist2[x + res * (y + res * z)];
                std::vector<float> dline(res);
                edt1d(tmp.data(), dline.data(), res);
                for (int z = 0; z < res; z++)
                    out1[x + res * (y + res * z)] = dline[z];
            }

        // Convert to signed distances in world units
        std::vector<float> sdf(N);
        for (int z = 0; z < res; z++)
            for (int y = 0; y < res; y++)
                for (int x = 0; x < res; x++)
                {
                    int id = idx3(x, y, z);
                    float d = std::sqrt(std::max(0.f, out1[id])) * voxel;
                    bool isInside = (!outside[id] && !surf[id]);
                    sdf[id] = isInside ? -d : d;
                }
        return sdf;
    }
} // namespace

Project::Project(AppResources &app, Render &render, const uint32_t particleCount,
                 std::string objName) : app(app), render(app, render)
{
    data.NUM_FORCE_LINES = 100;
    data.particleCount = particleCount;

    std::vector<std::array<float, 4>> tSoup, normals, pForce, obstacleSoup;

    make3DTexture();
    makeSampler();
    makeForceLines(pForce, data.NUM_FORCE_LINES);

    auto scene = loadScene(objName);

    tSoup = std::move(scene.renderSoup);
    normals = std::move(scene.renderNormals);
    obstacleSoup = std::move(scene.obstacleSoup);

    data.triangleCount = tSoup.size() / 3;

    Cmn::addStorage(data.bindings, 0);              // gAlive
    Cmn::addStorage(data.bindings, 1);              // gPosLife
    Cmn::addStorage(data.bindings, 2);              // gVelMass
    Cmn::addStorage(data.bindings, 3);              // gTriangleSoup
    Cmn::addCombinedImageSampler(data.bindings, 4); // gForceFieldSampler (3D force-field texture)
    Cmn::addStorage(data.bindings, 5);              // gNormals
    Cmn::addStorage(data.bindings, 6);              // gForceLines
    Cmn::addStorage(data.bindings, 7);              // gSpecies

    // Reserve bindings 8..13 for the neighbour search buffers.  These
    // bindings correspond to gCellCount, gCellOffset, gCellCursor,
    // gSortedPos, gSortedVel and gSortedSpecies.  They must be
    // declared before the descriptor set layout is created so that the
    // associated buffers can be bound later on.
    Cmn::addStorage(data.bindings, 8);  // gCellCount
    Cmn::addStorage(data.bindings, 9);  // gCellOffset
    Cmn::addStorage(data.bindings, 10); // gCellCursor
    Cmn::addStorage(data.bindings, 11); // gSortedPos
    Cmn::addStorage(data.bindings, 12); // gSortedVel
    Cmn::addStorage(data.bindings, 13); // gSortedSpecies

    // Reserve binding 14 for the obstacle signed distance field (SDF) sampler.
    // This is a 3D R32_SFLOAT texture in simulation space [0,1]^3 and is used
    // for collision in shaders/interact.comp.
    Cmn::addCombinedImageSampler(data.bindings, 14);

    // Binding 15: per-cell COM + mass buffer for mutual gravity (computed in cellcom.comp)
    Cmn::addStorage(data.bindings, 15); // gCellComMass

    // Bindings 16..17: scratch buffers for the parallel scan (scan.comp)
    Cmn::addStorage(data.bindings, 16); // gScanBlockSums
    Cmn::addStorage(data.bindings, 17); // gScanBlockOffsets

    // Bindings 18..19: interact work distribution
    // 18: prefix-sum offsets for per-cell output chunks (length numCells+1)
    // 19: indirect dispatch command for interact (vk::DispatchIndirectCommand)
    Cmn::addStorage(data.bindings, 18); // gCellChunkOffset
    Cmn::addStorage(data.bindings, 19); // gInteractDispatch
    Cmn::addStorage(data.bindings, 20); // gChunkToCell

    Cmn::createDescriptorSetLayout(app.device, data.bindings, data.descriptorSetLayout);

    using BFlag = vk::BufferUsageFlagBits;
    auto makeDLocalBuffer = [&](vk::BufferUsageFlags usage, vk::DeviceSize size, std::string name) -> Buffer
    {
        Buffer b;
        createBuffer(app.pDevice, app.device, size, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, name, b.buf,
                     b.mem);
        return b;
    };

    data.gAlive = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                   data.particleCount * 2 * sizeof(uint32_t), "gAlive");
    data.gPosLife = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                     data.particleCount * 2 * sizeof(float) * 4, "gPosLife");
    data.gVelMass = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                     data.particleCount * 2 * sizeof(float) * 4, "gVelMass");
    data.gTriangleSoup = makeDLocalBuffer(BFlag::eTransferDst | BFlag::eStorageBuffer,
                                          tSoup.size() * sizeof(float) * 4, "gTriangleSoup");
    data.gNormals = makeDLocalBuffer(BFlag::eTransferDst | BFlag::eStorageBuffer,
                                     normals.size() * sizeof(float) * 4, "gNormals");
    data.gForceLines = makeDLocalBuffer(BFlag::eTransferDst | BFlag::eStorageBuffer,
                                        pForce.size() * sizeof(float) * 4, "gForceLines");

    // Allocate device-local buffer for particle species IDs. Each particle has one species ID (uint32_t).
    data.gSpecies = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                     data.particleCount * sizeof(uint32_t), "gSpecies");

    // -------------------------------------------------------------------------
    // Neighbour search buffers (bindings 8..13)
    //
    // The compute pipeline implements a small spatial hash grid (see
    // count/scan/reorder/interact shaders). These buffers MUST exist before the
    // descriptor set is updated/bound, otherwise validation errors will report
    // VK_NULL_HANDLE or "descriptor was never updated".
    //
    // IMPORTANT: GRID_DIM must match the value used in the compute shaders
    // (specialisation constant index 2). See ProjectSolution::ProjectSolution.
    const uint32_t numCells = uint32_t(NUM_CELLS);
    const vk::DeviceSize cellBufSize = vk::DeviceSize(numCells * sizeof(uint32_t));

    // Note: gCellCount/gCellOffset include eTransferSrc to allow optional host-side
    // Optional host-side debug validation via staging copies.
    data.gCellCount = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                       cellBufSize, "gCellCount");
    data.gCellOffset = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eStorageBuffer,
                                        cellBufSize, "gCellOffset");
    data.gCellCursor = makeDLocalBuffer(BFlag::eTransferDst | BFlag::eStorageBuffer, cellBufSize, "gCellCursor");

    // Scratch scan buffers (bindings 16..17)
    // scan.comp uses local_size_x = 256 and scans 2*WG elements per workgroup.
    // numBlocks = ceil(numCells / (2*WG)).
    constexpr uint32_t SCAN_WG = 256u;
    const uint32_t numBlocks = (numCells + (2u * SCAN_WG) - 1u) / (2u * SCAN_WG);
    const vk::DeviceSize scanBlockBufSize = vk::DeviceSize(numBlocks * sizeof(uint32_t));
    data.gScanBlockSums = makeDLocalBuffer(BFlag::eStorageBuffer, scanBlockBufSize, "gScanBlockSums");
    data.gScanBlockOffsets = makeDLocalBuffer(BFlag::eStorageBuffer, scanBlockBufSize, "gScanBlockOffsets");

    // Interact work distribution buffers (bindings 18..19)
    // gCellChunkOffset: exclusive prefix sum of per-cell output chunks (ceil(count/OUT_WG))
    const vk::DeviceSize chunkOffsetBufSize = vk::DeviceSize((numCells + 1u) * sizeof(uint32_t));
    data.gCellChunkOffset = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                             chunkOffsetBufSize, "gCellChunkOffset");

    // gInteractDispatch: written by prepare_chunks.comp and consumed by vkCmdDispatchIndirect.
    const vk::DeviceSize dispatchCmdSize = vk::DeviceSize(3u * sizeof(uint32_t));
    data.gInteractDispatch = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer | BFlag::eIndirectBuffer,
                                              dispatchCmdSize, "gInteractDispatch");

    // gChunkToCell: chunkId -> cellId lookup written by prepare_chunks.comp and read by interact.comp.
    // Upper bound for totalChunks is ceil((particleCount + numCells*(OUT_WG-1)) / OUT_WG).
    constexpr uint32_t OUT_WG = 256u;
    const uint32_t maxChunks = (data.particleCount + numCells * (OUT_WG - 1u) + (OUT_WG - 1u)) / OUT_WG;
    const vk::DeviceSize chunkToCellSize = vk::DeviceSize(maxChunks * sizeof(uint32_t));
    data.gChunkToCell = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eTransferDst | BFlag::eStorageBuffer,
                                         chunkToCellSize, "gChunkToCell");

    const vk::DeviceSize sortedPosSize = vk::DeviceSize(data.particleCount) * sizeof(float) * 4; // vec4
    const vk::DeviceSize sortedVelSize = vk::DeviceSize(data.particleCount) * sizeof(float) * 4; // vec4
    const vk::DeviceSize sortedSpeciesSize = vk::DeviceSize(data.particleCount) * sizeof(uint32_t);
    // gSortedPos includes eTransferSrc for optional host-side debug validation.
    data.gSortedPos = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eStorageBuffer, sortedPosSize, "gSortedPos");
    data.gSortedVel = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eStorageBuffer, sortedVelSize, "gSortedVel");
    data.gSortedSpecies = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eStorageBuffer, sortedSpeciesSize, "gSortedSpecies");

    // Per-cell centre of mass (COM) + mass buffer for mutual gravity (binding 15)
    const vk::DeviceSize cellComSize = vk::DeviceSize(numCells) * sizeof(float) * 4; // vec4 per cell
    // gCellComMass includes eTransferSrc for optional host-side debug validation.
    data.gCellComMass = makeDLocalBuffer(BFlag::eTransferSrc | BFlag::eStorageBuffer, cellComSize, "gCellComMass");

    // -------------------------------------------------------------------------
    // Upload static scene/render data (triangle soup, normals, debug force lines)
    //
    // These buffers are device-local, so we must stage the upload. Without this
    // step the scene draw call renders garbage (often black / nothing), while
    // the particles may still appear due to unrelated buffers being written by
    // the compute pipeline.
    fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                data.gTriangleSoup, tSoup);
    fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                data.gNormals, normals);
    fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                data.gForceLines, pForce);

    // Initialise particle buffers + species so that rendering and compute start
    // from deterministic, valid data.
    {
        const uint32_t N = data.particleCount;
        std::vector<uint32_t> alive(N * 2u, 0u);
        std::vector<std::array<float, 4>> posLife(N * 2u);
        std::vector<std::array<float, 4>> velMass(N * 2u);
        std::vector<uint32_t> species(N, 0u);

        for (uint32_t i = 0; i < N; ++i)
        {
            alive[i] = 1u;
            // Spawn within the container volume; avoid exact borders for stability.
            float rx = 0.05f + 0.90f * (float(rand()) / float(RAND_MAX));
            float ry = 0.05f + 0.90f * (float(rand()) / float(RAND_MAX));
            float rz = 0.05f + 0.90f * (float(rand()) / float(RAND_MAX));
            posLife[i] = {rx, ry, rz, 1.0f};
            velMass[i] = {0.0f, 0.0f, 0.0f, 1.0f};
            species[i] = uint32_t(rand() % 4);

            // Mirror into the second half (ping-pong buffers)
            alive[i + N] = alive[i];
            posLife[i + N] = posLife[i];
            velMass[i + N] = velMass[i];
        }

        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                    data.gAlive, alive);
        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                    data.gPosLife, posLife);
        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                    data.gVelMass, velMass);
        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                    data.gSpecies, species);
    }

    // Build + upload obstacle SDF texture (binding 14).
    // The SDF is in simulation space [0,1]^3 and encodes prism + monkey (obstacleSoup).
    {
        std::vector<float> sdf = buildObstacleSdf(obstacleSoup, data.O_RES);
        vk::DeviceSize byteSize = vk::DeviceSize(sizeof(float) * sdf.size());

        vk::Buffer stagingBuf;
        vk::DeviceMemory stagingMem;
        createBuffer(app.pDevice, app.device, byteSize,
                     vk::BufferUsageFlagBits::eTransferSrc,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                     "ObstacleSDFStaging", stagingBuf, stagingMem);

        void *mapped = app.device.mapMemory(stagingMem, 0, byteSize);
        memcpy(mapped, sdf.data(), (size_t)byteSize);
        app.device.unmapMemory(stagingMem);

        vk::ImageCreateInfo imgInfo(vk::ImageCreateFlags{}, vk::ImageType::e3D,
                                    vk::Format::eR32Sfloat,
                                    vk::Extent3D((uint32_t)data.O_RES, (uint32_t)data.O_RES, (uint32_t)data.O_RES),
                                    1, 1,
                                    vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
                                    vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
                                    vk::SharingMode::eExclusive,
                                    0, nullptr,
                                    vk::ImageLayout::eUndefined);

        createImage(app.pDevice, app.device, imgInfo, vk::MemoryPropertyFlagBits::eDeviceLocal,
                    "ObstacleSDFImage", data.obstacleImage, data.obstacleImageMemory);

        vk::ImageViewCreateInfo viewInfo(
            {}, data.obstacleImage, vk::ImageViewType::e3D, vk::Format::eR32Sfloat,
            {{}, {}, {}, {}}, {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});
        data.obstacleView = app.device.createImageView(viewInfo);

        // Clamp sampler to avoid wrapping artefacts at borders.
        vk::PhysicalDeviceProperties properties = app.pDevice.getProperties();
        vk::SamplerCreateInfo samplerInfo(
            vk::SamplerCreateFlags{},
            vk::Filter::eLinear, vk::Filter::eLinear,
            vk::SamplerMipmapMode::eLinear,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerAddressMode::eClampToEdge,
            0.f,
            vk::Bool32(false),
            properties.limits.maxSamplerAnisotropy,
            vk::Bool32(false),
            vk::CompareOp::eAlways, 0.f, 0.f,
            vk::BorderColor::eIntOpaqueBlack,
            vk::Bool32(false));
        data.obstacleSampler = app.device.createSampler(samplerInfo);

        transitionImageLayout(app.device, app.transferCommandPool, app.transferQueue,
                              data.obstacleImage, vk::Format::eR32Sfloat,
                              vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal);
        copyBufferToImage(app.device, app.transferCommandPool, app.transferQueue,
                          stagingBuf, data.obstacleImage,
                          (uint32_t)data.O_RES, (uint32_t)data.O_RES, (uint32_t)data.O_RES);
        transitionImageLayout(app.device, app.computeCommandPool, app.computeQueue,
                              data.obstacleImage, vk::Format::eR32Sfloat,
                              vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal);

        app.device.destroyBuffer(stagingBuf);
        app.device.freeMemory(stagingMem);
    }

    // -------------------------------------------------------------------------

    Cmn::createDescriptorPool(app.device, data.bindings, data.descriptorPool);
    Cmn::allocateDescriptorSet(app.device, data.descriptorSet, data.descriptorPool, data.descriptorSetLayout);

    Cmn::bindBuffers(app.device, data.gAlive.buf, data.descriptorSet, 0);
    Cmn::bindBuffers(app.device, data.gPosLife.buf, data.descriptorSet, 1);
    Cmn::bindBuffers(app.device, data.gVelMass.buf, data.descriptorSet, 2);
    Cmn::bindBuffers(app.device, data.gTriangleSoup.buf, data.descriptorSet, 3);
    Cmn::bindCombinedImageSampler(app.device, data.textureView, data.textureSampler, data.descriptorSet, 4);
    Cmn::bindBuffers(app.device, data.gNormals.buf, data.descriptorSet, 5);
    Cmn::bindBuffers(app.device, data.gForceLines.buf, data.descriptorSet, 6);

    // Bind species buffer (binding 7)
    Cmn::bindBuffers(app.device, data.gSpecies.buf, data.descriptorSet, 7);

    // Bind the neighbour search buffers (bindings 8..13).  These buffers are
    // allocated earlier in the constructor and added to the descriptor set
    // layout via Cmn::addStorage.  They are cleared each frame via
    // vkCmdFillBuffer before counting and reordering.
    Cmn::bindBuffers(app.device, data.gCellCount.buf, data.descriptorSet, 8);
    Cmn::bindBuffers(app.device, data.gCellOffset.buf, data.descriptorSet, 9);
    Cmn::bindBuffers(app.device, data.gCellCursor.buf, data.descriptorSet, 10);
    Cmn::bindBuffers(app.device, data.gSortedPos.buf, data.descriptorSet, 11);
    Cmn::bindBuffers(app.device, data.gSortedVel.buf, data.descriptorSet, 12);
    Cmn::bindBuffers(app.device, data.gSortedSpecies.buf, data.descriptorSet, 13);

    // Binding 15: per-cell COM + mass (xyz = COM, w = mass/count)
    Cmn::bindBuffers(app.device, data.gCellComMass.buf, data.descriptorSet, 15);

    // Bindings 16..17: scratch scan buffers
    Cmn::bindBuffers(app.device, data.gScanBlockSums.buf, data.descriptorSet, 16);
    Cmn::bindBuffers(app.device, data.gScanBlockOffsets.buf, data.descriptorSet, 17);

    // Bindings 18..19: interact work distribution buffers
    Cmn::bindBuffers(app.device, data.gCellChunkOffset.buf, data.descriptorSet, 18);
    Cmn::bindBuffers(app.device, data.gInteractDispatch.buf, data.descriptorSet, 19);
    Cmn::bindBuffers(app.device, data.gChunkToCell.buf, data.descriptorSet, 20);

    // Bind the obstacle SDF sampler (binding 14) used for collision.
    // This is a 3D R32_SFLOAT texture in [0,1]^3 simulation space.
    Cmn::bindCombinedImageSampler(app.device, data.obstacleView, data.obstacleSampler, data.descriptorSet, 14);

    vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eAll, 0, sizeof(ProjectData::PushConstant));

    vk::PipelineLayoutCreateInfo pipInfo(vk::PipelineLayoutCreateFlags(), 1U, &data.descriptorSetLayout, 1U, &pcr);
    data.layout = app.device.createPipelineLayout(pipInfo);

    // Initialise simulation parameters. A small timestep with moderate
    // friction yields stable motion. All weights and forces can be
    // adjusted at runtime via the UI.
    data.push.dT = 0.005f;
    data.push.friction = 0.98f;
    data.push.forceStrength = 0.0f; // default: no noise field
    data.push.gravity = 0.5f;       // gravity strength (used by both gravity modes)
    data.push.cohWeight = 1.0f;     // cohesion weight
    data.push.alignWeight = 3.0f;   // alignment weight
    data.push.sepWeight = 0.025f;   // separation weight
    data.push.boundsMode = 0u;

    // Obstacle collision defaults (SDF)
    data.push.obstaclePadding = 0.002f;    // small positive padding against penetrations
    data.push.obstacleRestitution = 0.25f; // slightly inelastic by default
    data.push.debugSdf = 0u;

    // Gravity mode + tuning (pad0 is reused due to std140 alignment)
    data.push.pad0 = 0u;
    data.push.pad1 = 0u;
    data.push.pad2 = 0u;
    data.push.gravitySoftening = 1e-4f;
    data.push.gravityMaxAccel = 4.0f;
    data.push.gravityCellRadius = 4u;
    data.push.pad3 = 0u;
    this->render.prepare(data);
}

void Project::loop(ProjectSolution &solution)
{
    // Build a small control window to adjust simulation parameters.  This
    // interface allows real-time exploration of the system behaviour.  Each
    // parameter maps directly to a field in the push constant.
    ImGui::Begin("Simulation Controls", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::Text("Particle count: %u", data.particleCount);

    ImGui::Separator();
    ImGui::Text("Time & Damping");
    // Timestep slider: keep within a narrow range for stability
    ImGui::SliderFloat("dt (s)", &data.push.dT, 0.0005f, 0.02f);
    // Friction slider: values near 1 retain velocity; lower values dampen motion faster
    ImGui::SliderFloat("Friction", &data.push.friction, 0.5f, 1.0f);

    ImGui::Separator();
    ImGui::Text("Noise");
    // Noise strength slider: scales the volumetric force field sampled by the compute shader
    ImGui::SliderFloat("Noise Strength", &data.push.forceStrength, 0.0f, 0.2f);

    // Noise mode (reuses push-constant pad1; no layout changes)
    static const char *kNoiseModes[] = {
        "Off",
        "Flow Force",
        "Planar Flow (no Y)",
        "Curl (expensive)",
        "Advect / Streamline",
    };
    int noiseMode = static_cast<int>(data.push.pad1);
    if (ImGui::Combo("Noise Mode", &noiseMode, kNoiseModes, IM_ARRAYSIZE(kNoiseModes)))
    {
        if (noiseMode < 0)
            noiseMode = 0;
        if (noiseMode > 4)
            noiseMode = 4;
        data.push.pad1 = static_cast<uint32_t>(noiseMode);
    }

    // Noise flags (reuses push-constant pad2; no layout changes)
    bool normalizeField = (data.push.pad2 & ProjectData::PushConstant::NOISE_FLAG_NORMALIZE) != 0u;
    bool speciesPhase = (data.push.pad2 & ProjectData::PushConstant::NOISE_FLAG_SPECIESPHASE) != 0u;
    bool noiseFlagsChanged = false;
    noiseFlagsChanged |= ImGui::Checkbox("Normalize field", &normalizeField);
    noiseFlagsChanged |= ImGui::Checkbox("Species phase", &speciesPhase);
    if (noiseFlagsChanged)
    {
        uint32_t flags = 0u;
        if (normalizeField)
            flags |= ProjectData::PushConstant::NOISE_FLAG_NORMALIZE;
        if (speciesPhase)
            flags |= ProjectData::PushConstant::NOISE_FLAG_SPECIESPHASE;
        data.push.pad2 = flags;
    }

    if (data.push.pad1 == 3u)
    {
        ImGui::TextDisabled("Curl is expensive: it adds 6 extra 3D texture samples per particle.");
    }

    ImGui::Separator();
    ImGui::Text("Boids (Flocking)");
    // Cohesion slider: strength of attraction to the centre of same-species neighbours
    ImGui::SliderFloat("Cohesion", &data.push.cohWeight, 0.0f, 5.0f);
    // Alignment slider: strength of matching the average velocity of same-species neighbours
    ImGui::SliderFloat("Alignment", &data.push.alignWeight, 0.0f, 5.0f);
    // Separation: short-range repulsion between all particles.  A drag control
    // provides fine adjustment near zero.
    // Separation weight controls short-range repulsion.  Use a small step
    // to allow fine tuning of values near zero without abrupt jumps.
    ImGui::DragFloat("Separation", &data.push.sepWeight, 0.005f, 0.0f, 2.0f);

    ImGui::Separator();
    ImGui::Text("Gravity");
    // Gravity mode: choose how the Gravity slider is applied.
    // pad0 stores gravityMode (using an existing aligned slot).
    int gMode = static_cast<int>(data.push.pad0);
    if (ImGui::RadioButton("Center Gravity", gMode == 0))
        gMode = 0;
    ImGui::SameLine();
    if (ImGui::RadioButton("Mutual Gravity (Cells)", gMode == 1))
        gMode = 1;
    data.push.pad0 = static_cast<uint32_t>(gMode);

    // Gravity slider: strength used by the selected gravity mode
    ImGui::SliderFloat("Gravity strength", &data.push.gravity, 0.0f, 3.0f);

    // Mutual gravity tuning
    if (gMode == 1)
    {
        ImGui::Separator();
        ImGui::Text("Mutual Gravity Tuning");

        // Cell radius in grid space (controls how many neighbour cells are sampled)
        int cellR = static_cast<int>(data.push.gravityCellRadius);
        if (ImGui::SliderInt("Cell radius", &cellR, 0, 4))
        {
            if (cellR < 0)
                cellR = 0;
            if (cellR > 4)
                cellR = 4;
            data.push.gravityCellRadius = static_cast<uint32_t>(cellR);
        }

        // Softening helps prevent near-singular forces when COMs get very close.
        ImGui::DragFloat("Softening (eps)", &data.push.gravitySoftening, 1e-5f, 1e-6f, 1e-2f, "%.6f");
        // Clamp per-frame acceleration to avoid explosive impulses.
        ImGui::SliderFloat("Max accel", &data.push.gravityMaxAccel, 0.0f, 50.0f);
    }

    ImGui::Separator();
    ImGui::Text("Bounds");
    // Boundary mode selection
    int bMode = static_cast<int>(data.push.boundsMode);
    if (ImGui::RadioButton("Bounce", bMode == 0))
        bMode = 0;
    ImGui::SameLine();
    if (ImGui::RadioButton("Wrap", bMode == 1))
        bMode = 1;
    ImGui::SameLine();
    if (ImGui::RadioButton("Soft", bMode == 2))
        bMode = 2;
    data.push.boundsMode = static_cast<uint32_t>(bMode);

    ImGui::Separator();
    ImGui::Text("Obstacle Collision (SDF)");
    // Obstacle SDF collision controls
    ImGui::SliderFloat("Obstacle padding", &data.push.obstaclePadding, 0.0f, 0.02f);
    ImGui::SliderFloat("Obstacle restitution", &data.push.obstacleRestitution, 0.0f, 1.0f);

    ImGui::End();

    solution.compute();
    render.renderFrame(data);
}

void Project::cleanup()
{
    app.device.destroyImage(data.textureImage);
    app.device.freeMemory(data.textureImageMemory);
    app.device.destroyImageView(data.textureView);
    app.device.destroySampler(data.textureSampler);

    app.device.destroyDescriptorPool(data.descriptorPool);

    app.device.destroyPipelineLayout(data.layout);
    app.device.destroyDescriptorSetLayout(data.descriptorSetLayout);
    data.bindings.clear();

    auto Bclean = [&](Buffer &b)
    {
        app.device.destroyBuffer(b.buf);
        app.device.freeMemory(b.mem);
    };

    Bclean(data.gAlive);
    Bclean(data.gVelMass);
    Bclean(data.gTriangleSoup);
    Bclean(data.gPosLife);
    Bclean(data.gNormals);
    Bclean(data.gForceLines);
    Bclean(data.gSpecies);

    // Destroy spatial hash and sorted buffers
    Bclean(data.gCellCount);
    Bclean(data.gCellOffset);
    Bclean(data.gCellCursor);
    Bclean(data.gScanBlockSums);
    Bclean(data.gScanBlockOffsets);
    Bclean(data.gCellChunkOffset);
    Bclean(data.gInteractDispatch);
    Bclean(data.gChunkToCell);
    Bclean(data.gSortedPos);
    Bclean(data.gSortedVel);
    Bclean(data.gSortedSpecies);
    Bclean(data.gCellComMass);

    // Destroy obstacle SDF texture resources
    if (data.obstacleSampler)
        app.device.destroySampler(data.obstacleSampler);
    if (data.obstacleView)
        app.device.destroyImageView(data.obstacleView);
    if (data.obstacleImage)
        app.device.destroyImage(data.obstacleImage);
    if (data.obstacleImageMemory)
        app.device.freeMemory(data.obstacleImageMemory);

    render.destroy();
}
