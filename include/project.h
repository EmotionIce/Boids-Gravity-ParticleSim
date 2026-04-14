// Author: Etienne Izoard (2356505)
//
#pragma once

#include <iostream>
#include <cstdlib>
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>

#include "tiny_obj_loader.h"
#include <vulkan/vulkan.hpp>
#include <fstream>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <cfloat>
#include "initialization.h"
#include "utils.h"
#include "task_common.h"
#include "render.h"
#include "helper.h"

// Compile-time grid resolution used by spatial hashing passes.
// Must match the value specialised into compute shaders and the allocations in project.cpp.
inline constexpr int GRID_DIM = 8;
inline constexpr int NUM_CELLS = GRID_DIM * GRID_DIM * GRID_DIM;

struct ProjectData
{
    // Push constant shared between render and compute stages.
    //
    // Besides the MVP matrix (used by rendering) and camera position, this struct
    // carries the simulation parameters used by the compute shaders.
    //
    //  - dT: timestep in seconds.
    //  - friction: velocity retention per second (shader applies pow(friction, dT)).
    //  - forceStrength: scales the sampled 3D force-field noise.
    //  - gravity: strength used by the selected gravity mode (centre pull or mutual cell gravity).
    //  - cohWeight/alignWeight/sepWeight: Boids weights (see shaders/interact.comp).
    //  - boundsMode: boundary behaviour for the unit cube [0,1]^3:
    //        0 = Bounce: clamp position to [0,1] and reflect the corresponding velocity component
    //        1 = Wrap:   toroidal volume; wrap position into [0,1) without changing velocity
    //        2 = Soft:   clamp position to [0,1] and damp the corresponding velocity component (no reflection)
    //
    // Obstacle collision (SDF) is handled separately in interact.comp and happens before boundsMode.
    // pad0 is used as gravityMode (0 = centre pull, 1 = mutual cell gravity).
    struct PushConstant
    {
        // Model-view-projection matrix and origin of the camera. The MVP matrix
        // is used by the rendering shaders; `pos` is used by rendering only; the compute shaders do not read it.
        // The push constant is extended with numerous simulation parameters.
        // To satisfy the Vulkan std140 layout rules, the total size must be a multiple of 16 bytes.
        glm::mat4 mvp;
        glm::vec4 pos;
        float dT;                  // time step in seconds
        float friction;            // per-second velocity retention (0..1)
        float forceStrength;       // scaling factor for volumetric noise field
        float gravity;             // global attraction towards the centre
        float cohWeight;           // weight of cohesion (same-species attraction)
        float alignWeight;         // weight of alignment (match neighbour velocity)
        float sepWeight;           // weight of separation (repulsion at short range)
        uint32_t boundsMode;       // boundary behaviour:
                                   // 0 = bounce: clamp to [0,1] and reflect the corresponding velocity component
                                   // 1 = wrap:   toroidal volume, wrap position into [0,1) without changing velocity
                                   // 2 = soft:   clamp to [0,1] and damp the corresponding velocity component (no reflection)
        float obstaclePadding;     // obstacle SDF padding (world units)
        float obstacleRestitution; // restitution coefficient [0..1]
        uint32_t debugSdf;         // 1 = colour particles by SDF
        uint32_t pad0;             // gravityMode: 0 = centre pull, 1 = mutual (cell-based) gravity (reuses grid)
        // Noise settings (stored in the remaining padded fields for std140 alignment):
        //  pad1 = noiseMode (uint)
        //    0 = Off
        //    1 = Flow Force (raw field force):        vel += field * strength * dt
        //    2 = Planar Flow Force (no vertical):     same as Flow Force but field.y = 0
        //    3 = Curl Noise (texture curl, expensive):treat field as vector potential A and use curl(A)
        //    4 = Advect / Streamline:                 steer vel toward normalize(field) * targetSpeed
        //  pad2 = noiseFlags (uint bitmask)
        //    bit 0: Normalize field direction before use
        //    bit 1: Species phase (rotate noise direction per species around Y)
        uint32_t pad1;
        uint32_t pad2;

        // Helper bit definitions for noiseFlags (pad2). These are optional conveniences for host code.
        static constexpr uint32_t NOISE_FLAG_NORMALIZE = 1u << 0;
        static constexpr uint32_t NOISE_FLAG_SPECIESPHASE = 1u << 1;

        // Gravity stability/tuning (used primarily by mutual gravity mode).
        // Softening is applied as r2 + eps inside the inverse-distance computation.
        float gravitySoftening;     // epsilon for softening (typ. 1e-6 .. 1e-2)
        float gravityMaxAccel;      // clamp acceleration magnitude per frame
        uint32_t gravityCellRadius; // neighbour cell radius in mutual mode (0..4 is sensible)
        uint32_t pad3;              // padding (unused)
    };

    PushConstant push;
    uint32_t particleCount;
    uint32_t triangleCount;
    vk::Sampler textureSampler;
    vk::Image textureImage;
    vk::ImageView textureView;
    vk::DeviceMemory textureImageMemory;

    // Obstacle signed distance field (SDF) texture (R32_SFLOAT, 3D).
    // This is sampled in shaders/interact.comp for collision against scene geometry.
    vk::Sampler obstacleSampler;
    vk::Image obstacleImage;
    vk::ImageView obstacleView;
    vk::DeviceMemory obstacleImageMemory;
    const int O_RES = 128;

    const int V_RESx = 128;
    const int V_RESy = 128;
    const int V_RESz = 128;

    Buffer gAlive, gPosLife, gVelMass, gTriangleSoup, gNormals, gForceLines, gSpecies;
    Buffer gCellCount;
    Buffer gCellOffset;
    Buffer gCellCursor;
    // Scratch buffers for the parallel scan over gCellCount -> gCellOffset.
    // These are only used by scan.comp / scan_blocks.comp / scan_add.comp.
    Buffer gScanBlockSums;
    Buffer gScanBlockOffsets;
    // Work distribution for interact: prefix sum of per-cell output chunks.
    Buffer gCellChunkOffset; // length NUM_CELLS+1
    // Indirect dispatch command for interact (vk::DispatchIndirectCommand: x,y,z).
    Buffer gInteractDispatch;
    // Lookup table: chunkId -> cellId (length >= totalChunks).
    Buffer gChunkToCell;
    Buffer gSortedPos;
    Buffer gSortedVel;
    Buffer gSortedSpecies;
    Buffer gCellComMass; // per-cell centre of mass + mass (xyz = COM, w = mass/count)

    uint32_t NUM_FORCE_LINES;
    // Descriptor & Pipeline Layout
    std::vector<vk::DescriptorSetLayoutBinding> bindings;
    vk::DescriptorSetLayout descriptorSetLayout;

    vk::PipelineLayout layout;

    // Descriptor Pool
    vk::DescriptorPool descriptorPool;

    // Per-dispatch data
    vk::DescriptorSet descriptorSet;
};

class ProjectSolution
{
public:
    ProjectSolution(AppResources &app, ProjectData &datad, uint32_t workGroupSize_x, uint32_t triangleCacheSize);

    void cleanup();

    void compute();
    std::vector<float> result() const;

    float mstime, insideTime;

private:
    void make3DTexture();
    void makeSampler();
    void initParticles();

    AppResources &app;
    ProjectData &data;
    uint32_t workGroupSize_x;
    uint32_t triangleCacheSize;
    // Shader modules for the various compute stages.  The integration stage
    // combines neighbour interactions and basic motion, while the count,
    // scan, reorder and copy stages implement the spatial hash and
    // sorting pipeline.
    vk::ShaderModule countShader;
    vk::ShaderModule scanShader;
    vk::ShaderModule scanBlocksShader;
    vk::ShaderModule scanAddShader;
    vk::ShaderModule reorderShader;
    vk::ShaderModule reorderHistShader;
    vk::ShaderModule reorderGroupScanShader;
    vk::ShaderModule cellcomShader;
    vk::ShaderModule prepareChunksShader;
    vk::ShaderModule interactShader;
    vk::ShaderModule copyShader;

    // Compute pipelines for the above stages
    vk::Pipeline countPipeline;
    vk::Pipeline scanPipeline;
    vk::Pipeline scanBlocksPipeline;
    vk::Pipeline scanAddPipeline;
    vk::Pipeline reorderPipeline;
    vk::Pipeline reorderHistPipeline;
    vk::Pipeline reorderGroupScanPipeline;
    vk::Pipeline cellcomPipeline;
    vk::Pipeline prepareChunksPipeline;
    vk::Pipeline interactPipeline;
    vk::Pipeline copyPipeline;

    // Command buffer used to record the compute passes each frame
    vk::CommandBuffer cb;
};

class ProjectRender
{
public:
    AppResources &app;
    Render &render;

    vk::Pipeline opaquePipeline;
    vk::Pipeline transparentPipeline;
    vk::Pipeline linesPipeline;

    bool renderForceLines = false;
    bool fPress = false;

    ProjectRender(AppResources &app, Render &render) : app(app), render(render) {
                                                       };

    void createPipeline(vk::Pipeline &pipeline, ProjectData &data, const std::string &vertex,
                        const std::string &fragment,
                        vk::PrimitiveTopology primitiveType, vk::PolygonMode polygonMode,
                        vk::PipelineColorBlendAttachmentState blendState, vk::CullModeFlagBits cullMode,
                        unsigned int subpass, bool depthWrite)
    {
        vk::ShaderModule vertexM, fragmentM;
        // Read in SPIR-V code of shaders
        Cmn::createShader(app.device, vertexM, vertex);
        Cmn::createShader(app.device, fragmentM, fragment);

        // Put shader stage creation info in to array
        // Graphics Pipeline creation info requires array of shader stage creates
        vk::PipelineShaderStageCreateInfo shaderStageCI[] = {
            {{}, vk::ShaderStageFlagBits::eVertex, vertexM, "main", nullptr},
            {{}, vk::ShaderStageFlagBits::eFragment, fragmentM, "main", nullptr},
        };

        // Vertex input
        vk::PipelineVertexInputStateCreateInfo vertexInputSCI = {
            {},
            0,       // Vertex binding description  count
            nullptr, // List of Vertex Binding Descriptions (data spacing/stride information)
            0,       // Vertex attribute description count
            nullptr  // List of Vertex Attribute Descriptions (data format and where to bind to/from)
        };
        // Input assembly
        vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI = {
            {},
            primitiveType, // Primitive type to assemble vertices as
            false          // Allow overriding of "strip" topology to start new primitives
        };
        // Viewport & Scissor
        vk::Viewport viewport = {
            0.f,                       // x start coordinate
            (float)app.extent.height,  // y start coordinate
            (float)app.extent.width,   // Width of viewport
            -(float)app.extent.height, // Height of viewport
            0.f,                       // Min framebuffer depth,
            1.f                        // Max framebuffer depth
        };
        vk::Rect2D scissor = {
            {0, 0},    // Offset to use region from
            app.extent // Extent to describe region to use, starting at offset
        };
        vk::PipelineViewportStateCreateInfo viewportSCI = {
            {},
            1,         // Viewport count
            &viewport, // Viewport used
            1,         // Scissor count
            &scissor   // Scissor used
        };
        // Rasterizer
        vk::PipelineRasterizationStateCreateInfo rasterizationSCI = {
            {},
            false, // Change if fragments beyond near/far planes are clipped (default) or clamped to plane
            false,
            // Whether to discard data and skip rasterizer. Never creates fragments, only suitable for pipeline without framebuffer output
            polygonMode,                      // How to handle filling points between vertices
            cullMode,                         // Which face of a tri to cull
            vk::FrontFace::eCounterClockwise, // Winding to determine which side is front
            false,                            // Whether to add depth bias to fragments (good for stopping "shadow acne" in shadow mapping)
            0.f,
            0.f,
            0.f,
            1.f // How thick lines should be when drawn
        };
        vk::PipelineMultisampleStateCreateInfo multisampleSCI = {
            {},
            vk::SampleCountFlagBits::e1, // Number of samples to use per fragment
            false,                       // Enable multisample shading or not
            0.f,
            nullptr,
            false,
            false};
        // Depth stencil creation
        vk::PipelineDepthStencilStateCreateInfo depthStencilSCI = {
            {}, true, depthWrite, vk::CompareOp::eLess, false, false, {}, {}, 0.f, 0.f};
        // -- BLENDING --
        // Blending decides how to blend a new colour being written to a fragment, with the old value
        // Blend Attachment State (how blending is handled)
        vk::PipelineColorBlendAttachmentState colorBlendAttachmentState = blendState;
        // Colours to apply blending to
        colorBlendAttachmentState.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
        vk::PipelineColorBlendStateCreateInfo colorBlendSCI = {
            {},
            false, // logicOpEnable - Alternative to calculations is to use logical operations
            {},
            1,
            &colorBlendAttachmentState, // pAttachments
            {}};
        // Graphics Pipeline Creation
        vk::GraphicsPipelineCreateInfo cI = {
            {},
            2,                 // Number of shader stages
            &shaderStageCI[0], // List of shader stages
            &vertexInputSCI,   // All the fixed function pipeline states
            &inputAssemblySCI,
            nullptr,
            &viewportSCI,
            &rasterizationSCI,
            &multisampleSCI,
            &depthStencilSCI,
            &colorBlendSCI,
            nullptr,
            data.layout,       // Pipeline Layout pipeline should use
            render.renderPass, // Render pass description the pipeline is compatible with
            subpass,           // Subpass of render pass to use with pipeline
            // Pipeline Derivatives : Can create multiple pipelines that derive from one another for optimisation
            {}, // basePipelineHandle - Existing pipeline to derive from...
            0   // basePipelineIndex - or index of pipeline being created to derive from (in case creating multiple at once)
        };

        // Create Graphics Pipeline
        auto pipelines = app.device.createGraphicsPipelines(VK_NULL_HANDLE, {cI});
        if (pipelines.result != vk::Result::eSuccess)
            throw std::runtime_error("Pipeline creation failed");
        pipeline = pipelines.value[0];

        // Destroy Shader Modules, no longer needed after Pipeline created
        app.device.destroyShaderModule(vertexM);
        app.device.destroyShaderModule(fragmentM);
    }

    void prepare(ProjectData &data)
    {
        {
            // Opaque
            vk::PipelineColorBlendAttachmentState blendState = {false};

            createPipeline(opaquePipeline, data, workingDir + "build/shaders/soup.vert.spv",
                           workingDir + "build/shaders/phong.frag.spv", vk::PrimitiveTopology::eTriangleList,
                           vk::PolygonMode::eFill, blendState, vk::CullModeFlagBits::eBack, 0, true);
        }
        {
            // Transparent
            vk::PipelineColorBlendAttachmentState blendState = {
                true, vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
                vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd};

            createPipeline(transparentPipeline, data, workingDir + "build/shaders/particle.vert.spv",
                           workingDir + "build/shaders/white.frag.spv", vk::PrimitiveTopology::ePointList,
                           vk::PolygonMode::eFill, blendState, vk::CullModeFlagBits::eNone, 1, false);
        }
        {
            // Lines
            vk::PipelineColorBlendAttachmentState blendState = {
                true, vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
                vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd};

            createPipeline(linesPipeline, data, workingDir + "build/shaders/lines.vert.spv",
                           workingDir + "build/shaders/white.frag.spv", vk::PrimitiveTopology::eTriangleList,
                           vk::PolygonMode::eLine,
                           blendState, vk::CullModeFlagBits::eNone, 1, false);
        }
    }

    void destroy()
    {
        app.device.destroyPipeline(opaquePipeline);
        app.device.destroyPipeline(transparentPipeline);
        app.device.destroyPipeline(linesPipeline);
    }

    void renderFrame(ProjectData &data)
    {
        if (glfwGetKey(app.window, GLFW_KEY_F) == GLFW_PRESS)
        {
            if (!fPress)
            {
                renderForceLines = !renderForceLines;
                fPress = true;
            }
        }
        else if (fPress)
            fPress = false;

        ImGui::Render();

        render.renderFrame(
            [&](vk::CommandBuffer &cb)
            {
                cb.bindPipeline(vk::PipelineBindPoint::eGraphics, opaquePipeline);
                ProjectData::PushConstant pC = {
                    render.camera.viewProjectionMatrix(), glm::vec4(render.camera.position, 0.f)};
                cb.pushConstants(data.layout, vk::ShaderStageFlagBits::eAll, 0, sizeof(pC), &pC);
                cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, data.layout, 0, 1, &data.descriptorSet, 0,
                                      nullptr);
                cb.draw(3 * data.triangleCount, 1, 0, 0);
            },
            [&](vk::CommandBuffer &cb)
            {
                {
                    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, transparentPipeline);
                    ProjectData::PushConstant pC = {
                        render.camera.viewProjectionMatrix(), glm::vec4(render.camera.position, 0.f)};
                    cb.pushConstants(data.layout, vk::ShaderStageFlagBits::eAll, 0, sizeof(pC), &pC);
                    cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, data.layout, 0, 1, &data.descriptorSet, 0,
                                          nullptr);
                    cb.draw(data.particleCount, 1, 0, 0);
                }
                if (renderForceLines)
                {
                    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, linesPipeline);
                    ProjectData::PushConstant pC = {
                        render.camera.viewProjectionMatrix(), glm::vec4(render.camera.position, 0.f)};
                    cb.pushConstants(data.layout, vk::ShaderStageFlagBits::eAll, 0, sizeof(pC), &pC);
                    cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, data.layout, 0, 1, &data.descriptorSet, 0,
                                          nullptr);
                    cb.draw(3 * 10 * 10 * 10, 1, 0, 0);
                }
            });
    }
};

class Project
{
    AppResources &app;
    ProjectRender render;

public:
    ProjectData data;

    Project(AppResources &app, Render &render, uint32_t particleCount = 20,
            std::string objName = workingDir + "Assets/cubeJump.obj");

    void loop(ProjectSolution &solution);

    void cleanup();

private:
    /*  1- read, modify and setup the data for the texture as an std::vector<float>
        2- fill a staging buffer with data in 1
        3- Create an Image, allocate its memory and bind them
        4- Change the format of the image so that we can copy the data to it (eTransferDstOptimal)
        5- copy data from 2 to 3 with new format of 4
        6- Change the format again to make it accessible to the shader (eShaderReadOnlyOptimal)
        7- Destroy the staging buffer and free its memory
        ===================================================
        members modified:
        vk::Image textureImage
        vk::DeviceMemory textureImageMemory
    */
    void make3DTexture()
    {
        Buffer staging;

        {
            //  SCOPE : Read and Fill a vector
            FILE *fin = fopen((workingDir + "Assets/helix_float.raw").c_str(), "rb");
            if (!fin)
            {
                std::cout << "Unable to open volumetric data file." << std::endl;
                return;
            }

            // pVolume holds the data for the texture
            size_t tex_size = data.V_RESx * data.V_RESy * data.V_RESz;
            std::vector<std::array<float, 4>> pVolume(tex_size);
            // Flip the y and z axis of the volume and adjust the forces a little
            unsigned int i = 0;
            for (unsigned int z = 0; z < data.V_RESz; z++)
            {
                for (unsigned int y = 0; y < data.V_RESy; y++)
                {
                    for (unsigned int x = 0; x < data.V_RESx; x++)
                    {
                        std::array<float, 4> pForce;
                        fread(&pForce, sizeof(float), 3, fin);
                        pForce[2] *= 2.f;
                        float scale = (1.f - (float)z / (float)data.V_RESz) * 1.f;
                        pForce[0] *= scale;
                        pForce[1] *= scale;
                        pForce[2] *= scale * (1.f - exp(-(float)z / (float)data.V_RESz * 5.f));
                        pForce[3] = 0.f;

                        // std::swap(pForce[1], pForce[2]);
                        //  2 -> 0,
                        // pForce={ pForce[2], pForce[0], pForce[1], 0.f};

                        pVolume[data.V_RESx * data.V_RESz * z + data.V_RESy * y + x] = pForce;
                    }
                }
            }
            fclose(fin);
            createBuffer(app.pDevice, app.device, tex_size * sizeof(std::array<float, 4>),
                         vk::BufferUsageFlagBits::eTransferSrc,
                         vk::MemoryPropertyFlagBits::eHostCoherent | vk::MemoryPropertyFlagBits::eHostVisible,
                         "staging_tex", staging.buf, staging.mem);

            fillDeviceBuffer(app.device, staging.mem, pVolume);
        }

        auto makeImage = [&](vk::Image &image, vk::ImageView &imageView, vk::DeviceMemory &img_mem)
        {
            vk::ImageCreateInfo imgInfo(vk::ImageCreateFlags{}, vk::ImageType::e3D,          // VkImageCreateFlags, VkImageType
                                        vk::Format::eR32G32B32A32Sfloat,                     // VkImageFormat
                                        vk::Extent3D(data.V_RESx, data.V_RESy, data.V_RESz), // w,h,depth
                                        1, 1,                                                // mipLevels, arrayLayers,
                                        vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
                                        // VkSampleCountFlagBits, VkImageTiling
                                        vk::ImageUsageFlagBits::eSampled | // VkImageUsageFlags
                                            vk::ImageUsageFlagBits::eTransferDst,
                                        vk::SharingMode::eExclusive, // VkSharingMode
                                        0, nullptr,                  // queueFamilyIndexCount, *pQueueFamilyIndices
                                        vk::ImageLayout::eUndefined  // VkImageLayout
            );

            vk::MemoryRequirements img_mem_req;
            if (app.device.createImage(&imgInfo, nullptr, &image) != vk::Result::eSuccess)
            {
                throw std::runtime_error("failed to create image!");
            }

            app.device.getImageMemoryRequirements(image, &img_mem_req);
            vk::MemoryAllocateInfo allocInfo(img_mem_req.size,
                                             findMemoryType(img_mem_req.memoryTypeBits,
                                                            vk::MemoryPropertyFlagBits::eDeviceLocal, app.pDevice));

            img_mem = app.device.allocateMemory(allocInfo, nullptr);

            app.device.bindImageMemory(image, img_mem, 0);

            vk::ImageViewCreateInfo viewInfo(
                {}, image, vk::ImageViewType::e3D, vk::Format::eR32G32B32A32Sfloat,
                {{}, {}, {}, {}}, {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});

            imageView = app.device.createImageView(viewInfo);
        };

        makeImage(data.textureImage, data.textureView, data.textureImageMemory);
        setObjectName(app.device, data.textureImage, "3DTexImage");
        setObjectName(app.device, data.textureView, "3DTexView");
        setObjectName(app.device, data.textureImageMemory, "3DTexImageMemory");

        transitionImageLayout(
            app.device, app.transferCommandPool, app.transferQueue,
            data.textureImage, vk::Format::eR32G32B32A32Sfloat, vk::ImageLayout::eUndefined,
            vk::ImageLayout::eTransferDstOptimal);
        copyBufferToImage(app.device, app.transferCommandPool, app.transferQueue, staging.buf, data.textureImage,
                          data.V_RESx, data.V_RESy, data.V_RESz);
        transitionImageLayout(
            app.device, app.computeCommandPool, app.computeQueue,
            data.textureImage, vk::Format::eR32G32B32A32Sfloat, vk::ImageLayout::eTransferDstOptimal,
            vk::ImageLayout::eShaderReadOnlyOptimal);

        app.device.destroyBuffer(staging.buf);
        app.device.freeMemory(staging.mem);
    }

    void makeForceLines(std::vector<std::array<float, 4>> &pForce, uint32_t NUM_FORCE_LINES = 50)
    {
        // scatter force field sampling points
        pForce.resize(NUM_FORCE_LINES * 2);
        for (int i = 0; i < NUM_FORCE_LINES; i++)
        {
            pForce[2 * i] = {
                float(rand()) / float(RAND_MAX),
                float(rand()) / float(RAND_MAX),
                float(rand()) / float(RAND_MAX),
                0.0f};

            pForce[2 * i + 1] = pForce[2 * i];
            pForce[2 * i + 1][3] = 1.f;
        }
    }

    void makeSampler()
    {
        vk::PhysicalDeviceProperties properties = app.pDevice.getProperties();
        vk::SamplerCreateInfo samplerInfo(
            vk::SamplerCreateFlags{},
            vk::Filter::eLinear, vk::Filter::eLinear,
            vk::SamplerMipmapMode::eLinear,
            vk::SamplerAddressMode::eRepeat,
            vk::SamplerAddressMode::eRepeat,
            vk::SamplerAddressMode::eRepeat,
            0.f,
            vk::Bool32(false),
            properties.limits.maxSamplerAnisotropy,
            vk::Bool32(false),
            vk::CompareOp::eAlways, 0.f, 0.f,
            vk::BorderColor::eIntOpaqueBlack,
            vk::Bool32(false));
        data.textureSampler = app.device.createSampler(samplerInfo);
        setObjectName(app.device, data.textureSampler, "3DTexSampler");
    }

    /*
        Three buffers filled:
        gVelMass
        gPosLife
        gAlive
    */
    void initParticles()
    {
        // fill the array with some values
        std::vector<std::array<float, 4>> pPosLife, pVelMass;
        pPosLife.resize(2 * data.particleCount);
        pVelMass.resize(2 * data.particleCount);

        for (unsigned int i = 0; i < data.particleCount; i++)
        {
            // Place particles randomly within the central region of the unit cube
            pPosLife[i][0] = (float(rand()) / float(RAND_MAX) * 0.5f + 0.25f);
            pPosLife[i][1] = (float(rand()) / float(RAND_MAX) * 0.5f + 0.25f);
            pPosLife[i][2] = (float(rand()) / float(RAND_MAX) * 0.5f + 0.25f);
            // Set the initial lifetime to a fixed value (arbitrary large)
            pPosLife[i][3] = 10.0f;

            // Assign a small random velocity in the range [-0.5, 0.5] in each dimension
            auto randUnit = [&]()
            {
                return float(rand()) / float(RAND_MAX) * 2.0f - 1.0f;
            };
            pVelMass[i][0] = randUnit() * 0.2f;
            pVelMass[i][1] = randUnit() * 0.2f;
            pVelMass[i][2] = randUnit() * 0.2f;
            // Set a constant mass for all particles
            pVelMass[i][3] = 1.0f;
        }
        std::vector<uint32_t> pAlive(data.particleCount, 1); // init with 1
        pAlive.resize(2 * data.particleCount, 0);            // fill rest with 0

        // Fill the second half of the position and velocity arrays with zeros for now
        for (unsigned int i = data.particleCount; i < 2 * data.particleCount; ++i)
        {
            pPosLife[i] = {0.f, 0.f, 0.f, 0.f};
            pVelMass[i] = {0.f, 0.f, 0.f, 1.f};
        }

        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue, data.gVelMass,
                                    pVelMass);
        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue, data.gPosLife,
                                    pPosLife);
        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue, data.gAlive,
                                    pAlive);

        // Initialize species IDs for each particle. We use four species (0-3), assigned randomly.
        std::vector<uint32_t> species(data.particleCount);
        for (unsigned int i = 0; i < data.particleCount; ++i)
        {
            species[i] = uint32_t(rand()) % 4;
        }
        fillDeviceWithStagingBuffer(app.pDevice, app.device, app.transferCommandPool, app.transferQueue,
                                    data.gSpecies, species);
    }

    struct SceneLoadResult
    {
        std::vector<std::array<float, 4>> renderSoup;
        std::vector<std::array<float, 4>> renderNormals;
        std::vector<std::array<float, 4>> obstacleSoup;
        glm::vec3 containerMin{0.f, 0.f, 0.f};
        glm::vec3 containerMax{1.f, 1.f, 1.f};
    };

    // Load an OBJ scene. We keep the full triangle soup for rendering, but build an "obstacleSoup"
    // for collisions that excludes the container cube (walls). The container cube is detected via
    // connected components (DSU) on the "cubeNormal.001" shape, and its AABB defines the simulation
    // transform into [0,1]^3.
    SceneLoadResult loadScene(const std::string &dataFile)
    {
        SceneLoadResult out;

        tinyobj::ObjReaderConfig reader_config;
        reader_config.mtl_search_path = "";
        tinyobj::ObjReader reader;

        if (!reader.ParseFromFile(dataFile, reader_config))
        {
            if (!reader.Error().empty())
            {
                throw std::runtime_error("TinyObjReader: " + reader.Error());
            }
            throw std::runtime_error("TinyObjReader: failed to parse OBJ");
        }
        if (!reader.Warning().empty())
        {
            std::cout << "TinyObjReader warning: " << reader.Warning() << std::endl;
        }

        auto &attrib = reader.GetAttrib();
        auto &shapes = reader.GetShapes();

        // --- DSU helpers ---
        struct DSU
        {
            std::vector<int> p, r;
            DSU(int n) : p(n), r(n, 0)
            {
                for (int i = 0; i < n; i++)
                    p[i] = i;
            }
            int find(int a)
            {
                while (p[a] != a)
                {
                    p[a] = p[p[a]];
                    a = p[a];
                }
                return a;
            }
            void uni(int a, int b)
            {
                a = find(a);
                b = find(b);
                if (a == b)
                    return;
                if (r[a] < r[b])
                    std::swap(a, b);
                p[b] = a;
                if (r[a] == r[b])
                    r[a]++;
            }
        };

        // We first gather triangles per shape, and compute connected components for cubeNormal.001.
        const int vcount = int(attrib.vertices.size() / 3);
        DSU dsu(vcount);

        // Map: root -> bbox
        struct BBox
        {
            glm::vec3 mn{FLT_MAX}, mx{-FLT_MAX};
        };
        auto expandBBox = [&](BBox &b, const glm::vec3 &p)
        {
            b.mn = glm::min(b.mn, p);
            b.mx = glm::max(b.mx, p);
        };

        // Identify indices used by cubeNormal.001 and union face vertices.
        for (const auto &sh : shapes)
        {
            if (sh.name.find("cubeNormal") == std::string::npos)
                continue;

            size_t index_offset = 0;
            for (size_t f = 0; f < sh.mesh.num_face_vertices.size(); f++)
            {
                size_t fv = size_t(sh.mesh.num_face_vertices[f]);
                if (fv < 3)
                {
                    index_offset += fv;
                    continue;
                }

                // Union all vertices of the face.
                int v0 = sh.mesh.indices[index_offset + 0].vertex_index;
                for (size_t k = 1; k < fv; k++)
                {
                    int vk = sh.mesh.indices[index_offset + k].vertex_index;
                    if (v0 >= 0 && vk >= 0)
                        dsu.uni(v0, vk);
                }
                index_offset += fv;
            }
        }

        // Compute bbox per DSU root (only for vertices referenced by cubeNormal.001).
        std::unordered_map<int, BBox> compBBox;
        std::unordered_set<int> cubeVerts;
        for (const auto &sh : shapes)
        {
            if (sh.name.find("cubeNormal") == std::string::npos)
                continue;
            for (const auto &idx : sh.mesh.indices)
            {
                if (idx.vertex_index < 0)
                    continue;
                cubeVerts.insert(idx.vertex_index);
            }
        }
        for (int vi : cubeVerts)
        {
            int root = dsu.find(vi);
            glm::vec3 p(attrib.vertices[3 * size_t(vi) + 0], attrib.vertices[3 * size_t(vi) + 1], attrib.vertices[3 * size_t(vi) + 2]);
            expandBBox(compBBox[root], p);
        }

        // Choose container component as the one with largest diagonal length.
        int containerRoot = -1;
        float bestDiag = -1.f;
        for (auto &kv : compBBox)
        {
            glm::vec3 ext = kv.second.mx - kv.second.mn;
            float diag = glm::length(ext);
            if (diag > bestDiag)
            {
                bestDiag = diag;
                containerRoot = kv.first;
            }
        }
        if (containerRoot == -1)
        {
            // Fallback: compute bbox over all vertices
            glm::vec3 mn(FLT_MAX), mx(-FLT_MAX);
            for (size_t i = 0; i + 2 < attrib.vertices.size(); i += 3)
            {
                glm::vec3 p(attrib.vertices[i + 0], attrib.vertices[i + 1], attrib.vertices[i + 2]);
                mn = glm::min(mn, p);
                mx = glm::max(mx, p);
            }
            out.containerMin = mn;
            out.containerMax = mx;
        }
        else
        {
            out.containerMin = compBBox[containerRoot].mn;
            out.containerMax = compBBox[containerRoot].mx;
        }

        glm::vec3 cExt = out.containerMax - out.containerMin;
        cExt = glm::max(cExt, glm::vec3(1e-6f));

        auto toSim = [&](const glm::vec3 &p)
        {
            return (p - out.containerMin) / cExt;
        };

        auto addTri = [&](std::vector<std::array<float, 4>> &soup, std::vector<std::array<float, 4>> *norms,
                          const glm::vec3 &a, const glm::vec3 &b, const glm::vec3 &c,
                          const glm::vec3 &na, const glm::vec3 &nb, const glm::vec3 &nc)
        {
            soup.push_back({a.x, a.y, a.z, 0.f});
            soup.push_back({b.x, b.y, b.z, 0.f});
            soup.push_back({c.x, c.y, c.z, 0.f});
            if (norms)
            {
                norms->push_back({na.x, na.y, na.z, 0.f});
                norms->push_back({nb.x, nb.y, nb.z, 0.f});
                norms->push_back({nc.x, nc.y, nc.z, 0.f});
            }
        };

        // Build soups (fan triangulation for fv>3).
        for (const auto &sh : shapes)
        {
            const bool isMonkey = (sh.name.find("Suzanne") != std::string::npos);
            const bool isCube = (sh.name.find("cubeNormal") != std::string::npos);

            size_t index_offset = 0;
            for (size_t f = 0; f < sh.mesh.num_face_vertices.size(); f++)
            {
                size_t fv = size_t(sh.mesh.num_face_vertices[f]);
                if (fv < 3)
                {
                    index_offset += fv;
                    continue;
                }

                // Fetch first vertex of polygon
                auto idx0 = sh.mesh.indices[index_offset + 0];
                glm::vec3 p0(attrib.vertices[3 * size_t(idx0.vertex_index) + 0],
                             attrib.vertices[3 * size_t(idx0.vertex_index) + 1],
                             attrib.vertices[3 * size_t(idx0.vertex_index) + 2]);
                p0 = toSim(p0);

                glm::vec3 n0(0.f, 0.f, 1.f);
                if (idx0.normal_index >= 0 && (3 * size_t(idx0.normal_index) + 2) < attrib.normals.size())
                {
                    n0 = glm::vec3(attrib.normals[3 * size_t(idx0.normal_index) + 0],
                                   attrib.normals[3 * size_t(idx0.normal_index) + 1],
                                   attrib.normals[3 * size_t(idx0.normal_index) + 2]);
                }

                for (size_t k = 1; k + 1 < fv; k++)
                {
                    auto idx1 = sh.mesh.indices[index_offset + k];
                    auto idx2 = sh.mesh.indices[index_offset + k + 1];

                    glm::vec3 p1(attrib.vertices[3 * size_t(idx1.vertex_index) + 0],
                                 attrib.vertices[3 * size_t(idx1.vertex_index) + 1],
                                 attrib.vertices[3 * size_t(idx1.vertex_index) + 2]);
                    glm::vec3 p2(attrib.vertices[3 * size_t(idx2.vertex_index) + 0],
                                 attrib.vertices[3 * size_t(idx2.vertex_index) + 1],
                                 attrib.vertices[3 * size_t(idx2.vertex_index) + 2]);
                    p1 = toSim(p1);
                    p2 = toSim(p2);

                    glm::vec3 n1 = n0, n2 = n0;
                    if (idx1.normal_index >= 0 && (3 * size_t(idx1.normal_index) + 2) < attrib.normals.size())
                    {
                        n1 = glm::vec3(attrib.normals[3 * size_t(idx1.normal_index) + 0],
                                       attrib.normals[3 * size_t(idx1.normal_index) + 1],
                                       attrib.normals[3 * size_t(idx1.normal_index) + 2]);
                    }
                    if (idx2.normal_index >= 0 && (3 * size_t(idx2.normal_index) + 2) < attrib.normals.size())
                    {
                        n2 = glm::vec3(attrib.normals[3 * size_t(idx2.normal_index) + 0],
                                       attrib.normals[3 * size_t(idx2.normal_index) + 1],
                                       attrib.normals[3 * size_t(idx2.normal_index) + 2]);
                    }

                    // If normals are missing, compute face normal
                    if (idx0.normal_index < 0 || idx1.normal_index < 0 || idx2.normal_index < 0)
                    {
                        glm::vec3 fn = glm::normalize(glm::cross(p1 - p0, p2 - p0));
                        n0 = n1 = n2 = fn;
                    }

                    addTri(out.renderSoup, &out.renderNormals, p0, p1, p2, n0, n1, n2);

                    // Obstacles:
                    // - Monkey is always obstacle
                    // - For cubeNormal, only components NOT equal to containerRoot are obstacles (prism)
                    bool obstacle = false;
                    if (isMonkey)
                        obstacle = true;
                    if (isCube)
                    {
                        int r0 = dsu.find(idx0.vertex_index);
                        // If this triangle belongs to non-container component, keep as obstacle
                        if (r0 != containerRoot)
                            obstacle = true;
                    }
                    if (obstacle)
                    {
                        addTri(out.obstacleSoup, nullptr, p0, p1, p2, n0, n1, n2);
                    }
                }

                index_offset += fv;
            }
        }

        return out;
    }
};
