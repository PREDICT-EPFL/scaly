// The GPU update through Vulkan compute, with the shaders of the OpenGL version. Both dispatches are recorded once
// and the same command buffer is submitted for every update; buffers stay mapped.
// Usage: bench_vk spirv_dir N P HALF DRAW SHEAR [seconds] [spin|fence]
#include "loop.h"
#include <vulkan/vulkan.h>
#define CHECK(x) do { VkResult r_ = (x); if (r_ < 0) { fprintf(stderr, "%s: %d\n", #x, r_); exit(1); } } while (0)
static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkFence fence;
static void* mem[6];
static size_t sizes[6];
static int spin, draw;

static VkPipeline pipeline(VkPipelineLayout layout, const char* dir, const char* file, int groups) {
  char path[512]; snprintf(path, sizeof path, "%s/%s", dir, file);
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  static uint32_t code[65536];
  size_t len = fread(code, 1, sizeof code, f);
  fclose(f);
  VkShaderModule m;
  CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code}, NULL, &m));
  VkSpecializationInfo spec = {1, &(VkSpecializationMapEntry){0, 0, 4}, 4, &groups};
  VkPipeline p;
  CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main", .pSpecializationInfo = &spec}, .layout = layout}, NULL, &p));
  return p;
}
static void update(const params_t* p, uint32_t reset, const void* noise, float* average, double* upload) {
  if (!draw) {
    double t = now();
    memcpy(mem[4], noise, sizes[4]);
    *upload = now() - t;
  }
  memcpy(mem[0], p, sizeof *p);
  *(volatile uint32_t*)mem[1] = reset;
  CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd}, fence));
  if (spin) while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {}
  else CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
  CHECK(vkResetFences(dev, 1, &fence));
  memcpy(average, mem[5], 128);
}
int main(int argc, char** argv) {
  const char* dir = argv[1];
  int n = atoi(argv[2]), P = atoi(argv[3]), half = atoi(argv[4]), shear = atoi(argv[6]), groups = n / (64 * P);
  draw = atoi(argv[5]);
  double budget = argc > 7 ? atof(argv[7]) : 1;
  spin = argc > 8 && !strcmp(argv[8], "spin");
  VkInstance inst;
  CHECK(vkCreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_0}}, NULL, &inst));
  uint32_t one = 1;
  VkPhysicalDevice phys;
  CHECK(vkEnumeratePhysicalDevices(inst, &one, &phys));
  float prio = 1;
  CHECK(vkCreateDevice(phys, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
    .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio}}, NULL, &dev));
  vkGetDeviceQueue(dev, 0, 0, &queue);
  VkPhysicalDeviceMemoryProperties props;
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  uint32_t type = 0;
  const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  while ((props.memoryTypes[type].propertyFlags & want) != want) ++type;
  const size_t sz[6] = {sizeof(params_t), 4, (size_t)groups * 32, (size_t)groups * 256, draw == 1 ? 16 : (size_t)n * H * (half ? 2 : 4), 128};
  VkDescriptorSetLayoutBinding bind[6];
  VkDescriptorBufferInfo info[6];
  for (int i = 0; i < 6; ++i) {
    sizes[i] = sz[i];
    VkDescriptorType dt = i ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bind[i] = (VkDescriptorSetLayoutBinding){i, dt, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkBuffer b; VkDeviceMemory m; VkMemoryRequirements req;
    CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz[i], .usage = i ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT}, NULL, &b));
    vkGetBufferMemoryRequirements(dev, b, &req);
    CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type}, NULL, &m));
    CHECK(vkBindBufferMemory(dev, b, m, 0));
    CHECK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &mem[i]));
    info[i] = (VkDescriptorBufferInfo){b, 0, VK_WHOLE_SIZE};
  }
  VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkDescriptorPool pool; VkDescriptorSet set; VkCommandPool cpool;
  CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = bind}, NULL, &dsl));
  CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl}, NULL, &layout));
  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5}};
  CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ps}, NULL, &pool));
  CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl}, &set));
  for (int i = 0; i < 6; ++i)
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i, .descriptorCount = 1, .descriptorType = bind[i].descriptorType, .pBufferInfo = &info[i]}, 0, NULL);
  char file[64];
  snprintf(file, sizeof file, "rollout_%d%d%d%d.spv", P, half, draw, shear);
  VkPipeline rollout = pipeline(layout, dir, file, groups), combine = pipeline(layout, dir, "combine.spv", groups);
  CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &cpool));
  CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd));
  CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rollout);
  vkCmdDispatch(cmd, groups, 1, 1);
  VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, combine);
  vkCmdDispatch(cmd, 1, 1, 1);
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
  CHECK(vkEndCommandBuffer(cmd));
  CHECK(vkCreateFence(dev, &(VkFenceCreateInfo){VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
  char name[64];
  snprintf(name, sizeof name, "vk_f%d_p%d%s%s_%s", half ? 16 : 32, P, shear ? "_shear" : "_trig", draw == 2 ? "_store" : draw ? "_draw" : "_upload", spin ? "spin" : "fence");
  run_loop(name, n, P, half, draw, shear, budget, update);
  return 0;
}
