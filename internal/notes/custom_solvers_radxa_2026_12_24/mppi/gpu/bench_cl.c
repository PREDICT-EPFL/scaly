// The GPU update through OpenCL: one kernel, and the groups joined on the CPU.
// Usage: bench_cl dir N HALF DRAW(0|2) [seconds]
#define CL_TARGET_OPENCL_VERSION 120
#include "loop.h"
#include <CL/cl.h>
#define CHECK(e) do { if (e) { fprintf(stderr, "OpenCL error %d at line %d\n", e, __LINE__); exit(1); } } while (0)
static cl_command_queue q;
static cl_kernel kernel;
static cl_mem buf[4];
static size_t noise_bytes;
static int groups, draw;
static double gpu[100000];
static int n_gpu;
static void update(const params_t* p, uint32_t reset, const void* noise, float* average, double* upload) {
  cl_int e;
  if (!draw) {
    double t = now();
    void* m = clEnqueueMapBuffer(q, buf[3], CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, noise_bytes, 0, NULL, NULL, &e); CHECK(e);
    memcpy(m, noise, noise_bytes);
    CHECK(clEnqueueUnmapMemObject(q, buf[3], m, 0, NULL, NULL));
    *upload = now() - t;
  }
  CHECK(clEnqueueWriteBuffer(q, buf[0], CL_FALSE, 0, sizeof *p, p, 0, NULL, NULL));
  CHECK(clEnqueueWriteBuffer(q, buf[1], CL_FALSE, 0, 4, &reset, 0, NULL, NULL));
  size_t global = groups * 64, local = 64;
  cl_event ev;
  CHECK(clEnqueueNDRangeKernel(q, kernel, 1, NULL, &global, &local, 0, NULL, &ev));
  static float out[68 * 4096];
  CHECK(clEnqueueReadBuffer(q, buf[2], CL_TRUE, 0, groups * 68 * 4, out, 0, NULL, NULL));
  cl_ulong a = 0, b = 0;
  clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &a, NULL);
  clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &b, NULL);
  clReleaseEvent(ev);
  if (n_gpu < 100000) gpu[n_gpu++] = (b - a) * 1e-3;
  float low = INFINITY, total = 0;
  memset(average, 0, 128);
  for (int g = 0; g < groups; ++g) low = fminf(low, out[68 * g + 64]);
  for (int g = 0; g < groups; ++g) {
    const float* o = out + 68 * g;
    float x = (low - o[64]) / p->cfg[0];
    if (x < -24) continue;
    float f = expf(x);
    total += f * (o[65] + o[66]);
    for (int k = 0; k < H; ++k) average[k] += f * (o[k] + o[32 + k]);
  }
  for (int k = 0; k < H; ++k) average[k] /= total;
}
int main(int argc, char** argv) {
  int n = atoi(argv[2]), half = atoi(argv[3]);
  draw = atoi(argv[4]), groups = n / 256, noise_bytes = (size_t)n * H * (half ? 2 : 4);
  double budget = argc > 5 ? atof(argv[5]) : 1;
  cl_platform_id plat; cl_device_id dev; cl_int e;
  CHECK(clGetPlatformIDs(1, &plat, NULL));
  CHECK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, NULL));
  cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &e); CHECK(e);
  q = clCreateCommandQueue(ctx, dev, getenv("PROFILE") ? CL_QUEUE_PROFILING_ENABLE : 0, &e); CHECK(e);
  char path[512], *src = calloc(1, 65536), opt[128], log[8192] = "";
  snprintf(path, sizeof path, "%s/rollout.cl", argv[1]);
  FILE* f = fopen(path, "r");
  if (!f || !fread(src, 1, 65535, f)) { perror(path); return 1; }
  fclose(f);
  cl_program prog = clCreateProgramWithSource(ctx, 1, (const char**)&src, NULL, &e); CHECK(e);
  snprintf(opt, sizeof opt, "-cl-std=CL1.2 -cl-mad-enable -cl-fast-relaxed-math -DHALF=%d -DDRAW=%d", half, draw);
  e = clBuildProgram(prog, 1, &dev, opt, NULL, NULL);
  if (e) { clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "%s\n", log); return 1; }
  kernel = clCreateKernel(prog, "rollout", &e); CHECK(e);
  size_t sizes[4] = {sizeof(params_t), 4, (size_t)groups * 68 * 4, noise_bytes};
  for (int i = 0; i < 4; ++i) {
    buf[i] = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, sizes[i], NULL, &e); CHECK(e);
    CHECK(clSetKernelArg(kernel, i, sizeof(cl_mem), &buf[i]));
  }
  CHECK(clSetKernelArg(kernel, 4, 64 * 16, NULL));
  CHECK(clSetKernelArg(kernel, 5, 8, NULL));
  char name[64];
  snprintf(name, sizeof name, "cl_f%d_p4_shear_%s", half ? 16 : 32, draw ? "store" : "upload");
  run_loop(name, n, 4, half, draw, 1, budget, update);
  if (getenv("PROFILE")) { qsort(gpu, n_gpu, sizeof *gpu, cmp); printf("  kernel time, median %.1f us\n", gpu[n_gpu / 2]); }
  return 0;
}
