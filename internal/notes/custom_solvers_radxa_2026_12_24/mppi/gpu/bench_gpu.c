// Closed-loop swing-up with the update on the GPU through OpenGL ES 3.1 compute and a surfaceless EGL context.
// Usage: bench_gpu shader_dir N P HALF DRAW SHEAR [seconds] [spin|finish]
// QUALITY=200 reports the closed-loop cost as the CPU harness does.
#define _GNU_SOURCE
#include "../cpu/common.h"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <fcntl.h>
#include <gbm.h>
#include <sched.h>

static GLuint program(const char* dir, const char* file, const char* defines) {
  char path[512], *src = calloc(1, 65536);
  snprintf(path, sizeof path, "%s/%s", dir, file);
  FILE* f = fopen(path, "r");
  if (!f) { perror(path); exit(1); }
  int len = snprintf(src, 65536, "#version 310 es\n%s\n", defines);
  if (!fread(src + len, 1, 65535 - len, f)) exit(1);
  fclose(f);
  GLuint s = glCreateShader(GL_COMPUTE_SHADER), p = glCreateProgram();
  glShaderSource(s, 1, (const char**)&src, NULL);
  glCompileShader(s);
  char log[4096]; GLint ok;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) { glGetShaderInfoLog(s, sizeof log, NULL, log); fprintf(stderr, "%s: %s\n", file, log); exit(1); }
  glAttachShader(p, s);
  glLinkProgram(p);
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) { glGetProgramInfoLog(p, sizeof log, NULL, log); fprintf(stderr, "%s: %s\n", file, log); exit(1); }
  free(src);
  return p;
}
static void context(void) {
  EGLDisplay d = EGL_NO_DISPLAY;
  int fd = open("/dev/dri/renderD128", O_RDWR);
  if (fd >= 0) d = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm_create_device(fd), NULL);
  if (d == EGL_NO_DISPLAY || !eglInitialize(d, NULL, NULL)) {
    d = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    if (!eglInitialize(d, NULL, NULL)) { fprintf(stderr, "no EGL display\n"); exit(1); }
  }
  eglBindAPI(EGL_OPENGL_ES_API);
  const EGLint attr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
  EGLContext c = eglCreateContext(d, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attr);
  if (!c || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) { fprintf(stderr, "no context: %x\n", eglGetError()); exit(1); }
}
static void wait_gpu(int spin) {
  if (!spin) { glFinish(); return; }
  GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  glFlush();
  while (glClientWaitSync(s, 0, 0) == GL_TIMEOUT_EXPIRED) {}
  glDeleteSync(s);
}

int main(int argc, char** argv) {
  const char* dir = argv[1];
  int n = atoi(argv[2]), P = atoi(argv[3]), half = atoi(argv[4]), draw = atoi(argv[5]), shear = atoi(argv[6]);
  double budget = argc > 7 ? atof(argv[7]) : 1;
  int spin = argc > 8 && !strcmp(argv[8], "spin"), groups = n / (64 * P), B = 64 * P;
  const int episodes = getenv("QUALITY") ? atoi(getenv("QUALITY")) : 0;
  const int cpu_join = getenv("CPUJOIN") != NULL;  // join the groups on the CPU instead of in a second dispatch
  context();
  const char* ext = (const char*)glGetString(GL_EXTENSIONS);
  int timer = strstr(ext, "GL_EXT_disjoint_timer_query") != NULL;
  if (getenv("INFO")) {
    GLint size[3], inv, shared;
    for (int i = 0; i < 3; ++i) glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, i, &size[i]);
    glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &inv);
    glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &shared);
    printf("%s | %s | workgroup %dx%dx%d, %d invocations, %d bytes shared | timer query %d\n%s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION), size[0], size[1], size[2], inv, shared, timer, ext);
    return 0;
  }
  char defines[256];
  snprintf(defines, sizeof defines, "#define P %d\n#define HALF %d\n#define DRAW %d\n#define SHEAR %d\n#define GROUPS %d", P, half, draw, shear, groups);
  GLuint rollout = program(dir, "rollout.comp", defines), combine = program(dir, "combine.comp", defines);
  size_t noise_bytes = draw == 1 ? 16 : (size_t)n * H * (half ? 2 : 4);
  size_t sizes[6] = {48 + 16 * 8, 4, (size_t)groups * 32, (size_t)groups * 256, noise_bytes, 128};
  GLuint buf[6];
  glGenBuffers(6, buf);
  for (int i = 0; i < 6; ++i) {
    GLenum target = i ? GL_SHADER_STORAGE_BUFFER : GL_UNIFORM_BUFFER;
    glBindBufferBase(target, i, buf[i]);
    glBufferData(target, sizes[i], NULL, i == 5 ? GL_DYNAMIC_READ : GL_DYNAMIC_DRAW);
  }
  double* noise = aligned_alloc(64, (size_t)n * H * 8);
  void* native = aligned_alloc(64, (size_t)n * H * 8);
  GLuint query;
  if (timer) glGenQueries(1, &query);
  static double t[100000], tg[100000], tu[100000];
  int m = 0, held = 0;
  double err = 0, worst = 0, sum = 0, sum2 = 0, start = now();
  for (int seed = 0; episodes ? seed < episodes : seed < 1000 && now() - start < budget; ++seed) {
    double x[2] = {M_PI, 0}, total = 0, last = 0;
    args_t a = {.n = n};
    rng_t rng;
    rng_seed(&rng, 77 + seed);
    for (int step = 0; step < STEPS; ++step) {
      int near = cos(x[0]) > 0.98 && fabs(x[1]) < 0.7;
      a.sigma = near ? 0.2 : 2.0, a.temperature = near ? 0.0025 : 0.25;
      a.x[0] = x[0], a.x[1] = x[1];
      if (!draw) {
        for (long i = 0; i < (long)n * H; i += 8) {
          float32x4_t p, q; float e[8];
          normal8(&rng, (float)a.sigma, &p, &q);
          vst1q_f32(e, p); vst1q_f32(e + 4, q);
          for (int l = 0; l < 8; ++l) noise[i + l] = e[l];
        }
        convert(noise, native, n, half ? 'h' : 'f', B);
      }
      double t0 = now();
      if (!draw) {  // copy into memory the GPU reads
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[4]);
        void* p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, noise_bytes, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);
        memcpy(p, native, noise_bytes);
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
      }
      double t1 = now();
      float params[44] = {0};
      double h0 = sin(0.5 * x[0]);
      params[0] = shear ? sin(x[0]) : x[0], params[1] = 2 * h0 * h0, params[2] = DT * x[1];
      params[4] = a.temperature, params[5] = a.sigma, params[6] = a.temperature / (a.sigma * a.sigma);
      uint32_t s[2] = {(uint32_t)seed * 7919u + 1, (uint32_t)step * 104729u + 1}, reset;
      float high = 1e30f;  // the shader's order-preserving encoding of a positive float sets the top bit
      memcpy(&reset, &high, 4), reset |= 0x80000000u;
      memcpy(params + 8, s, 8);
      for (int k = 0; k < H; ++k) params[12 + k] = a.nominal[k];
      glBindBuffer(GL_UNIFORM_BUFFER, buf[0]);
      glBufferData(GL_UNIFORM_BUFFER, sizeof params, params, GL_STREAM_DRAW);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[1]);
      glBufferData(GL_SHADER_STORAGE_BUFFER, 4, &reset, GL_STREAM_DRAW);
      if (timer) glBeginQuery(GL_TIME_ELAPSED_EXT, query);
      glUseProgram(rollout);
      glDispatchCompute(groups, 1, 1);
      if (!cpu_join) {
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glUseProgram(combine);
        glDispatchCompute(1, 1, 1);
      }
      if (timer) glEndQuery(GL_TIME_ELAPSED_EXT);
      glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
      wait_gpu(spin);
      double u, next[H] = {0};
      if (cpu_join) {
        static float stat[8 * 4096], sums[64 * 4096];
        for (int i = 2; i < 4; ++i) {
          glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[i]);
          memcpy(i == 2 ? stat : sums, glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizes[i], GL_MAP_READ_BIT), sizes[i]);
          glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        }
        float low = INFINITY, total = 0, acc[H] = {0};
        for (int g = 0; g < groups; ++g) low = fminf(low, stat[8 * g]);
        for (int g = 0; g < groups; ++g) {
          float x = (low - stat[8 * g]) / params[4];
          if (x < -24) continue;
          float f = expf(x);
          total += f * (stat[8 * g + 1] + stat[8 * g + 5]);
          for (int k = 0; k < H; ++k) acc[k] += f * (sums[64 * g + k] + sums[64 * g + 32 + k]);
        }
        u = acc[0] / total;
        for (int k = 0; k + 1 < H; ++k) next[k] = acc[k + 1] / total;
      } else {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[5]);
        const float* r = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 128, GL_MAP_READ_BIT);
        u = r[0];
        for (int k = 0; k + 1 < H; ++k) next[k] = r[k + 1];
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
      }
      double t2 = now();
      GLuint64 ns = 0;
      if (timer) {
        GLuint v; glGetQueryObjectuiv(query, GL_QUERY_RESULT, &v); ns = v;
      }
      if (seed || step) if (m < 100000) t[m] = (t2 - t0) * 1e6, tu[m] = (t1 - t0) * 1e6, tg[m++] = ns * 1e-3;
      if (!draw && seed == 0 && step % 4 == 0 && n <= 4096) {
        double ur, nr[H];
        reference(&a, noise, &ur, nr);
        err = fmax(err, fabs(u - ur));
        for (int k = 0; k < H; ++k) err = fmax(err, fabs(next[k] - nr[k]));
      }
      pendulum(x, u);
      memcpy(a.nominal, next, sizeof next);
      total += 4 * (1 - cos(x[0])) + 0.05 * x[1] * x[1];
      if (step >= STEPS - 20) last = fmax(last, fabs(atan2(sin(x[0]), cos(x[0]))));
      if (!episodes && now() - start > 4 * budget) break;
    }
    worst = fmax(worst, last), held += last < 0.1, sum += total, sum2 += total * total;
  }
  if (glGetError()) fprintf(stderr, "GL error\n");
  char name[64];
  snprintf(name, sizeof name, "gl_f%d_p%d%s%s%s", half ? 16 : 32, P, shear ? "_shear" : "_trig", draw == 2 ? "_store" : draw ? "_draw" : "_upload", cpu_join ? "_cj" : "");
  if (episodes) {
    double mean = sum / episodes;
    printf("%-24s %7d  mean closed-loop cost %8.3f +- %.3f, held %d/%d, worst final angle %.3f\n", name, n, mean, sqrt((sum2 / episodes - mean * mean) / episodes), held, episodes, worst);
    return 0;
  }
  qsort(t, m, sizeof *t, cmp), qsort(tg, m, sizeof *tg, cmp), qsort(tu, m, sizeof *tu, cmp);
  printf("%-24s %7d %-6s median %9.1f  min %9.1f  p99 %9.1f us | upload %8.1f  gpu %9.1f us | ns/roll %7.2f  err %.1e  updates %d\n", name, n, spin ? "spin" : "finish", t[m / 2], t[0], t[(int)(m * 0.99)], tu[m / 2], tg[m / 2], t[m / 2] * 1e3 / n, err, m);
  return 0;
}
