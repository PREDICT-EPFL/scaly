// rollout.comp with P = 4 and the shear rotation, in OpenCL C. HALF selects real 16-bit arithmetic for the state.
// DRAW 0 reads the noise, 2 draws it once and keeps it for the average. The host joins the groups.
#if HALF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half T; typedef half4 V;
#define C(x) x##h
#define NARROW convert_half4
#else
typedef float T; typedef float4 V;
#define C(x) x##f
#define NARROW
#endif
#define H 32
typedef struct { float4 state, cfg; uint4 seed; float nominal[H]; } params_t;
inline uint order(float x) { uint b = as_uint(x); return (b >> 31) ? ~b : b | 0x80000000u; }
inline float unorder(uint b) { return as_float((b >> 31) ? b & 0x7fffffffu : ~b); }
inline float4 normals(uint sample, uint block, uint2 seed, float sigma) {
  uint4 v = (uint4)(sample, block, seed) * 1664525u + 1013904223u;
  v += v.yzxy * v.wxyz;
  v ^= v >> 16;
  v += v.yzxy * v.wxyz;
  float2 radius = sigma * native_sqrt(-2.0f * native_log(convert_float2(v.xy >> 8) * 5.9604645e-8f + 2.9802322e-8f));
  float2 angle = convert_float2(v.zw >> 8) * 3.7450704e-7f;
  return (float4)(radius * native_cos(angle), radius * native_sin(angle));
}
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void rollout(constant params_t* p, global volatile uint* best, global float* out, global V* noise, local float4* weight, local uint* shared_) {
  uint group = get_group_id(0), id = get_local_id(0);
  if (id == 0) shared_[0] = order(1e30f);
  barrier(CLK_LOCAL_MEM_FENCE);
  float4 cfg = p->cfg, cost = 0;
  V s = (V)((T)p->state.x), w = (V)((T)p->state.y), d = (V)((T)p->state.z);
  for (int k0 = 0; k0 < H; k0 += 4) {
    V run = 0;
    for (int k = k0; k < k0 + 4; ++k) {
      uint at = (group * H + k) * 64 + id;
#if DRAW
      V e = NARROW(normals(group * 64 + id, k, p->seed.xy, cfg.y));
      noise[at] = e;
#else
      V e = noise[at];
#endif
      T nom = (T)p->nominal[k];
      run += (T)(cfg.z * p->nominal[k]) * e;
      V u = clamp(e + nom, (V)C(-2.0), (V)C(2.0));
      d = clamp(d + C(0.0375) * s + C(0.0075) * u, (V)C(-0.4), (V)C(0.4));
      V d2 = d * d;
#if HALF
      V sd = d * (0.99997346h - 0.165338085h * d2), td = d * (0.49998639h + 0.0423436078h * d2);
#else
      V sd = d * (0.99999997f + d2 * (-0.166663819f + 0.00828583755f * d2)), td = d * (0.50000006f + d2 * (0.0416604391f + 0.00426980453f * d2));
#endif
      w += td * s;
      s += sd - sd * w;
      w += td * s;
      run += C(4.0) * w + C(20.0) * d2;
    }
    cost += convert_float4(run);
  }
  float2 m2 = min(cost.xy, cost.zw);
  atomic_min(shared_, order(min(m2.x, m2.y)));
  barrier(CLK_LOCAL_MEM_FENCE);
  float low = unorder(shared_[0]);
  weight[id] = native_exp((low - cost) / cfg.x);
  if (id == 0) shared_[1] = atomic_min(best, shared_[0]);
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  uint k = id & 31, start = id & 32;
  float acc = 0, total = 0;
  if (low - unorder(shared_[1]) < 24.0f * cfg.x) {
    float nom = p->nominal[k];
    for (uint i = start; i < start + 32; ++i) {
      acc += dot(weight[i], clamp(convert_float4(noise[(group * H + k) * 64 + i]) + nom, -2.0f, 2.0f));
      total += dot(weight[i], (float4)1.0f);
    }
  }
  // Per group: 64 half sums, then the best cost and the two halves of the weight sum.
  out[group * 68 + id] = acc;
  if (k == 0) out[group * 68 + 65 + (start >> 5)] = total;
  if (id == 0) out[group * 68 + 64] = low;
}
