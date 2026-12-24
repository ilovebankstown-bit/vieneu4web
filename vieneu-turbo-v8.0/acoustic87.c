// V8.7 standalone acoustic candidates. They are not substituted into the
// ONNX acoustic path; tests compare their outputs and timing separately.
#include <wasm_simd128.h>
typedef unsigned U;
typedef v128_t V;
#define api(name) __attribute__((export_name(name)))
api("version") U version(){return 87;}
#define V87_SCRATCH_FLOATS 20000
static float scratch[V87_SCRATCH_FLOATS] __attribute__((aligned(16)));
static U scratchCalls;
api("scratchPtr") U scratchPtr(){return (U)scratch;}
api("scratchFloats") U scratchFloats(){return V87_SCRATCH_FLOATS;}
api("scratchCalls") U scratchCallsFn(){return scratchCalls;}
static inline float rnd(float x){return (float)(int)(x+(x>=0?0.5f:-0.5f));}
static inline float clampf(float x,float lo,float hi){return x<lo?lo:x>hi?hi:x;}
static inline void rmsInto(const float *in,const float *weight,float *out,U n,float eps){
 float sum=0;for(U i=0;i<n;i++)sum+=in[i]*in[i];
 const float scale=1/__builtin_sqrtf(sum/(float)n+eps);
 const V s=wasm_f32x4_splat(scale);
 for(U i=0;i+4<=n;i+=4)wasm_v128_store(out+i,wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(in+i),s),wasm_v128_load(weight+i)));
 for(U i=n&~3u;i<n;i++)out[i]=in[i]*scale*weight[i];
}
// Fused RMSNorm + dynamic asymmetric int8 quantization matching the acoustic
// graph's norm/quant pair: scale=(max-min)/255, zero=clamp(round(-min/scale),0,255),
// q=clamp(round(v/scale)+zero-128,-128,127).
api("fusedNormQuant") void fusedNormQuant(const float *in,const float *weight,float *norm,float *scaleOut,float *zeroOut,float *biasOut,signed char *q,U n,float eps){
 scratchCalls++;
 if(n>V87_SCRATCH_FLOATS)return;
 rmsInto(in,weight,scratch,n,eps);
 float mn=0,mx=0;
 for(U i=0;i<n;i++){const float v=scratch[i];if(v<mn)mn=v;if(v>mx)mx=v;}
 const float scale=(mx-mn)/255.f>1e-20f?(mx-mn)/255.f:1e-20f;
 const float zero=clampf(rnd(-mn/scale),0.f,255.f);
 const float bias=128.f-zero;
 *scaleOut=scale;*zeroOut=zero;*biasOut=bias;
 for(U i=0;i<n;i++){
  if(norm)norm[i]=scratch[i];
  float quant=clampf(rnd(scratch[i]/scale)+zero-128.f,-128.f,127.f);
  q[i]=(signed char)(int)quant;
 }
}
// Stable top-k: descending value, ties ordered by lower index.
api("stableTopK") U stableTopK(const float *values,U n,U k,U *out){
 if(!k)return 0;
 if(k>n)k=n;
 if(k>32)return 0;
 U ids[32];
 const U first=n<k?n:k;
 for(U i=0;i<first;i++){
  U j=i;
  while(j>0&&(values[i]>values[ids[j-1]]||(values[i]==values[ids[j-1]]&&i<ids[j-1]))){ids[j]=ids[j-1];j--;}
  ids[j]=i;
 }
 for(U i=k;i<n;i++){
  const float v=values[i];
  if(!(v>values[ids[k-1]]))continue;
  U j=k-1;
  while(j>0&&v>values[ids[j-1]]){ids[j]=ids[j-1];j--;}
  ids[j]=i;
 }
 for(U i=0;i<k;i++)out[i]=ids[i];
 return k;
}
api("rmsNorm") void rmsNorm(const float *in,const float *weight,float *out,U n,float eps){rmsInto(in,weight,out,n,eps);}
