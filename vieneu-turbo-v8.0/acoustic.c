// V8.3 native acoustic kernel candidates. The ONNX path remains authoritative
// until these kernels pass audio and code equivalence tests.
#include <wasm_simd128.h>
typedef unsigned U;
typedef v128_t V;
#define api(name) __attribute__((export_name(name)))
#define ld wasm_v128_load
#define mul wasm_f32x4_mul
#define add wasm_f32x4_add

api("dotInt8") float dotInt8(const signed char *x,const signed char *w,U n,float scale,int zero){
  V a=wasm_f32x4_splat(0),b=a,c=a,d=a;
  for(U i=0;i+16<=n;i+=16){
    a=add(a,mul(wasm_f32x4_make((float)x[i]*(w[i]-zero),(float)x[i+1]*(w[i+1]-zero),(float)x[i+2]*(w[i+2]-zero),(float)x[i+3]*(w[i+3]-zero)),wasm_f32x4_splat(1)));
    b=add(b,mul(wasm_f32x4_make((float)x[i+4]*(w[i+4]-zero),(float)x[i+5]*(w[i+5]-zero),(float)x[i+6]*(w[i+6]-zero),(float)x[i+7]*(w[i+7]-zero)),wasm_f32x4_splat(1)));
    c=add(c,mul(wasm_f32x4_make((float)x[i+8]*(w[i+8]-zero),(float)x[i+9]*(w[i+9]-zero),(float)x[i+10]*(w[i+10]-zero),(float)x[i+11]*(w[i+11]-zero)),wasm_f32x4_splat(1)));
    d=add(d,mul(wasm_f32x4_make((float)x[i+12]*(w[i+12]-zero),(float)x[i+13]*(w[i+13]-zero),(float)x[i+14]*(w[i+14]-zero),(float)x[i+15]*(w[i+15]-zero)),wasm_f32x4_splat(1)));
  }
  float result=
    (wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(b,0)+wasm_f32x4_extract_lane(c,0)+wasm_f32x4_extract_lane(d,0))+
    (wasm_f32x4_extract_lane(a,1)+wasm_f32x4_extract_lane(b,1)+wasm_f32x4_extract_lane(c,1)+wasm_f32x4_extract_lane(d,1))+
    (wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(b,2)+wasm_f32x4_extract_lane(c,2)+wasm_f32x4_extract_lane(d,2))+
    (wasm_f32x4_extract_lane(a,3)+wasm_f32x4_extract_lane(b,3)+wasm_f32x4_extract_lane(c,3)+wasm_f32x4_extract_lane(d,3));
  for(U i=n&~15u;i<n;i++)result+=(float)x[i]*(w[i]-zero);
  return result*scale;
}

api("rmsNorm") void rmsNorm(const float *input,const float *weight,float *output,U n,float epsilon){
  float sum=0;for(U i=0;i<n;i++)sum+=input[i]*input[i];
  float scale=1/__builtin_sqrtf(sum/n+epsilon);
  V s=wasm_f32x4_splat(scale);
  for(U i=0;i+4<=n;i+=4)wasm_v128_store(output+i,mul(mul(ld(input+i),s),ld(weight+i)));
  for(U i=n&~3u;i<n;i++)output[i]=input[i]*scale*weight[i];
}
