// Turbo decoder-only transformer. One 16-weight group per scale.
#include <wasm_simd128.h>
typedef unsigned U;
typedef unsigned char B;
typedef v128_t V;
#define api(name) __attribute__((export_name(name)))
#define H 768
#define T 512
#define N 1024
#define ld wasm_v128_load
#define mul wasm_f32x4_mul
#define add wasm_f32x4_add
#define sub wasm_f32x4_sub
#define splat wasm_f32x4_splat
extern float expf(float),cosf(float),sinf(float),powf(float,float);
static float x[T*H],z[T*H],q[T*H],k[T*256],v[T*256],out[T*H],tmp[T*H],gate[T*3072],up[T*3072];
static float ck[12][N][256],cv[12][N][256],halves[65536],scores[N];
static U meta[84][4],bits;
static B *model;
// V8.6 optional layout expansion. Derived in memory from the compact weights;
// downloads stay compressed.
#define V86_NONE 0xffffffffu
static U layoutFlags,preOffset[84],expOffset[84],extraUsed;
static int layoutReady;
static B *extraBase;
static U layoutFormat(U flags){return (flags>>8)&3;}
static int formatFor(U flags,U id){const U f=layoutFormat(flags);return f==3?(id>=77?0:1):f;}
static int useExpandFor(U flags,U id){
 const U group=(flags>>4)&7;
 if(group==1)return id>=77;
 if(group==2)return id%7<4;
 if(group==3)return id%7==0||id%7==3;
 if(group==4)return id>=70;
 if(group==5)return id>=77&&id%7>=4;
 if(group==6)return id%7<4;
 if(group==7)return 1;
 return 0;
}
api("extraBytes") U extraBytes(U flags){
 U total=0;
 for(U id=0;id<84;id++){
  const U *p=meta[id];
  if(!p[2]||!p[3])continue;
  if((flags&1)&&id%7>=4)total+=p[2]*p[3]/2;
  if(useExpandFor(flags,id)){
   const int fmt=formatFor(flags,id);
   if(fmt==1)total+=p[2]*p[3]*2;
   else if(fmt==2)total+=p[2]*p[3]+p[3]*4;
   else total+=p[2]*p[3]*4;
  }
 }
 return total;
}
// Optional V8.0 counters. They do not alter the numerical path.
static U cpuStats[8];
api("resetStats") void resetStats(){for(U i=0;i<8;i++)cpuStats[i]=0;}
api("stats") U stats(){return (U)cpuStats;}
api("setup") U setup(B *m,U b){
 model=m;bits=b;
 for(U i=0;i<65536;i++){
  U h=i&32767;union{U i;float f;} u={.i=(h<<13)+(112u<<23)};
  float f=h<1024?h*0x1p-24f:u.f;
  halves[i]=(i&32768)?-f:f;
 }
 return (U)meta;
}
api("input") U input(){return (U)x;}
static inline float sum(V a){
 return (wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(a,1))+(wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(a,3));
}
static inline float dot(const float *a,const float *b,U n){
 V r=splat(0),s=r,t=r,u=r;
 for(U j=0;j<n;j+=16){
  r=add(r,mul(ld(a+j),ld(b+j)));s=add(s,mul(ld(a+j+4),ld(b+j+4)));
  t=add(t,mul(ld(a+j+8),ld(b+j+8)));u=add(u,mul(ld(a+j+12),ld(b+j+12)));
 }
 return sum(add(add(r,s),add(t,u)));
}
api("logits") void logits(float *a,float *w,float *y,U n){
 for(U i=0;i<n;i++)y[i]=dot(a,w+i*H,H);
}
// Compressed weights stay resident. Cache each codebook once, never a full matrix.
static V book4[65536],book3[36][4096];
static float anglesC[T][32],anglesS[T][32];
static void expand(V *table,U offset,U n){
 const unsigned short *b=(const unsigned short*)(model+offset);
 for(U i=0;i<n;i++,b+=4)table[i]=wasm_f32x4_make(halves[b[0]],halves[b[1]],halves[b[2]],halves[b[3]]);
}
api("prepare") void prepare(U cpu){
 expand(book4,82944,65536);
 if(cpu)for(U i=0;i<36;i++)expand(book3[i],meta[7*(i/3)+4+i%3][0],4096);
}
// Decode one packed group and store expanded FP32 values.
static inline void expandGroup(float *d,const V *book,const float *lut,const B *sc,const B *si,U bits){
 V s=splat(lut[*sc]);U q[4];
 if(bits==4){
  const unsigned short *u=(const unsigned short*)si;
  q[0]=u[0];q[1]=u[1];q[2]=u[2];q[3]=u[3];
 }else{
  U l=si[0]|(si[1]<<8)|(si[2]<<16),h=si[3]|(si[4]<<8)|(si[5]<<16);
  q[0]=l&4095;q[1]=l>>12;q[2]=h&4095;q[3]=h>>12;
 }
 wasm_v128_store(d,mul(book[q[0]],s));
 wasm_v128_store(d+4,mul(book[q[1]],s));
 wasm_v128_store(d+8,mul(book[q[2]],s));
 wasm_v128_store(d+12,mul(book[q[3]],s));
}
// Exact IEEE-754 binary16 <-> binary32 conversions used by the lossy layout
// experiments. They are evaluated under the same parity gate as every layout;
// if parity fails the layout is rejected and not used.
static inline float bitsToFloat(U u){union{U u;float f;} v={u};return v.f;}
static inline float halfToFloat(unsigned short h){
 const U sign=(U)(h&0x8000u)<<16, exp=(h>>10)&31u, mant=h&1023u;
 if(exp==0){
  if(!mant)return bitsToFloat(sign);
  U e=113u,m=mant;
  while(!(m&1024u)){m<<=1;e--;}
  return bitsToFloat(sign|(e<<23)|((m&1023u)<<13));
 }
 if(exp==31)return bitsToFloat(sign|(255u<<23)|(mant<<13));
 return bitsToFloat(sign|((exp+112u)<<23)|(mant<<13));
}
static inline unsigned short floatToHalf(float f){
 union{U u;float f;} v={f};
 const U sign=(v.u>>16)&0x8000u,x=v.u&0x7fffffffu;
 if(x>=0x7f800000u)return (unsigned short)(sign|(x>0x7f800000u?0x7e00u:0x7c00u));
 if(x>=0x477ff000u)return (unsigned short)(sign|0x7c00u);
 if(x<0x33000000u)return (unsigned short)sign;
 if(x<0x38800000u){
  const U exp=(x>>23)&255u,mant=(x&0x7fffffu)|0x800000u,shift=126u-exp;
  U half=(mant+(1u<<(shift-1)))>>shift;
  if(half>1023u)half=1023u;
  return (unsigned short)(sign|half);
 }
 const U exp=(x>>23)&255u,mant=x&0x7fffffu;
 U he=exp-112u,hm=(mant+0x1000u)>>13;
 if(hm>=0x400u){hm=0;he++;}
 if(he>=31u)return (unsigned short)(sign|0x7c00u);
 return (unsigned short)(sign|(he<<10)|hm);
}
static void expandF16(U id,float *dst,U flags,U bits){
 const U *p=meta[id],dim=p[2],ch=p[3];
 const V *book=bits==4?book4:book3[(id/7)*3+id%7-4];
 const float *lut=(const float*)(model+p[1]);
 const B *scales=(const B*)(lut+256),*ids=scales+dim*ch/16;
 const U spc=dim/16,ipc=bits==4?dim/2:dim*3/8;
 unsigned short *out=(unsigned short*)dst;
 for(U c=0;c<ch;c++){
  const B *sc=scales+c*spc,*si=ids+c*ipc;
  unsigned short *d=out+c*dim;
  for(U j=0;j<dim;j+=16,sc++,si+=bits==4?8:6){
   float w[4] __attribute__((aligned(16)));
   expandGroup(w,book,lut,sc,si,bits);
   d[j]=floatToHalf(w[0]);d[j+1]=floatToHalf(w[1]);d[j+2]=floatToHalf(w[2]);d[j+3]=floatToHalf(w[3]);
  }
 }
}
static void expandI8(U id,B *dst,U flags,U bits){
 const U *p=meta[id],dim=p[2],ch=p[3];
 const V *book=bits==4?book4:book3[(id/7)*3+id%7-4];
 const float *lut=(const float*)(model+p[1]);
 const B *scales=(const B*)(lut+256),*ids=scales+dim*ch/16;
 const U spc=dim/16,ipc=bits==4?dim/2:dim*3/8;
 signed char *out=(signed char*)dst;
 float *qs=(float*)(dst+dim*ch);
 for(U c=0;c<ch;c++){
  const B *sc=scales+c*spc,*si=ids+c*ipc;
  float peak=0;
  for(U j=0;j<dim;j+=16,sc++,si+=bits==4?8:6){
   float w[4] __attribute__((aligned(16)));
   expandGroup(w,book,lut,sc,si,bits);
   for(U k=0;k<4;k++){float a=w[k]<0?-w[k]:w[k];if(a>peak)peak=a;}
  }
  const float scale=peak>0?peak/127.f:1.f;
  qs[c]=scale;
  signed char *d=out+c*dim;
  sc=scales+c*spc;si=ids+c*ipc;
  for(U j=0;j<dim;j+=16,sc++,si+=bits==4?8:6){
   float w[4] __attribute__((aligned(16)));
   expandGroup(w,book,lut,sc,si,bits);
   for(U k=0;k<4;k++){
    float q=w[k]/scale;int v=(int)(q+(q>=0?.5f:-.5f));
    if(v<-127)v=-127;if(v>127)v=127;
    d[j+k]=(signed char)v;
   }
  }
 }
}
api("prepare86") U prepare86(B *extra,U flags){
 layoutFlags=flags;extraBase=extra;extraUsed=0;layoutReady=1;
 for(U id=0;id<84;id++){preOffset[id]=V86_NONE;expOffset[id]=V86_NONE;}
 U cursor=0;
 for(U id=0;id<84;id++){
  const U *p=meta[id];
  if(!p[2]||!p[3])continue;
  if((flags&1)&&id%7>=4){preOffset[id]=cursor;cursor+=p[2]*p[3]/2;}
  if(useExpandFor(flags,id)){expOffset[id]=cursor;const int fmt=formatFor(flags,id);
   if(fmt==1)cursor+=p[2]*p[3]*2;
   else if(fmt==2)cursor+=p[2]*p[3]+p[3]*4;
   else cursor+=p[2]*p[3]*4;
  }
 }
 // Predecode packed 3-bit indices into four 12-bit indices per 16 weights.
 if(flags&1){
  for(U id=0;id<84;id++){
   if(id%7<4||preOffset[id]==V86_NONE)continue;
   const U *p=meta[id],dim=p[2],ch=p[3];
   const B *base=model+p[1];
   const B *ids=base+1024+dim*ch/16;
   unsigned short *dst=(unsigned short*)(extra+preOffset[id]);
   const U per=dim*3/8;
   for(U c=0;c<ch;c++){
    const B *s=ids+c*per;
    for(U j=0;j<dim/16;j++,s+=6,dst+=4){
     U l=s[0]|(s[1]<<8)|(s[2]<<16),h=s[3]|(s[4]<<8)|(s[5]<<16);
     dst[0]=l&4095;dst[1]=l>>12;dst[2]=h&4095;dst[3]=h>>12;
    }
   }
  }
 }
 // Expand selected matrices once, preserving book*scale in the chosen layout.
 if((flags>>4)&7){
  for(U id=0;id<84;id++){
   if(expOffset[id]==V86_NONE)continue;
   const U bits=id%7>=4?3:4;const U *p=meta[id],dim=p[2],ch=p[3];
   const int fmt=formatFor(flags,id);
   float *dst=(float*)(extra+expOffset[id]);
   if(fmt==1)expandF16(id,dst,flags,bits);
   else if(fmt==2)expandI8(id,extra+expOffset[id],flags,bits);
   else{
    const V *book=bits==4?book4:book3[(id/7)*3+id%7-4];
    const float *lut=(const float*)(model+p[1]);
    const B *scales=(const B*)(lut+256),*ids=scales+dim*ch/16;
    const U spc=dim/16,ipc=bits==4?dim/2:dim*3/8;
    for(U c=0;c<ch;c++){
     const B *sc=scales+c*spc,*si=ids+c*ipc;
     float *d=dst+c*dim;
     for(U j=0;j<dim;j+=16,sc++,si+=bits==4?8:6)expandGroup(d+j,book,lut,sc,si,bits);
    }
   }
  }
 }
 return cursor;
}
// Four independent SIMD accumulators in the original reduction order.
static inline __attribute__((always_inline)) float packedDotRaw(const float *src,const V *book,const float *lut,const B *scales,const B *ids,U dim,U bits){
 V a=splat(0),b=a,c=a,d=a;
 for(U j=0;j<dim;j+=16,ids+=2*bits){
  V s=splat(lut[*scales++]);
  U i0,i1,i2,i3;
  if(bits==4){
   const unsigned short *p=(const unsigned short*)ids;
   i0=p[0];i1=p[1];i2=p[2];i3=p[3];
  }else{
   U l=ids[0]|(ids[1]<<8)|(ids[2]<<16),h=ids[3]|(ids[4]<<8)|(ids[5]<<16);
   i0=l&4095;i1=l>>12;i2=h&4095;i3=h>>12;
  }
  a=add(a,mul(ld(src+j),mul(book[i0],s)));
  b=add(b,mul(ld(src+j+4),mul(book[i1],s)));
  c=add(c,mul(ld(src+j+8),mul(book[i2],s)));
  d=add(d,mul(ld(src+j+12),mul(book[i3],s)));
 }
 return sum(add(add(a,b),add(c,d)));
}
static inline __attribute__((always_inline)) float packedDot(const float *src,const V *book,const float *lut,const B *scales,const B *ids,U dim,U bits){
 cpuStats[3]++;
 return packedDotRaw(src,book,lut,scales,ids,dim,bits);
}
#ifdef V85_SHARED
static volatile int cancelFlag __attribute__((aligned(4)));
#define V85_CANCELLED() __atomic_load_n(&cancelFlag,__ATOMIC_RELAXED)
#else
#define V85_CANCELLED() 0
#endif
static inline float dotExpanded(const float *src,const float *w,U dim){
 V a=splat(0),b=a,c=a,d=a;
 for(U j=0;j<dim;j+=16){
  a=add(a,mul(ld(src+j),ld(w+j)));
  b=add(b,mul(ld(src+j+4),ld(w+j+4)));
  c=add(c,mul(ld(src+j+8),ld(w+j+8)));
  d=add(d,mul(ld(src+j+12),ld(w+j+12)));
 }
 return sum(add(add(a,b),add(c,d)));
}
static inline float predecodedDot(const float *src,const V *book,const float *lut,const B *scales,const unsigned short *q,U dim){
 V a=splat(0),b=a,c=a,d=a;
 for(U j=0;j<dim;j+=16,scales++,q+=4){
  V s=splat(lut[*scales]);
  a=add(a,mul(ld(src+j),mul(book[q[0]],s)));
  b=add(b,mul(ld(src+j+4),mul(book[q[1]],s)));
  c=add(c,mul(ld(src+j+8),mul(book[q[2]],s)));
  d=add(d,mul(ld(src+j+12),mul(book[q[3]],s)));
 }
 return sum(add(add(a,b),add(c,d)));
}
#ifdef V86_FIXED
#define DEF_DOT_EXPANDED(NAME,DIM) static inline float NAME(const float *src,const float *w){\
 V a=splat(0),b=a,c=a,d=a;\
 for(U j=0;j<DIM;j+=16){\
  a=add(a,mul(ld(src+j),ld(w+j)));b=add(b,mul(ld(src+j+4),ld(w+j+4)));\
  c=add(c,mul(ld(src+j+8),ld(w+j+8)));d=add(d,mul(ld(src+j+12),ld(w+j+12)));\
 }\
 return sum(add(add(a,b),add(c,d)));\
}
#define DEF_PREDECODED(NAME,DIM) static inline float NAME(const float *src,const V *book,const float *lut,const B *scales,const unsigned short *q){\
 V a=splat(0),b=a,c=a,d=a;\
 for(U j=0;j<DIM;j+=16,scales++,q+=4){\
  V s=splat(lut[*scales]);\
  a=add(a,mul(ld(src+j),mul(book[q[0]],s)));b=add(b,mul(ld(src+j+4),mul(book[q[1]],s)));\
  c=add(c,mul(ld(src+j+8),mul(book[q[2]],s)));d=add(d,mul(ld(src+j+12),mul(book[q[3]],s)));\
 }\
 return sum(add(add(a,b),add(c,d)));\
}
#define DEF_PACKED3(NAME,DIM) static inline float NAME(const float *src,const V *book,const float *lut,const B *scales,const B *ids){\
 V a=splat(0),b=a,c=a,d=a;\
 for(U j=0;j<DIM;j+=16,ids+=6){\
  V s=splat(lut[*scales++]);\
  U l=ids[0]|(ids[1]<<8)|(ids[2]<<16),h=ids[3]|(ids[4]<<8)|(ids[5]<<16);\
  a=add(a,mul(ld(src+j),mul(book[l&4095],s)));b=add(b,mul(ld(src+j+4),mul(book[l>>12],s)));\
  c=add(c,mul(ld(src+j+8),mul(book[h&4095],s)));d=add(d,mul(ld(src+j+12),mul(book[h>>12],s)));\
 }\
 return sum(add(add(a,b),add(c,d)));\
}
#define DEF_PACKED4(NAME,DIM) static inline float NAME(const float *src,const V *book,const float *lut,const B *scales,const B *ids){\
 V a=splat(0),b=a,c=a,d=a;\
 for(U j=0;j<DIM;j+=16,ids+=8){\
  V s=splat(lut[*scales++]);const unsigned short *p=(const unsigned short*)ids;\
  a=add(a,mul(ld(src+j),mul(book[p[0]],s)));b=add(b,mul(ld(src+j+4),mul(book[p[1]],s)));\
  c=add(c,mul(ld(src+j+8),mul(book[p[2]],s)));d=add(d,mul(ld(src+j+12),mul(book[p[3]],s)));\
 }\
 return sum(add(add(a,b),add(c,d)));\
}
DEF_DOT_EXPANDED(dotExpanded768,768)
DEF_DOT_EXPANDED(dotExpanded3072,3072)
DEF_PREDECODED(predecodedDot768,768)
DEF_PREDECODED(predecodedDot3072,3072)
DEF_PACKED3(packed3_768,768)
DEF_PACKED3(packed3_3072,3072)
DEF_PACKED4(packed4_768,768)
#endif
static inline V loadHalf4(const unsigned short *h){
 return wasm_f32x4_make(halfToFloat(h[0]),halfToFloat(h[1]),halfToFloat(h[2]),halfToFloat(h[3]));
}
static inline V loadI8x4(const signed char *q,float scale){
 return wasm_f32x4_make((float)q[0]*scale,(float)q[1]*scale,(float)q[2]*scale,(float)q[3]*scale);
}
static inline float dotF16(const float *src,const unsigned short *w,U dim){
 V a=splat(0),b=a,c=a,d=a;
 for(U j=0;j<dim;j+=16){
  a=add(a,mul(ld(src+j),loadHalf4(w+j)));
  b=add(b,mul(ld(src+j+4),loadHalf4(w+j+4)));
  c=add(c,mul(ld(src+j+8),loadHalf4(w+j+8)));
  d=add(d,mul(ld(src+j+12),loadHalf4(w+j+12)));
 }
 return sum(add(add(a,b),add(c,d)));
}
static inline float dotI8(const float *src,const signed char *q,float scale,U dim){
 V a=splat(0),b=a,c=a,d=a;
 for(U j=0;j<dim;j+=16){
  a=add(a,mul(ld(src+j),loadI8x4(q+j,scale)));
  b=add(b,mul(ld(src+j+4),loadI8x4(q+j+4,scale)));
  c=add(c,mul(ld(src+j+8),loadI8x4(q+j+8,scale)));
  d=add(d,mul(ld(src+j+12),loadI8x4(q+j+12,scale)));
 }
 return sum(add(add(a,b),add(c,d)));
}
// Compute output channels [cStart,cEnd) without changing their arithmetic order.
static void matRange(U id,U rows,float *src,float *dest,U cStart,U cEnd){
 const U bits=id%7>=4?3:4;const U *p=meta[id];U dim=p[2],ch=p[3];
 const V *book=bits==4?book4:book3[(id/7)*3+id%7-4];
 const float *lut=(const float *)(model+p[1]);
 const B *scales=(const B *)(lut+256),*ids=scales+dim*ch/16;
 const int expanded=layoutReady&&expOffset[id]!=V86_NONE;
 const int predecoded=layoutReady&&!expanded&&(layoutFlags&1)&&bits==3&&preOffset[id]!=V86_NONE;
 const U fmt=expanded?formatFor(layoutFlags,id):0;
 if(rows==1){
  if(expanded&&fmt==1){
   const unsigned short *h=(const unsigned short*)(extraBase+expOffset[id]);
   for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=dotF16(src,h+c*dim,dim);}
   return;
  }
  if(expanded&&fmt==2){
   const signed char *q=(const signed char*)(extraBase+expOffset[id]);
   const float *qs=(const float*)(extraBase+expOffset[id]+dim*ch);
   for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=dotI8(src,q+c*dim,qs[c],dim);}
   return;
  }
#ifdef V86_FIXED
  if(dim==768||dim==3072){
   if(expanded){
    const float *w=(const float*)(extraBase+expOffset[id]);
    for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=dim==768?dotExpanded768(src,w+c*dim):dotExpanded3072(src,w+c*dim);}
   }else if(predecoded){
    const unsigned short *q=(const unsigned short*)(extraBase+preOffset[id]);
    const U stride=dim/4;
    for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=dim==768?predecodedDot768(src,book,lut,scales+c*dim/16,q+c*stride):predecodedDot3072(src,book,lut,scales+c*dim/16,q+c*stride);}
   }else if(bits==3){
    for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=dim==768?packed3_768(src,book,lut,scales+c*dim/16,ids+c*dim*3/8):packed3_3072(src,book,lut,scales+c*dim/16,ids+c*dim*3/8);}
   }else{
    for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=packed4_768(src,book,lut,scales+c*dim/16,ids+c*dim/2);}
   }
   return;
  }
#endif
  if(expanded){
   const float *w=(const float*)(extraBase+expOffset[id]);
   for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=dotExpanded(src,w+c*dim,dim);}
  }else if(predecoded){
   const unsigned short *q=(const unsigned short*)(extraBase+preOffset[id]);
   const U stride=dim/4;
   for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=predecodedDot(src,book,lut,scales+c*dim/16,q+c*stride,dim);}
  }else if(bits==3){
   for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=packedDotRaw(src,book,lut,scales+c*dim/16,ids+c*dim*3/8,dim,3);}
  }else{
   for(U c=cStart;c<cEnd;c++){if(((c-cStart)&31)==0&&V85_CANCELLED())return;dest[c]=packedDotRaw(src,book,lut,scales+c*dim/16,ids+c*dim/2,dim,4);}
  }
  return;
 }
 scales+=cStart*dim/16;
 ids+=cStart*(bits==4?dim/2:dim*3/8);
 const float *expBase=expanded?(const float*)(extraBase+expOffset[id]):0;
 const unsigned short *preBase=predecoded?(const unsigned short*)(extraBase+preOffset[id]):0;
 const U preStride=dim/4;
 float w[3072];
 for(U c=cStart;c<cEnd;c++){
  if(((c-cStart)&31)==0&&V85_CANCELLED())return;
  const float *wc;
  if(expanded){
   if(fmt==1){
    const unsigned short *h=(const unsigned short*)(extraBase+expOffset[id])+c*dim;
    for(U j=0;j<dim;j++)w[j]=halfToFloat(h[j]);
    wc=w;
   }else if(fmt==2){
    const signed char *q=(const signed char*)(extraBase+expOffset[id])+c*dim;
    const float qs=((const float*)(extraBase+expOffset[id]+dim*ch))[c];
    for(U j=0;j<dim;j++)w[j]=(float)q[j]*qs;
    wc=w;
   }else wc=expBase+c*dim;
  }
  else if(predecoded){
   const unsigned short *q=preBase+c*preStride;
   for(U j=0;j<dim;j+=16,q+=4){
    V s=splat(lut[*scales++]);
    wasm_v128_store(w+j,mul(book[q[0]],s));
    wasm_v128_store(w+j+4,mul(book[q[1]],s));
    wasm_v128_store(w+j+8,mul(book[q[2]],s));
    wasm_v128_store(w+j+12,mul(book[q[3]],s));
   }
   wc=w;
  }else{
   for(U j=0;j<dim;j+=16){
    V s=splat(lut[*scales++]);
    if(bits==4){
     const unsigned short *code=(const unsigned short*)ids;
     for(U h=0;h<4;h++)wasm_v128_store(w+j+4*h,mul(book[code[h]],s));
     ids+=8;
    }else{
     for(U h=0;h<2;h++,ids+=3){
      U t=ids[0]|(ids[1]<<8)|(ids[2]<<16);
      wasm_v128_store(w+j+8*h,mul(book[t&4095],s));
      wasm_v128_store(w+j+8*h+4,mul(book[t>>12],s));
     }
    }
   }
   wc=w;
  }
  U i=0;
  for(;i+1<rows;i+=2){
   const float *r=src+i*dim,*t=r+dim;
   V a=splat(0),b=a,e=a,f=a,g=a,h=a,l=a,m=a;
   for(U j=0;j<dim;j+=16){
    V u=ld(wc+j);a=add(a,mul(ld(r+j),u));g=add(g,mul(ld(t+j),u));
    u=ld(wc+j+4);b=add(b,mul(ld(r+j+4),u));h=add(h,mul(ld(t+j+4),u));
    u=ld(wc+j+8);e=add(e,mul(ld(r+j+8),u));l=add(l,mul(ld(t+j+8),u));
    u=ld(wc+j+12);f=add(f,mul(ld(r+j+12),u));m=add(m,mul(ld(t+j+12),u));
   }
   dest[i*ch+c]=sum(add(add(a,b),add(e,f)));
   dest[(i+1)*ch+c]=sum(add(add(g,h),add(l,m)));
  }
  if(i<rows)dest[i*ch+c]=dot(src+i*dim,wc,dim);
 }
}
#ifdef V85_SHARED
// Shared-memory task queue. The coordinator computes one channel slice and
// waits in Atomics.wait through an imported host function while helpers finish.
extern int v85Wait(int *addr,int expected);
extern int v85Notify(int *addr,int count);
static volatile int taskSeq __attribute__((aligned(4)));
static volatile int taskDone __attribute__((aligned(4)));
static volatile int threadCount=1;
static U taskId,taskRows,taskSrc,taskDst;
api("setThreads") void setThreads(U n){__atomic_store_n(&threadCount,n?n:1,__ATOMIC_RELEASE);}
api("threads") U threads(){return (U)__atomic_load_n(&threadCount,__ATOMIC_ACQUIRE);}
api("cancelTasks") void cancelTasks(){
 __atomic_store_n(&cancelFlag,1,__ATOMIC_RELEASE);
 v85Notify((int*)&taskSeq,64);
 v85Notify((int*)&taskDone,64);
}
api("clearCancel") void clearCancel(){__atomic_store_n(&cancelFlag,0,__ATOMIC_RELEASE);}
static void computeTaskRange(U slot,U n){
 const U ch=meta[taskId][3];
 const U c0=(ch*slot)/n,c1=(ch*(slot+1))/n;
 if(c0<c1)matRange(taskId,taskRows,(float*)taskSrc,(float*)taskDst,c0,c1);
}
api("workerLoop") void workerLoop(U slot,U n){
 int seen=0;
 for(;;){
  int seq;
  for(;;){
   seq=__atomic_load_n(&taskSeq,__ATOMIC_ACQUIRE);
   if(seq!=seen)break;
   if(__atomic_load_n(&cancelFlag,__ATOMIC_ACQUIRE))return;
   v85Wait((int*)&taskSeq,seen);
  }
  if(seq<0)return;
  seen=seq;
  if(__atomic_load_n(&cancelFlag,__ATOMIC_ACQUIRE))return;
  computeTaskRange(slot,n);
  __atomic_add_fetch(&taskDone,1,__ATOMIC_ACQ_REL);
  v85Notify((int*)&taskDone,1);
  if(__atomic_load_n(&cancelFlag,__ATOMIC_ACQUIRE))return;
 }
}
#endif
static void mat(U id,U rows,float *src,float *dest){
  cpuStats[2]++;
 const U *p=meta[id],ch=p[3];
 if(rows==1)cpuStats[3]+=ch;
#ifdef V85_SHARED
 const U n=(U)__atomic_load_n(&threadCount,__ATOMIC_ACQUIRE);
 if(n>1){
  if(__atomic_load_n(&cancelFlag,__ATOMIC_ACQUIRE))return;
  taskId=id;taskRows=rows;taskSrc=(U)src;taskDst=(U)dest;
  __atomic_store_n(&taskDone,0,__ATOMIC_RELEASE);
  __atomic_add_fetch(&taskSeq,1,__ATOMIC_ACQ_REL);
  v85Notify((int*)&taskSeq,(int)n);
  computeTaskRange(0,n);
  for(;;){
   int done=__atomic_load_n(&taskDone,__ATOMIC_ACQUIRE);
   if(done>=(int)(n-1)||__atomic_load_n(&cancelFlag,__ATOMIC_ACQUIRE))break;
   v85Wait((int*)&taskDone,done);
  }
  return;
 }
#endif
 matRange(id,rows,src,dest,0,ch);
}
static void norm(float *a,float *b,float *w,U dim){
  float scale=1/__builtin_sqrtf(dot(a,a,dim)/dim+1e-6f);
  const V s=splat(scale);
  // Keep the scalar operation order: (a * scale) * weight.
  for(U i=0;i<dim;i+=4)wasm_v128_store(b+i,mul(mul(ld(a+i),s),ld(w+i)));
}
static void rope(float *a,U heads,U pos,float *w,float *cosines,float *sines){
  for(U h=0;h<heads;h++,a+=64){
    norm(a,a,w,64);
    for(U j=0;j<32;j+=4){
      V l=ld(a+j),r=ld(a+j+32),c=ld(cosines+j),s=ld(sines+j);
      wasm_v128_store(a+j,sub(mul(l,c),mul(r,s)));
      wasm_v128_store(a+j+32,add(mul(r,c),mul(l,s)));
    }
  }
}
api("forward") U forward(U rows,U start){
  cpuStats[0]++;cpuStats[1]+=rows;
 if(!rows||rows>T||start+rows>N)__builtin_trap();
 for(U j=0;j<32;j++){
  float freq=powf(10000.f,-(float)j/32.f);
  for(U i=0;i<rows;i++){float angle=(start+i)*freq;anglesC[i][j]=cosf(angle);anglesS[i][j]=sinf(angle);}
 }
 for(U layer=0;layer<12;layer++){
  float *w=(float*)model+layer*1664;
  U m=layer*7;
  for(U i=0;i<rows;i++)norm(x+i*H,z+i*H,w+128,H);
  // Last layer only needs the final query and output. Keep every KV row.
  const U first=layer==11?rows-1:0, live=rows-first;
  mat(m,live,z+first*H,q+first*H);mat(m+1,rows,z,k);mat(m+2,rows,z,v);
  for(U i=0;i<rows;i++){
   U pos=start+i;float *co=anglesC[i],*si=anglesS[i];
   if(i>=first)rope(q+i*H,12,pos,w,co,si);
   rope(k+i*256,4,pos,w+64,co,si);
   for(U j=0;j<256;j++){ck[layer][pos][j]=k[i*256+j];cv[layer][pos][j]=v[i*256+j];}
   if(i<first)continue;
   for(U h=0;h<12;h++){
    U off=h/3*64;float *d=out+i*H+h*64,peak=-1e30f,total=0;
     for(U t=0;t<=pos;t++){
      cpuStats[4]++;
      float a=dot(q+i*H+h*64,ck[layer][t]+off,64)*.125f;
     scores[t]=a;if(a>peak)peak=a;
    }
    for(U t=0;t<=pos;t++)total+=(scores[t]=expf(scores[t]-peak));
    for(U j=0;j<64;j++)d[j]=0;
    for(U t=0;t<=pos;t++){
     V r=splat(scores[t]/total);
     for(U j=0;j<64;j+=4)wasm_v128_store(d+j,add(ld(d+j),mul(r,ld(cv[layer][t]+off+j))));
    }
   }
  }
  float *active=x+first*H;
  mat(m+3,live,out+first*H,tmp);
  for(U j=0;j<live*H;j++)active[j]+=tmp[j];
  for(U i=0;i<live;i++)norm(active+i*H,z+i*H,w+896,H);
  mat(m+4,live,z,gate);mat(m+5,live,z,up);
  for(U j=0;j<live*3072;j++)gate[j]=gate[j]/(1+expf(-gate[j]))*up[j];
  mat(m+6,live,gate,tmp);
  for(U j=0;j<live*H;j++)active[j]+=tmp[j];
 }
 norm(x+(rows-1)*H,z,(float*)model+19968,H);
 return (U)z;
}
// Each channel has a 256-float scale table followed by scales and indices.
static void unpackrow(const B *base,U n,U row,float *dst){
 const float *lut=(const float*)base;
 const B *scales=base+1024;
 const unsigned short *ids=(const unsigned short*)(scales+n*48)+row*192;
 for(U j=0;j<192;j++){
  wasm_v128_store(dst+4*j,mul(splat(lut[scales[row*48+j/4]]),book4[ids[j]]));
 }
}
api("row") void row(const B *base,U n,U i,float *dst){cpuStats[5]++;unpackrow(base,n,i,dst);}
api("packedScores") void packedScores(float *a,const B *base,float *y,U n){
 const float *lut=(const float*)base;
 const B *scales=base+1024,*ids=scales+n*48;
 for(U i=0;i<n;i++)y[i]=packedDot(a,book4,lut,scales+i*48,ids+i*384,H,4);
}
