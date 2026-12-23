// One shared quantized activation buffer per session.
// VieNeu B Compact acoustic layer. All offsets in the parameter buffer are words.
// A single submission handles all 16 codebooks. The first two tokens share
// dynamic activation quantization, as in the original cached ONNX graph.
const acousticBindings=`
@group(0) @binding(0) var<storage,read> w:array<u32>;
@group(0) @binding(1) var<storage,read_write> a:array<f32>;
@group(0) @binding(2) var<storage,read> p:array<u32>;
@group(0) @binding(3) var<storage,read> head:array<u32>;
@group(0) @binding(4) var<storage,read> book:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> packedX:array<u32>;
fn wt(i:u32)->f32{return bitcast<f32>(w[i]);}
`;
const acousticShader=`${acousticBindings}
fn embed4(base:u32,row:u32,n:u32,j:u32)->vec4f{
 let t=row*192u+j;
 let sc=(head[base+256u+t/16u]>>((t/4u%4u)*8u))&255u;
 let idx=(head[base+256u+n*12u+t/2u]>>(16u*(j%2u)))&65535u;
 return book[idx]*bitcast<f32>(head[base+sc]);
}
@compute @workgroup_size(64)
fn inputToken(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;let t=p[0]+i/192u;let j=i%192u;
 var v=vec4f(0);
 if(t==0u){let b=4u*j;v=vec4f(a[b],a[b+1],a[b+2],a[b+3]);}
 else if(t==1u){v=embed4(0u,5u,419u,j);}
 else{v=embed4(p[2],u32(a[60000u+t-2u]),1024u,j);}
 for(var l=0u;l<4u;l++){a[1000u+i*4u+l]=v[l]+wt(p[3]+768u*t+4u*j+l);}
}
var<workgroup> lo:array<f32,64>;
var<workgroup> hi:array<f32,64>;

// Combine the two row RMS normalizations and dynamic activation quantization
// into one workgroup. Preserve the original joint scale for the first two rows.
@compute @workgroup_size(64)
fn normQuant(@builtin(local_invocation_index) i:u32){
 let n=768u;let rows=p[3];
 var sum1=0.f;var sum2=0.f;
 for(var j=i;j<n;j+=64u){
  let v=a[p[0]+j];sum1+=v*v;
  if(rows==2u){let z=a[p[0]+n+j];sum2+=z*z;}
 }
 lo[i]=sum1;hi[i]=sum2;workgroupBarrier();
 for(var s=32u;s>0u;s>>=1u){
  if(i<s){lo[i]+=lo[i+s];hi[i]+=hi[i+s];}workgroupBarrier();
 }
 let f1=inverseSqrt(lo[0]/768.f+1e-6);
 let f2=inverseSqrt(hi[0]/768.f+1e-6);
 workgroupBarrier();
 var mn=0.f;var mx=0.f;
 for(var j=i;j<n*rows;j+=64u){
  let v=a[p[0]+j]*select(f1,f2,j>=n)*wt(p[2]+j%n);
  a[p[1]+j]=v;mn=min(mn,v);mx=max(mx,v);
 }
 lo[i]=mn;hi[i]=mx;workgroupBarrier();storageBarrier();
 for(var s=32u;s>0u;s>>=1u){
  if(i<s){lo[i]=min(lo[i],lo[i+s]);hi[i]=max(hi[i],hi[i+s]);}workgroupBarrier();
 }
 let scale=max((hi[0]-lo[0])/255.f,1e-20);
 let zero=clamp(round(-lo[0]/scale),0.f,255.f);
 if(i==0u){a[59998]=scale;a[59999]=128.f-zero;}
 for(var j=i;j<n*rows/4u;j+=64u){
  let b=p[1]+j*4u;
  let z=vec4f(a[b],a[b+1],a[b+2],a[b+3]);
  let q=clamp(round(z/scale)+vec4f(zero-128.f),vec4f(-128),vec4f(127));
  packedX[j]=pack4xI8(vec4i(q));
 }
}
// One dispatch for query and key normalization and the value cache update.
@compute @workgroup_size(64)
fn qkvPost(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let kind=g.x/8u;let h=g.x%8u;let row=g.y;let b=4000u+row*2304u+kind*768u+h*96u;
 let cacheRow=p[0]+row;let dst=select(b,select(30000u,44000u,kind==2u)+cacheRow*768u+h*96u,kind!=0u);
 if(kind==2u){
  for(var j=i;j<96u;j+=64u){a[dst+j]=a[b+j];}
  return;
 }
 var r=0.f;for(var j=i;j<96u;j+=64u){let v=a[b+j];r+=v*v;}
 lo[i]=r;workgroupBarrier();
 for(var s=32u;s>0u;s>>=1u){if(i<s){lo[i]+=lo[i+s];}workgroupBarrier();}
 let f=inverseSqrt(lo[0]/96.f+1e-6);let wtBase=select(p[1],p[2],kind==1u);
 for(var j=i;j<96u;j+=64u){a[dst+j]=a[b+j]*f*wt(wtBase+j);}
}
var<workgroup> dotSums:array<i32,64>;
fn tiledMat(i:u32,g:vec3u,cols:u32){
 let c=g.x*cols+i%cols;let lane=i/cols;let lanes=64u/cols;
 let n=p[1];let k=p[0]/4u;let code=p[2]+c;let input=g.y*k;
 var total=0i;
 for(var j=lane;j<k;j+=lanes){total+=dot4I8Packed(packedX[input+j],w[code+j*n]);}
 dotSums[i]=total;workgroupBarrier();
 for(var stride=32u;stride>=cols;stride>>=1u){
  if(i<stride){dotSums[i]+=dotSums[i+stride];}workgroupBarrier();
 }
 if(i<cols){
  let y=f32(dotSums[i]+i32(a[59999])*bitcast<i32>(w[p[3]+n+c]))*(a[59998]*wt(p[3]+c));
  let dst=p[4]+g.y*p[5]+c;
  if(p[6]>0u){a[dst]+=y;}else{a[dst]=y;}
 }
}
@compute @workgroup_size(64)
fn mat4(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledMat(i,g,4u);}
@compute @workgroup_size(64)
fn mat8(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledMat(i,g,8u);}
@compute @workgroup_size(64)
fn mat16(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledMat(i,g,16u);}


// Gate and up projections share the quantized input and workgroup reduction.
var<workgroup> gateSums:array<i32,64>;
fn tiledGate(i:u32,g:vec3u,cols:u32){
 let c=g.x*cols+i%cols;let lane=i/cols;let lanes=64u/cols;
 let n=p[1];let k=p[0]/4u;let input=g.y*k;
 var acc=0i;var acc2=0i;
 for(var j=lane;j<k;j+=lanes){
  let x=packedX[input+j];let widx=c+j*n;
  acc+=dot4I8Packed(x,w[p[2]+widx]);acc2+=dot4I8Packed(x,w[p[6]+widx]);
 }
 dotSums[i]=acc;gateSums[i]=acc2;workgroupBarrier();
 for(var stride=32u;stride>=cols;stride>>=1u){
  if(i<stride){dotSums[i]+=dotSums[i+stride];gateSums[i]+=gateSums[i+stride];}workgroupBarrier();
 }
 if(i<cols){
  let z=i32(a[59999]);let scale=a[59998];
  let gate=f32(dotSums[i]+z*bitcast<i32>(w[p[3]+n+c]))*(scale*wt(p[3]+c));
  let up=f32(gateSums[i]+z*bitcast<i32>(w[p[7]+n+c]))*(scale*wt(p[7]+c));
  let dst=g.y*n+c;
  if(p[9]!=0u){a[p[4]+dst]=gate*(1.f/(1.f+exp(-gate)))*up;}
  else{a[p[4]+dst]=gate;a[p[8]+dst]=up;}
 }
}
@compute @workgroup_size(64)
fn gate4(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledGate(i,g,4u);}
@compute @workgroup_size(64)
fn gate8(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledGate(i,g,8u);}
@compute @workgroup_size(64)
fn gate16(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledGate(i,g,16u);}

@compute @workgroup_size(64)
fn norm(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let n=p[4];let b=p[0]+g.x*n;let dst=p[1]+g.x*n;
 var r=0.f;
 for(var j=i;j<n;j+=64u){let v=a[b+j];r+=v*v;}
 lo[i]=r;workgroupBarrier();
 for(var s=32u;s>0u;s>>=1u){if(i<s){lo[i]+=lo[i+s];}workgroupBarrier();}
 let f=inverseSqrt(lo[0]/f32(n)+1e-6);
 for(var j=i;j<n;j+=64u){a[dst+j]=a[b+j]*f*wt(p[2]+j);}
}
@compute @workgroup_size(64)
fn quant(@builtin(local_invocation_index) i:u32){
 var mn=0.f;var mx=0.f;
 for(var j=i;j<p[1];j+=64u){
  var v=a[p[0]+j];
  if(p[2]!=0u){v=v*(1.f/(1.f+exp(-v)))*a[p[2]+j];a[p[0]+j]=v;}
  mn=min(mn,v);mx=max(mx,v);
 }
 lo[i]=mn;hi[i]=mx;workgroupBarrier();storageBarrier();
 for(var s=32u;s>0u;s>>=1u){
  if(i<s){lo[i]=min(lo[i],lo[i+s]);hi[i]=max(hi[i],hi[i+s]);}workgroupBarrier();
 }
 let scale=max((hi[0]-lo[0])/255.f,1e-20);
 let zero=clamp(round(-lo[0]/scale),0.f,255.f);
 if(i==0u){a[59998]=scale;a[59999]=128.f-zero;}
 for(var j=i;j<p[1]/4u;j+=64u){
  let b=p[0]+j*4u;
  let z=vec4f(a[b],a[b+1],a[b+2],a[b+3]);
  let q=clamp(round(z/scale)+vec4f(zero-128.f),vec4f(-128),vec4f(127));
  packedX[j]=pack4xI8(vec4i(q));
 }
}
@compute @workgroup_size(64)
fn mat(@builtin(global_invocation_id) g:vec3u){
 let c=g.x;let n=p[1];let k=p[0]/4u;
 let code=p[2]+c;let input=g.y*k;
 var total=0i;
 for(var j=0u;j<k;j++){total+=dot4I8Packed(packedX[input+j],w[code+j*n]);}
 let y=f32(total+i32(a[59999])*bitcast<i32>(w[p[3]+n+c]))*(a[59998]*wt(p[3]+c));
 let dst=p[4]+g.y*p[5]+c;
 if(p[6]>0u){a[dst]+=y;}else{a[dst]=y;}
}
@compute @workgroup_size(64)
fn kv(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;
 a[44000u+p[0]*768u+i]=a[5536u+(i/768u)*2304u+i%768u];
}
@compute @workgroup_size(32)
fn att(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let h=g.x*96u;let row=g.y;let last=p[0]+row;
 let q=4000u+row*2304u+h;
 if(i<=last){
  var v=0.f;
  for(var j=0u;j<96u;j++){v+=a[q+j]*a[30000u+i*768u+h+j];}
  lo[i]=v*0.1020620726;
 }
 workgroupBarrier();
 var mx=lo[0];for(var j=1u;j<=last;j++){mx=max(mx,lo[j]);}
 var den=0.f;var y=vec3f(0);
 for(var j=0u;j<=last;j++){
  let f=exp(lo[j]-mx);den+=f;
  let b=44000u+j*768u+h+i;
  y+=vec3f(a[b],a[b+32],a[b+64])*f;
 }
 for(var j=0u;j<3u;j++){a[9000u+row*768u+h+i+j*32u]=y[j]/den;}
}
@compute @workgroup_size(32)
fn attShared(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 let h=g.x*96u;let row=g.y;let last=p[0]+row;
 let q=4000u+row*2304u+h;
 if(i<=last){
  var v=0.f;
  for(var j=0u;j<96u;j++){v+=a[q+j]*a[30000u+i*768u+h+j];}
  lo[i]=v*0.1020620726;
 }
 workgroupBarrier();
 var mx=lo[0];for(var j=1u;j<=last;j++){mx=max(mx,lo[j]);}
 if(i<=last){hi[i]=exp(lo[i]-mx);}
 workgroupBarrier();
 var den=0.f;var y=vec3f(0);
 for(var j=0u;j<=last;j++){
  let f=hi[j];den+=f;
  let b=44000u+j*768u+h+i;
  y+=vec3f(a[b],a[b+32],a[b+64])*f;
 }
 for(var j=0u;j<3u;j++){a[9000u+row*768u+h+i+j*32u]=y[j]/den;}
}
@compute @workgroup_size(64)
fn score(@builtin(global_invocation_id) g:vec3u){
 let c=g.x;if(c>=p[1]){return;}
 var s=vec4f(0);var t=s;var u=s;var v=s;
 for(var j=0u;j<192u;j+=4u){
  let x=p[2]+4u*j;
  s+=embed4(p[0],c,p[1],j)*vec4f(a[x],a[x+1],a[x+2],a[x+3]);
  t+=embed4(p[0],c,p[1],j+1u)*vec4f(a[x+4],a[x+5],a[x+6],a[x+7]);
  u+=embed4(p[0],c,p[1],j+2u)*vec4f(a[x+8],a[x+9],a[x+10],a[x+11]);
  v+=embed4(p[0],c,p[1],j+3u)*vec4f(a[x+12],a[x+13],a[x+14],a[x+15]);
 }
 let r=(s+t)+(u+v);var z=(r.x+r.y)+(r.z+r.w);
 if(p[1]==1024u){
  for(var j=0u;j<64u;j++){if(a[61000u+p[3]*64u+j]==f32(c)){z=select(z/1.2,z*1.2,z<0);break;}}
 }
 a[20000u+c]=z;
}

// Cache the current hidden vector in shared memory and decode each 16-weight
// block with one scale load and two packed-ID loads.
var<workgroup> scoreX:array<vec4f,192>;
@compute @workgroup_size(64)
fn scoreFast(@builtin(local_invocation_index) i:u32,@builtin(global_invocation_id) g:vec3u){
 for(var j=i;j<192u;j+=64u){
  let x=p[2]+j*4u;scoreX[j]=vec4f(a[x],a[x+1],a[x+2],a[x+3]);
 }
 workgroupBarrier();
 let c=g.x;let n=p[1];if(c>=n){return;}
 let base=p[0];let sb=base+256u+c*12u;let ib=base+256u+n*12u+c*96u;
 var s=vec4f(0);var t=s;var u=s;var v=s;
 for(var j=0u;j<192u;j+=4u){
  let scaleID=(head[sb+j/16u]>>(8u*(j/4u%4u)))&255u;
  let scale=bitcast<f32>(head[base+scaleID]);let ids1=head[ib+j/2u];let ids2=head[ib+j/2u+1u];
  s+=(book[ids1&65535u]*scale)*scoreX[j];
  t+=(book[ids1>>16u]*scale)*scoreX[j+1u];
  u+=(book[ids2&65535u]*scale)*scoreX[j+2u];
  v+=(book[ids2>>16u]*scale)*scoreX[j+3u];
 }
 let r=(s+t)+(u+v);var z=(r.x+r.y)+(r.z+r.w);
 if(n==1024u){
  let mask=packedX[1024u+p[3]*32u+c/32u];
  if((mask&(1u<<(c%32u)))!=0u){z=select(z/1.2,z*1.2,z<0);}
 }
 a[20000u+c]=z;
}

// Transposed head layout: within each block of 64 rows, adjacent lanes read
// adjacent scale and code words. The last text block has only 35 rows.
fn headStride(n:u32,c:u32)->u32{return min(64u,n-(c/64u)*64u);}
fn headWord(n:u32,c:u32,k:u32,j:u32)->u32{
 let b=(c/64u)*64u;
 return b*k+(c-b)+j*headStride(n,c);
}
fn embedTile(base:u32,c:u32,n:u32,j:u32)->vec4f{
 let sc=(head[base+256u+headWord(n,c,12u,j/16u)]>>(8u*(j/4u%4u)))&255u;
 let idx=(head[base+256u+n*12u+headWord(n,c,96u,j/2u)]>>(16u*(j%2u)))&65535u;
 return book[idx]*bitcast<f32>(head[base+sc]);
}
fn penalize(c:u32,n:u32,z:f32)->f32{
 if(n==1024u){
  let mask=packedX[1024u+p[3]*32u+c/32u];
  if((mask&(1u<<(c%32u)))!=0u){return select(z/1.2,z*1.2,z<0);}
 }
 return z;
}
@compute @workgroup_size(64)
fn scoreTile(@builtin(local_invocation_index) i:u32,@builtin(global_invocation_id) g:vec3u){
 for(var j=i;j<192u;j+=64u){
  let x=p[2]+j*4u;scoreX[j]=vec4f(a[x],a[x+1],a[x+2],a[x+3]);
 }
 workgroupBarrier();
 let c=g.x;let n=p[1];if(c>=n){return;}
 let base=p[0];let sb=base+256u+headWord(n,c,12u,0u);let ib=base+256u+n*12u+headWord(n,c,96u,0u);
 let stride=headStride(n,c);
 var s=vec4f(0);var t=s;var u=s;var v=s;
 for(var j=0u;j<192u;j+=4u){
  let scaleID=(head[sb+(j/16u)*stride]>>(8u*(j/4u%4u)))&255u;
  let scale=bitcast<f32>(head[base+scaleID]);let ids1=head[ib+(j/2u)*stride];let ids2=head[ib+(j/2u+1u)*stride];
  s+=(book[ids1&65535u]*scale)*scoreX[j];
  t+=(book[ids1>>16u]*scale)*scoreX[j+1u];
  u+=(book[ids2&65535u]*scale)*scoreX[j+2u];
  v+=(book[ids2>>16u]*scale)*scoreX[j+3u];
 }
 let r=(s+t)+(u+v);a[20000u+c]=penalize(c,n,(r.x+r.y)+(r.z+r.w));
}
// Each of four lanes accumulates one original vec4 sum in the same order.
// Combine the four lanes with the original FP32 reduction tree.
var<workgroup> scorePartial:array<vec4f,64>;
@compute @workgroup_size(64)
fn score16(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 for(var j=i;j<192u;j+=64u){
  let x=p[2]+j*4u;scoreX[j]=vec4f(a[x],a[x+1],a[x+2],a[x+3]);
 }
 workgroupBarrier();
 let c=g.x*16u+i%16u;let lane=i/16u;let n=p[1];
 var sum=vec4f(0);
 if(c<n){
  let base=p[0];let sb=base+256u+headWord(n,c,12u,0u);let ib=base+256u+n*12u+headWord(n,c,96u,0u);
  let stride=headStride(n,c);
  for(var j=lane;j<192u;j+=4u){
   let sc=(head[sb+(j/16u)*stride]>>(8u*(j/4u%4u)))&255u;
   let id=(head[ib+(j/2u)*stride]>>(16u*(j%2u)))&65535u;
   sum+=(book[id]*bitcast<f32>(head[base+sc]))*scoreX[j];
  }
 }
 scorePartial[i]=sum;workgroupBarrier();
 if(i<16u&&c<n){let r=(scorePartial[i]+scorePartial[i+16u])+(scorePartial[i+32u]+scorePartial[i+48u]);a[20000u+c]=penalize(c,n,(r.x+r.y)+(r.z+r.w));}
}

@compute @workgroup_size(1)
fn sample(){
 if(p[1]==419u){
  var end=1.f;
  for(var j=0u;j<419u;j++){if(a[20000u+j]>a[20006]){end=0.f;}}
  a[60016]=end;return;
 }
 var ids:array<u32,25>;var best:array<f32,25>;
 for(var i=0u;i<25u;i++){best[i]=-1e30;}
 for(var i=0u;i<1024u;i++){
  let z=a[20000u+i];if(z<=best[24]){continue;}
  var j=24u;while(j>0u&&z>best[j-1u]){best[j]=best[j-1u];ids[j]=ids[j-1u];j--;}
  best[j]=z;ids[j]=i;
 }
 var total=0.f;let top=best[0];
 for(var i=0u;i<25u;i++){best[i]=exp((best[i]-top)/a[60116]);total+=best[i];}
 var k=0u;var sum=0.f;
 while(k<25u&&sum<total*0.95){sum+=best[k];k++;}
 var r=a[60100u+p[0]]*sum;var id=ids[k-1u];
 for(var j=0u;j<k;j++){r-=best[j];if(r<=0.f){id=ids[j];break;}}
 a[60000u+p[0]]=f32(id);
}

// Sort 16 contiguous logits per lane, then merge the top 25 from each
// adjacent run. Equal scores keep the lower token ID.
var<workgroup> merge0:array<vec2u,1024>;
var<workgroup> merge1:array<vec2u,1024>;
fn ahead(a:vec2u,b:vec2u)->bool{
 let x=bitcast<f32>(a.x);let y=bitcast<f32>(b.x);
 return x>y||(x==y&&a.y<b.y);
}
fn readMerge(i:u32,side:bool)->vec2u{
 if(side){return merge1[i];}return merge0[i];
}
@compute @workgroup_size(64)
fn sampleMerge(@builtin(local_invocation_index) i:u32){
 var local:array<vec2u,16>;
 for(var j=0u;j<16u;j++){
  let id=i*16u+j;let item=vec2u(bitcast<u32>(a[20000u+id]),id);
  var k=j;
  while(k>0u&&ahead(item,local[k-1u])){local[k]=local[k-1u];k--;}
  local[k]=item;
 }
 for(var j=0u;j<16u;j++){merge0[i*16u+j]=local[j];}
 workgroupBarrier();
 var side=false;
 for(var size=1u;size<64u;size*=2u){
  if(i<64u/(size*2u)){
   let base=i*size*32u;let right=base+size*16u;let count=min(25u,size*16u);let limit=min(25u,2u*count);
   var l=0u;var r=0u;
   for(var j=0u;j<limit;j++){
    var item=vec2u(0);
    if(l==count){item=readMerge(right+r,side);r++;}
    else if(r==count){item=readMerge(base+l,side);l++;}
    else{
     let x=readMerge(base+l,side);let y=readMerge(right+r,side);
     if(ahead(x,y)){item=x;l++;}else{item=y;r++;}
    }
    if(side){merge0[base+j]=item;}else{merge1[base+j]=item;}
   }
  }
  workgroupBarrier();side=!side;
 }
 if(i==0u){
  var best:array<f32,25>;var total=0.f;let top=bitcast<f32>(merge0[0].x);
  for(var j=0u;j<25u;j++){best[j]=exp((bitcast<f32>(merge0[j].x)-top)/a[60116]);total+=best[j];}
  var k=0u;var sum=0.f;while(k<25u&&sum<total*0.95){sum+=best[k];k++;}
  var r=a[60100u+p[0]]*sum;var id=merge0[k-1u].y;
  for(var j=0u;j<k;j++){r-=best[j];if(r<=0.f){id=merge0[j].y;break;}}
  a[60000u+p[0]]=f32(id);
 }
}
@compute @workgroup_size(64)
fn feedback(@builtin(global_invocation_id) g:vec3u){
 let j=g.x;
 if(j<192u){
  var v=embedTile(0u,5u,419u,j);
  for(var ch=0u;ch<16u;ch++){
   let base=256u+419u*108u+ch*(256u+1024u*108u);
   v+=embedTile(base,u32(a[60000u+ch]),1024u,j);
  }
  for(var k=0u;k<4u;k++){a[4u*j+k]=v[k]+a[63000u+4u*j+k];}
 }
 if(j<16u){
  let slot=u32(a[60117])%64u;
  let id=u32(a[60000u+j]);let off=61000u+j*64u;
  a[off+slot]=f32(id);
  let count=min(64u,u32(a[60117])+1u);
  for(var k=0u;k<32u;k++){packedX[1024u+j*32u+k]=0u;}
  for(var k=0u;k<count;k++){
   let c=u32(a[off+k]);packedX[1024u+j*32u+c/32u]|=1u<<(c%32u);
  }
 }
}
`;
class AcousticGPU{
  async init(variant="serial",shared=null,splitNorm=false){
  this.variant=variant;const fused=variant!=="serial";const cols=variant.startsWith("tile4")?4:variant.startsWith("tile8")?8:variant.startsWith("tile16")?16:64;
  const gate=variant.includes('-gate')||variant.includes('-act')||variant.includes('-layout')||variant.includes('-score')||variant.includes('-merge');
  const activation=gate&&!variant.includes('-gate'),transposed=variant.includes('-layout')||variant.includes('-score')||variant.includes('-merge');
  const scoreWide=variant.includes('-score')||variant.includes('-merge'),merge=variant.includes('-merge');
  this.shared=shared;this.ownsDevice=!shared;this.buffers=[];
  let d;
  if(shared){d=this.d=shared.d;this.info={vendor:shared.info.vendor,architecture:shared.info.architecture};}
  else{
   const ad=await navigator.gpu.requestAdapter(document.getElementById('power').value?{powerPreference:document.getElementById('power').value}:{});
   if(!ad)throw Error('No WebGPU adapter');
   this.info={vendor:ad.info.vendor,architecture:ad.info.architecture};d=this.d=await ad.requestDevice({requiredFeatures:ad.features.has('timestamp-query')?['timestamp-query']:[]});
   d.lost.then(()=>this.error='Acoustic GPU device lost');
  }
  this.onError=e=>this.error=e.error.message;d.addEventListener('uncapturederror',this.onError);
  let shader=acousticShader;
  if(transposed)shader=shader.replaceAll('v=embed4(', 'v=embedTile(');
  if(variant.endsWith('-int')){
   const fn=`fn preciseScale(mx:f32,mn:f32)->f32{
    let r=mx-mn;let u=bitcast<u32>(r);let e=i32((u>>23u)&255u);
    if(e<9||e>=255){return r/255.f;}
    let m=(u&8388607u)|8388608u;var n=m<<8u;var ex=e-8;
    if(n/255u>=16777216u){n=m<<7u;ex=e-7;}
    var q=n/255u;if(n%255u>=128u){q++;}
    if(q>=16777216u){q>>=1u;ex++;}
    return bitcast<f32>((u32(ex)<<23u)|(q&8388607u));
   }`;
   shader=fn+shader.replaceAll("(hi[0]-lo[0])/255.f","preciseScale(hi[0],lo[0])");
  }else if(variant.endsWith('-comp')){
   const fn=`fn preciseScale(mx:f32,mn:f32)->f32{
    let x=mx;let y=-mn;let r=x+y;let z=r-x;let err=(x-(r-z))+(y-z);
    let q=r*0.00392156862745098;
    return q+(fma(-q,255.f,r)+err)*0.00392156862745098;
   }`;
   shader=fn+shader.replaceAll("(hi[0]-lo[0])/255.f","preciseScale(hi[0],lo[0])");
  }
   this.acousticSource=shader;
   const mod=d.createShaderModule({code:shader});
  const errs=(await mod.getCompilationInfo()).messages.filter(m=>m.type==='error');
  if(errs.length)throw Error(errs.map(e=>e.lineNum+' '+e.message).join(' '));
   this.layoutEntries=[0,1,2,3,4,5].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:[1,5].includes(binding)?'storage':'read-only-storage',hasDynamicOffset:binding===2}}));
   const layout=d.createBindGroupLayout({entries:this.layoutEntries});
  const pl=d.createPipelineLayout({bindGroupLayouts:[layout]});this.pipes={};this.feedbackLayout=pl;this.feedbackModule=mod;
   await Promise.all(['inputToken','norm','quant','mat','kv','att','score','sample','normQuant','qkvPost','mat4','mat8','mat16','scoreFast',...(gate?['gate'+cols]:[]),...(transposed?[scoreWide?'score16':'scoreTile']:[]),...(merge?['sampleMerge']:[])].map(async entryPoint=>this.pipes[entryPoint]=await d.createComputePipelineAsync({layout:pl,compute:{module:mod,entryPoint}})));
  const raw=(await bytes('acoustic'))[1];
  if(raw.length!==7207223)throw Error('Expected SuperLite B acoustic weights');
  const data=new Uint32Array(1900000);let cursor=0;
  const put=(at,n)=>{const i=cursor;data.set(new Uint32Array(raw.slice(at,at+4*n).buffer),cursor);cursor+=n;return i};
  const pos=put(412,17*768),n1=put(70524,768),qn=put(73639,96),kn=put(74064,96),n2=put(74484,768),nf=put(77590,768);
  const mats=[[768,2304,92303,80675],[768,768,1865734,1861786],[768,2048,2465917,2455569],[768,2048,4049140,4038792],[2048,768,5625963,5622015]].map(([k,n,off,sc])=>{
   const s=put(sc,n),sum=cursor;cursor+=n;const code=cursor;
   const a=new Int8Array(raw.buffer,off,k*n);
   for(let i=0;i<k*n;i+=4*n)for(let c=0;c<n;c++){
    const j=i+c;data[cursor++]=(a[j]&255)|((a[j+n]&255)<<8)|((a[j+2*n]&255)<<16)|(a[j+3*n]<<24);
    data[sum+c]+=a[j]+a[j+n]+a[j+2*n]+a[j+3*n]
   }
   return [k,n,code,s]
  });
  const ops=this.ops=[],params=new Uint32Array(400*64);
  const job=(name,x,y,...args)=>{params.set(args,ops.length*64);ops.push([name,x,y])};
  const block=ch=>ch<0?0:256+419*108+ch*(256+1024*108);
   for(let ch=0;ch<16;ch++){
   const r=ch?1:2,t=ch?ch+1:0;
    const mat=(id,dst,stride,add=0)=>job(cols===64?'mat':'mat'+cols,mats[id][1]/cols,r,...mats[id],dst,stride,add);
   const norm=(src,dst,weight)=>job('norm',r,1,src,dst,weight,0,768);
   const quant=(src,k,up=0)=>job('quant',1,1,src,k*r,up);
    job('inputToken',r*3,1,t,r,block(ch-1),pos,n1);
    if(fused&&!splitNorm)job('normQuant',1,1,1000,11000,n1,r);else{norm(1000,11000,n1);quant(11000,768)}mat(0,4000,2304);
   if(fused)job('qkvPost',24,r,t,qn,kn);else{for(let i=0;i<r;i++){
    job('norm',8,1,4000+i*2304,4000+i*2304,qn,0,96);
    job('norm',8,1,4768+i*2304,30000+(t+i)*768,kn,0,96);
   }
   job('kv',r*12,1,t);}job('att',8,r,t);quant(9000,768);mat(1,1000,768,1);
    if(fused&&!splitNorm)job('normQuant',1,1,1000,11000,n2,r);else{norm(1000,11000,n2);quant(11000,768)}if(gate)job('gate'+cols,mats[2][1]/cols,r,...mats[2],14000,2048,mats[3][2],mats[3][3],22000,activation?1:0);
   else{mat(2,14000,2048);mat(3,22000,2048);}
   quant(14000,2048,activation?0:22000);mat(4,1000,768,1);norm(1000,11000,nf);
   const proj=transposed?(scoreWide?'score16':'scoreTile'):fused?'scoreFast':'score',width=scoreWide?16:64;
   if(!ch){job(proj,Math.ceil(419/width),1,0,419,11000,0);job('sample',1,1,0,419)}
    job(proj,1024/width,1,block(ch),1024,11000+(r-1)*768,ch);job(merge?'sampleMerge':'sample',1,1,ch,1024);
   }
   this.fullRange63=[{start:0,end:ops.length}];
  const buf=(size,src)=>{const b=d.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});this.buffers.push(b);if(src)d.queue.writeBuffer(b,0,src);return b};
  const half=new Uint16Array(api.memory.buffer,weightsBase+82944,262144);
  const table=Float32Array.from(half,h=>(h&32768?-1:1)*(h%32768<1024?h%1024*2**-24:(1+h%1024/1024)*2**((h>>10&31)-15)));
  let headData=new Uint8Array(api.memory.buffer,heads,7276304);
  if(transposed){
   const words=new Uint32Array(headData.slice().buffer);
   const stripe=(start,n,k)=>{
    for(let b=0;b<n;b+=64){const width=Math.min(64,n-b),offset=start+b*k,tile=words.slice(offset,offset+width*k);for(let i=0;i<width;i++)for(let j=0;j<k;j++)words[offset+j*width+i]=tile[i*k+j]}
   };
   for(let ch=-1;ch<16;ch++){const n=ch<0?419:1024,base=block(ch)+256;stripe(base,n,12);stripe(base+n*12,n,96)}
   headData=new Uint8Array(words.buffer);
  }
   const buffers=[buf(data.byteLength,data),this.a=buf(65536*4),buf(params.byteLength,params),buf(7276304,headData),buf(table.byteLength,table),this.packed=buf(6144)];
   this.bindings=buffers.map((buffer,binding)=>({binding,resource:{buffer,size:binding===2?256:buffer.size}}));
   this.bg=d.createBindGroup({layout,entries:this.bindings});
  this.read=d.createBuffer({size:88,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});this.buffers.push(this.read);
  if(shared){
   this.jointRead=d.createBuffer({size:3184,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});this.buffers.push(this.jointRead);
  }
  if(d.features.has('timestamp-query')){this.query=d.createQuerySet({type:'timestamp',count:2});this.res=d.createBuffer({size:256,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});this.buffers.push(this.res)}
 }
  encode(enc,h,hist,rand,temp,resident=false,clock61=null,diagnostic=null,fastMat=false,experiment=null,computePass=null){
  const d=this.d;
  if(this.error||this.shared?.failed)throw Error(this.error||this.shared.failed);
  if(!resident){const draws=this.draws??=new Float32Array(17);draws.set(rand);draws[16]=temp;
  if(h)d.queue.writeBuffer(this.a,0,h);d.queue.writeBuffer(this.a,60100*4,draws);
  if(this.variant==="serial"){const history=this.history??=new Float32Array(1024);history.fill(-1);hist.forEach((v,i)=>history.set(v,64*i));d.queue.writeBuffer(this.a,61000*4,history)}
  if(this.variant!=='serial'){const mask=this.mask??=new Uint32Array(512);mask.fill(0);hist.forEach((row,ch)=>row.forEach(id=>mask[ch*32+(id>>5)]|=1<<(id&31)));d.queue.writeBuffer(this.packed,4096,mask)}
  }
   const ranges=diagnostic?.ranges||this.fullRange63;
    for(const [index,{start,end}] of ranges.entries()){
    const timestamps=diagnostic?{timestampWrites:{querySet:diagnostic.query,beginningOfPassWriteIndex:index*2,endOfPassWriteIndex:index*2+1}}:clock61;
    const pass=computePass||enc.beginComputePass(timestamps??(!resident&&this.query?{timestampWrites:{querySet:this.query,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1}}:{}));
    for(let i=start;i<end;i++){
      const [name,x,y]=this.ops[i];
      if(experiment?.input&&name==='normQuant'&&this.ops[i-1]?.[0]==='inputToken')continue;
      const entry=resident&&name==='att'?'attShared':name;
      const tiled=experiment?.mat&&['mat8','gate8'].includes(entry)&&(experiment.mat!==-8||y===2);
      const rowPair=tiled&&experiment.mat===-8&&y===2;
       const sampler=experiment?.sampling?this.experiments64[experiment.sampling]:null;
       const score=sampler?.score&&entry==='score16'&&x===64;
       const input=experiment?.input&&entry==='inputToken'&&this.ops[i+1]?.[0]==='normQuant';
       const direct=experiment?.pass&&entry==='inputToken'&&(input||x===6);
       const pipeline=direct?this.direct66[input?'inputNorm65':'inputToken']:input?this.experiments64.input:tiled?this.experiments64[experiment.mat][entry]:sampler&&entry==='sampleMerge'?sampler.sample:score?sampler.score:
        (experiment?.reduce&&this.experiments64.reduce[entry])||
        (fastMat&&this.fastMat63[entry])||this.pipes[entry];
      pass.setPipeline(pipeline);
       const columns=experiment?.mat>64?experiment.mat-64:Math.abs(experiment?.mat);
       pass.setBindGroup(0,direct?this.direct66.bindings:this.bg,[i*256]);pass.dispatchWorkgroups(input?1:tiled?x*8/columns:score?32:x,rowPair?1:y)
    }
    if(!computePass)pass.end();
   }
 }
 async run(h,hist,rand,temp){
  const d=this.d,enc=d.createCommandEncoder();this.encode(enc,h,hist,rand,temp);
  enc.copyBufferToBuffer(this.a,60000*4,this.read,0,68);
  if(this.query){enc.resolveQuerySet(this.query,0,2,this.res,0);enc.copyBufferToBuffer(this.res,0,this.read,72,16)}
  d.queue.submit([enc.finish()]);
  await this.read.mapAsync(GPUMapMode.READ);
  const range=this.read.getMappedRange(),a=Array.from(new Float32Array(range,0,17)),t=new BigUint64Array(range,72,2);
  this.gpuMS=this.query&&t[1]>t[0]?Number(t[1]-t[0])/1e6:null;this.read.unmap();
  if(this.error||a.some(v=>!Number.isInteger(v)||v<0||v>=1024))throw Error(this.error||'Invalid acoustic codes');
  const end=!!a.pop();return [a,end]
 }
 async runJoint(backbone,input,pos,hist,rand,temp,measure=true){
   if(this.shared!==backbone||!this.jointRead)throw Error('Joint device mismatch');
   const timed=measure&&!!backbone.query&&!!this.query;
   const clock=timed?undefined:{};
   const d=this.d,begin=performance.now(),enc=d.createCommandEncoder(),hiddenOffset=backbone.encode(input,pos,enc,false,0,clock);
   enc.copyBufferToBuffer(backbone.a,hiddenOffset,this.a,0,3072);
   this.encode(enc,null,hist,rand,temp,false,clock);
  enc.copyBufferToBuffer(this.a,60000*4,this.jointRead,0,68);
  enc.copyBufferToBuffer(backbone.a,hiddenOffset,this.jointRead,68,3072);
   if(timed){
   enc.resolveQuerySet(backbone.query,0,2,backbone.res,0);
   enc.copyBufferToBuffer(backbone.res,0,this.jointRead,3152,16);
   enc.resolveQuerySet(this.query,0,2,this.res,0);
   enc.copyBufferToBuffer(this.res,0,this.jointRead,3168,16);
  }
  const submit=performance.now();d.queue.submit([enc.finish()]);
  await this.jointRead.mapAsync(GPUMapMode.READ);
  const map=performance.now(),range=this.jointRead.getMappedRange();
  const a=Array.from(new Float32Array(range,0,17)),h=new Float32Array(range.slice(68,3140));
  const t=new BigUint64Array(range,3152,4);
   const backboneGPU=timed&&t[1]>t[0]?Number(t[1]-t[0])/1e6:null;
   const acousticGPU=timed&&t[3]>t[2]?Number(t[3]-t[2])/1e6:null;
  this.jointRead.unmap();
  if(this.error||backbone.failed||a.some(v=>!Number.isInteger(v)||v<0||v>=1024)||!h.every(Number.isFinite))throw Error(this.error||backbone.failed||'Invalid joint output');
  const end=!!a.pop();return {codes:a,end,h,wall:performance.now()-begin,backboneGPU,acousticGPU,submitThroughMap:map-submit,hostRead:performance.now()-map}
 }
   async residentFrames(input,anchor,rng,temp,cap,batch,abort,log,merged=false,measure=false,profileAcoustic=false,fastMat=false,experiment={}){
    if(![2,4].includes(batch))throw Error('Invalid batch');
   const d=this.d,b=this.shared;
    if(fastMat&&!this.fastMat63)await this.initFastMat63();
    if(experiment.sampling||experiment.mat||experiment.input||experiment.reduce)await this.prepare64(experiment);
  if(!this.feedbackPipe){
   this.pipes.attShared=await d.createComputePipelineAsync({layout:this.feedbackLayout,compute:{module:this.feedbackModule,entryPoint:"attShared"}});this.feedbackPipe=await d.createComputePipelineAsync({layout:this.feedbackLayout,compute:{module:this.feedbackModule,entryPoint:'feedback'}});
    this.batchRead=d.createBuffer({size:928,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});this.buffers.push(this.batchRead)
  }
  d.queue.writeBuffer(this.a,63000*4,Float32Array.from(anchor));
  d.queue.writeBuffer(this.packed,4096,new Uint32Array(512));
    const timed=measure&&d.features.has('timestamp-query');
    const sharedPass=experiment.pass&&merged&&!timed;
    if(sharedPass)await this.preparePass66();
    const kernelSettings={...experiment,pass:sharedPass};
   const diagnostics=timed&&profileAcoustic?this.acousticDiagnostics63():null;
   let acousticProfile=null;
   if(merged&&!this.draw61){
    this.draw61=d.createBuffer({size:576,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});this.buffers.push(this.draw61);
  }
  if(timed&&!this.q61){
    this.q61=d.createQuerySet({type:'timestamp',count:48});
    this.res61=d.createBuffer({size:512,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});this.buffers.push(this.res61);
  }
  const clock=i=>timed?{timestampWrites:{querySet:this.q61,beginningOfPassWriteIndex:i,endOfPassWriteIndex:i+1}}:undefined;
    const draws=this.residentDraws??=new Float32Array(8*18);
   const fillDraws=offset=>{
    for(let i=0;i<16;i++)draws[offset+i]=rng();
    draws[offset+16]=temp;draws[offset+17]=submitted++;
   };
    const frames=[],timings=[];let pos=0,ended=false,submitted=0;
    const cached=experiment.prefix?b.prefix64:null;
    const prefillTag=(b.prefill64?.tag||'')+(b.attention68?'/attention68':'');
    b.prefix64=null;
    let prefixRows=0;
    if(cached?.tag===prefillTag&&input.length===cached.input.length&&input.every((v,i)=>v===cached.input[i]))prefixRows=input.length/768;
    // For a changed sentence, the initial two tokens are independent of
    // the suffix. The voice-code suffix itself follows and depends on text.
    else if(cached?.tag===prefillTag&&input.length>3*768&&input.subarray(0,2*768).every((v,i)=>v===cached.input[i]))prefixRows=2;
    const fullHit=prefixRows===input.length/768;
    if(experiment.prefix&&!b.promptHidden64)b.promptHidden64=d.createBuffer({size:3072,usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
  while(frames.length<cap&&!ended){
   if(abort())throw Error('Generation stopped.');
    const t=performance.now(),n=Math.min(experiment.adaptive&&merged&&batch===4&&frames.length>=4&&frames.length<20?8:batch,cap-frames.length),firstFrame=submitted;
    log('GPU generation · '+frames.length+' frames');
    const group=merged?d.createCommandEncoder():null;
    if(merged){
     for(let j=0;j<n;j++)fillDraws(j*18);
     d.queue.writeBuffer(this.draw61,0,draws,0,n*18);
    }
     for(let j=0;j<n;j++){
      const enc=group||d.createCommandEncoder();
      if(merged)enc.copyBufferToBuffer(this.draw61,j*72,this.a,60100*4,72);
      else{
       fillDraws(0);
       d.queue.writeBuffer(this.a,60100*4,draws,0,18);
      }
      let pass;
      if(!pos&&fullHit){
       if(timed)enc.beginComputePass(clock(j*6)).end();
       enc.copyBufferToBuffer(b.promptHidden64,0,sharedPass?b.a:this.a,sharedPass?512*768*4:0,3072);
      }else{
       // A cache miss needs the original hidden vector before feedback changes it.
       if(sharedPass&&(pos||!experiment.prefix))pass=enc.beginComputePass();
       const offset=b.encode(pos?null:input.subarray(prefixRows*768),pos||prefixRows,enc,true,merged?j:0,clock(j*6),pass);
       if(!sharedPass)enc.copyBufferToBuffer(b.a,offset,this.a,0,3072);
       if(!pos&&experiment.prefix)enc.copyBufferToBuffer(b.a,offset,b.promptHidden64,0,3072);
      }
      pos=pos?pos+1:input.length/768;
      const sample=diagnostics&&firstFrame+j===1;
      if(sharedPass&&!pass)pass=enc.beginComputePass();
      this.encode(enc,null,null,null,temp,true,clock(j*6+2),sample?diagnostics:null,fastMat,kernelSettings,pass);
     if(sample){
      // Keep the ordinary query slots populated without pretending the split
      // diagnostic passes are a comparable whole-acoustic pass.
      enc.beginComputePass(clock(j*6+2)).end();
      enc.resolveQuerySet(diagnostics.query,0,diagnostics.count,diagnostics.resolve,0);
      enc.copyBufferToBuffer(diagnostics.resolve,0,diagnostics.read,0,diagnostics.count*8);
     }
    pass??=enc.beginComputePass(clock(j*6+4));
    pass.setPipeline(sharedPass?this.direct66.feedback:this.feedbackPipe);pass.setBindGroup(0,sharedPass?this.direct66.bindings:this.bg,[0]);pass.dispatchWorkgroups(3);pass.end();
    if(!sharedPass)enc.copyBufferToBuffer(this.a,0,b.a,0,3072);
    enc.copyBufferToBuffer(this.a,60000*4,this.batchRead,j*68,68);
    if(timed&&j===n-1){
     enc.resolveQuerySet(this.q61,0,6*n,this.res61,0);
     enc.copyBufferToBuffer(this.res61,0,this.batchRead,544,48*n);
    }
    if(!merged||j===n-1)d.queue.submit([enc.finish()]);
   }
   const wait=performance.now();await this.batchRead.mapAsync(GPUMapMode.READ);
   const range=this.batchRead.getMappedRange(),data=new Float32Array(range,0,n*17).slice();
   let gpuMS=null;
   if(timed){
    const ts=new BigUint64Array(range,544,n*6);
    const diff=k=>ts[k+1]>=ts[k]&&ts[k]>0n?Number(ts[k+1]-ts[k])/1e6:null;
    gpuMS=Array.from({length:n},(_,i)=>({backbone:diff(i*6),acoustic:diff(i*6+2),feedback:diff(i*6+4)}));
   }
    this.batchRead.unmap();
    if(diagnostics&&!acousticProfile&&submitted>=2){
     await diagnostics.read.mapAsync(GPUMapMode.READ);
     try{
      const ts=new BigUint64Array(diagnostics.read.getMappedRange());
      const passes=diagnostics.ranges.map(({category,start,end},i)=>({category,dispatches:end-start,
       ms:ts[i*2]>0n&&ts[i*2+1]>=ts[i*2]?Number(ts[i*2+1]-ts[i*2])/1e6:null}));
      const totals={};
      for(const {category,ms} of passes)totals[category]=totals[category]===null||ms===null?null:(totals[category]||0)+ms;
      const sample=gpuMS?.[1-firstFrame];
      acousticProfile={frame:2,passes,totals,feedbackMS:sample?.feedback??null};
      if(sample)sample.acoustic=null;
     }finally{diagnostics.read.unmap()}
    }
   if(this.error||b.failed)throw Error(this.error||b.failed);
   for(let j=0;j<n&&!ended;j++){
    const row=Array.from(data.slice(j*17,j*17+17)),flag=row.pop();
    if((flag!==0&&flag!==1)||row.some(x=>!Number.isInteger(x)||x<0||x>=1024))throw Error('Invalid GPU frame');
    frames.push(row);ended=!!flag;
   }
    timings.push({merged,sharedPass,submits:merged?1:n,gpuMS,submitted:n,wall:performance.now()-t,wait:performance.now()-wait})
  }
     if(experiment.prefix&&frames.length)b.prefix64={tag:prefillTag,input:input.slice()};
    return {frames,ended,submitted,timings,acousticProfile,prefixRows,sharedPass}
   }
   async preparePass66(){
    if(this.direct66)return;
    const d=this.d;
    const layout=d.createBindGroupLayout({entries:[...this.layoutEntries,{binding:6,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}}]});
    const pipeLayout=d.createPipelineLayout({bindGroupLayouts:[layout]});
    const code=`@group(0) @binding(6) var<storage,read_write> backbone66:array<f32>;\n${this.acousticSource}${acousticInput65}`
     .replace('let b=4u*j;v=vec4f(a[b],a[b+1],a[b+2],a[b+3]);','let b=512u*768u+4u*j;v=vec4f(backbone66[b],backbone66[b+1u],backbone66[b+2u],backbone66[b+3u]);')
     .replace('let b=4u*lane;v=vec4f(a[b],a[b+1u],a[b+2u],a[b+3u]);','let b=512u*768u+4u*lane;v=vec4f(backbone66[b],backbone66[b+1u],backbone66[b+2u],backbone66[b+3u]);')
     .replace('a[4u*j+k]=v[k]+a[63000u+4u*j+k];','backbone66[4u*j+k]=v[k]+a[63000u+4u*j+k];');
    const module=d.createShaderModule({code});
    const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');
    if(error)throw Error(error.message);
    const pipelines=await Promise.all(['inputToken','inputNorm65','feedback'].map(async entryPoint=>[entryPoint,
     await d.createComputePipelineAsync({layout:pipeLayout,compute:{module,entryPoint}})]));
    this.direct66={...Object.fromEntries(pipelines),bindings:d.createBindGroup({layout,entries:[...this.bindings,
     {binding:6,resource:{buffer:this.shared.a}}]})};
   }
   async prepare64({sampling,mat,input,reduce}){
    const cache=this.experiments64??={};
    const compile=async(code,entries)=>{
     const module=this.d.createShaderModule({code});
     const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');
     if(error)throw Error(error.message);
     return Promise.all(entries.map(entryPoint=>this.d.createComputePipelineAsync({layout:this.feedbackLayout,compute:{module,entryPoint}})));
    };
    if(sampling&&!cache[sampling]){
     const [source,entry,extra]={rank:[acousticRank64(),'sampleRank'],bitonic:[acousticBitonic64,'sampleBitonic'],fused:[acousticFused64,'sampleRank','scoreLocal']}[sampling];
     const [sample,score]=await compile(acousticShader+source,extra?[entry,extra]:[entry]);
     cache[sampling]={sample,score};
    }
    if(mat&&!cache[mat]){
     const vector=mat>64;
     const [mat8,gate8]=await compile(vector?acousticVectorMat65(mat-64):acousticShader+(mat===-8?acousticRows64:acousticMat64(mat)),vector?['mat65','gate65']:['mat64','gate64']);
     cache[mat]={mat8,gate8};
    }
    if(input&&!cache.input)[cache.input]=await compile(this.acousticSource+acousticInput65,['inputNorm65']);
    if(reduce&&!cache.reduce){
     const [normQuant,quant]=await compile(acousticReduce67(this.acousticSource),['normQuant67','quant67']);
     cache.reduce={normQuant,quant};
    }
   }
  async initFastMat63(){
   if(this.variant!=='tile8-merge-int')throw Error('Acoustic register reduction requires tile8-merge-int.');
   // The exact packed integer dot products are unchanged. Only the eight
   // shared lane totals for each output are summed with fewer barriers.
   const sum=array=>Array.from({length:8},(_,i)=>`${array}[i+${i*8}u]`).join('+');
   const source=`${acousticBindings}
   var<workgroup> dotSums:array<i32,64>;
   var<workgroup> gateSums:array<i32,64>;
   fn fastMat(i:u32,g:vec3u,paired:bool){
    let c=g.x*8u+i%8u;let n=p[1];let k=p[0]/4u;
    var total=0i;var upTotal=0i;
    for(var j=i/8u;j<k;j+=8u){
     let x=packedX[g.y*k+j];let index=c+j*n;
     total+=dot4I8Packed(x,w[p[2]+index]);
     if(paired){upTotal+=dot4I8Packed(x,w[p[6]+index]);}
    }
    dotSums[i]=total;
    if(paired){gateSums[i]=upTotal;}
    workgroupBarrier();
    if(i>=8u){return;}
    let z=i32(a[59999]);let scale=a[59998];
    let y=f32((${sum('dotSums')})+z*bitcast<i32>(w[p[3]+n+c]))*(scale*wt(p[3]+c));
    let dst=p[4]+g.y*p[5]+c;
    if(paired){
     let up=f32((${sum('gateSums')})+z*bitcast<i32>(w[p[7]+n+c]))*(scale*wt(p[7]+c));
     a[dst]=y*(1.f/(1.f+exp(-y)))*up;
    }else if(p[6]!=0u){a[dst]+=y;}
    else{a[dst]=y;}
   }
   @compute @workgroup_size(64)
   fn mat8(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){fastMat(i,g,false);}
   @compute @workgroup_size(64)
   fn gate8(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){fastMat(i,g,true);}`;
   const module=this.d.createShaderModule({code:source});
   const error=(await module.getCompilationInfo()).messages.find(m=>m.type==='error');
   if(error)throw Error(error.message);
   const entries=await Promise.all(['mat8','gate8'].map(async entryPoint=>[entryPoint,
    await this.d.createComputePipelineAsync({layout:this.feedbackLayout,compute:{module,entryPoint}})]));
   this.fastMat63=Object.fromEntries(entries);
  }
  acousticDiagnostics63(){
   if(this.diagnostics63)return this.diagnostics63;
   const category=name=>{
    if(name==='normQuant')return 'normalization + quantization';
    if(name==='quant')return 'quantization';
    if(name==='att')return 'attention';
    if(name.startsWith('mat')||name.startsWith('gate'))return 'matrix multiplication';
    if(name.startsWith('score'))return 'token scoring';
    if(name.startsWith('sample'))return 'sampling';
    return name;
   };
   const ranges=[];
   this.ops.forEach(([name],i)=>{
    const group=category(name),last=ranges.at(-1);
    if(last?.category===group)last.end=i+1;
    else ranges.push({category:group,start:i,end:i+1});
   });
   const d=this.d,count=ranges.length*2;
   const query=d.createQuerySet({type:'timestamp',count});
   const resolve=d.createBuffer({size:count*8,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
   const read=d.createBuffer({size:count*8,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
   this.buffers.push(resolve,read);
   return this.diagnostics63={ranges,count,query,resolve,read};
  }
  dispose(){
   this.diagnostics63?.query.destroy();
  this.q61?.destroy();this.d?.removeEventListener('uncapturederror',this.onError);
  if(this.ownsDevice)this.d?.destroy();
  else{for(const b of this.buffers||[])b.destroy();this.query?.destroy()}
 }
}
