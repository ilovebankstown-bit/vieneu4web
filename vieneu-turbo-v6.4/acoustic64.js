// Merge exact top-25 subsets. Each retained item finds its output rank
// directly; no lane walks a full merge list on behalf of the workgroup.
function acousticRank64(fused=false){
 const load=fused?`
 for(var j=i;j<800u;j+=128u){
  let index=(j/25u)*32u+j%25u;
  ranks0[index]=vec2u(bitcast<u32>(a[20000u+index]),u32(a[24000u+index]));
 }`:`
 var local:array<vec2u,8>;
 for(var j=0u;j<8u;j++){
  let id=i*8u+j;let item=vec2u(bitcast<u32>(a[20000u+id]),id);
  var k=j;
  while(k>0u&&ahead(item,local[k-1u])){local[k]=local[k-1u];k--;}
  local[k]=item;
 }
 for(var j=0u;j<8u;j++){ranks0[i*8u+j]=local[j];}`;
 return `
var<workgroup> ranks0:array<vec2u,1024>;
var<workgroup> ranks1:array<vec2u,1024>;
fn rankItem(i:u32,side:bool)->vec2u{
 if(side){return ranks1[i];}return ranks0[i];
}
@compute @workgroup_size(128)
fn sampleRank(@builtin(local_invocation_index) i:u32){
 ${load}
 workgroupBarrier();
 var side=false;
 for(var width=${fused?32:8}u;width<1024u;width*=2u){
  let count=min(25u,width);
  for(var j=i;j<1024u/width*count;j+=128u){
   let run=j/count;let index=j%count;
   let item=rankItem(run*width+index,side);
   let other=(run^1u)*width;
   var lo=0u;var hi=min(count,25u-index);
   while(lo<hi){
    let mid=(lo+hi)/2u;
    if(ahead(rankItem(other+mid,side),item)){lo=mid+1u;}else{hi=mid;}
   }
   let rank=index+lo;
   if(rank<25u){
    let dst=(run&~1u)*width+rank;
    if(side){ranks0[dst]=item;}else{ranks1[dst]=item;}
   }
  }
  workgroupBarrier();side=!side;
 }
 if(i==0u){${sampleTop64('ranks1')}}
}`;
}

function sampleTop64(buffer){
 return `
 var prob:array<f32,25>;var total=0.f;let top=bitcast<f32>(${buffer}[0].x);
 for(var j=0u;j<25u;j++){prob[j]=exp((bitcast<f32>(${buffer}[j].x)-top)/a[60116]);total+=prob[j];}
 var k=0u;var sum=0.f;while(k<25u&&sum<total*0.95){sum+=prob[k];k++;}
 var r=a[60100u+p[0]]*sum;var id=${buffer}[k-1u].y;
 for(var j=0u;j<k;j++){r-=prob[j];if(r<=0.f){id=${buffer}[j].y;break;}}
 a[60000u+p[0]]=f32(id);`;
}

// A fixed-size bitonic compare/swap network. Each 32-item sorted block
// retains the best 32 items when paired; the discarded half cannot reach
// the global top 25. One workgroup stays responsible for all 1024 logits.
const acousticBitonic64=`
var<workgroup> best32:array<vec2u,1024>;
fn exchange(left:u32,right:u32,higherFirst:bool){
 let x=best32[left];let y=best32[right];
 if(ahead(y,x)==higherFirst){best32[left]=y;best32[right]=x;}
}
@compute @workgroup_size(256)
fn sampleBitonic(@builtin(local_invocation_index) i:u32){
 for(var j=i;j<1024u;j+=256u){best32[j]=vec2u(bitcast<u32>(a[20000u+j]),j);}
 workgroupBarrier();
 for(var size=2u;size<=32u;size*=2u){
  for(var distance=size/2u;distance>0u;distance/=2u){
   for(var j=i;j<512u;j+=256u){
    let left=(j/distance)*distance*2u+j%distance;
    exchange(left,left+distance,size==32u||(left&size)==0u);
   }
   workgroupBarrier();
  }
 }
 for(var span=32u;span<1024u;span*=2u){
  for(var j=i;j<16384u/span;j+=256u){
   let left=(j/32u)*span*2u;let lane=j%32u;
   exchange(left+lane,left+span+31u-lane,true);
  }
  workgroupBarrier();
  for(var distance=16u;distance>0u;distance/=2u){
   for(var j=i;j<8192u/span;j+=256u){
    let left=(j/16u)*span*2u+((j%16u)/distance)*distance*2u+j%distance;
    exchange(left,left+distance,true);
   }
   workgroupBarrier();
  }
 }
 if(i==0u){${sampleTop64('best32')}}
}`;

// Score 32 candidates per group, using the original four accumulation lanes
// per token. The same workgroup keeps only its top 25, before the final merge.
const acousticFused64=`
var<workgroup> localScore:array<vec4f,128>;
var<workgroup> localTop:array<vec2u,32>;
@compute @workgroup_size(128)
fn scoreLocal(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){
 for(var j=i;j<192u;j+=128u){
  let x=p[2]+j*4u;scoreX[j]=vec4f(a[x],a[x+1u],a[x+2u],a[x+3u]);
 }
 workgroupBarrier();
 let c=g.x*32u+i%32u;let lane=i/32u;
 let base=p[0];let sb=base+256u+headWord(1024u,c,12u,0u);let ib=base+256u+1024u*12u+headWord(1024u,c,96u,0u);
 let stride=headStride(1024u,c);
 var value=vec4f(0);
 for(var j=lane;j<192u;j+=4u){
  let sc=(head[sb+(j/16u)*stride]>>(8u*(j/4u%4u)))&255u;
  let id=(head[ib+(j/2u)*stride]>>(16u*(j%2u)))&65535u;
  value+=(book[id]*bitcast<f32>(head[base+sc]))*scoreX[j];
 }
 localScore[i]=value;workgroupBarrier();
 if(i<32u){
  let r=(localScore[i]+localScore[i+32u])+(localScore[i+64u]+localScore[i+96u]);
  localTop[i]=vec2u(bitcast<u32>(penalize(c,1024u,(r.x+r.y)+(r.z+r.w))),c);
 }
 workgroupBarrier();
 for(var size=2u;size<=32u;size*=2u){
  for(var distance=size/2u;distance>0u;distance/=2u){
   if(i<16u){
    let left=(i/distance)*distance*2u+i%distance;
    let x=localTop[left];let y=localTop[left+distance];
    if(ahead(y,x)==((left&size)==0u)){localTop[left]=y;localTop[left+distance]=x;}
   }
   workgroupBarrier();
  }
 }
 if(i<25u){a[20000u+g.x*32u+i]=bitcast<f32>(localTop[i].x);a[24000u+g.x*32u+i]=f32(localTop[i].y);}
}
`+acousticRank64(true);

// Generate only the alternative pipeline entry points. The existing INT8
// kernels already use dot4I8Packed; reuse their scale and residual paths.
function acousticMat64(tile){
 return `
 @compute @workgroup_size(64)
 fn mat64(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledMat(i,g,${tile}u);}
 @compute @workgroup_size(64)
 fn gate64(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){tiledGate(i,g,${tile}u);}`;
}

// The first acoustic step has two rows. Reuse each packed weight for both
// and reuse its zero-point correction, which is shared by both rows.
const acousticRows64=`
var<workgroup> secondDot:array<i32,64>;
var<workgroup> secondGate:array<i32,64>;
fn matPair(i:u32,g:vec3u,paired:bool){
 let n=p[1];let k=p[0]/4u;let c=g.x*8u+i%8u;
 var sum0=0i;var sum1=0i;var up0=0i;var up1=0i;
 for(var j=i/8u;j<k;j+=8u){
  let offset=c+j*n;let weight=w[p[2]+offset];let x=packedX[j];
  let second=packedX[k+j];
  sum0+=dot4I8Packed(x,weight);sum1+=dot4I8Packed(second,weight);
  if(paired){
   let up=w[p[6]+offset];up0+=dot4I8Packed(x,up);
   up1+=dot4I8Packed(second,up);
  }
 }
 dotSums[i]=sum0;secondDot[i]=sum1;gateSums[i]=up0;secondGate[i]=up1;
 workgroupBarrier();
 for(var span=32u;span>=8u;span>>=1u){
  if(i<span){
   dotSums[i]+=dotSums[i+span];
   secondDot[i]+=secondDot[i+span];
   if(paired){gateSums[i]+=gateSums[i+span];secondGate[i]+=secondGate[i+span];}
  }
  workgroupBarrier();
 }
 if(i<8u){
  let z=i32(a[59999]);let scale=a[59998];
  let correction=z*bitcast<i32>(w[p[3]+n+c]);let factor=scale*wt(p[3]+c);
  var correctionUp=0i;var factorUp=0.f;
  if(paired){correctionUp=z*bitcast<i32>(w[p[7]+n+c]);factorUp=scale*wt(p[7]+c);}
  for(var row=0u;row<2u;row++){
   let y=f32(select(dotSums[i],secondDot[i],row==1u)+correction)*factor;
   let dst=p[4]+row*p[5]+c;
   if(paired){
    let up=f32(select(gateSums[i],secondGate[i],row==1u)+correctionUp)*factorUp;
    a[dst]=y*(1.f/(1.f+exp(-y)))*up;
   }else if(p[6]!=0u){a[dst]+=y;}
   else{a[dst]=y;}
  }
 }
}
@compute @workgroup_size(64)
fn mat64(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){matPair(i,g,false);}
@compute @workgroup_size(64)
fn gate64(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){matPair(i,g,true);}`;
