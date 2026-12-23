// The opening acoustic RMSNorm and quantizer own all inputs for this step.
// Stage both rows locally, keeping the V6.4 reduction and rounding order.
const acousticInput65=`
var<workgroup> input65:array<f32,1536>;

@compute @workgroup_size(64)
fn inputNorm65(@builtin(local_invocation_index) i:u32){
 let rows=p[1];let offset=p[0];let positions=p[3]+offset*768u;
 for(var j=i;j<192u*rows;j+=64u){
  let row=j/192u;let t=offset+row;let lane=j%192u;
  var v=vec4f(0);
  if(t==0u){let b=4u*lane;v=vec4f(a[b],a[b+1u],a[b+2u],a[b+3u]);}
  else if(t==1u){v=embedTile(0u,5u,419u,lane);}
  else{v=embedTile(p[2],u32(a[60000u+t-2u]),1024u,lane);}
  for(var l=0u;l<4u;l++){
   let b=j*4u+l;let value=v[l]+wt(positions+b);
   input65[b]=value;a[1000u+b]=value;
  }
 }
 workgroupBarrier();
 var sum1=0.f;var sum2=0.f;
 for(var j=i;j<768u;j+=64u){
  let v=input65[j];sum1+=v*v;
  if(rows==2u){let z=input65[768u+j];sum2+=z*z;}
 }
 lo[i]=sum1;hi[i]=sum2;workgroupBarrier();
 for(var s=32u;s>0u;s>>=1u){
  if(i<s){lo[i]+=lo[i+s];hi[i]+=hi[i+s];}workgroupBarrier();
 }
 let f1=inverseSqrt(lo[0]/768.f+1e-6);let f2=inverseSqrt(hi[0]/768.f+1e-6);
 workgroupBarrier();
 var mn=0.f;var mx=0.f;
 for(var j=i;j<768u*rows;j+=64u){
  let v=input65[j]*select(f1,f2,j>=768u)*wt(p[4]+j%768u);
  input65[j]=v;mn=min(mn,v);mx=max(mx,v);
 }
 lo[i]=mn;hi[i]=mx;workgroupBarrier();
 for(var s=32u;s>0u;s>>=1u){
  if(i<s){lo[i]=min(lo[i],lo[i+s]);hi[i]=max(hi[i],hi[i+s]);}workgroupBarrier();
 }
 let scale=max(preciseScale(hi[0],lo[0]),1e-20);
 let zero=clamp(round(-lo[0]/scale),0.f,255.f);
 if(i==0u){a[59998]=scale;a[59999]=128.f-zero;}
 for(var j=i;j<192u*rows;j+=64u){
  let b=j*4u;let z=vec4f(input65[b],input65[b+1u],input65[b+2u],input65[b+3u]);
  let q=clamp(round(z/scale)+vec4f(zero-128.f),vec4f(-128),vec4f(127));
  packedX[j]=pack4xI8(vec4i(q));
 }
}`;

// Each lane owns two adjacent output channels. The interleaved weight layout
// exposes the two words as one aligned load and reuses the activation word.
function acousticVectorMat65(columns){
 const count=columns/2,lanes=64/count;
 const source=acousticBindings.replace('w:array<u32>', 'w:array<vec2u>')
  .replace('bitcast<f32>(w[i])','bitcast<f32>(weight65(i))');
 const sum=name=>Array.from({length:lanes},(_,i)=>`${name}[i+${i*count}u]`).join('+');
 return `${source}
 fn weight65(i:u32)->u32{return w[i/2u][i%2u];}
var<workgroup> sums65:array<vec2i,64>;
 var<workgroup> up65:array<vec2i,64>;
 fn vectorMat65(i:u32,g:vec3u,gate:bool){
  let n=p[1];let k=p[0]/4u;let c=g.x*${columns}u+(i%${count}u)*2u;
  var sum=vec2i(0);var up=vec2i(0);
  for(var j=i/${count}u;j<k;j+=${lanes}u){
   let x=packedX[g.y*k+j];let idx=(c+j*n)/2u;
   let value=w[p[2]/2u+idx];sum+=vec2i(dot4I8Packed(x,value.x),dot4I8Packed(x,value.y));
   if(gate){let v=w[p[6]/2u+idx];up+=vec2i(dot4I8Packed(x,v.x),dot4I8Packed(x,v.y));}
  }
  sums65[i]=sum;if(gate){up65[i]=up;}workgroupBarrier();
  if(i>=${count}u){return;}
  let totals=${sum('sums65')};
  var ups=vec2i(0);if(gate){ups=${sum('up65')};}
  let zero=i32(a[59999]);let scale=a[59998];
  for(var j=0u;j<2u;j++){
   let ch=c+j;let dst=p[4]+g.y*p[5]+ch;
   let y=f32(totals[j]+zero*bitcast<i32>(weight65(p[3]+n+ch)))*(scale*wt(p[3]+ch));
   if(gate){
    let other=f32(ups[j]+zero*bitcast<i32>(weight65(p[7]+n+ch)))*(scale*wt(p[7]+ch));
    a[dst]=y*(1.f/(1.f+exp(-y)))*other;
   }else if(p[6]!=0u){a[dst]+=y;}
   else{a[dst]=y;}
  }
 }
 @compute @workgroup_size(64)
 fn mat65(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){vectorMat65(i,g,false);}
 @compute @workgroup_size(64)
 fn gate65(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) g:vec3u){vectorMat65(i,g,true);}`;
}
