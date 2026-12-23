// Fold the exact 64-lane reduction tree into eight register partials and
// one shared exchange. Keep the V6.6 pairing order for the RMS sums.
function acousticReduce67(source){
 const tree=(span,end,index,term,combine)=>span===end?term(index):
  combine(tree(span*2,end,index,term,combine),tree(span*2,end,index+span,term,combine));
 const sum=(a,b)=>`(${a}+${b})`;
 const min=(a,b)=>`min(${a},${b})`;
 const max=(a,b)=>`max(${a},${b})`;
 const reduce=(first,second,op1,op2)=>`
  if(i<8u){
   reduceLo67[i]=${tree(8,64,0,off=>`lo[i+${off}u]`,op1)};
   reduceHi67[i]=${tree(8,64,0,off=>`hi[i+${off}u]`,op2)};
  }
  workgroupBarrier();
  let ${first}=${tree(1,8,0,off=>`reduceLo67[${off}u]`,op1)};
  let ${second}=${tree(1,8,0,off=>`reduceHi67[${off}u]`,op2)};`;
 const rms=source.slice(source.indexOf('fn normQuant('),source.indexOf('// One dispatch for query'));
 const quant=source.slice(source.indexOf('fn quant('),source.indexOf('@compute @workgroup_size(64)\nfn mat('));
 const quantTree=/for\(var s=32u;s>0u;s>>=1u\)\{\s*if\(i<s\)\{lo\[i\]=min\(lo\[i\],lo\[i\+s\]\);hi\[i\]=max\(hi\[i\],hi\[i\+s\]\);\}workgroupBarrier\(\);\s*\}/;
 const replaceQuant=code=>code.replace(quantTree,reduce('minimum','maximum',min,max))
  .replace('preciseScale(hi[0],lo[0])','preciseScale(maximum,minimum)').replace('-lo[0]/scale','-minimum/scale');
 return `${source}
 var<workgroup> reduceLo67:array<f32,8>;
 var<workgroup> reduceHi67:array<f32,8>;
 @compute @workgroup_size(64)
 ${replaceQuant(rms.replace('fn normQuant(','fn normQuant67(')
  .replace(/for\(var s=32u;s>0u;s>>=1u\)\{\s*if\(i<s\)\{lo\[i\]\+=lo\[i\+s\];hi\[i\]\+=hi\[i\+s\];\}workgroupBarrier\(\);\s*\}/,reduce('energy1','energy2',sum,sum))
  .replace('lo[0]/768.f','energy1/768.f').replace('hi[0]/768.f','energy2/768.f'))}
 @compute @workgroup_size(64)
 ${replaceQuant(quant.replace('fn quant(','fn quant67('))}`;
}
