/* V8.3 acoustic-kernel reference layer.
 *
 * The ONNX acoustic graph remains the numerical authority. These small,
 * deterministic kernels are used for profiling and future WASM dispatch; they
 * are not silently substituted into synthesis until their output is validated.
 */
(function(global){
  function rmsNorm(input, weight, epsilon=1e-6){
    let sum=0;
    for(const value of input)sum+=value*value;
    const scale=1/Math.sqrt(sum/input.length+epsilon);
    const output=new Float32Array(input.length);
    for(let i=0;i<input.length;i++)output[i]=input[i]*scale*weight[i];
    return output;
  }
  function dotInt8(input, weights, scale=1, zero=0){
    let sum=0;
    const n=Math.min(input.length,weights.length);
    for(let i=0;i<n;i++)sum+=input[i]*(weights[i]-zero);
    return sum*scale;
  }
  function topK(values,k=25){
    const ids=Array.from(values,(_,id)=>id);
    ids.sort((a,b)=>values[b]-values[a]||a-b);
    return ids.slice(0,k);
  }
  global.V83AcousticKernel={rmsNorm,dotInt8,topK,version:'reference-v1'};
})(globalThis);
