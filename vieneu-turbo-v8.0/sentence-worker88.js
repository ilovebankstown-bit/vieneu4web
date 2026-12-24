/* Dedicated worker runtime for isolated, indexed sentence jobs.
 * The worker module must export createSentenceState(config) -> { run(job, control), close() }.
 * `run` returns { codes: Array|TypedArray, ended: boolean, pcm: Float32Array } and
 * must check control.cancelled() between inference steps.
 */
(function attach(root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root && typeof root.postMessage === 'function' && typeof root.addEventListener === 'function') {
    api.install(root, url => import(url), (url, options) => fetch(url, options));
  }
})(typeof self !== 'undefined' ? self : null, function createApi() {
  'use strict';

  function install(scope, loadModule, fetchAsset = (url, options) => fetch(url, options)) {
    if (!scope || typeof scope.addEventListener !== 'function' || typeof loadModule !== 'function' || typeof fetchAsset !== 'function') {
      throw new TypeError('sentence worker requires a message scope, module loader and asset fetcher');
    }
    let state = null, initPromise = null, closing = false, disposed = false, queue = Promise.resolve();
    const cancelled = new Set(), activeJobs = new Set();
    const send = (message, transfer = []) => scope.postMessage(message, transfer);
    const workerHeap = { supported: Number.isFinite(scope.performance?.memory?.usedJSHeapSize), currentBytes: null, peakBytes: null, samples: 0 };
    const sampleHeap = () => {
      const value = scope.performance?.memory?.usedJSHeapSize;
      if (!Number.isFinite(value)) return;
      workerHeap.currentBytes = value;
      workerHeap.peakBytes = Math.max(workerHeap.peakBytes ?? 0, value);
      workerHeap.samples++;
    };
    const heapTimer = typeof scope.setInterval === 'function' ? scope.setInterval(sampleHeap, 25) : null;

    async function dispose() {
      if (disposed) return;
      closing = true;
      disposed = true;
      if (heapTimer != null) scope.clearInterval?.(heapTimer);
      const current = state;
      state = null;
      if (current && typeof current.close === 'function') await current.close();
    }

    async function initialize(message) {
      if (closing) throw new Error('sentence worker is closed');
      if (state) return;
      if (!message.moduleUrl || typeof message.moduleUrl !== 'string') throw new Error('INIT requires moduleUrl');
      const moduleUrl = new URL(message.moduleUrl, scope.location?.href ?? message.moduleUrl).href;
      if (scope.location?.origin && new URL(moduleUrl).origin !== scope.location.origin) throw new Error('cross-origin worker module rejected');
      const module = await loadModule(moduleUrl);
      if (closing) throw new Error('sentence worker closed during initialization');
      if (typeof module.createSentenceState !== 'function') throw new Error('worker module must export createSentenceState');
      const assetManifest = message.assets ?? {};
      if (!assetManifest || typeof assetManifest !== 'object' || Array.isArray(assetManifest)) throw new Error('INIT assets must be a name-to-URL object');
      const assets = {};
      const base = scope.location?.href ?? message.moduleUrl;
      const origin = scope.location?.origin ?? new URL(base).origin;
      for (const [name, rawUrl] of Object.entries(assetManifest)) {
        if (typeof rawUrl !== 'string' || !name) throw new Error('asset manifest entries require a name and URL');
        const url = new URL(rawUrl, base);
        if (url.origin !== origin) throw new Error(`cross-origin worker asset rejected: ${name}`);
        const response = await fetchAsset(url.href, { mode: 'same-origin', credentials: 'same-origin' });
        if (!response?.ok) throw new Error(`worker asset ${name} returned HTTP ${response?.status ?? 'error'}`);
        assets[name] = await response.arrayBuffer();
      }
      if (closing) throw new Error('sentence worker closed during asset loading');
      const created = await module.createSentenceState(message.config ?? {}, assets);
      if (!created || typeof created.run !== 'function') {
        await created?.close?.();
        throw new Error('createSentenceState must return a state with run(job, control)');
      }
      if (closing) {
        await created.close?.();
        throw new Error('sentence worker closed during state creation');
      }
      state = created;
    }

    async function runJob(message) {
      const { jobId, index, job } = message;
      try {
        if (!Number.isInteger(index) || index < 0) throw new Error('RUN requires a non-negative integer index');
        if (typeof jobId !== 'string' || !jobId) throw new Error('RUN requires jobId');
        activeJobs.add(jobId);
        if (closing) throw new Error('sentence worker is closed');
        await initPromise;
        const isCancelled = () => cancelled.has(jobId) || closing;
        if (isCancelled()) {
          send({ type: 'CANCELLED', jobId, index });
          return;
        }
        send({ type: 'START', jobId, index });
        const result = await state.run(job, { cancelled: isCancelled, index, jobId });
        if (isCancelled()) {
          send({ type: 'CANCELLED', jobId, index });
          return;
        }
        if (!result || !Array.isArray(result.codes) && !ArrayBuffer.isView(result.codes) || typeof result.ended !== 'boolean' || !(result.pcm instanceof Float32Array)) {
          throw new Error('sentence state returned malformed codes/ended/pcm');
        }
        const codes = result.codes instanceof Int32Array ? result.codes.slice() : Int32Array.from(result.codes);
        const pcm = result.pcm.slice();
        sampleHeap();
        const stateResources = typeof state.resourceSnapshot === 'function' ? state.resourceSnapshot() : {};
        const resources = { ...stateResources, workerHeap: { ...workerHeap } };
        send({ type: 'RESULT', jobId, index, codes, ended: result.ended, pcm, resources }, [codes.buffer, pcm.buffer]);
      } catch (error) {
        if (cancelled.has(jobId) || closing) send({ type: 'CANCELLED', jobId, index });
        else send({ type: 'ERROR', jobId, index, error: String(error?.message ?? error) });
      } finally {
        activeJobs.delete(jobId);
        cancelled.delete(jobId);
      }
    }

    scope.addEventListener('message', event => {
      const message = event?.data ?? {};
      if (message.type === 'CANCEL') {
        if (typeof message.jobId === 'string') cancelled.add(message.jobId);
        return;
      }
      if (message.type === 'CLOSE') {
        closing = true;
        for (const jobId of activeJobs) cancelled.add(jobId);
        queue = queue.then(dispose, dispose).catch(error => send({ type: 'ERROR', error: String(error?.message ?? error) }));
        return;
      }
      if (message.type === 'INIT') {
        if (!initPromise) {
          initPromise = initialize(message).catch(error => {
            send({ type: 'ERROR', phase: 'init', error: String(error?.message ?? error) });
            throw error;
          });
          initPromise.catch(() => {});
        }
        initPromise.then(() => send({ type: 'READY' }), () => {});
        return;
      }
      if (message.type === 'RUN') {
        queue = queue.then(() => runJob(message), () => runJob(message));
      }
    });
    return { dispose, get closed() { return closing; } };
  }

  return { install, version: 'sentence-worker88-v1' };
});
