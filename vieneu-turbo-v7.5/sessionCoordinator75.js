(function (global) {
  'use strict';

  function abortError(message = 'Operation cancelled') {
    const err = new Error(message);
    err.name = 'AbortError';
    return err;
  }

  function timeoutError(key, ms) {
    const err = new Error(`Session creation timed out for "${key}" after ${ms} ms`);
    err.name = 'TimeoutError';
    err.sessionKey = key;
    err.timeoutMs = ms;
    return err;
  }

  function checkAborted(signal) {
    if (signal?.aborted) {
      throw signal.reason instanceof Error
        ? signal.reason
        : abortError(typeof signal.reason === 'string' ? signal.reason : 'Operation cancelled');
    }
  }

  /**
   * Serializes and deduplicates all ONNX Runtime InferenceSession creation.
   *
   * Rationale (V7.5 conflict matrix):
   *   Concurrent creation of a GPU decoder session with either CPU acoustic
   *   or CPU decoder session timed out 30/30 times across GTX 1050 Ti and
   *   RX 580. All session creation therefore passes through this single queue.
   *
   * Note: A JS timeout cannot interrupt a hung WASM/ONNX call in-place.
   * Provide `onStall({ key, timeoutMs, error })` to terminate the affected
   * worker and recreate a fresh coordinator in a replacement worker.
   */
  class SessionCoordinator {
    constructor(options = {}) {
      this.queue = Promise.resolve();
      this.sessions = new Map();       // key -> Promise<session>
      this.resolved = new Map();       // key -> session (for disposal)
      this.released = new WeakSet();   // idempotent release guard
      this.controllers = new Map();    // key -> Set<AbortController>
      this.epoch = 0;
      this.disposed = false;
      this.activeCreations = 0;
      this.peakCreations = 0;
      this.defaultTimeoutMs = options.defaultTimeoutMs ?? 30000;
      this.onStall = options.onStall ?? null;
      this.onEvent = options.onEvent ?? null;
      this.events = [];
    }

    _emit(type, key, extra = {}) {
      const event = {
        type,
        key,
        epoch: this.epoch,
        t: typeof performance !== 'undefined' ? performance.now() : Date.now(),
        ...extra,
      };
      this.events.push(event);
      if (this.events.length > 500) this.events.shift();
      this.onEvent?.(event);
    }

    has(key) {
      return this.sessions.has(key);
    }

    isReady(key) {
      return this.resolved.has(key);
    }

    /**
     * Acquire (or reuse) a session created via `factory({ signal })`.
     * All factories execute strictly one at a time in FIFO order.
     */
    acquire(key, factory, options = {}) {
      if (this.disposed) {
        return Promise.reject(abortError('SessionCoordinator has been disposed'));
      }
      if (this.sessions.has(key)) {
        this._emit('dedup', key);
        return this.sessions.get(key);
      }

      const timeoutMs = options.timeoutMs ?? this.defaultTimeoutMs;
      const callerSignal = options.signal ?? null;
      const internalController = new AbortController();
      const callEpoch = this.epoch;

      if (!this.controllers.has(key)) this.controllers.set(key, new Set());
      this.controllers.get(key).add(internalController);

      const onCallerAbort = () => {
        internalController.abort(callerSignal.reason ?? abortError(`Cancelled "${key}"`));
      };
      if (callerSignal) {
        if (callerSignal.aborted) onCallerAbort();
        else callerSignal.addEventListener('abort', onCallerAbort, { once: true });
      }

      this._emit('queued', key, { timeoutMs });

      const run = async () => {
        // Check cancellation / disposal / epoch before touching ONNX Runtime.
        if (this.disposed || this.epoch !== callEpoch) {
          throw abortError(`Stale creation skipped for "${key}"`);
        }
        checkAborted(internalController.signal);

        this.activeCreations++;
        if (this.activeCreations > this.peakCreations) {
          this.peakCreations = this.activeCreations;
        }
        this._emit('started', key, { activeCreations: this.activeCreations });

        let timer = null;
        let timedOut = false;
        let raceSettled = false;

        try {
          const work = Promise.resolve().then(() => factory({ signal: internalController.signal }));
          // Always clean up a session if it resolves after timeout/cancel/disposal.
          work.then(
            (session) => {
              if (raceSettled || this.disposed || this.epoch !== callEpoch || internalController.signal.aborted) {
                this._safeRelease(key, session);
              }
            },
            () => {}
          );

          const raceTargets = [work];

          if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
            raceTargets.push(
              new Promise((_, reject) => {
                timer = setTimeout(() => {
                  timedOut = true;
                  const err = timeoutError(key, timeoutMs);
                  this._emit('timeout', key, { timeoutMs });
                  internalController.abort(err);
                  // Trigger external worker termination/recovery if provided.
                  if (typeof this.onStall === 'function') {
                    Promise.resolve().then(() => this.onStall({ key, timeoutMs, error: err }));
                  }
                  reject(err);
                }, timeoutMs);
              })
            );
          }

          const abortPromise = new Promise((_, reject) => {
            if (internalController.signal.aborted) {
              reject(internalController.signal.reason ?? abortError(`Cancelled "${key}"`));
              return;
            }
            internalController.signal.addEventListener(
              'abort',
              () => {
                reject(internalController.signal.reason ?? abortError(`Cancelled "${key}"`));
              },
              { once: true }
            );
          });
          raceTargets.push(abortPromise);

          const session = await Promise.race(raceTargets).catch((err) => {
            raceSettled = true;
            throw err;
          });

          // If cancelled/disposed/timed out after factory resolved, release immediately.
          if (this.disposed || this.epoch !== callEpoch || internalController.signal.aborted) {
            raceSettled = true;
            await this._safeRelease(key, session);
            throw internalController.signal.reason ?? abortError(`Discarded late session "${key}"`);
          }

          this.resolved.set(key, session);
          this._emit('ready', key);
          return session;
        } catch (err) {
          this._emit(timedOut ? 'stalled' : err?.name === 'AbortError' ? 'cancelled' : 'failed', key, {
            error: err?.message ?? String(err),
          });
          throw err;
        } finally {
          if (timer !== null) clearTimeout(timer);
          this.activeCreations--;
        }
      };

      const task = this.queue.then(run, run);
      this.sessions.set(key, task);

      // Keep queue unblocked even after failures or cancellations.
      this.queue = task.catch(() => {});

      task.catch(() => {
        if (this.sessions.get(key) === task) {
          this.sessions.delete(key);
        }
        this.resolved.delete(key);
      }).finally(() => {
        if (callerSignal) callerSignal.removeEventListener('abort', onCallerAbort);
        const set = this.controllers.get(key);
        if (set) {
          set.delete(internalController);
          if (set.size === 0) this.controllers.delete(key);
        }
      });

      return task;
    }

    async _safeRelease(key, session) {
      if (!session || this.released.has(session)) return;
      this.released.add(session);
      try {
        if (typeof session.release === 'function') await session.release();
        else if (typeof session.dispose === 'function') await session.dispose();
        else if (typeof session.close === 'function') await session.close();
        this._emit('released', key);
      } catch (err) {
        this._emit('release-error', key, { error: err?.message ?? String(err) });
      }
    }

    async release(key) {
      const pending = this.sessions.get(key);
      const ready = this.resolved.get(key);
      this.sessions.delete(key);
      this.resolved.delete(key);

      const set = this.controllers.get(key);
      if (set) {
        for (const c of set) c.abort(abortError(`Released "${key}"`));
        this.controllers.delete(key);
      }

      if (ready) {
        await this._safeRelease(key, ready);
        return true;
      }
      if (pending) {
        const session = await pending.catch(() => null);
        if (session) {
          await this._safeRelease(key, session);
          return true;
        }
      }
      return false;
    }

    cancel(key, reason = 'Cancelled by caller') {
      const set = this.controllers.get(key);
      if (!set) return false;
      for (const c of set) c.abort(abortError(reason));
      return true;
    }

    cancelAll(reason = 'Cancelled all pending sessions') {
      this.epoch++;
      for (const set of this.controllers.values()) {
        for (const c of set) c.abort(abortError(reason));
      }
      this.controllers.clear();
    }

    async disposeAll() {
      this.disposed = true;
      this.cancelAll('SessionCoordinator disposed');
      const keys = new Set([...this.resolved.keys(), ...this.sessions.keys()]);
      const tasks = [];
      for (const key of keys) {
        tasks.push(this.release(key));
      }
      await Promise.allSettled(tasks);
      this.queue = Promise.resolve();
    }
  }

  /**
   * GPU-first initialization orchestrator with lazy serialized CPU fallback.
   *
   * Supported benchmark arms:
   *   - 'A': Legacy V7.3 production behavior (passthrough hook)
   *   - 'B': GPU-first (backbone + GPU decoder concurrent, GPU acoustic after
   *          backbone ready, CPU sessions deferred until fallback)
   *   - 'C': B + concurrent synthetic decoder warmup after GPU decoder ready
   *   - 'D': B + early token generation allowed as soon as GPU backbone +
   *          GPU acoustic are ready (while GPU decoder finishes setup)
   *   - 'cpu': Direct serialized CPU-only initialization (no WebGPU)
   */
  class GPUFirstInitializer75 {
    constructor({
      coordinator,
      initBackbone,
      createGPUDecoder,
      initGPUAcoustic,
      warmupGPUDecoder,
      cleanupGPU,
      createCPUAcoustic,
      createCPUDecoder,
      recoverWorker,
      onEvent,
    }) {
      this.coordinator = coordinator ?? new SessionCoordinator({ onEvent });
      this.initBackbone = initBackbone;
      this.createGPUDecoder = createGPUDecoder;
      this.initGPUAcoustic = initGPUAcoustic;
      this.warmupGPUDecoder = warmupGPUDecoder ?? null;
      this.cleanupGPU = cleanupGPU ?? (async () => {});
      this.createCPUAcoustic = createCPUAcoustic;
      this.createCPUDecoder = createCPUDecoder;
      this.recoverWorker = recoverWorker ?? null;
      this.onEvent = onEvent ?? null;
      this.state = { mode: null, arm: null, backbone: null, acoustic: null, decoder: null, fallbackReason: null };
    }

    async initialize({ arm = 'B', signal, decoderTimeoutMs = 30000 } = {}) {
      const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const timings = {};
      const mark = (name) => {
        timings[name] = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startedAt;
      };

      if (arm === 'cpu') {
        return this._initCPUOnly({ signal, decoderTimeoutMs, timings, mark, reason: null });
      }

      if (arm === 'A') {
        // Arm A retains V7.3 production behavior as an explicit selectable fallback.
        const [backbone, decoder] = await Promise.all([
          this.initBackbone({ signal }),
          this.coordinator.acquire('gpu-decoder', this.createGPUDecoder, { signal, timeoutMs: decoderTimeoutMs }),
        ]);
        const acoustic = await this.initGPUAcoustic({ backbone, signal });
        mark('readyMS');
        this.state = { mode: 'gpu', arm: 'A', backbone, acoustic, decoder, fallbackReason: null };
        return { ...this.state, timings, canGenerateEarly: false };
      }

      // Arms B, C, D: GPU-first initialization.
      let stalled = false;
      const origOnStall = this.coordinator.onStall;
      this.coordinator.onStall = (info) => {
        stalled = true;
        origOnStall?.(info);
      };

      let backbone = null;
      let decoder = null;
      let acoustic = null;

      try {
        checkAborted(signal);

        // 1. Start GPU backbone and GPU decoder concurrently.
        //    Backbone is pure WebGPU (no ONNX session), so it does not block the coordinator.
        const backbonePromise = Promise.resolve()
          .then(() => this.initBackbone({ signal }))
          .then((res) => {
            mark('backboneReadyMS');
            return res;
          });

        const decoderPromise = this.coordinator
          .acquire('gpu-decoder', this.createGPUDecoder, { signal, timeoutMs: decoderTimeoutMs })
          .then(async (session) => {
            mark('decoderReadyMS');
            if (arm === 'C' && this.warmupGPUDecoder) {
              await this.warmupGPUDecoder(session, { signal });
              mark('decoderWarmupMS');
            }
            return session;
          });

        // 2. Initialize GPU acoustic as soon as backbone dependency is ready.
        const acousticPromise = backbonePromise.then(async (bb) => {
          checkAborted(signal);
          const ac = await this.initGPUAcoustic({ backbone: bb, signal });
          mark('acousticReadyMS');
          return ac;
        });

        // Arm D allows token generation once backbone + GPU acoustic are ready,
        // while the GPU decoder finishes initializing in parallel.
        if (arm === 'D') {
          [backbone, acoustic] = await Promise.all([backbonePromise, acousticPromise]);
          mark('earlyGenerateReadyMS');
          this.state = {
            mode: 'gpu',
            arm,
            backbone,
            acoustic,
            decoder: null,
            decoderPromise,
            fallbackReason: null,
          };
          // Do not swallow decoder errors; caller awaits decoderPromise before decoding.
          decoderPromise.then(
            (d) => {
              this.state.decoder = d;
              mark('readyMS');
            },
            () => {}
          );
          return {
            ...this.state,
            timings,
            canGenerateEarly: true,
            waitForDecoder: async () => {
              try {
                const d = await decoderPromise;
                this.state.decoder = d;
                return d;
              } catch (err) {
                if (signal?.aborted) throw err;
                return this._fallbackToCPU({
                  reason: err?.message ?? String(err),
                  stalled: stalled || err?.name === 'TimeoutError',
                  signal,
                  decoderTimeoutMs,
                  timings,
                  mark,
                });
              }
            },
          };
        }

        [backbone, decoder, acoustic] = await Promise.all([backbonePromise, decoderPromise, acousticPromise]);
        mark('readyMS');
        this.state = { mode: 'gpu', arm, backbone, acoustic, decoder, fallbackReason: null };
        return { ...this.state, timings, canGenerateEarly: false };
      } catch (err) {
        if (signal?.aborted || err?.name === 'AbortError') {
          await this._cleanupFailedGPU();
          throw err;
        }
        return this._fallbackToCPU({
          reason: err?.message ?? String(err),
          stalled: stalled || err?.name === 'TimeoutError',
          signal,
          decoderTimeoutMs,
          timings,
          mark,
        });
      } finally {
        this.coordinator.onStall = origOnStall;
      }
    }

    async _cleanupFailedGPU() {
      await Promise.allSettled([
        this.coordinator.release('gpu-decoder'),
        Promise.resolve().then(() => this.cleanupGPU()),
      ]);
      this.state = { mode: null, arm: this.state.arm, backbone: null, acoustic: null, decoder: null, fallbackReason: null };
    }

    async _fallbackToCPU({ reason, stalled, signal, decoderTimeoutMs, timings, mark }) {
      this.onEvent?.({ type: 'gpu-fallback', reason, stalled });
      await this._cleanupFailedGPU();

      // If an ONNX Runtime session hung, terminate the affected worker and
      // switch to a fresh coordinator/worker before attempting CPU recovery.
      if (stalled && typeof this.recoverWorker === 'function') {
        const recovered = await this.recoverWorker({ reason });
        if (recovered?.coordinator) this.coordinator = recovered.coordinator;
        if (recovered?.createCPUAcoustic) this.createCPUAcoustic = recovered.createCPUAcoustic;
        if (recovered?.createCPUDecoder) this.createCPUDecoder = recovered.createCPUDecoder;
        this.onEvent?.({ type: 'worker-recovered', reason });
      }

      return this._initCPUOnly({ signal, decoderTimeoutMs, timings, mark, reason });
    }

    async _initCPUOnly({ signal, decoderTimeoutMs, timings, mark, reason }) {
      checkAborted(signal);
      // Both CPU sessions go through the shared coordinator, so they are strictly serialized.
      const cpuAcoustic = await this.coordinator.acquire('cpu-acoustic', this.createCPUAcoustic, {
        signal,
        timeoutMs: decoderTimeoutMs,
      });
      mark('cpuAcousticReadyMS');

      const cpuDecoder = await this.coordinator.acquire('cpu-decoder', this.createCPUDecoder, {
        signal,
        timeoutMs: decoderTimeoutMs,
      });
      mark('cpuDecoderReadyMS');
      mark('readyMS');

      this.state = {
        mode: 'cpu',
        arm: this.state.arm ?? 'cpu',
        backbone: null,
        acoustic: cpuAcoustic,
        decoder: cpuDecoder,
        fallbackReason: reason,
      };
      return { ...this.state, timings, canGenerateEarly: false };
    }

    /**
     * Lazy CPU fallback helper for runtime GPU device loss or decoder failure.
     */
    async handleDeviceLoss(reason = 'GPU device lost', options = {}) {
      return this._fallbackToCPU({
        reason,
        stalled: false,
        signal: options.signal,
        decoderTimeoutMs: options.decoderTimeoutMs ?? 30000,
        timings: {},
        mark: () => {},
      });
    }

    async dispose() {
      await Promise.allSettled([
        this.coordinator.disposeAll(),
        Promise.resolve().then(() => this.cleanupGPU()),
      ]);
    }
  }

  const exportsObj = { SessionCoordinator, GPUFirstInitializer75 };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  } else {
    global.SessionCoordinator = SessionCoordinator;
    global.GPUFirstInitializer75 = GPUFirstInitializer75;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
