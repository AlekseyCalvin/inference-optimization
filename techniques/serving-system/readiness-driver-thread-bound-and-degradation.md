---
id: readiness-driver-thread-bound-and-degradation
name: Bound readiness checks on a shared engine thread
category: serving-system
secondary_categories:
  - methodology
summary: "Keep the health endpoint independent of the engine. Bound the wait for live readiness
  diagnostics so a long prefill cannot block probes indefinitely. A timeout omits diagnostics rather
  than changing the readiness verdict."
hardware:
  - AMD Radeon 8060S / Strix Halo (gfx1151)
hardware_features:
  - one resident engine driver thread with command queue
  - HTTP health, readiness and metrics endpoints
model_features:
  - resident GGUF/MTP serving with long prefill ticks
  - startup readiness state and live loop snapshots
models:
  - Qwen3.5-35B-A3B
  - Qwen3.8-27B
bottleneck: latency/launch
related:
  - fast-readiness-signaling
  - sole-engine-service-independent-children
  - execution-failure-containment
  - capability-vs-evidence-speculative-admission
  - public-route-benchmark-provenance-and-baseline-scoping
projects:
  - project: hipengine
    status: default
    date: 2026-09-21
    result: "With the driver held and a 0.6 s command budget, /health answered independently and
      /ready returned ready: true within the budget plus test slack. The test simulated contention,
      not a production timeout."
lineage:
  origin: "Built in hipEngine after readiness probes behind a busy sole driver thread could return
    false engine_unavailable or queue behind long engine work."
  credit:
    - shisa-ai/hipEngine contributors
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/server/api.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/engine_service.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_server_ready_driver_bound.py
    - https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_server_ready_degradation.py
---

## What it does

The engine service runs on one driver thread. A readiness endpoint that synchronously reads live
engine state can queue behind a long prefill tick or context preparation and time out, making a
healthy service look unavailable. This technique keeps `/health` independent of the engine,
checks startup state and service health for `/ready`, and limits how long it waits for optional
live diagnostics. If the snapshot times out, an otherwise ready service still returns HTTP 200.

## How it works

- **Keep `/health` engine-free.** `/health` returns a static dict and never reads the engine, so
  it answers immediately even while the driver thread is held by a long prefill or context
  preparation.
- **Check service health before and after the snapshot.** A reported service failure overrides
  a successful startup. Missing diagnostics alone do not establish a failure.
- **Bound the snapshot read by the engine command budget.** `_engine_service_health` reads
  nonblocking `EngineService.health` hooks and catches `EngineCommandTimeout`, returning `None`
  for diagnostics instead of an error. `/ready` uses `await asyncio.to_thread(_live_loop_snapshot,
  engine)` to keep the event loop responsive. The engine enforces the command timeout (300 s
  by default) and logs `ENGINE_COMMAND_SLOW` after 10 s.
- **Degrade diagnostics, not readiness.** On timeout, omit the live snapshot fields and still
  answer 200 with `ready: true` and no `engine_unavailable`. A real fault reported by the health
  hook still fails readiness; an unreadable probe reports the failure rather than claiming a clean
  shutdown.
- **Do not add an endpoint-level `asyncio.wait_for`.** A command abandoned by a caller still runs
  on the sole driver thread; repeated polling with a short endpoint timeout can exhaust the
  default executor and leave queued work behind. Use the existing engine command budget.
- **Pin the error taxonomy separately.** Keep retryable 503/429, non-retryable 501,
  `Retry-After` clamping and alias integrity covered by tests so readiness degradation does not
  blur request-serving errors.

## Why it fits the hardware and the model

hipEngine serves resident GGUF models through one engine driver thread; a single prefill tick or
context-pool growth can occupy that thread for longer than a typical HTTP health-check timeout.
On gfx1151 and gfx1100, the service also runs MTP and resident batches, so a readiness probe that
waits behind a long tick can make an operator or load balancer mark a healthy service unhealthy.
Testing with a real `EngineService` held by a synthetic driver command exercises the same queueing
behavior without waiting for a real 300 s prefill. No live MTP-duration measurement was found
that holds the driver for the full default budget.

## Results

With the driver busy and a 0.6 s command timeout, `/health` answered without waiting for the
engine. `/ready` returned HTTP 200 with `ready: true` within the timeout plus test slack. A
separate test made every diagnostic read raise `EngineCommandTimeout`; the response omitted
live diagnostics without reporting `engine_unavailable`. The default command timeout was five
minutes.

## Tradeoffs and pitfalls

- **A timed-out diagnostic read is not a failed service.** Keep the startup readiness verdict and
  omit live fields; do not return 503 `engine_unavailable` for a diagnostics timeout.
- **A real health fault must still fail readiness.** Catch only the timeout for diagnostics; an
  unreadable probe or reported service failure should surface through the lifetime-check path.
- **Avoid endpoint timeouts on a single-driver queue.** `asyncio.wait_for` cancels the caller but
  not the driver command; repeated short timeouts can pile up work and exhaust the executor.
- **This mechanism is tested with a synthetic held driver.** There is no live measurement of a
  real MTP cycle holding the driver long enough to hit the 300 s default; treat the pressure test
  as mechanism coverage, not a long-prefill benchmark.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/server/api.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/generation/engine_service.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/ENVS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_server_ready_driver_bound.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/tests/test_unit_server_ready_degradation.py>)

## Related techniques

- [Fast readiness signaling: ready file, HTTP availability, front door from container start](<./fast-readiness-signaling.md>)
- [One model-owning engine service with independent child completion](<./sole-engine-service-independent-children.md>)
- [Contain execution failures by tracking which requests changed state](<./execution-failure-containment.md>)
- [Separate speculative decoding support from automatic selection](<./capability-vs-evidence-speculative-admission.md>)
- [Benchmark through the public route, record resolved provenance, and scope historical baselines](<../methodology/public-route-benchmark-provenance-and-baseline-scoping.md>)

<!-- END GENERATED REFERENCES -->
