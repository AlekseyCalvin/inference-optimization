---
id: parallel-hedged-range-download-hydration
name: Parallel hedged byte-range downloads for weight hydration from object storage
category: serving-system
secondary_categories:
  - offload-memory
  - hardware-os
summary: Fetch raw weight files from R2 as many concurrent HTTP Range requests (20-128 workers,
  16-128 MiB ranges) written at their file offsets, choose the mirror by time to first byte, and
  re-request ('hedge') any range that runs much slower than the median from an idle worker or
  another mirror, instead of single streams, tar archives or network volumes.
hardware:
  - Cloudflare R2 (mirrors weur, enam, wnam)
  - RunPod and Lambda rented GPUs (L4, RTX 4090, RTX 5090, H100, H200)
  - Nebius / RunPod 8xH200 nodes
hardware_features:
  - HTTP Range requests
  - host NIC bandwidth
  - positional writes (pwrite) into pre-sized files
model_features: []
models:
  - Qwen3.5-0.8B
  - Qwen3.5-2B
  - Qwen3.5-4B
  - Qwen3.8-27B
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - DeepSeek-V4.1-Flash-1214
bottleneck: other
related:
  - object-store-shard-splitting
  - overlap-engine-start-with-download
  - overlapped-download-h2d-weight-streaming
  - odirect-disk-overflow-hydration-buffer
  - r2-hydrated-ephemeral-gpu-jobs
  - header-only-manifest-byte-range
  - measured-network-cpu-aware-placement
  - cancel-slow-starting-hosts
  - hydration-dirty-page-writeback-throttling
  - runtime-env-from-object-storage
projects:
  - project: other:podtrain
    status: default
    date: 2026-10-08
    result: fixes a node that sat 10-14 min 'hydrating' on one slow response; db77f3f stopped won hedges
      retrying into freed chunks and double-counting bytes (a 27B pod reported 40.08 of 34.46 GB)
  - project: other:podtrain
    status: superseded
    date: 2026-10-01
    result: "27 s vs 45-51 s start, removed in 44ce2ec (2026-10-06): volumes pin pods to datacenters; R2
      hydration everywhere"
  - project: switchyard
    status: default
    date: 2026-10-11
    result: "fresh L4 EUR-IS-1: model hydration 590.3 MB/s (2B) and 515.1 MB/s (4B); launch -> first
      content 33.828 s (2B) and 43.539 s (4B) vs earlier archive runs 71.586 / 146.736 s"
  - project: pocket-engine
    status: default
    date: 2026-10-15
    result: 600-1,200 MB/s on most RunPod/Lambda hosts (8.6 GB of Qwen3.8-27B per host); one connection
      15-140 MB/s; 27B FP8 (31 GB) in 25-55 s
  - project: muse-serving
    status: default
    date: 2026-10-23
    result: "R4 rehearsal RunPod 1x H200 EU: 561.1 GB in ~12.3 min at 760 MB/s from podtrain-weur;
      planned 8xH200 run budgeted ~12.5 min of hydration inside the project's 60 node-minute total"
  - project: dsx
    status: default
    date: 2026-12-17
    result: "DeepSeek-V4.1-Flash-1214 quantization & publishing (r2_fast.py, stdlib-only pod client with controller-minted SigV4 presigned URLs -> zero R2 creds on pod): 64 MiB hedged downloads (48-64 workers, stall_s=20s, anytime tail hedge 3.5x median) hit 621.4-704.0 MB/s (252.6-302.3 GB in 406-429 s); flattened 256 MiB multipart uploads hit 854.5-868.6 MB/s (510.3 GB in 597 s, 553.9 GB in 638 s); renting a $0.315/h 7.3 Gbps cloud transfer pod published 555 GB across two HF Xet branches (242-636.7 MB/s) in 1.24 h for $0.39 vs ~3.8 MB/s local uplink"
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "Nebius 8xH200 eu-north1 spot: 555 GB in 16 min (568 MB/s, mirror enam chosen by a
      single-stream probe; the probe became 16-stream afterwards)"
lineage:
  origin: Hedged requests are the tail-latency technique described by Jeffrey Dean and Luiz Andre
    Barroso in 'The Tail at Scale' (CACM 2013); our sources do not cite it, and each loader here was
    built independently from measured stalls. the project team directed the raw-range form in
    Switchyard ('Doesn't R2 allow you to start downloads from an arbitrary location? ... stream it
    in chunks?' and 'Why do we need to store weights in a tar?', Codex Switchyard root thread lines
    ~19691 and ~19726, evening of 2026-10-11 Pacific). The Dean and Barroso paper is credited from
    general knowledge, not from our sources.
  credit:
    - Jeffrey Dean and Luiz Andre Barroso (hedged requests)
    - "the project team (direction: raw ranges, no tar)"
    - Claude Code for the project team (podtrain/Bullet Train hedging, r2fetch probe, Muse
      r2pull/hydrate.py)
    - Codex agents (Switchyard raw hydration)
  confidence: medium
  source_urls:
    - https://developers.cloudflare.com/r2/platform/limits/
    - https://github.com/aria2/aria2/issues/126
---

## What it does

Ephemeral GPU nodes have to pull tens to hundreds of GB of weights from object storage at every cold start. One
HTTP connection to R2 delivers 15-140 MB/s, so a single stream (or a tar archive piped through one decoder) wastes
most of a host's network. Many concurrent byte-range requests into the same objects reach 600-1,200 MB/s on good
hosts. But with many ranges in flight, a few always crawl (1-20 MB/s) and stretch the whole download by 10-40 s, or
by minutes if a connection trickles without ever timing out. Hedging handles that tail: a range that runs far longer
than the median is requested again by an idle worker, often from a different mirror, and the first copy to finish
wins.

## How it works

The common shape across all five implementations:

1. **Store raw files, not archives.** Weights are immutable raw objects (Switchyard keeps safetensors headers,
   tensor bytes, tokenizer and config in their original representation). Compression gains little on weights (BF16
   to about 78%, FP4 hardly at all) and a sequential tar reader prevents later parts of one big file from being
   consumed independently. Runtime envs and compiler caches, which do compress, stay as independent zstd frames.
2. **Presign on the controller.** Nodes receive expiring presigned URLs, never storage keys.
3. **Pick a mirror.** Time one range (Muse: one 64 MiB range of the largest object from each mirror in parallel,
   then a 16-stream rate) and take the fastest, defaulting to the bucket nearest the node's region unless it is
   measurably slower.
4. **Pre-size destination files and fan out ranges.** Each worker requests an exact interval and `pwrite`s it at
   the matching file offset through a small copy buffer. Muse's rule is "every worker takes the next 64 MiB range of
   the earliest unfinished item", so items arrive in plan order and gated groups (rootfs, then target weights)
   complete early.
5. **Guard the tail.** podtrain/Bullet: a connection silent for `STALL_S = 20` s is dropped and retried on the next
   mirror; once every range is requested, one running longer than `max(HEDGE_AFTER = 15 s, 3 x median)` gets a
   duplicate request on another mirror and the first to finish wins; no byte at all for `NO_PROGRESS_S = 120` s
   fails the run rather than billing to its time cap. Muse: any in-flight range older than
   `max(hedge_after = 20 s, 4 x median)` is handed to the next idle worker, at any time (not only at the end).
6. **Verify structurally, publish atomically.** Exact HTTP status (206 with an exact `Content-Range`), exact body
   length, then atomic rename of the complete directory. Hashes are computed at preparation; trusted startup checks
   structure only (Muse hashes a file once complete, while it is still in page cache).

Range sizes and concurrency in use: podtrain/Bullet 48 connections, 16 MiB ranges for groups marked `first` and
256 MiB `PART` otherwise; Switchyard 128 MiB ranges with a shared limit of 20 workers across runtime and model;
pocket-engine `r2fetch.py` 48 threads x 64 MiB; Muse 96 threads x 64 MiB (128 were tried and stalled `docker import`).

## Why it fits the hardware and the model

Cloudflare documents no egress, GET-rate or per-connection limits for R2 reads, so aggregate throughput scales with
connections until the host NIC or disk saturates. Per-host variance dominates: in EUR-IS-1 an L4 host got 220 MB/s
and a PRO 6000 host 952 MB/s, so each node should gate on its own measured download rather than a datacenter grade.
Large checkpoints (533-561 GB for the Muse target) turn every percent of tail into minutes of paid 8xH200 time.

## Results

| Project | Conditions | Measurement |
|---|---|---|
| pocket-engine probe | 29 RunPod/Lambda hosts, 8.6 GB of Qwen3.8-27B each, 48 threads x 64 MiB, nearest mirror | 600-1,200 MB/s on most hosts; one connection 15-140 MB/s; a few ranges at 1-20 MB/s added 10-40 s; Bullet's older loader medians 150-400 MB/s |
| Switchyard raw ranges | fresh L4 pods EUR-IS-1, 20 workers x 128 MiB, no GPU cache | model hydration 6.398 s / 590.3 MB/s (2B), 16.354 s / 515.1 MB/s (4B); launch -> first content 33.828 / 43.539 s (earlier archive runs 71.586 / 146.736 s, different controller and region) |
| Switchyard raw ranges | fresh RTX 4090, 4B, published GPU cache | raw weight hydration 10.963 s; scheduler start -> first content 29.172 s |
| podtrain network volumes (superseded) | RunPod, volume per datacenter | 27 s vs 45-51 s start; removed because volumes pin pods to datacenters |
| Muse r2pull | R4 rehearsal, RunPod 1x H200 EU, mirror podtrain-weur | 561.1 GB in ~12.3 min at 760 MB/s |
| Muse plan | October 8xH200 timeline, the project's budget of 60 node-minutes in total, 55-min watchdog | hydration of the 533 GB target plus 48-shard rootfs planned at ~12.5 min after a ~1 min boot |
| Muse hydrate.py | Nebius 8xH200 eu-north1 spot, mirror enam | 555 GB in 16 min (568 MB/s) |

Switchyard's raw path deliberately had no retry or stall recovery, and a separate EUR-IS-2 host recorded a 145 s
body-await outlier on one 128 MiB range (0.293 s spent writing it). That is the failure hedging exists for.

## Tradeoffs and pitfalls

- A trickling connection never trips a plain socket timeout. Use a stall timer on bytes delivered, plus a
  whole-download no-progress watchdog.
- When a hedge loses, stop it. Bullet's first version let the losing copy retry into a chunk whose buffer was
  already extracted and freed (`memoryview: a bytes-like object is required, not NoneType`), and both copies counted
  their bytes, so a 27B pod reported 40.08 of 34.46 GB. Count each range's bytes once.
- Hedging only at the end is too late: in Muse's R4 rehearsal, stuck ranges were hedged only after everything else
  had been requested, so "hedge anytime" replaced it.
- Piping curl into tar broke on R2 connection resets (pocket-engine bench kit); download each chunk whole to
  `/dev/shm` with retries before extraction. Muse's R4 also hit an extractor dying while spawning bash, fixed with
  extraction retries.
- A single time-to-first-byte probe is noisy; Muse uses a 16-stream rate probe and a region preference.
- Too many threads hurt downstream stages: Muse saw `docker import` stall at 15 GB of 37 under 128 download threads.
- Off-the-shelf tools fall short: aria2c caps `-x` at 16 connections per server and rclone defaults to 4 streams.
- Network volumes start faster but lock placement to one datacenter; object storage plus a fast loader keeps the
  whole market available.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Limits](<https://developers.cloudflare.com/r2/platform/limits/>)
- [Increment number of max-connection-per-server](<https://github.com/aria2/aria2/issues/126>)

## Related techniques

- [Split giant checkpoint shards into ~5 GB parts for object-store downloads](<./object-store-shard-splitting.md>)
- [Start the engine before hydration finishes, gated on readiness markers](<./overlap-engine-start-with-download.md>)
- [Stream weights to final GPU tensors as bytes land](<./overlapped-download-h2d-weight-streaming.md>)
- [O_DIRECT disk overflow instead of tmpfs for hydration buffers](<./odirect-disk-overflow-hydration-buffer.md>)
- [R2-hydrated ephemeral rented GPU jobs with watchdogs](<../methodology/r2-hydrated-ephemeral-gpu-jobs.md>)
- [Checkpoint manifest and selective tensor extraction from safetensors headers via HTTP byte ranges](<./header-only-manifest-byte-range.md>)
- [Host placement by measured object-store throughput and single-thread CPU speed](<./measured-network-cpu-aware-placement.md>)
- [Cancel slow-starting hosts from measured hydration bandwidth and image-pull timeouts](<./cancel-slow-starting-hosts.md>)
- [Diagnose hydration stalls as dirty-page writeback throttling (balance_dirty_pages) and drop build-only components from serving](<./hydration-dirty-page-writeback-throttling.md>)
- [Ship the Python/vLLM runtime env from object storage instead of a large image](<./runtime-env-from-object-storage.md>)

<!-- END GENERATED REFERENCES -->
