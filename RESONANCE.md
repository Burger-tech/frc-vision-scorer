# Resonance's Parallax

This is a fork of [Paradox2102/frc-vision-scorer](https://github.com/Paradox2102/frc-vision-scorer),
tuned for [Resonance Scouting](https://github.com/Burger-tech/resonance-scouting). Resonance rents
cloud GPUs that run Parallax on every match of an event, nobody watching. It reads only robot
positions and team labels (cycles, movement, defense, auto paths, where robots drive).

It stays under the AGPL-3.0, like upstream: see [LICENSE](LICENSE).

## What's different

| Change | Why | Upstream behaviour |
|---|---|---|
| `headless` setting, on by default | No HUD is drawn, no picture frames go out on the websocket, and no HUD video is recorded or rendered afterwards. `meta.json`, which the scouting metrics read, is unchanged. | `HEADLESS=0` |
| `frame_export_workers` | The SAM3 frame export resizes and JPEG-encodes each camera view on a thread pool while the next frame decodes. Same files, byte for byte. | `FRAME_EXPORT_WORKERS=1` |
| `sam3_keep_models`, on by default | Built SAM3 predictors stay on the GPU for the next match instead of being rebuilt from the checkpoint every job (~30-40 s a match). Only on cards with 40 GB or more; smaller cards free them for the judge, as upstream does. | `SAM3_KEEP_MODELS=0` |
| SAM3 step timings | Each view's tracking time is split into detector calls, SAM3 session opens, prompts, propagation and the tracker's own work, saved as `timings['sam3.<step>']` and printed per view. Only measures; changes no results. | Only the `sam3_tracking` total |
| Boundary detector reads forward | SAM3's boundary detector decodes full-resolution frames every 2 s of footage (0.5 s in the opening), plus the frame before each for motion. Upstream seeks twice per call (~330 ms on 60 fps 1080p); `web/frame_reader.py` reads the motion frame first and grabs forward (~95 ms at 2 s gaps, ~26 ms at 0.5 s). Seeking and decoding forward give identical pixels, so detections are unchanged. | Two seeks per boundary |
| Judge preprocesses outside its lock | `/v1/systemone` builds the prompt and preprocesses images before taking the GPU lock, so one request's CPU work overlaps another's forward pass. Same answers. | Everything under the lock |
| `phase_a_batch`, off by default | Selective tracking first runs the detector and person model on every exported frame, one at a time (~100 s a match on main). With N > 1, `web/batch_detect.py` reads N frames ahead and runs each model once per N frames, then narrows each result to the confidence the cascade asks for. On qm1 frames (CPU) batched and single results had the same boxes within 0.0001 px; The same block also embeds every robot crop in one S4 pass (`S4RobotEmbedder.embed_many`) instead of one pass per frame; the embed step then reads the stored vectors. | One frame per model call |
| `selective_spare_auto`, off by default | With `selective_sam_budget_frac` < 1, frames up to the end of auto (+ `selective_spare_auto_seconds`, 3 s) always get SAM and don't count toward the budget, so the budget thins out teleop only. The qm1 runs showed the budget costs auto paths, not teleop. | The budget counts every frame |

Resonance's runner also sends these settings with every match. They exist upstream too:
`floor_fuel_track`, `airborne_corner_views`, `fuel_final_labels`, `announcer` and
`robot_height_sidecar` off (2026 fuel tracking and commentary, which Resonance doesn't use). It
keeps `sam3_parallel_views` off: on qm1 it lost a fifth of the robot coverage in auto and was
slower than tracking the views one after another.

## Resonance match profile

The Resonance runner sets `RESONANCE_MATCH_PROFILE=1` for live processing. The local
or RunPod job driver checks the **running** app's `/api/settings` before submission.
It sets only advertised options, never edits the saved swarm, and respects explicit
job overrides. Old drivers ignore the flag. If settings are unavailable, processing
uses the original job config.

- `resonance_tracking_only=true` skips the scoring detector, hub updates, ball
  attribution and score OCR. Use this only for scouting: replay scores are zero,
  not official scores. It requires headless mode with floor fuel, announcer and
  final fuel labels off. Clock scanning, team-number reads, window labels, person
  detection and the Kalman fallback's main robot detector still run.
- `analysis_batch=4` batches the analysis prefetch detectors by model and image
  shape and groups full-resolution S4 crops across cameras before fusion. This is
  separate from `phase_a_batch=16`. It also allows up to four CPU workers for
  final-label crops and JPEG preparation, respecting the CPU quota. The worker
  pool never makes requests: reader call counts, batch sizes and order stay the
  same. `window_labels.video_s` measures the video pass and `window_labels.payload_s`
  the time preparing requests when pooled. To disable these opt-ins, submit
  `analysis_batch=1` and `resonance_tracking_only=false` in the job config.
- S4 writes normalized RGB planes directly into the input batch. Bumper reads
  reuse the aligned native image instead of warping it twice. With the optional
  Clef multi-frame reader, raw legibility still decides which crops to use; only
  selected crops are deinterlaced, on the read worker instead of the frame loop.
- The Phase A sweep reads at most one extra block of JPEGs while inferring. Models
  reduce their own batch sizes on memory pressure. A terminal detector failure
  warns and retries the view using uniform tracking. A missing export stops the job
  before a filename gap can shift source timestamps. Unused intermediate frames
  advance without BGR conversion unless raw fuel tracking needs them.

For comparisons use the same videos, hardware and warmed models. Check per-team
coverage in auto and teleop, unidentified time, swaps and path gaps, not just speed.
The websocket still reports the core processing time. Replay `timings.core` preserves
that measurement. The metadata file measures through final labeling; the database's
`processing_sec` / `timings.total` also includes saving the replay (`replay.finalize`).
The driver's `wall_final_s` includes submission and waiting for the replay.
`identity.final` includes window labels. `torch.compile` measures lazy Dynamo compile
scopes when available. `peak.rss_mib` and `peak.torch_vram_mib` are half-second
samples of process RSS and torch allocations, not whole-card measurements. These
counters include concurrent work in the same process. Stages overlap; don't sum them.

## Measured (before the match profile)

RunPod L40S, event 2026code, match qm1 each time, one GPU:

| Run | Whole job | SAM3 | Robot-seconds seen in auto |
|---|---|---|---|
| upstream defaults | 1598 s | 706 s | 92.5 |
| runner settings + `headless`, parallel views on | 978 s | 638 s (wall) | 73.9 |
| runner settings + `headless`, parallel views off | 929 s | 648 s | 92.5 |
| all fork changes, parallel views off (repeat) | 929 s | 671 s | 92.7 |

Speed settings on 2026code qm1, one L40S (2026-12-14), each on top of the
runner settings and every fork change above. "Seen" is robot-seconds with a
tracked position; "unidentified" is teleop robot-seconds without a team.

| Setting | Whole job | Auto seen | Teleop seen | Unidentified teleop | Verdict |
|---|---|---|---|---|---|
| none (baseline) | 929 s | 92.7 | 562.5 | 133.0 | |
| `sam3_compile` | 684 s | 92.5 | 570.2 | 132.7 | kept |
| `sam3_multiplex` | main view alone 909 s (stopped) | | | | slower |
| `selective_mask_prop` off | 851 s | 76.6 | 584.5 | 192.5 | worse |
| `sam3_track_fps` 5 | 473 s | 83.7 | 589.6 | 130.7 | loses auto (7725: 3 s) |
| `selective_sam_budget_frac` 0.5 | 379 s | 74.0 | 570.1 | 142.2 | loses auto |
| `sam3_compile` + budget 0.5 + `selective_spare_auto` + `phase_a_batch` 16 | 579 s (wall 651, first job on the pod) | 92.7 | 586.2 | 126.8 | |
| same, budget 0.35 | 485 s (wall 554) | 92.5 | 582.9 | 144.8 | |
| same as the first, no `phase_a_batch` | 516 s (wall 583) | 92.7 | 595.2 | 134.3 | |
| as the first, with block embedding (9d515fb4), first job on the pod | 632 s (wall 697) | 92.7 | 582.1 | 145.5 | |
| block embedding, budget 0.35, second job | 432 s (wall 495) | 92.5 | 598.2 | 129.5 | on for cloud runs |

Sparing auto brought 7725's auto back to 18.7 s (3 s with the plain budget).
Batching cut the main view's detector sweep from 73 s to 53 s. Embedding the block
in one S4 pass took the main view's whole sweep (detect + embed) from 105 s to 55 s
when warm; the first job on a pod also pays for SAM3 compiling, so compare warm jobs.

With the 0.5 budget, SAM3 propagation is only ~47 s; what's left is selective
mode's per-frame detector sweep (~146 s over both views, see `phase_a_batch`)
and the tracker's own Python (~148 s).

Two jobs on one L40S at once (two app processes sharing `SAM_PHASE_LOCK_FILE`,
qm1 and qm2 started together): both finished in 1705 s. Run one after the
other they take roughly 1050 s + 950 s of wall time, so the gain is about 15%,
not worth teaching the swarm to run two jobs per pod yet. SAM3 tracking is
the part that can't overlap.

## Keeping up with upstream

```bash
git remote add upstream https://github.com/Paradox2102/frc-vision-scorer.git   # once
git fetch upstream
git merge upstream/main
```

Resonance's changes are kept small and behind settings so merges stay easy.
