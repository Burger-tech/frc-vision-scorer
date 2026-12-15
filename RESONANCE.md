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
| `phase_a_batch`, off by default | Selective tracking first runs the detector and person model on every exported frame, one at a time (~100 s a match on main). With N > 1, `web/batch_detect.py` reads N frames ahead and runs each model once per N frames, then narrows each result to the confidence the cascade asks for. On qm1 frames (CPU) batched and single results had the same boxes within 0.0001 px; needs a GPU A/B before it goes on. | One frame per model call |

Resonance's runner also sends these settings with every match. They exist upstream too:
`floor_fuel_track`, `airborne_corner_views`, `fuel_final_labels`, `announcer` and
`robot_height_sidecar` off (2026 fuel tracking and commentary, which Resonance doesn't use). It
keeps `sam3_parallel_views` off: on qm1 it lost a fifth of the robot coverage in auto and was
slower than tracking the views one after another.

## Measured

RunPod L40S, event 2026code, match qm1 each time, one GPU:

| Run | Whole job | SAM3 | Robot-seconds seen in auto |
|---|---|---|---|
| upstream defaults | 1598 s | 706 s | 92.5 |
| runner settings + `headless`, parallel views on | 978 s | 638 s (wall) | 73.9 |
| runner settings + `headless`, parallel views off | 929 s | 648 s | 92.5 |
| all fork changes, parallel views off (repeat) | 929 s | 671 s | 92.7 |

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
