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

Resonance's runner also sends these settings with every match. They exist upstream too:
`floor_fuel_track`, `airborne_corner_views`, `fuel_final_labels`, `announcer` and
`robot_height_sidecar` off (2026 fuel tracking and commentary, which Resonance doesn't use), and
`sam3_parallel_views` on (the camera views track at the same time on 48 GB cards).

## Measured

RunPod L40S, event 2026code, one GPU:

| Match | Settings | Whole job |
|---|---|---|
| qm1 | upstream defaults | 1598 s |
| qm2 | runner settings + `headless` | 801 s |

## Keeping up with upstream

```bash
git remote add upstream https://github.com/Paradox2102/frc-vision-scorer.git   # once
git fetch upstream
git merge upstream/main
```

Resonance's changes are kept small and behind settings so merges stay easy.
