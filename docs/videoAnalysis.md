# Video analysis of a futsal clip

`analyzeVideo` applies the working pipeline to a clip that has no annotations: it detects the
ball, tracks players, estimates court homographies, assigns teams and goalkeepers, measures the
match statistics and writes an annotated video and a report. It is an application of the
methods that the sealed validation commands evaluate. It reuses their rules and frozen
configurations unchanged, but its output on a new clip is not validated and is not a research
result.

The input is a short clip from one continuous broadcast camera. Full matches, half time with a
change of ends, replays and camera cuts are not handled (see [Limits](#limits)).

## Models and rules

[videoAnalysis.yaml](../configs/video/videoAnalysis.yaml) pins configuration 4 at the working
seed 44 checkpoints by SHA-256. A checkpoint with another hash is refused. To use other models,
copy the file, change the hashes and pass the copy with `--config`.

| Step | Model or rule | Source configuration |
| --- | --- | --- |
| Ball | ball-only YOLO26m (`ballMixedMSeed44`), detector only, most confident ball at 0.25 | `researchValidation.yaml` operational confidence |
| Players | generic player YOLO26m (`playerMixedMSeed44`), native BoT-SORT, ReID off | [tracking](tracking.md), `tracking.yaml` |
| Court | landmark YOLO26m (`courtMAugmentationSeed44`), robust homography per frame | [homography](homography.md) |
| Geometry | checked temporal fill and fixed-centre PTZ camera, policy `interpolatedCheckedPtzVerified` | [fill](homographyFill.md), [PTZ](ptzCamera.md) |
| Teams | SigLIP torso embeddings, UMAP + KMeans, role rules, appearance outliers, per-track aggregation and the track consistency rules | [team roles](teamRoles.md), `teamAssignmentRules.yaml` |
| Statistics | possession, positions, observed distance, heatmap zones, court zones, team shape | [possession](possession.md), [track distance](trackDistance.md), [heatmaps](heatmaps.md), [zones](courtZones.md), [team shape](teamShape.md) |

Ball and court inference uses the minimal letterbox (`rect`) of the sealed validation
evaluations; players use the tracker settings of `trackRun`. The ball is not tracked, because
the native trackers dropped about 43% of the ball detections on validation.

The clip is treated as one match, one source and one tracker segment. Team A is the team
whose projected outfield players have the lower mean court x, so it defends Side A in the clip;
without enough verified projections, the names A and B are arbitrary (`none` in the report).

### Frame rate

The frozen frame counts refer to the 30 fps validation videos. They are converted through
seconds to the frame rate of the clip, rounding half up: the possession hold (0.2 s) and switch
(0.1 s), the maximum fill gap (0.5 s), the clean-crop run that splits a track (0.5 s) and the
frames over the team limit before a part loses its team (0.5 s). `evaluation.json` records both values. Seconds use the
container frame rate.

### Reserved test videos

The registered own videos that contain reserved test matches are listed by hash in the
configuration. Such a video is refused, unless the requested frames lie inside one reviewed
interval of a training or validation match (for example match12 in `jogo9-16.mp4`). A re-encoded
copy is not recognized, so never analyse test-match footage.

## Run

Install the `trainingGpu`, `tracking`, `teamFeatures`, `teamClustering` and `reporting` extras.
Cache the SigLIP snapshot once, as described in [team roles](teamRoles.md#commands). On the server:

```bash
FUTSAL_VIDEO=/path/clip.mp4 bash scripts/runVideoAnalysis.sh
```

The script uses the seed 44 checkpoints under `$FUTSAL_WORK/runs` unless `FUTSAL_*_CHECKPOINT`
is set, and writes to `$FUTSAL_WORK/reports/videoAnalysis/<time>_<clip>`. Directly:

```text
uv run python -m futsal analyzeVideo --video clip.mp4 --outputDir out/clip01 --ballCheckpoint ball.pt --playerCheckpoint player.pt --courtCheckpoint court.pt --device 0 [--startFrame 0 --endFrame 899] [--courtLength 38 --courtWidth 19] [--layers boxes,ball] [--outputScale 0.5]
uv run python -m futsal renderVideo --analysisDir out/clip01 --video clip.mp4 --output out/clip01All.mp4 --layers all
uv run python -m futsal reportVideo --analysisDir out/clip01 --outputDir out/clip01Report
```

`--device cpu` works but is slow. `--endFrame` is inclusive. Without court dimensions, the
nominal 40 x 20 m court is used.

### Annotated video layers

`--layers` takes a comma-separated list, `all` or `none`. The default is `boxes,ball`.

| Layer | Drawing |
| --- | --- |
| `boxes` | Player boxes coloured by team class (team A, team B, goalkeepers A/B, grey unlabelled) with track ID; a player without a team shows `?`, `?A` (appearance atypical for their team, such as a referee), `?O` (off the court) or `?L` (over the team limit) |
| `ball` | Ball circle and a marker over the player in possession |
| `court` | Court lines of the homography used for positions: green own verified, cyan fill, magenta PTZ |
| `landmarks` | Detected court landmarks, green inliers and red outliers |
| `minimap` | Top view of the projected positions |
| `possession` | Running team possession bar and current smoothed state |

`renderVideo` redraws from `evidence/overlays.jsonl` without inference, after checking that the
video has the analysed hash. The output is MP4 (`mp4v`) at the clip's frame rate, without audio.

## Output

| Path | Contents |
| --- | --- |
| `evaluation.json`, `evaluationContract.json` | Video identity, frame range, checkpoints, configurations, frame-rate conversions, code snapshot, status; sealed |
| `evidence/frames.jsonl` | Per frame: player (with track IDs), ball and court detections at confidence 0.10 or above, and the frame's own homography |
| `evidence/crops.jsonl`, `embeddings.npz` | Torso crops and their appearance features |
| `evidence/geometry.jsonl` | Own homography, fill and PTZ estimates and the position source per frame |
| `evidence/teams.json`, `trackAssignments.jsonl` | Team decision and the team class per track detection |
| `evidence/positions.csv`, `tracks.csv` | Court positions with exclusion reasons; per track team class, centroid, coverage and observed distance |
| `evidence/possessionFrames.csv`, `possessionSpells.csv` | Raw and smoothed possession per frame, and spells |
| `evidence/heatmapZones.csv`, `zones.csv`, `teamShape.csv` | 5 m zone shares, court and team zones, team shape per frame |
| `evidence/summary.json`, `overlays.jsonl` | Summary of all statistics; per-frame drawing data |
| `annotated.mp4`, `report/` | Presentation: annotated video, `report.md` and figures |

## Limits

- Nothing here is validated on new clips: the rules were checked on three own validation
  matches, and the thresholds were fixed there. The track consistency rules are on by default;
  their values were declared before their validation measurement.
- One continuous camera is assumed. A cut, replay or close-up breaks tracks, the PTZ camera and
  the side convention; frames without court landmarks give no positions.
- A clip that crosses half time swaps the sides; team names would mix.
- Track IDs are local tracker output. Distances are exploratory: PTZ jitter and fragments affect
  them, and the court size is nominal unless given.
- Possession is an image-space rule on the detected ball; ball height and passes are not modelled.
- Referees are not detector targets; a detected referee joins a team cluster.
