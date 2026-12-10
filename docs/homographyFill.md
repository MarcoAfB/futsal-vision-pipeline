# Temporal homography fill

Each validation frame gets its own court homography (see
[homography.md](homography.md)), and positions use only `verified` frames.
Validation clips are consecutive frames and the processing is offline, so a frame
without its own verified homography that sits between two verified frames can
borrow geometry from both neighbours. `fillHomography` adds these fills to a
sealed homography evaluation without running a model.

## Method

A frame is filled when all of these hold:

- its own prediction is `minimal` or `rejected`;
- it lies between two `verified` frames of the same match and source;
- at most `maxGapFrames` frame indices separate those two neighbours.

Clip edges are never extrapolated, and frames of different sources are never
bridged.

The fill projects a court grid through both neighbouring homographies. It keeps
grid points that lie in front of both cameras and inside the image for at least
one of them. It moves their image positions linearly by the frame's fraction of
the gap, then refits a homography to the moved positions. This follows pans and
zooms of the court image, unlike averaging matrix entries. A fill that fails the
orientation gates of the estimator is rejected.

The frame's own detected landmarks, the candidates at the point confidence of
the parent evaluation, then check the fill:

| Status | Condition |
| --- | --- |
| `interpolatedChecked` | at least `minCandidateAgreement` of the landmarks reproject within `candidateToleranceDiagonal` of the image diagonal |
| `interpolatedUnchecked` | the frame has no detected landmark |
| `fillRejected` | the landmarks disagree (`candidatesDisagree`), or the fit failed |

[homographyFill.yaml](../configs/evaluation/homographyFill.yaml) fixes a 15-frame
maximum gap (0.5 s at 30 fps), a 1% diagonal tolerance (the estimator's inlier
threshold), half of the landmarks and a 1 m grid. These values were fixed before
any fill result. The gap was chosen after seeing how long runs of non-verified
validation frames are, so the gap sensitivity table is diagnostic only.

## Run

```text
uv run python -m futsal fillHomography --homographyEvaluationDir <homography archive> --courtEvaluationDir <its court evaluation> --playerEvaluationDir <its athlete evaluation> --outputDir <new output>
```

The parent seal is verified. The court and athlete evaluations must be the
parent's own inputs, identified by contract; pass `--playerEvaluationDir` exactly
when the parent used one. An already filled evaluation is refused.

The output is a sealed `homographyEvaluation`, so every homography consumer
accepts it. Each parent frame and athlete row is kept unchanged:

- frame rows gain a `fill`: status, reasons, gap, neighbours, matrix, landmark
  check, and grid and landmark errors against the reference homography;
- frame rows also gain `fillSensitivity`, which covers fills up to the largest
  diagnostic gap;
- athlete rows gain the fill status and the fill's court-only and end-to-end
  errors.

The summary adds `temporalFill`, overall and per match, over frames with a
verified reference. It compares three position policies, says how good each fill
status is, gives athlete errors under each policy and the gap sensitivity table.

The policies are:

| Policy | Homographies used |
| --- | --- |
| `verified` | the frame's own verified prediction only; this equals the parent |
| `interpolatedChecked` | verified frames, or checked fills; the primary policy |
| `interpolated` | also unchecked fills |

## Downstream use

`measureTrackDistance` and `buildHeatmaps` accept `--homographyPolicy`, which
defaults to `verified`. The two interpolated policies require a filled
evaluation, and the policy is recorded in the output's `method`. A frame's own
verified prediction always takes precedence over a fill. Its own `minimal` or
`rejected` estimate never supplies positions.

A [PTZ camera evaluation](ptzCamera.md) of a filled evaluation keeps its fills;
there, a frame's accepted PTZ estimate comes before its fill.

Heatmaps accept a filled evaluation whose parent is the homography of the team
evaluation, since every parent estimate is unchanged. Team labels still come
from the parent's verified frames. Zones and team shape inherit the policy from
the heatmap archive.

## Limitations

- An unchecked fill has no evidence of its own.
- A checked fill with two or three landmarks rests on little evidence.
- A camera cut inside a gap is caught only by the landmark check and the gap limit;
  segment cut review is still pending.
- Linear motion of the court image is an approximation for fast pans and zooms.
- Validation frames selected the court checkpoint and the gap limit; these are not
  test results.
