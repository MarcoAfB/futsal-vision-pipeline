# Observed athlete track distance

`measureTrackDistance` estimates the distance covered by local athlete tracks in
reviewed validation clips. It reads one completed `trackRun` tracker condition
and one completed `evaluateHomography` archive. The command runs on the base
environment and uses the archived predictions and geometry without reading media
or running inference.

```text
uv run python -m futsal measureTrackDistance --trackingDir <tracking archive> --condition player_botsort --homographyEvaluationDir <homography archive> --outputDir <new output>
uv run python -m futsal reportRun --evaluationDir <track distance output> --outputDir <new report>
```

The command verifies both evidence seals. Frames are joined by record ID and
must agree on image hash, match, source, frame index and image dimensions.
Tracking frames outside the overlap remain in the coverage counts. The condition
must contain athlete classes and track IDs. The archived tracker operational
confidence selects the observations.

## Distance and coverage

Athlete boxes use their bottom centre as a proxy for the point touching the
floor. Only `verified` predicted homographies supply positions by default.
`--homographyPolicy interpolatedChecked` or `interpolated` also uses the
[temporal fills](homographyFill.md) of a filled homography evaluation, and the
PTZ policies use [PTZ camera estimates](ptzCamera.md); the coverage tables count
the substitutes used. Independent PTZ estimates can add frame-to-frame jitter to
the summed distance. Boxes ending
within half a pixel of the bottom image edge are treated as clipped. Invalid
projections and points outside the court plus the archived margin are excluded.
Court dimensions come from the homography archive and their source is reported
per match. A nominal court size supplies an approximate scale in metres.

The sum includes Euclidean distances only between consecutive frame indices of
the same `(segmentId, trackId)` with two valid positions. A gap in detections or
projections starts a new fragment. The trajectory total adds the measured steps
from its fragments. A blank result means no step could be measured. Zero means
there was at least one measured step and no observed displacement.

| Output | Contents |
| --- | --- |
| `evidence/positions.csv` | One row per qualifying athlete observation with frame and track IDs, position or exclusion reason, fragment index and distance from the preceding frame when measured. |
| `evidence/trackDistances.csv` | One row per local track with its distance, number of measured steps, and valid positions divided by the inclusive frame span between its first and last qualifying detections. |
| `evidence/summary.json` and `report.md` | Coverage and exclusions by match and segment, track availability, cut-review status and court dimension provenance. |

The evaluation contract binds the output tables, input archive identities and
code snapshot. `reportRun` can regenerate the presentation from the evaluation.

## Interpretation

These exploratory estimates describe the visible parts of local tracker
trajectories. Pending camera-cut review is retained in the tables and report.
Cuts, ID switches, box jitter and homography jitter can add apparent movement.
Missing observations and rejected positions leave part of the path unmeasured.
The calculation uses consecutive projected samples directly, with no time or
velocity estimate. It applies to the reviewed validation clips only.
