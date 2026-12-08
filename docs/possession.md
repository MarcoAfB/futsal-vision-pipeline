# Team ball possession

`measurePossession` measures which team controls the ball in reviewed validation
clips. It reports the possession share per match and a timeline of possession
spells. It reads one completed player tracker condition, the track-level
`extractTeamFeatures` and `evaluateTeams` archives built from that condition, and
exactly one ball source. The ball source is either a completed `runValidation`
archive with a ball stage (`--ballEvaluationDir`, untracked detections) or one
condition of a ball tracking campaign (`--ballTrackingDir` with
`--ballCondition`). An optional detailed evaluation with ball and athlete classes
supplies an annotation-derived reference; it must be the one the team evaluation
was scored against. The command reads no media and runs no inference. `reportRun`
draws the figures and needs the `reporting` extra.

```text
uv run python -m futsal measurePossession --trackingDir <player tracking> --condition player_botsort --teamFeaturesDir <team features> --teamEvaluationDir <team evaluation> --ballEvaluationDir <ball runValidation> --referenceEvaluationDir <detailed evaluation> --outputDir <new output>
uv run python -m futsal reportRun --evaluationDir <possession output> --outputDir <new report>
```

Replace `--ballEvaluationDir` by `--ballTrackingDir <ball tracking> --ballCondition
ball_detector` to read a tracked or detector-only ball condition instead. Both
sources give the same states for the same detections.

Every input seal is verified, and the team archives must come from the player
condition. Ball frames join player frames by record ID and must agree on image
hash, match, source, frame index and dimensions. Frames without a ball record,
and with a reference, frames without a reference record, are excluded and counted.

## Possession in each frame

The rule works in the image, so it needs no homography and ignores ball height.
The ball is the most confident ball detection at the operational confidence of
the ball source's protocol, or the annotated ball in the reference. A reference frame with two
annotated balls is `ambiguousBall`. Athletes are detections at the player
protocol's operational confidence, labelled by their trajectory's team, or the
annotated detailed athletes. Goalkeepers count for their team.

The distance is from the ball centre to the athlete's box bottom centre, divided
by the box height to absorb perspective. The nearest athlete within
`maxRelativeDistance` controls the ball. The frame is `contested` when an athlete
of the other team is also within the radius and at most `contestedRatio` times
farther. The frame is `unlabelled` when the controlling detection has no team
label, `free` when no athlete is within the radius, and `noBall` without a ball.

## Timeline and shares

Timelines run over consecutive frames of one tracking segment; a missing frame
starts a new block. A team needs `switchFrames` consecutive frames to take or
change possession, and those frames are then assigned to it. Frames without a
team state keep the current team for up to `holdFrames` frames; longer gaps
become `none`. A block starts as `none` until the first confirmation.

The team A share is team A frames divided by team A and team B frames, per match,
both raw and smoothed. Spells are runs of one team, and switches count changes of
team between consecutive spells of a block. Seconds use `framesPerSecond`; all
own validation videos are 30 fps in the raw inventory. Shares do not depend on
it. Team A/B names come from the team evaluation and are not court Side A/B.
[possession.yaml](../configs/evaluation/possession.yaml) fixes the thresholds.

## Reference comparison

The reference applies the same rule and timeline to the annotations. Per match
the comparison reports the absolute team A share error, the share error with A
and B exchanged as a naming diagnostic, the share of frames with the same
smoothed state, the switch counts and a raw state confusion matrix. Two hybrid
sources, predicted ball with annotated athletes and annotated ball with predicted
athletes, show whether disagreement comes from the ball or from players and teams.

| Output | Contents |
| --- | --- |
| `evidence/frames.csv` | One row per frame with ball, controlling track, distance, raw and smoothed states per source. |
| `evidence/spells.csv` | Possession spells per source and block with frames and seconds. |
| `evidence/summary.json` | Shares, state counts, spells, switches, comparison and excluded frames per match. |
| `report.md` and `figures/` | Tables, share bars and timelines of predicted and reference possession. |

The evaluation contract binds the tables, input identities, configuration and
code snapshot. `reportRun` regenerates the presentation.

## Interpretation

The reference measures how detection and team errors propagate through the rule.
It does not validate the rule against human judgement of possession, which would
need a separate possession annotation. The clips are short and their camera cuts
are pending review. Team naming can be arbitrary in a match without verified
geometry, and goalkeeper labels inherit the low goalkeeper recall of the team
assignment.
