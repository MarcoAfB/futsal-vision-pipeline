# Court zone occupancy

`measureCourtZones` measures where each team stands in tactical zones of the
court: thirds, corridors and penalty areas. It reads one sealed `buildHeatmaps`
archive and reuses its court positions, team labels, cohorts and, when present,
the annotation-derived reference positions. It reads no media, recomputes no
projection and runs no inference. `reportRun` draws the figures and needs the
`reporting` extra.

```text
uv run python -m futsal measureCourtZones --heatmapEvaluationDir <heatmap output> --outputDir <new output>
uv run python -m futsal reportRun --evaluationDir <zone output> --outputDir <new report>
```

The heatmap archive seal is verified and its identity, with the contracts of its
own inputs, enters the new evaluation. See [heatmaps](heatmaps.md) for how
positions, team groups and the two cohorts are built.

## Zones

Court coordinates run from Side A to Side B along the length and from the upper
touchline, far from the camera, to the lower one. Positions inside the court
margin count in the edge zone.

| Family | Zones |
| --- | --- |
| `courtThird` | `sideA`, `middle`, `sideB`: equal thirds of the length |
| `corridor` | `upper`, `central`, `lower`: equal thirds of the width |
| `grid` | the nine third and corridor combinations, such as `sideA-upper` |
| `penaltyArea` | `sideA`, `sideB`, `outside` |
| `teamThird` | `defensive`, `middle`, `attacking`, for team groups |
| `teamPenaltyArea` | `own`, `opponent`, `outside`, for team groups |

A penalty area holds the positions within `penaltyDistance` of the goal between
its posts, the area that the court model draws. Team-relative zones follow the
team assignment convention that team A defends Side A in the clip. Where the
predicted team naming is `none`, team names and therefore their defensive and
attacking zones are arbitrary.

## Shares and comparison

Each athlete-frame observation counts once, as in the heatmaps. A share is the
zone count divided by the group's valid positions in one match, cohort and
source; matches are never pooled. Per match, group, family and cohort the
comparison reports the position counts, the total variation distance between the
predicted and reference shares and the largest zone share error.

| Output | Contents |
| --- | --- |
| `evidence/occupancy.csv` | Counts and shares per source, cohort, match, group, zone family and zone. |
| `evidence/comparison.csv` | Predicted versus reference distances per cohort, match, group and family. |
| `evidence/summary.json` | Court, team naming source and valid positions per match, plus the comparison. |
| `report.md` and `figures/` | Team thirds and penalty areas, corridors, the comparison and a 3 x 3 grid per team. |

## Interpretation

Shares describe observations, not time. The broadcast camera follows play, so
zones near the ball are over-represented and distant zones may be missing. The
reference applies the same zones to annotated athletes projected with the
reference homography; it measures detection, team and projection errors, not
tactical meaning. Clips are short, their camera cuts are pending review, court
dimensions are nominal unless measured and goalkeeper groups inherit the low
goalkeeper recall of the team assignment.
