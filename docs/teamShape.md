# Team shape

`measureTeamShape` measures the shape of each team per frame: centroid, width
and depth. It also reports the mean position of each tracker trajectory. It reads
one sealed `buildHeatmaps` archive and reuses its court positions, team labels,
cohorts, trajectory centroids and, when present, the annotation-derived reference
positions. It reads no media and runs no inference. `reportRun` draws the
figures and needs the `reporting` extra.

```text
uv run python -m futsal measureTeamShape --heatmapEvaluationDir <heatmap output> --outputDir <new output>
uv run python -m futsal reportRun --evaluationDir <shape output> --outputDir <new report>
```

## Per-frame shape

For each frame and team the shape uses the team's valid positions, without
goalkeepers by default. A frame needs `minPlayers` positions; otherwise it is
counted as `insufficientPlayers` and has no shape.

| Metric | Definition |
| --- | --- |
| `centroidXMeters`, `centroidYMeters` | Mean position of the team |
| `depthMeters` | Maximum minus minimum x, along the court length |
| `widthMeters` | Maximum minus minimum y, across the court |
| `ownGoalDistanceMeters` | Centroid distance from the team's own goal line |

The own goal distance follows the team assignment convention that team A defends
Side A in the clip. Where the predicted team naming is `none` it is arbitrary.
Per match, team, cohort and source the summary gives the median, quartiles and
mean of each metric; the mean frame centroid is the team's mean position.
[teamShape.yaml](../configs/evaluation/teamShape.yaml) fixes three players,
excludes goalkeepers and converts frames to seconds at 30 frames per second.

## Reference comparison and mean positions

With reference positions, frames where both sources have a shape for the same
team are paired. The comparison reports the centroid distance, the width and
depth mean absolute errors and their mean signed errors (predicted minus
reference), plus frames with a shape in only one source.

The mean position of a trajectory is its heatmap centroid, kept when it has at
least the heatmap `minTrackPositions` valid positions. A trajectory is local to
a segment and can switch identity, so mean positions are exploratory and have no
reference.

| Output | Contents |
| --- | --- |
| `evidence/frames.csv` | One row per source, cohort, frame and team with players, status and shape. |
| `evidence/comparison.csv` | Paired frames with centroid, width and depth errors. |
| `evidence/meanPositions.csv` | Trajectory centroids with team class and valid positions. |
| `evidence/summary.json` | Distributions, coverage and comparison per match, team and cohort. |
| `report.md` and `figures/` | Tables, shape timelines and the mean position map per match. |

## Interpretation

The broadcast view usually shows two or three of the four outfield players of a
team, so the shape is that of the visible players. Width and depth are lower
bounds of the team's true extent, and the centroid leans towards play. Clips are
short, their camera cuts are pending review, court dimensions are nominal unless
measured and goalkeeper labels inherit the low goalkeeper recall of the team
assignment.
