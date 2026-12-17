# Team and role assignment

The generic player detector finds athletes without team or role. This component
assigns each of its detections one of the four athlete classes,
`outfieldPlayerTeamA`, `outfieldPlayerTeamB`, `goalkeeperTeamA` and
`goalkeeperTeamB`, and scores the result against the detailed validation labels.
It reads sealed evaluation archives only, runs no detector and never reads the
reserved test data. By default every detection is classified on its own, from a
model of its match fitted once. When the detections come from a tracker condition
of a sealed `trackRun` campaign, the same model is also read per track (see
[Track aggregation](#track-aggregation)).

Team A/B identifies a team within one original match only. It follows the
initial-side convention: team A defends Side A in the clip. Court Side A/B is
fixed geometry. A single frame does not show which team is "A", which is why a
detector that predicts the four classes directly has to guess.

## Two steps

```text
extractTeamFeatures  sealed playerOnly evaluation or trackRun condition + media store -> kind teamFeatures
evaluateTeams        teamFeatures + homographyEvaluation + detailed reference -> kind teamEvaluation
```

`extractTeamFeatures` needs the images and, for SigLIP, a GPU. It runs on the
server. `evaluateTeams` needs only NumPy, scikit-learn and UMAP and runs where the
sealed archives are. The player evaluation may be any sealed validation stage
with a `player` class, such as player-only or ball-player; only its `player`
detections are used. Only the court homographies of the homography evaluation
are used, so it may come from another player evaluation, but every shared frame
must have the same image hash.

### Features

For every generic `player` detection at or above `detectionConfidence`, a torso
window is cropped (`torsoTop` to `torsoBottom` of the box height, without
`sideMargin` of the width on each side). A crop whose box overlaps another
detection above `overlapIouMax` is marked unclean: it is classified but does not
fit the clusters. Each crop gets one or both of:

- `siglip`: the L2-normalized pooled output of the frozen SigLIP vision encoder
  named in the configuration, at a fixed revision.
- `colorHistogram`: a square-rooted HSV histogram, a cheap baseline that also
  serves the software tests.

Evidence: `crops.jsonl` (one row per detection), `frames.jsonl` (every frame of
the player evaluation, including frames without detections) and `embeddings.npz`.

### Assignment

Per original match:

1. Clean crops are reduced with UMAP (cosine, fixed seed) and clustered with
   K-means into `clusterCount` groups; every crop of the match is then assigned
   to a group.
2. The two largest groups are the outfield teams.
3. A smaller group becomes a goalkeeper of one side when it holds at most
   `goalkeeperMaxShare` of the crops and either
   - at least `minEvidence` members are projected by an accepted homography and
     at least `goalkeeperZoneMin` of them lie within `goalRadiusMeters` of one goal
     centre (`goalZone`), or
   - too few members are projected, and the side-specific landmarks detected in
     their frames agree on one side in at least `goalkeeperSideMin` of the votes
     (`sideVote`).
   One goalkeeper group per side is kept, the one with the stronger evidence.
4. Other groups join the nearest team centre (`mergedNearestTeam`).
5. In each frame at most one goalkeeper per side is kept; extra ones join the
   nearest team (`frameGoalkeeperLimit`).

Names: a goalkeeper is named after the side of the goal it defends. The outfield
team whose projected members have the lower mean court x is team A (`meanX`).
Without `minEvidence` projected members per team the outfield names are arbitrary
(`none`). Projections use the bottom centre of the box and only frames whose
homography status is listed in `homographyStatuses` (default `verified`).

### Scoring

Predictions are matched to the detailed references class-agnostically at
`matchIou`. The summary reports role accuracy (goalkeeper or outfield), team
accuracy and class accuracy over matched athletes, plus per-class operational
precision, recall and F1 and the confusion matrix, overall and by match.

Each score appears twice:

- `named`: as predicted.
- `bestSwap`: A and B exchanged jointly for outfield players and goalkeepers in
  each match where that increases correct classes. It reads the labels, so it is
  a diagnostic of the naming rule, not a deployable result.

The four-class detector of the detailed reference evaluation is scored the same
way as a baseline. Its scores therefore separate localization and role errors
from the arbitrary A/B convention.

## Track aggregation

`extractTeamFeatures --trackingDir <trackRun campaign> --condition <conditionId>`
reads the detections of one completed condition of a verified `trackingComparison`
archive instead of a player evaluation. The references come from the campaign's
sealed selection; crop rows also carry `segmentId` and, for tracker conditions,
`trackId`. The detector-only condition (`<label>_detector`) has no track IDs and
gives the per-detection result on the same inference path as the trackers.

For a tracker condition `evaluateTeams` reports three sources over the same
references: `pipeline` (per detection, as above, on the tracker's boxes), `track`
and `baseline`. `track` reuses the clusters and per-detection roles of `pipeline`
and decides per track, keyed by `(segmentId, trackId)` because track IDs restart
in every segment:

1. A track with at least `minEvidence` projected detections is a goalkeeper when
   at least `goalkeeperZoneMin` of them lie within `goalRadiusMeters` of a goal
   centre; its side is the majority goal side of those detections
   (`trackGoalZone`). Otherwise it is outfield, whatever its cluster said.
2. A track with fewer projected detections is a goalkeeper when more than half of
   its embedded detections were (`trackRoleMajority`), on their majority side.
3. Goalkeeper tracks are accepted strongest first (geometric before majority, then
   more near-goal detections, then longer tracks). A track that would put a second
   goalkeeper on one side in any frame becomes outfield as a whole
   (`trackGoalkeeperLimit`).
4. Outfield tracks take the majority of their detections' team votes: the team of
   an outfield detection, or the nearest team centre for a detection that was a
   goalkeeper (`trackTeamVote`). Ties go to the higher summed confidence.
5. Detections of a track without a usable crop inherit its label; tracks with no
   embedded detection stay unassigned.
6. Outfield names are recomputed with the track teams (`meanX` or `none`).

No threshold is added: the step reuses `teamAssignment.yaml`. A single-detection
track keeps its per-detection label unless it was a goalkeeper removed by rule 3.
The difference between `track` and `pipeline` is the effect of the aggregation on
identical boxes and clusters. Evidence adds `trackAssignments.jsonl` and
`trackMatches.json`; the summary adds `track` and the cohort counts `tracks` and
`inheritedDetections`.

Protocol fixed before the first run (2026-11-19): BoT-SORT (`<label>_botsort`) is
the primary condition, because it was the only tracker at least as good as
detector-only in F1 in every validation match of the generic player campaign. The
other trackers and the detector-only condition are a sensitivity analysis, not a
search for the best tracker. Track IDs are tracker output, not verified
identities; no IDF1 or HOTA is implied. Tracking covers every validation frame of
its cohort, while scoring uses the frames shared with the detailed references.

## Appearance outliers

A team assignment configuration may add `appearanceOutliers: {modifiedZ}`. The
clusters and roles above are unchanged; afterwards each detection gets the cosine
distance between its SigLIP embedding and the mean embedding of its team (the team
of its `teamVote`). The mean, median and MAD of a team come from its clean outfield
detections, so goalkeepers do not widen it. An outfield detection whose modified
z-score `0.6745 (d - median) / MAD` exceeds `modifiedZ` gets role `unassigned`,
class `None` and source `appearanceOutlier`; a team whose MAD is zero flags nothing.
This targets people who look unlike the team they were clustered into, such as a
referee inside a team cluster. The cut-off 3.5 is the usual Iglewicz–Hoaglin value,
declared without tuning. Because the distance distribution is right-skewed, a few
percent of a real player's crops can exceed it; the track rules below decide per
track part, so such crops take the team of their part.

## Track consistency rules

A team assignment configuration may add a `trackRules` block. Without it, `track`
is exactly the aggregation above. With it, the aggregation decides per **track
part**, keyed by `(segmentId, trackId, trackPart)`, and applies three rules that
follow futsal: one goalkeeper and at most four outfield players per team, and
people who are not players (referees, bench) belong to no team.
[teamAssignmentRules.yaml](../configs/evaluation/teamAssignmentRules.yaml) is the
frozen configuration plus appearance outliers and the rules. Its values were
declared on 2026-12-16 and revised on 2026-12-17, before any validation measurement
with them: a public broadcast clip showed that the cluster left over by the
four-cluster K-means can be half of a team (only one goalkeeper was on screen), so
an earlier rule that removed that cluster was replaced by appearance outliers.

1. **Split at a sustained appearance change.** Along a track, in frame order, the
   clean crops form runs of equal appearance group: their cluster, or a group of
   their own for appearance outliers. A run of at least `splitMinVotes` crops of
   another group than the current part starts a new part. Shorter runs stay in the
   part around them, and unclean crops stay in the part they follow. This separates
   the two athletes of a tracker ID switch, which would otherwise share one label
   for the whole track.
2. **Parts without a team.** A part gets role `unassigned`, class `None` and a
   reason when:
   - `appearanceOutlier`: most of its clean votes are appearance outliers;
   - `offCourt`: at least `minEvidence` detections are projected, and their median
     position lies more than `offCourtMarginMeters` outside the court.

   These parts are not goalkeeper candidates.
3. **Team limit.** Rules 1–5 of the aggregation then run on the remaining parts,
   and the outfield names are computed. While a frame holds more than
   `maxOutfieldPerTeam` outfield parts of one team, a part loses its team
   (`teamLimitExcess`) only if it is over the limit in at least
   `minOverflowFrames` frames; among those, the least typical goes first (the
   largest mean distance of its votes to their team's appearance, then the fewest
   detections). Brief excesses, such as a substitution or two tracks on one
   athlete around an ID switch, are tolerated: removing a whole part for them
   would cost a real player far more frames than it fixes. The decision covers the
   whole part, and the names are not recomputed afterwards.

Track assignment rows add `trackPart` and `unassignedReason`; the decision adds
`trackParts`, `splitTracks`, `unassignedParts` and `teamLimits` (frame-team pairs
over the limit before the rule, excess parts and the pairs that stay over it), and
the per-match decision adds
the number of `appearanceOutliers`. Parts without a team are not scored as
athletes. A real athlete left without a team therefore counts as missed, and a
referee removed from a team is one false positive fewer. Downstream, such a player
has no team: the possession state becomes `unlabelled` when they are nearest the
ball, heatmaps count them in `all` and `unassigned`, and team shape leaves them out.

## Commands

Install `--extra trainingGpu --extra teamFeatures` on the server and
`--extra teamClustering --extra reporting` where the evaluation runs. The SigLIP
files are downloaded once with network access:

```bash
HF_HUB_OFFLINE=0 .venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('google/siglip-base-patch16-224', revision='<siglipRevision>', \
allow_patterns=['config.json', 'model.safetensors', 'preprocessor_config.json'])"
```

On the server, from a clean checkout:

```bash
FUTSAL_PLAYER_EVALUATION=<playerOnly runValidation directory> bash scripts/runTeamFeatures.sh
```

Then, after the result transfer:

```bash
uv run python -m futsal evaluateTeams --featuresDir <teamFeatures> \
  --homographyEvaluationDir <homographyEvaluation> --referenceEvaluationDir <detailed runValidation> \
  --outputDir <new directory>
```

For every condition of a tracking campaign (BoT-SORT first), on the server:

```bash
FUTSAL_TRACKING_EVALUATION=<trackRun campaign> FUTSAL_HOMOGRAPHY_EVALUATION=<homographyEvaluation> FUTSAL_REFERENCE_EVALUATION=<detailed runValidation> bash scripts/runTrackTeams.sh
```

`FUTSAL_TRACK_CONDITIONS="player_botsort player_detector"` narrows the run. The
server environment needs the `teamFeatures` and `teamClustering` extras.

`reportRun --evaluationDir` regenerates the Markdown report from the sealed
evidence.

## Limitations

- Match 11 is the hardest validation match. Its broadcast looks more amateur than
  the others, and the researcher deliberately placed it in validation to probe the
  limits of the models. Weak results there (for example no usable court homography
  and goalkeepers that cannot be separated by appearance) describe those limits;
  they are not a defect of the sample. Report it separately and read pooled
  figures with that in mind. This is the researcher's description of the source,
  not a quantity measured by this component.
- Thresholds in `configs/evaluation/teamAssignment.yaml` were fixed before any
  validation result; adjusting them on validation frames would bias the result.
  Tune on training matches if needed.
- A clip that crosses a change of ends breaks the side convention.
- Goalkeeper groups need enough frames of that goalkeeper; a goalkeeper seen in
  very few frames is merged into a team.
- Track aggregation inherits tracker errors: an ID switch between athletes mixes
  their votes, and fragments of one athlete are decided separately. Without
  accepted homographies (match 11) only the per-detection roles can mark a
  goalkeeper track.
- Referees are not detector targets; any detected referee is assigned to a group
  and counts as a false positive. Appearance outliers remove a referee only when
  their crops look unlike the team they were clustered into, and the own data have
  no referee labels, so the effect on referees is measured only indirectly (fewer
  athlete false positives, real athletes left without a team). A referee in a
  goalkeeper cluster is not tested, because goalkeepers are excluded.
- Splitting needs the clusters to separate the athletes of an ID switch; an
  appearance change of one athlete (lighting, occlusion) longer than
  `splitMinVotes` also splits a track, without changing its team when the cluster
  is the same team.
