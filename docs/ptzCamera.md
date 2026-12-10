# Fixed-centre PTZ camera homographies

A [temporal fill](homographyFill.md) reaches only non-verified frames between two
verified frames that are close together. Frames at clip edges, in long runs
without a verified frame, or with fewer than four or only collinear landmarks
keep no homography. A broadcast camera usually stays in one place and only pans,
tilts and zooms. Once its centre is known, two landmarks fix a frame's rotation
and focal length, and collinear landmarks are enough. `estimatePtzHomography`
adds these estimates to a sealed homography evaluation without running a model.

## Camera model

The court lies on the plane z = 0, x points toward Side B, y toward the camera
and z down. The camera has square pixels, its principal point at the image
centre and no lens distortion. A court-to-image homography is
H = K R [r1 r2 −RC], with K = diag(f, f, 1), rotation R and centre C.

`decomposeHomography` recovers f, R and C from a verified homography. The focal
length comes from the orthogonality and equal-norm constraints of the first two
columns, the rotation is re-orthonormalized, and the sign puts the court in front
of the camera.

## Sequence camera

A sequence is one match and source. Its anchors are the frames whose own
prediction is `verified`:

- the camera centre is the coordinate-wise median of the anchor centres;
- the plausible focal range spans the anchor focal lengths, divided and
  multiplied by `focalMarginFactor`;
- each anchor is refitted with the shared centre from its own landmarks. It
  agrees when the refit is `ptzVerified` and keeps at least as many inliers as
  its own homography.

The sequence is available when it has at least `minAnchorFrames` anchors and at
least `minAnchorAgreement` of them agree. Otherwise it is unavailable, with reason
`tooFewAnchors` or `inconsistentCentre`, and its frames receive no PTZ estimate.

## Frame estimate

In an available sequence, every frame whose own prediction is not `verified`
uses its detected landmarks at the point confidence of the parent evaluation.
For a candidate focal length, the rotation that aligns the court directions seen
from the centre with the image rays is a closed-form fit. Every landmark pair
gives its exact focal length and rotation. A pair counts only when its focal
length lies in the plausible range and the pose passes the orientation gates of
the estimator. Landmarks within `candidateToleranceDiagonal` of the image
diagonal are inliers. The pair with most inliers, then the lowest truncated
squared residual, wins. With three or more inliers the focal length is refined on
them by a grid and golden-section search.

| Status | Condition |
| --- | --- |
| `ptzVerified` | at least three inliers, inlier RMSE within the estimator limit, orientation gates passed |
| `ptzMinimal` | exactly two inliers: an exact fit with no evidence of its own |
| `ptzRejected` | fewer than two landmarks (`insufficientPoints`), no pair in the focal range and gates (`noConsistentPair`), high inlier RMSE or an orientation reason |

[ptzCamera.yaml](../configs/evaluation/ptzCamera.yaml) fixes 10 anchors, 80%
anchor agreement, the 1% diagonal inlier threshold of the estimator, a focal
margin of 1.25 and 200 grid steps. These values were fixed before any PTZ
accuracy result. While the method was developed, the spread of the decomposed
validation centres, the anchor agreement and the PTZ status counts were
inspected on predictions, not labels. The anchor agreement rule, which requires
a refit to keep its own inliers, was tightened after a synthetic moving-camera
test and checked on validation anchors without labels.

## Run

```text
uv run python -m futsal estimatePtzHomography --homographyEvaluationDir <homography or filled archive> --courtEvaluationDir <its court evaluation> --playerEvaluationDir <its athlete evaluation> --outputDir <new output>
```

The parent may be an original or a [temporally filled](homographyFill.md)
evaluation. Its seal is verified, and the court and athlete evaluations must be
its own inputs, identified by contract. An evaluation that already has PTZ
estimates is refused. `inputs.parentHomography` names the direct parent and
`inputs.rootHomography` the original evaluation.

The output is a sealed `homographyEvaluation`. Each parent frame and athlete row
is kept unchanged, including fills:

- non-verified frame rows gain `ptz`: status, reasons, inliers, focal length,
  rotation, matrix, and grid and landmark errors against the reference;
- verified anchors gain `ptzRefit`, the model check: refit status, agreement,
  inliers, focal length and grid p90;
- athlete rows gain the PTZ status and the PTZ court-only and end-to-end errors.

The summary adds `ptzCamera`, overall and per match, over frames with a verified
reference. It lists the sequence cameras and compares the position policies. It
also gives the quality of each PTZ status, athlete errors per policy, the anchor
refits, and frames that have both a `ptzVerified` estimate and a checked fill.

| Policy | Homographies used |
| --- | --- |
| `ptzVerified` | verified frames, or `ptzVerified` estimates |
| `ptz` | also `ptzMinimal` estimates |
| `ptzVerifiedInterpolatedChecked` | verified frames, `ptzVerified` estimates, then checked fills |
| `interpolatedCheckedPtzVerified` | verified frames, checked fills, then `ptzVerified` estimates; the primary policy of a filled parent |

The order of a policy's statuses is its precedence: the first status that one of
the frame's estimates has supplies the position.

The fill policies of a filled parent are reported again and must equal the
parent's.

## Downstream use

`measureTrackDistance` and `buildHeatmaps` accept the PTZ policies through
`--homographyPolicy`; they require a PTZ evaluation, and policies with fills also
require a filled parent. A frame's own verified prediction always comes first; the
policy decides whether its PTZ estimate or its fill comes next. Its own `minimal`
or `rejected` estimate never supplies positions. Heatmaps accept a PTZ evaluation
whose direct parent or root is the homography of the team evaluation.

## Precedence selection on validation

PTZ before fill (`ptzVerifiedInterpolatedChecked`) was fixed before any PTZ
result. The first validation run showed that, on frames with both estimates, the
checked fill was more often within 1 m. The fill-first policy
(`interpolatedCheckedPtzVerified`) is therefore compared with it on validation by
a rule fixed before the fill-first policy was evaluated:

- the false-valid rate is the share of accepted verified-reference frames with a
  grid p90 above 1 m; only a policy with a rate of at most 2.5% qualifies;
- among qualifying policies, the one with the highest share of verified-reference
  frames with a grid p90 of at most 1 m is selected;
- a tie goes to the lower false-valid rate, then to PTZ before fill;
- if neither qualifies, the primary policy stays `interpolatedChecked`, without
  PTZ;
- the decision uses all validation matches pooled, on the configuration 4 seed 44
  evaluation. Per-match rates, athlete errors, heatmaps and track distances are
  reported but do not decide;
- the selected policy is then frozen and reapplied to later court checkpoints
  without a new selection.

The rule selected the fill-first policy, with a false-valid rate just below the
limit; the PTZ-first policy exceeded it. The fill-first policy is now the primary
policy of a PTZ evaluation of a filled parent; `ptzVerified` remains the primary
policy of an unfilled parent.

The rule is not blind. It was set after the overlap diagnostic was seen, which
already implied its outcome, and the 2.5% limit sits just above the false-valid
rate of the verified-only policy. Rates
of the selected policy on validation are therefore optimistic; confirmation
belongs to the reserved test set.

## Limitations

- The model assumes a fixed centre, square pixels, a centred principal point and
  no lens distortion. A moving or replaced camera inside a sequence is caught
  only by the anchor agreement.
- A sequence without enough verified anchors gets no estimate.
- A `ptzMinimal` estimate has no evidence of its own.
- Each frame is estimated independently, so positions can jitter between
  consecutive frames. Observed track distances add this jitter.
- Validation frames selected the court checkpoint and were inspected while the
  method was developed; these are not test results.
