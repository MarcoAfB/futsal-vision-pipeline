# Futsal match analysis from video
 
Getting match statistics from ordinary futsal video, filmed by a single camera.
 


https://github.com/user-attachments/assets/b19a8bc2-d56e-4d60-a8d6-0e618223f67d


 
*Everything drawn on the video was produced automatically.*
 
Futsal gets little investment, and the sensors professional teams use to collect
match data are expensive. This project explores a cheaper route: using only the
video of the match to estimate ball possession, the areas each team occupies and
how far players move.
 
**A match the system had never seen.** This match, and the court it was played
on, are not among the 14 annotated matches used to train, validate and test the
system. The clip shows how it behaves in a new place, with new teams. It is an
illustration of the current state, not a measure of accuracy.
 
## How to read the video
 
| On screen | Meaning |
| --- | --- |
| Blue and orange-red boxes | Players, one colour per team (A and B) |
| Light blue and amber boxes (`GK`) | Goalkeepers |
| Grey box (`?`) | A person whose team the system could not decide |
| Number above a box | A temporary label for following that person, not the shirt number |
| Yellow circle | The ball |
| Yellow triangle and thicker box | The player who has the ball |
| Lines over the court | Where the system believes the court lines are |
| Small circles on the court | Reference points: green were used, red were discarded |
 
The colour of the court lines shows how the system worked out the position:
**green** from that exact moment of the video, **cyan** from the moments just
before and after, and **magenta** from how the camera moves.
 
## How it works
 
The work is split into small tasks, each handled by the tool that suits it.
 
**Three models look at the image.** One finds the ball, one finds the players,
and one finds reference points on the court, such as corners and penalty marks.
All three are the medium size of YOLO26, a family of ready-made detection
models, trained further on futsal images.
 
**Other techniques turn those detections into a match:**
 
- **Following players.** A tracker links each player from one frame to the next
  and gives them a temporary number. The ball is only detected, not followed,
  because the trackers tested lost too many ball detections.
- **From image to court.** Futsal courts have a known layout, so a few reference
  points are enough to work out where the camera is looking and convert each
  player's place in the image into metres on the court. The system rejects
  results that don't make geometric sense. When one frame isn't enough, it uses
  nearby frames or what it knows about the camera.
- **Finding the teams.** No model is taught what "team A" looks like, because
  the shirts change every match. The system compares the players' shirts and
  groups the ones that look alike. Goalkeepers are found by combining their
  different shirt with their position near the goal.
 
The exact rules are in the [video analysis guide](docs/videoAnalysis.md).
 
## Where it stands
 
This is an undergraduate thesis in progress. The system works best when players
are apart and the court lines are visible. It still loses the ball at times,
mixes up players who cross paths, and sometimes puts a player or referee on the
wrong team.
 
**The work so far has gone into three questions:**
 
1. **Which model size to use.** Five sizes of YOLO26 were compared (n, s, m, l
   and x). The current version uses the medium one, YOLO26m.
2. **How to divide the tasks.** One model for everything was compared with
   separate models. The current version uses one each for the ball, the players
   and the court.
3. **How to solve each task better.** The main example is telling the teams
   apart. At first, a single detector had to find each player and name their
   team directly. Now the detector only finds the players, and a later step
   sorts them into teams and goalkeepers.
 
**Techniques in the current version:**
 
| Step | Used |
| --- | --- |
| Ball | YOLO26m, detection only |
| Players | YOLO26m with BoT-SORT tracking |
| Court points | YOLO26m, trained with real and synthetic court images |
| Position on the court | Homography, temporal interpolation and a PTZ camera model |
| Teams and goalkeepers | SigLIP, UMAP and K-means, plus position rules |
 
**Optimization is still to come.** The models use mostly standard training
settings, the tracker runs with its default settings, and there has been no
systematic search for better ones. The results shown here are a starting point.
 
---
 
# Technical documentation
 
Train a single-class ball detector on naturally mixed public/own data with the
[mixed ball workflow](docs/ballMixed.md). It keeps own validation separate and
audits full shuffled epoch coverage, without source oversampling.
 
Train a single-class generic player detector on naturally mixed public/own data
with the [mixed player workflow](docs/playerMixed.md). It reuses the mixed ball
recipe, own validation and full shuffled epoch coverage audits.
 
Train one ball and generic player detector on naturally mixed public/own data
with the [mixed ball-player workflow](docs/ballPlayerMixed.md). It reuses the
mixed recipe, own validation and full shuffled epoch coverage audits.
The [seed replicates](docs/mixedSeeds.md) repeat the mixed ball + player, ball and
player profiles with further seeds to measure training variability, and
[object augmentation](docs/objectAugmentation.md) trains them with light augmentation. The
[court seed replicates](docs/courtSeeds.md) do the same for the augmented court model.
 
The [player-only curriculum](docs/playerCurriculum.md) trains independent YOLO26
n/s/m/l/x detectors through 1/2/4 athlete classes, without ball targets, using
`--curriculum players`. It reuses shared images and stage-local memory recovery.
 
Train a public-to-own object curriculum through 2, 3 and 5 classes, including ball
at every stage, with independent YOLO26 n/s/m/l/x models. See the
[object curriculum guide](docs/objectCurriculum.md) for shared-view preparation,
per-stage batch8/4/2/1 recovery and resumable campaign reports.
 
Compare completed ball-only models with all six native trackers and detector-only
baselines using `compareBallTrackers`. The [ball tracking guide](docs/ballTracking.md)
documents full-validation selection, pinned dependencies, sealed results, retry
and inference-free report regeneration.
 
All training tasks support YOLO26 sizes `n/s/m/l/x` through YAML or `--modelSize`.
See [model sizes and variant comparisons](docs/modelSizes.md) for independent
component selection, matching official weights and explicit comparison modes.
 
The court detector supports an independently generated synthetic training supplement.
Use the same training profile with or without `--syntheticDir`; see
[generation, training and comparison](docs/syntheticCourt.md).
 
A reproducible foundation for futsal computer vision research, with source
registration, read-only auditing and curriculum dataset preparation. The first
experiment targets one detector for ball, four athlete classes and twenty court
landmarks. Audited smoke, real-data pilot and scientific curriculum profiles are
implemented. The server pilot and scientific campaign require execution evidence.
 
`fillHomography` [fills court homographies](docs/homographyFill.md) of
non-verified frames between verified ones.
`estimatePtzHomography` estimates [fixed-centre PTZ camera homographies](docs/ptzCamera.md)
for non-verified frames with two or more landmarks.
`measureTrackDistance` estimates [observed athlete track distances](docs/trackDistance.md)
from sealed tracking and homography evaluations on own validation clips, optionally
after [trajectory smoothing](docs/trackDistance.md#trajectory-smoothing).
`buildHeatmaps` builds [team and trajectory court heatmaps](docs/heatmaps.md) and
compares team occupancy with an annotation-derived reference.
`measurePossession` measures [team ball possession](docs/possession.md) shares
and timelines and compares them with the same rule applied to annotations.
`measureCourtZones` measures [court zone occupancy](docs/courtZones.md) by thirds,
corridors and penalty areas, and `measureTeamShape` measures the [team shape](docs/teamShape.md):
centroid, width, depth and mean trajectory positions, both from a heatmap archive.
`benchmarkInference` measures the [inference cost](docs/inferenceCost.md) of the
four detector configurations on the same validation frames.
`analyzeVideo` runs the whole [video analysis](docs/videoAnalysis.md) on a short clip:
ball, tracked players, court homographies, teams, possession, positions, distances,
zones and team shape, with an annotated video (`renderVideo` redraws it with other layers)
and a report.
 
## Development
 
Use Python 3.12 or 3.13 and uv. From the project root, on Windows or Linux:
 
```text
uv sync --locked
uv run python -m futsal --version
uv run ruff check .
uv run pytest
```
 
If pytest's system temporary directory is not writable, use a fresh project-local
directory: `uv run pytest --basetemp .pytest_cache/localTestRun`.
 
The environment is isolated from the previous implementation. The dependency lockfile
is part of the project. The optional training extra uses CPU wheels; the UTFPR
server environment will be checked before scientific GPU training.
 
## Scientific server workflow
 
Follow the [server guide](docs/serverTraining.md) for the real-only full curriculum,
Python/CUDA environment, resource pilot, profile freeze, seeds and continuation.
The scientific stages use complete task-specific cohorts, with explicit schedules
and isolated runtime copies. [Transport scripts](docs/dataTransfer.md) package
verified data and return checkpoints/sealed reports without runtime image copies.
Scripts and technical profiles are versioned; datasets, archives and machine
settings are ignored. Server execution is distinct from local software checks.
 
The [independent object/court workflow](docs/separatedDetection.md) adds two direct
official-weight YOLO26n trainings with 5 and 20 classes, incremental data projections,
joint canonical validation and sealed single-seed quality comparison against the
completed curriculum. It preserves task-specific quarantine and reserved test data.
 
## Technical training smoke
 
Install `uv sync --locked --extra training --extra reporting`, inspect the local CPU environment,
and prepare the explicit official YOLO26n weights. The `train` command then runs
genericObjects -> roleObjects -> unified25 with 32 training records per stage,
16 shared validation records, and one epoch per stage. It audits class-name
checkpoint transfer and preserves the verified data bundle. Read
[training instructions](docs/training.md) for commands, dependencies, evidence,
failure handling and the limits of these technical metrics. Test data is reserved.
 
## Validation research reports
 
New training CLI runs publish an English Markdown report with equally prominent
chapters for all curriculum stages. Reports include class and original-match
results, fixed-threshold detection errors, native court-point localization,
support and quarantine context, selected reference/prediction panels, and exact
checkpoint/data/code provenance. Research results and technical execution status
remain distinct. Final test data is never evaluated by these commands.
 
`evaluateRun` evaluates archived best checkpoints on either the recorded validation
cohort or an explicitly requested full validation set. Scientific profiles already
record the full per-task cohorts and evaluate once. `reportRun` regenerates
presentation from sealed evidence without model inference. After generation,
open `outputs/reports/index.md`, then the linked `report.md`. Tables are CSV,
plots are SVG/PNG, and qualitative examples are a small deterministic selection.
See [evaluation and reporting](docs/evaluation.md) for commands and metric definitions.
[Team and role assignment](docs/teamRoles.md) derives the four athlete classes
from generic player detections and court homographies.
 
## Dataset inventory
 
The local raw tree contains own videos/XMLs and the five real public sources.
`python -m futsal verifyRawSources --dataRoot data/raw` verifies its source contract.
See [raw sources](docs/rawSources.md) for the layout and integrity checks.
 
 
From the project root, point `dataRoot` at the directory containing the original
registered sources. The project keeps these inputs in data/raw:
 
```text
uv run python -m futsal inventory --dataRoot data/raw --outputDir outputs/initialInventory
```
 
Use `--config <path>` for a different catalog; the default is
`configs/dataSources.yaml`, relative to the working directory. Sources are read in
place. The output directory must be outside `dataRoot` and cannot overwrite the
catalog or label map. Generated outputs stay outside Git.
 
The command writes `inventory.json` and `report.md`, including source provenance,
reviewed-frame records, per-match class coverage, media metadata, and findings.
 
| Exit code | Meaning |
|---|---|
| 0 | Audit completed with no error findings; warnings may exist. |
| 1 | Audit completed and reports were written; source findings require review. |
| 2 | The command could not complete because of an input or output failure. |
 
After exit code 2, existing outputs must not be treated as results of that run.
Outputs are replaced atomically per file, rather than as a single transaction.
 
Read [source registration](docs/dataSources.md), [annotation formats](docs/annotationFormats.md),
and the [initial audit](docs/initialAudit.md) for dataset-specific decisions and limitations.
 
## Curriculum datasets
 
Prepare the 2-to-3-to-25 class curriculum using the frozen original-match split:
 
```text
uv run python -m futsal planDataset --dataRoot data/raw --outputDir outputs/curriculumPlan
uv run python -m futsal prepareDataset --dataRoot data/raw --plan outputs/curriculumPlan/plan.json --outputDir data/prepared/curriculumV1
uv run python -m futsal verifyDataset --datasetDir data/prepared/curriculumV1
```
 
Planning and preparation require new output directories. Expected quarantine is
recorded per task. All 25 canonical classes have eligible training and test
annotations; the test images and labels remain reserved. Validation has no
lowerCornerSideB support. Each stage has a portable `dataset.yaml` with training
and validation only. Public annotations retain their original semantics and
enter only compatible public training stages.
 
The bundle includes source hashes, native observations, transformed labels,
quarantine previews and a verifiable output contract. Read
[dataset preparation](docs/dataPreparation.md) for source eligibility, split
proportions, geometry rules, commands and limitations. No GPU packages are needed.
 
## Conventions
 
Use [shared media and task views](docs/sharedData.md) to reuse existing curriculum
and projection images across independent training variants without copying them
into new datasets, runs or evaluation work directories. Existing prepared bundles
remain supported; shared views use `--mediaStoreDir`.
 
Code, configuration, documentation, and commit messages use English. Owned names use
camelCase; classes use PascalCase. Tool-required filenames and external APIs retain
their required spelling. Original data filenames and labels are preserved.
 
Source code lives in `src/futsal`, configuration in `configs`, tests in `tests`, and
technical documentation in `docs`. Source and tests are grouped by responsibility:
 
```text
src/futsal/
  __init__.py
  __main__.py
  cli.py
  annotations/
  inventory/
  datasets/
  training/
  tracking/
  evaluation/
  reporting/
```
 
See [package architecture](docs/architecture.md) for module locations, dependencies
and source archiving. Experimental variants use configuration files and a shared
implementation. Commits describe coherent changes with their validation.
 
Datasets, model weights, environments, and generated results are excluded from Git.
The raw source data must remain unchanged. Source licensing is independent of this
implementation and must be checked before redistribution.
 
