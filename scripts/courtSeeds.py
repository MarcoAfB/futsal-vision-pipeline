"""Checks for court seed replicates of the seed42 augmented YOLO26m run; see docs/courtSeeds.md.

A replicate must reuse the reference run's view, initial weights, synthetic subset and resolved
profile, so that only the training seed differs.
"""

import argparse
import sys
from pathlib import Path

from futsal.datasets.datasetFiles import readJson

project = Path(__file__).resolve().parents[1]
profile = project / "configs/training/courtPointsMAugmented.yaml"
referencePattern = "runs/courtMAugmentationSeed42_*/yolo26mAugmentedAttempt01/run.json"


def replicateDifferences(reference, candidate, prefix=""):
    differences = []
    for key in sorted(set(reference) | set(candidate)):
        if not prefix and key == "seed":
            continue
        path = f"{prefix}{key}"
        left, right = reference.get(key), candidate.get(key)
        if isinstance(left, dict) and isinstance(right, dict):
            differences.extend(replicateDifferences(left, right, f"{path}."))
        elif left != right or key not in reference or key not in candidate:
            differences.append(path)
    return differences


def referenceRun(workDir):
    found = sorted(Path(workDir).glob(referencePattern))
    if len(found) != 1:
        raise ValueError(f"Expected one seed42 augmented court run.json, found {len(found)}.")
    run = readJson(found[0])
    if run["status"] != "completed":
        raise ValueError(f"The seed42 reference run is not completed: {found[0]}.")
    return run


def replicateProfile(datasetDir, seed):
    from futsal.training.trainingConfig import loadTrainingConfig, resolveTrainingConfig

    config = loadTrainingConfig(profile, readJson(Path(datasetDir) / "plan.json")["recipe"])
    return {**resolveTrainingConfig(config, seed=seed, modelSize="m"), "sourcePolicy": "realWithSyntheticCourt"}


def syntheticDirectory(workDir, contractId):
    from futsal.datasets.syntheticCourt import verifySyntheticCourt

    matches = [path.parent for path in sorted(Path(workDir).glob("data/generated/syntheticCourt1000Seed42_*/contract.json"))
               if readJson(path)["contractId"] == contractId]
    if len(matches) != 1:
        raise ValueError(f"Expected one synthetic subset with contract {contractId}, found {len(matches)}.")
    if verifySyntheticCourt(matches[0])["contractId"] != contractId:
        raise ValueError("The synthetic subset does not verify against its contract.")
    return matches[0]


def preflight(workDir, datasetDir, weights, seed):
    from futsal.training.modelWeights import verifyWeights

    reference = referenceRun(workDir)
    if readJson(Path(datasetDir) / "contract.json")["contractId"] != reference["contractId"]:
        raise ValueError("The court view contract differs from the seed42 reference run.")
    if verifyWeights(weights, "m")["sha256"] != reference["initialWeights"]["sha256"]:
        raise ValueError("The initial weights differ from the seed42 reference run.")
    differences = replicateDifferences(reference["configuration"], replicateProfile(datasetDir, seed))
    if differences:
        raise ValueError(f"The profile differs from the seed42 reference beyond the seed: {', '.join(differences)}.")
    return syntheticDirectory(workDir, reference["syntheticSource"]["contractId"])


def runState(runDir, reportDir):
    runPath = Path(runDir) / "run.json"
    if not Path(runDir).exists():
        return "train"
    if not runPath.is_file() or readJson(runPath)["status"] != "completed":
        return "stop"
    for state in sorted(Path(reportDir).glob("runValidation-*/reportState.json")):
        if readJson(state).get("evaluationStatus") == "completed":
            return "done"
    return "evaluate"


def checkRun(workDir, runDir, seed):
    run, reference = readJson(Path(runDir) / "run.json"), referenceRun(workDir)
    if run["status"] != "completed" or run["configuration"]["seed"] != seed:
        raise ValueError(f"Run {runDir} is not a completed seed {seed} run.")
    if run["methodId"] != reference["methodId"]:
        raise ValueError("The replicate methodId differs from the seed42 reference run.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preflight", help="Verify inputs and print the synthetic subset directory.")
    for name in ("--workDir", "--datasetDir", "--weights"):
        check.add_argument(name, type=Path, required=True)
    check.add_argument("--seed", type=int, required=True)
    state = commands.add_parser("status", help="Print train, done, evaluate or stop for one replicate.")
    state.add_argument("--runDir", type=Path, required=True)
    state.add_argument("--reportDir", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate a completed replicate whose report failed.")
    for name in ("--runDir", "--datasetDir", "--reportRoot", "--workRoot", "--mediaStoreDir"):
        evaluate.add_argument(name, type=Path, required=True)
    done = commands.add_parser("checkRun", help="Confirm a completed replicate keeps the reference methodId.")
    done.add_argument("--workDir", type=Path, required=True)
    done.add_argument("--runDir", type=Path, required=True)
    done.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            print(preflight(args.workDir, args.datasetDir, args.weights, args.seed))
        elif args.command == "status":
            print(runState(args.runDir, args.reportDir))
        elif args.command == "evaluate":
            from futsal.reporting.researchCli import generateRunReport

            complete, path = generateRunReport(args.runDir, args.datasetDir,
                                               project / "configs/evaluation/researchValidation.yaml",
                                               reportRoot=args.reportRoot, workRoot=args.workRoot,
                                               mediaStoreDir=args.mediaStoreDir)
            print(f"Research report: {path}")
            return 0 if complete else 1
        else:
            checkRun(args.workDir, args.runDir, args.seed)
            print(f"Seed {args.seed} replicate matches the seed42 reference method.")
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"Court seed check failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
