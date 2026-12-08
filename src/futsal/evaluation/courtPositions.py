import csv

from futsal.datasets.datasetFiles import readJson
from futsal.evaluation.teamRun import sealedKind


def readCsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validPositions(rows, classKey):
    return [{"matchId": row["matchId"], "sourceId": row["sourceId"], "recordId": row["recordId"],
             "frameIndex": int(row["frameIndex"]), "teamClass": row[classKey] or None,
             "point": (float(row["courtXMeters"]), float(row["courtYMeters"])),
             "commonGeometry": row["commonGeometry"] == "True"}
            for row in rows if row["positionStatus"] == "valid"]


def sealedCourtPositions(heatmapEvaluationDir):
    """Valid predicted and, when present, reference court positions of a sealed courtHeatmaps archive."""
    root, state, identity = sealedKind(heatmapEvaluationDir, "courtHeatmaps", "Court heatmaps")
    evidence = root / "evidence"
    predicted = validPositions(readCsv(evidence / "positions.csv"), "teamClass")
    references = validPositions(readCsv(evidence / "referencePositions.csv"), "className") \
        if "references" in state["inputs"] else None
    return root, state, identity, readJson(evidence / "summary.json"), predicted, references


def heatmapInputs(state):
    return {name: item["contractId"] for name, item in state["inputs"].items()}


def cohortRows(rows, cohort):
    return [row for row in rows if cohort == "available" or row["commonGeometry"]]
