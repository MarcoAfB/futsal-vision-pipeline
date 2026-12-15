from collections import Counter

from futsal.evaluation.courtZones import zoneFamilies
from futsal.evaluation.heatmapRun import groupedPoints, matchCourt, trackRows, zoneRows
from futsal.evaluation.possessionRun import frameRows, smoothRows
from futsal.evaluation.possessionRun import sourceSummary as possessionSummary
from futsal.evaluation.teamShapeRun import shapeRows
from futsal.evaluation.teamShapeRun import sourceSummary as shapeSummary
from futsal.evaluation.trackDistance import measureTrajectories
from futsal.evaluation.zoneOccupancyRun import groupZones, occupancyRows

shapeTeams = ("A", "B")


def clipPositions(frames, geometryRows, settings, labels):
    """Court positions and observed distances of the player tracks, labelled with their team class."""
    clip = frames[0]
    selection = {"segments": [{**{key: clip[key] for key in ("segmentId", "matchId", "sourceId")},
                               "internalCutsStatus": "notReviewed"}],
                 "references": frames}
    predictions = [{"detections": frame["player"]} for frame in frames]
    observations, distances, coverage = measureTrajectories(
        selection, predictions, geometryRows, settings["geometry"], settings["homography"]["courtMarginMeters"],
        settings["tracking"]["operationalConfidence"], settings["video"]["positionPolicy"])
    for row in observations:
        row.update(labels.get((row["recordId"], row["segmentId"], row["trackId"]), {"teamClass": None, "role": None}),
                   commonGeometry=False)
    return observations, distances, coverage


def validPoints(observations):
    return [{"matchId": row["matchId"], "sourceId": row["sourceId"], "recordId": row["recordId"],
             "frameIndex": row["frameIndex"], "teamClass": row["teamClass"],
             "point": (row["courtXMeters"], row["courtYMeters"])}
            for row in observations if row["positionStatus"] == "valid"]


def trackTable(observations, distances, courts):
    measured = {(row["segmentId"], row["trackId"]): row for row in distances}
    rows = trackRows(observations, courts)
    for row in rows:
        distance = measured[row["segmentId"], row["trackId"]]
        row.update({key: distance[key] for key in ("sourceId", "internalCutsStatus", "startFrame", "endFrame",
                                                   "spanFrames", "fragmentCount", "measuredSteps",
                                                   "positionCoverage", "observedDistanceMeters")})
    return rows


def clipPossession(frames, labels, settings, timing):
    """Image-space possession rule and timeline of the validated possession method on the clip."""
    rows, _ = frameRows(frames, [{"detections": frame["player"]} for frame in frames],
                        [{"detections": frame["ball"]} for frame in frames], labels, None,
                        settings["tracking"]["operationalConfidence"], settings["research"]["operationalConfidence"],
                        timing["possession"])
    spells = smoothRows(rows, ["predicted"], timing["possession"])
    return rows, spells, possessionSummary(rows, spells, "predicted")


def clipShape(points, courts, timing):
    rows = shapeRows("predicted", "available", points, courts, timing["teamShape"])
    summary = {team: shapeSummary([row for row in rows if row["team"] == team]) for team in shapeTeams}
    return rows, summary


def clipStatistics(frames, geometryRows, settings, timing, labels):
    clipId = frames[0]["matchId"]
    courts = {clipId: matchCourt(settings["geometry"], clipId)}
    observations, distances, coverage = clipPositions(frames, geometryRows, settings, labels)
    points = validPoints(observations)
    heatmapZones = zoneRows("predicted", "available", groupedPoints(observations, "teamClass", "available"), courts,
                            settings["heatmaps"]["zoneCellMeters"])
    occupancy = occupancyRows("predicted", "available", groupZones(points, courts, settings["geometry"]["markings"]))
    shapes, shapeSummaries = clipShape(points, courts, timing)
    possessionFrames, spells, possession = clipPossession(frames, labels, settings, timing)
    tracks = trackTable(observations, distances, courts)
    summary = {"court": courts[clipId], "coverage": coverage["byMatch"][clipId],
               "positionStatuses": dict(Counter(row["positionStatus"] for row in observations)),
               "tracks": {"count": len(tracks), "measured": sum(row["observedDistanceMeters"] is not None
                                                               for row in tracks),
                          "byTeamClass": dict(Counter(str(row["teamClass"]) for row in tracks))},
               "possession": possession, "teamShape": shapeSummaries, "zoneFamilies": list(zoneFamilies)}
    tables = {"positions": observations, "tracks": tracks, "heatmapZones": heatmapZones, "zones": occupancy,
              "teamShape": shapes, "possessionFrames": possessionFrames, "possessionSpells": spells}
    return tables, summary
