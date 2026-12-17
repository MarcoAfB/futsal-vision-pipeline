from pathlib import Path

import cv2
import numpy as np

from futsal.evaluation.possession import boxCentre
from futsal.geometry.courtModel import courtPolylines
from futsal.reporting.homographyFigures import drawCourt
from futsal.video.videoSource import readFrames

layerNames = ("boxes", "ball", "court", "landmarks", "minimap", "possession")
defaultLayers = ("boxes", "ball")
# BGR colours of the Okabe-Ito palette used by the possession figures.
classColours = {"outfieldPlayerTeamA": (178, 114, 0), "outfieldPlayerTeamB": (0, 94, 213),
                "goalkeeperTeamA": (233, 180, 86), "goalkeeperTeamB": (0, 159, 230), None: (170, 170, 170)}
teamColours = {"teamA": classColours["outfieldPlayerTeamA"], "teamB": classColours["outfieldPlayerTeamB"]}
sourceColours = {"verified": (80, 220, 80), "interpolatedChecked": (230, 220, 0), "interpolatedUnchecked": (230, 220, 0),
                 "ptzVerified": (255, 0, 255), "ptzMinimal": (255, 0, 255)}
ballColour, white, black = (0, 230, 255), (255, 255, 255), (0, 0, 0)


def parseLayers(value):
    """Comma-separated layer names, 'all' or 'none'."""
    text = str(value).strip()
    if text == "none":
        return ()
    names = layerNames if text == "all" else tuple(dict.fromkeys(name.strip() for name in text.split(",") if name.strip()))
    unknown = sorted(set(names) - set(layerNames))
    if unknown or not names:
        raise ValueError(f"Unknown or empty layers {unknown}; choose from {', '.join(layerNames)}, all or none.")
    return names


# Why a player has no team: atypical appearance such as a referee, off the court, or over the team limit.
reasonCodes = {"appearanceOutlier": "A", "offCourt": "O", "teamLimitExcess": "L"}


def shortClass(teamClass, reason=None):
    if teamClass is None:
        return f"?{reasonCodes.get(reason, '')}"
    return f"GK {teamClass[-1]}" if teamClass.startswith("goalkeeper") else teamClass[-1]


def playerLabel(labels, frame, item):
    label = labels.get((frame["recordId"], frame["segmentId"], item["trackId"]), {})
    return {"teamClass": label.get("teamClass"), "unassignedReason": label.get("unassignedReason")}


def frameOverlays(frames, geometryRows, labels, possessionRows, observations, playerConfidence, ballConfidence):
    """Everything the renderer draws, per frame, from the analysis tables."""
    possession = {row["recordId"]: row for row in possessionRows}
    positions = {}
    for row in observations:
        if row["positionStatus"] == "valid":
            positions.setdefault(row["recordId"], []).append([row["courtXMeters"], row["courtYMeters"], row["teamClass"]])
    overlays = []
    for frame, geometry in zip(frames, geometryRows, strict=True):
        players = [{"box": item["box"], "trackId": item["trackId"], **playerLabel(labels, frame, item)}
                   for item in frame["player"] if item["confidence"] >= playerConfidence]
        balls = [item for item in frame["ball"] if item["confidence"] >= ballConfidence]
        ball = max(balls, key=lambda item: item["confidence"]) if balls else None
        state = possession.get(frame["recordId"], {})
        source = geometry["positionSource"]
        estimate = None if source is None else geometry[source]
        overlays.append({"recordId": frame["recordId"], "frameIndex": frame["frameIndex"], "players": players,
                         "ball": None if ball is None else ball["box"], "possessorTrackId": state.get("predictedTrackId"),
                         "rawState": state.get("predictedState"), "state": state.get("predictedSmoothed"),
                         "homographyStatus": None if estimate is None else estimate["status"],
                         "courtToImage": None if estimate is None else estimate["courtToImage"],
                         "landmarks": [[*item["image"], bool(item["inlier"])]
                                       for item in frame["homography"]["candidates"]],
                         "positions": positions.get(frame["recordId"], [])})
    return overlays


def outlinedText(image, text, origin, scale, colour=white):
    thickness = max(1, round(2 * scale))
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, black, thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, colour, thickness, cv2.LINE_AA)


def drawBoxes(image, overlay, scale):
    for player in overlay["players"]:
        x0, y0, x1, y1 = (int(round(value)) for value in player["box"])
        colour = classColours.get(player["teamClass"], classColours[None])
        width = max(2, round(3 * scale)) if player["trackId"] == overlay["possessorTrackId"] else max(1, round(2 * scale))
        cv2.rectangle(image, (x0, y0), (x1, y1), colour, width, cv2.LINE_AA)
        label = shortClass(player["teamClass"], player.get("unassignedReason"))
        outlinedText(image, f"{player['trackId']} {label}", (x0, max(12, y0 - 6)), scale, colour)


def drawBall(image, overlay, scale):
    if overlay["ball"] is None:
        return
    centre = tuple(int(round(value)) for value in boxCentre(overlay["ball"]))
    radius = max(6, int(round(max(overlay["ball"][2] - overlay["ball"][0], overlay["ball"][3] - overlay["ball"][1]))))
    cv2.circle(image, centre, radius, ballColour, max(2, round(2 * scale)), cv2.LINE_AA)
    for player in overlay["players"]:
        if player["trackId"] is not None and player["trackId"] == overlay["possessorTrackId"]:
            x0, y0, x1, _ = player["box"]
            tip = (int(round((x0 + x1) / 2)), int(round(y0 - 10 * scale)))
            size = int(round(9 * scale)) + 4
            triangle = np.array([tip, (tip[0] - size, tip[1] - 2 * size), (tip[0] + size, tip[1] - 2 * size)])
            cv2.fillPoly(image, [triangle.astype(np.int32)], ballColour, cv2.LINE_AA)


def drawCourtLines(image, overlay, court, markings):
    if overlay["courtToImage"] is not None:
        drawCourt(image, np.asarray(overlay["courtToImage"]), court, markings,
                  sourceColours.get(overlay["homographyStatus"], white))


def drawLandmarks(image, overlay, scale):
    for x, y, inlier in overlay["landmarks"]:
        cv2.circle(image, (int(round(x)), int(round(y))), max(5, round(8 * scale)),
                   sourceColours["verified"] if inlier else (60, 60, 230), 2, cv2.LINE_AA)


def drawMinimap(image, overlay, court, markings):
    height, width = image.shape[:2]
    panelWidth = width // 4
    unit = (panelWidth - 20) / court["length"]
    panelHeight = int(court["width"] * unit) + 20
    left, top = width - panelWidth - 10, height - panelHeight - 10
    image[top:top + panelHeight, left:left + panelWidth] //= 3

    def toPanel(x, y):
        return int(round(left + 10 + x * unit)), int(round(top + 10 + y * unit))

    for polyline in courtPolylines(court, markings):
        cv2.polylines(image, [np.array([toPanel(*point) for point in polyline], dtype=np.int32)], False,
                      (200, 200, 200), 1, cv2.LINE_AA)
    for x, y, teamClass in overlay["positions"]:
        cv2.circle(image, toPanel(x, y), 5, classColours.get(teamClass, classColours[None]), -1, cv2.LINE_AA)


def drawPossession(image, overlay, totals, scale):
    teamA, teamB = totals["teamA"], totals["teamB"]
    left, top = int(20 * scale), int(20 * scale)
    width, height = int(360 * scale), int(26 * scale)
    if teamA + teamB:
        split = left + int(round(width * teamA / (teamA + teamB)))
        cv2.rectangle(image, (left, top), (split, top + height), teamColours["teamA"], -1)
        cv2.rectangle(image, (split, top), (left + width, top + height), teamColours["teamB"], -1)
        text = f"A {100 * teamA / (teamA + teamB):.0f}%  B {100 * teamB / (teamA + teamB):.0f}%"
    else:
        cv2.rectangle(image, (left, top), (left + width, top + height), (90, 90, 90), -1)
        text = "No team possession yet"
    outlinedText(image, text, (left + 8, top + height - int(7 * scale)), scale)
    outlinedText(image, f"state: {overlay['state'] or 'n/a'}", (left, top + height + int(28 * scale)), scale)


def drawOverlay(image, overlay, layers, court, markings, totals):
    scale = image.shape[0] / 1080
    if "court" in layers:
        drawCourtLines(image, overlay, court, markings)
    if "landmarks" in layers:
        drawLandmarks(image, overlay, scale)
    if "boxes" in layers:
        drawBoxes(image, overlay, scale)
    if "ball" in layers:
        drawBall(image, overlay, scale)
    if "minimap" in layers:
        drawMinimap(image, overlay, court, markings)
    if "possession" in layers:
        drawPossession(image, overlay, totals, scale)
    return image


def renderClip(videoPath, overlays, outputPath, layers, court, markings, framesPerSecond, *, outputScale=1.0,
               progress=print):
    """Second pass: redraw the analysed frames of the video with the chosen layers into a new MP4."""
    outputPath = Path(outputPath)
    if outputPath.exists() or outputPath.suffix.lower() != ".mp4":
        raise ValueError("The rendered video must be a new .mp4 file.")
    if not 0 < outputScale <= 4:
        raise ValueError("outputScale must be in (0, 4].")
    byFrame = {overlay["frameIndex"]: overlay for overlay in overlays}
    first, last = overlays[0]["frameIndex"], overlays[-1]["frameIndex"]
    writer, totals, written = None, {"teamA": 0, "teamB": 0}, 0
    try:
        for frameIndex, image in readFrames(videoPath, first, last):
            overlay = byFrame[frameIndex]
            if overlay["state"] in totals:
                totals[overlay["state"]] += 1
            drawOverlay(image, overlay, layers, court, markings, totals)
            if outputScale != 1.0:
                image = cv2.resize(image, (round(image.shape[1] * outputScale), round(image.shape[0] * outputScale)),
                                   interpolation=cv2.INTER_AREA)
            if writer is None:
                outputPath.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(outputPath), cv2.VideoWriter_fourcc(*"mp4v"), framesPerSecond,
                                         (image.shape[1], image.shape[0]))
                if not writer.isOpened():
                    raise OSError(f"Cannot write video: {outputPath}.")
            writer.write(image)
            written += 1
            if written % 250 == 0:
                progress(f"Frames rendered: {written}/{len(overlays)}")
    finally:
        if writer is not None:
            writer.release()
    if written != len(overlays):
        raise ValueError(f"Rendered {written} frames, but the analysis has {len(overlays)}.")
    return {"path": str(outputPath), "frames": written, "layers": list(layers), "outputScale": outputScale}
