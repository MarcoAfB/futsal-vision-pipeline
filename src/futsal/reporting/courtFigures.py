from futsal.geometry.courtModel import courtPolylines


def drawCourt(axes, court, markings, colour="#555555"):
    for line in courtPolylines(court, markings):
        axes.plot(line[:, 0], line[:, 1], color=colour, linewidth=0.8)
    axes.set_xlim(0, court["length"])
    axes.set_ylim(court["width"], 0)
    axes.set_aspect("equal")
    axes.set_xticks([0, court["length"] / 2, court["length"]], ["Side A", "Halfway", "Side B"])
    axes.set_yticks([])
