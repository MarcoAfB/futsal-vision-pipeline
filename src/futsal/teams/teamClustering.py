import numpy as np


def reduceFeatures(features, clean, config):
    if config["reduction"] == "none":
        return np.asarray(features, dtype=float)
    from umap import UMAP

    reducer = UMAP(n_components=config["umapComponents"], n_neighbors=min(config["umapNeighbors"], int(clean.sum()) - 1),
                   min_dist=config["umapMinDistance"], metric="cosine", random_state=config["seed"])
    reducer.fit(features[clean])
    return np.asarray(reducer.transform(features), dtype=float)


def clusterFeatures(features, clean, config):
    """Fit one match on its clean crops and assign every crop of that match.

    Returns cluster labels, cluster centres and the reduced points in which both live.
    """
    from sklearn.cluster import KMeans

    if int(clean.sum()) < max(config["minCleanCrops"], config["clusterCount"]):
        raise ValueError("Too few clean athlete crops to cluster a match.")
    points = reduceFeatures(features, clean, config)
    model = KMeans(n_clusters=config["clusterCount"], n_init=10, random_state=config["seed"]).fit(points[clean])
    return model.predict(points), model.cluster_centers_, points


def atypicality(features, teamOf, reference):
    """Cosine distance of every crop to its team's mean embedding, and its modified z-score.

    The centre, median and MAD of a team come from its reference crops (its clean outfield crops),
    so goalkeepers do not widen the team. A team whose MAD is zero gives its crops a z-score of 0.
    """
    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    distance, score = np.zeros(len(unit)), np.zeros(len(unit))
    for team in np.unique(teamOf):
        members = teamOf == team
        own = members & reference
        centre = unit[own].mean(0)
        distance[members] = 1 - unit[members] @ (centre / np.linalg.norm(centre))
        median = np.median(distance[own])
        mad = np.median(np.abs(distance[own] - median))
        if mad > 0:
            score[members] = 0.6745 * (distance[members] - median) / mad
    return distance, score
