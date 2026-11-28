"""The road graph: segment identity, crash matching, hops, message-passing topologies."""

import gzip
import hashlib
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import scipy.sparse as sp
import torch
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.strtree import STRtree

DATA = Path(__file__).resolve().parents[1] / "data"  # the committed frozen inputs
MATCH_LIMIT_M = 50  # a crash further than this from any road is attributed to none
# An OSM edge belongs to a segment when they share a street name, their headings
# are within 45 degrees, and 60% of five sample points lie inside a 40 m corridor.
CORRIDOR_M = 40
SUPPORT = 0.6
GRAPH_FEATURES = ("degree", "betweenness")  # graph-derived, so an ablation leaves them stale
U_TURN_DEGREES = 150  # segments whose headings differ by more run opposite ways


def _street(name):
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
    if words and words[0] in {"north", "south", "east", "west", "n", "s", "e", "w"}:
        words = words[1:]
    suffixes = "avenue ave street st road rd boulevard blvd drive dr parkway pkwy court ct place pl"
    if words and words[-1] in suffixes.split():
        words = words[:-1]
    return " ".join(words)


def match_roads(segments_json, projected, keep):
    metadata = pd.DataFrame(json.loads(segments_json.read_text()))
    metadata["segment_id"] = metadata.segmentid.astype(int)
    metadata = metadata.loc[metadata.segment_id.isin(keep)].copy()
    metadata["geometry"] = [
        LineString(
            [(float(r.start_lon), float(r._lif_lat)), (float(r._lit_lon), float(r._lit_lat))]
        )
        for _, r in metadata.iterrows()
    ]
    frame = gpd.GeoDataFrame(metadata, geometry="geometry", crs="EPSG:4326").to_crs(
        projected.graph["crs"]
    )
    lines = list(frame.geometry)
    tree = STRtree(lines)

    matches = []
    for (u, v, key), edge in ox.graph_to_gdfs(projected, nodes=False).iterrows():
        name = edge.get("name", "")
        names = {
            _street(n) for n in (name if isinstance(name, list) else [name]) if isinstance(n, str)
        }
        names -= {""}
        vector = np.array(
            [
                projected.nodes[v]["x"] - projected.nodes[u]["x"],
                projected.nodes[v]["y"] - projected.nodes[u]["y"],
            ]
        )
        points = [edge.geometry.interpolate(f, normalized=True) for f in np.linspace(0.1, 0.9, 5)]
        candidates = []
        for i in tree.query(edge.geometry.buffer(CORRIDOR_M)):
            line = lines[i]
            direction = np.array(line.coords[-1]) - np.array(line.coords[0])
            scale = np.linalg.norm(vector) * np.linalg.norm(direction)
            if not scale or np.dot(vector, direction) / scale < np.cos(np.pi / 4):
                continue
            if _street(frame.iloc[i].street) not in names:
                continue
            distances = np.array([line.distance(point) for point in points])
            support = float((distances <= CORRIDOR_M).mean())
            if support >= SUPPORT:
                candidates.append(
                    (-support, float(distances.mean()), int(frame.iloc[i].segment_id))
                )
        if candidates:
            _, _, segment = min(candidates)
            matches.append(
                {
                    "edge_u": u,
                    "edge_v": v,
                    "edge_key": key,
                    "segment_id": segment,
                    "length_m": float(edge.get("length", 0.0)),
                    "dx": float(vector[0]),
                    "dy": float(vector[1]),
                }
            )
    if not matches:
        raise ValueError("no OSM edge matched a traffic segment")
    midpoints = pd.DataFrame(
        {
            "segment_id": frame.segment_id.to_numpy(),
            "x_m": frame.geometry.centroid.x.to_numpy(),
            "y_m": frame.geometry.centroid.y.to_numpy(),
        }
    )
    return pd.DataFrame(matches), midpoints


def identity_mismatches(
    reported, segment_ids, segments_json=DATA / "chicago-traffic-segments.json"
):
    """Study segments an archive describes differently from the committed reference, by
    street, direction, cross streets or an endpoint more than about ten metres away. An
    id that came to denote another road must not be joined to this graph's node."""
    fields = {
        "street": "street",
        "direction": "_direction",
        "from_street": "_fromst",
        "to_street": "_tost",
        "start_longitude": "start_lon",
        "start_latitude": "_lif_lat",
        "end_longitude": "_lit_lon",
        "end_latitude": "_lit_lat",
    }
    reference = pd.DataFrame(json.loads(Path(segments_json).read_text()))
    reference = reference.assign(segment_id=reference["segmentid"].astype(int))
    both = reported.drop_duplicates().merge(reference, on="segment_id", suffixes=("", "_reference"))
    both = both[both["segment_id"].isin(segment_ids)]
    differs = pd.Series(False, index=both.index)
    for field, name in fields.items():
        ours = both[name if name != field else f"{field}_reference"]
        if field.endswith("tude"):
            differs |= (both[field] - ours.astype(float)).abs() > 1e-4
        else:
            differs |= both[field].str.strip().str.lower() != ours.str.strip().str.lower()
    return np.sort(both.loc[differs, "segment_id"].unique())


def match_crashes(crashes, projected, roads):
    """Each crash's segment or why it has none; nearest edge on the full network, so a
    crash on an unmonitored street is never snapped to a monitored one."""
    audit = crashes.reset_index(drop=True).rename(columns={"timestamp": "crash_time"})
    latitude = pd.to_numeric(audit.latitude, errors="coerce")
    longitude = pd.to_numeric(audit.longitude, errors="coerce")
    usable = latitude.between(-90, 90) & longitude.between(-180, 180)
    usable &= ~((latitude == 0) & (longitude == 0))
    audit["match_status"] = "invalid_coordinates"
    audit["distance_m"] = np.nan
    audit["segment_id"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
    if not usable.any():
        return audit
    x, y = Transformer.from_crs("EPSG:4326", projected.graph["crs"], always_xy=True).transform(
        longitude[usable], latitude[usable]
    )
    finite = np.isfinite(x) & np.isfinite(y)
    where = audit.index[usable][finite]
    edges, distances = ox.distance.nearest_edges(
        projected, np.asarray(x)[finite], np.asarray(y)[finite], return_dist=True
    )
    segment_of = {
        (int(r.edge_u), int(r.edge_v), int(r.edge_key)): int(r.segment_id)
        for r in roads.itertuples()
    }
    for row, edge, distance in zip(where, edges, distances, strict=True):
        segment = segment_of.get(tuple(int(n) for n in edge))
        audit.at[row, "distance_m"] = float(distance)
        if distance > MATCH_LIMIT_M:
            audit.at[row, "match_status"] = "too_far"
        elif segment is None:
            audit.at[row, "match_status"] = "outside_subgraph"
        else:
            audit.at[row, "match_status"] = "matched"
            audit.at[row, "segment_id"] = segment
    return audit


def segment_graph(roads):
    """Segments linked when their OSM edges share a junction, weighted by mean length."""
    length = defaultdict(float)
    touching = defaultdict(set)
    for row in roads.itertuples():
        segment = int(row.segment_id)
        length[segment] += float(row.length_m)
        touching[int(row.edge_u)].add(segment)
        touching[int(row.edge_v)].add(segment)
    graph = nx.Graph()
    for segment, metres in length.items():
        graph.add_node(segment, length_m=metres)
    for segments in touching.values():
        for a, b in combinations(sorted(segments), 2):
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, weight=max((length[a] + length[b]) / 2, 1.0))
    return graph


def directed_transitions(roads):
    """Segment A -> B when a matched OSM edge of A ends at the junction a matched edge of B
    leaves, unless B runs back the way A came: a U-turn, however the junction's short
    connecting edges are drawn. The frozen network carries no turn restrictions, so this
    approximates feasible downstream connectivity rather than legal movements. Also
    returns how many U-turns were left out."""
    heading = roads.groupby("segment_id")[["dx", "dy"]].sum()
    heading = heading.div(np.hypot(heading["dx"], heading["dy"]), axis=0)
    leaving = defaultdict(set)
    for row in roads.itertuples():
        leaving[int(row.edge_u)].add(int(row.segment_id))
    limit = np.cos(np.radians(U_TURN_DEGREES))
    pairs, u_turns = set(), set()
    for row in roads.itertuples():
        arriving = int(row.segment_id)
        for departing in leaving[int(row.edge_v)] - {arriving}:
            forward = heading.loc[arriving] @ heading.loc[departing] > limit
            (pairs if forward else u_turns).add((arriving, departing))
    return pd.DataFrame(sorted(pairs), columns=["src", "dst"]), len(u_turns)


def segment_tables(graph):
    nx.set_node_attributes(graph, dict(graph.degree()), "degree")
    # Weighted betweenness depends on exact weight ties and moves at the 1e-2 level
    # between builds that sum segment lengths in a different order.
    betweenness = nx.betweenness_centrality(graph, weight="weight", normalized=True)
    nx.set_node_attributes(graph, betweenness, "betweenness")
    segments = pd.DataFrame.from_dict(dict(graph.nodes(data=True)), orient="index")
    segments.index.name = "segment_id"
    segments = segments.reset_index().sort_values("segment_id", ignore_index=True)
    both = {(int(u), int(v)) for u, v in graph.edges()}
    both |= {(v, u) for u, v in both}
    return segments, pd.DataFrame(sorted(both), columns=["src", "dst"])


def build_road_graph(observed, crashes):
    """The committed street network (never re-downloaded: a fresh one renumbers its
    nodes) matched to the observed segments; segments with their midpoints, undirected
    and directed edges, crash audit, and the facts provenance keeps about the build."""
    raw = gzip.decompress((DATA / "chicago_road_network.graphml.gz").read_bytes())
    projected = ox.project_graph(ox.load_graphml(graphml_str=raw.decode()))
    roads, midpoints = match_roads(DATA / "chicago-traffic-segments.json", projected, observed)
    audit = match_crashes(crashes, projected, roads)
    segments, edges = segment_tables(segment_graph(roads))
    segments = segments.merge(midpoints, on="segment_id", validate="1:1")
    directed, u_turns = directed_transitions(roads)
    matched = audit["match_status"].value_counts().to_dict()
    print(f"{len(segments):,} segments, {len(edges):,} arcs, {len(directed):,} directed; {matched}")
    facts = {
        "street_graph_sha256": hashlib.sha256(raw).hexdigest(),
        "u_turns_excluded": u_turns,
        "crash_records": {"fetched": len(audit), **matched},
    }
    return segments, edges, directed, audit, facts


def build_edge_index(edges, segment_ids):
    """`[2, arcs]` in node-index order; unknown segments and self loops dropped."""
    node = {segment: index for index, segment in enumerate(segment_ids)}
    pairs = {
        (node[src], node[dst])
        for src, dst in zip(edges["src"], edges["dst"], strict=True)
        if src in node and dst in node and src != dst
    }
    if not pairs:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(sorted(pairs), dtype=torch.long).t().contiguous()


def neighbourhood(edge_index, num_roads, hops):
    """Reachability within `hops` undirected hops, self included (contamination over-reaches)."""
    adjacency = sp.csr_matrix(
        (np.ones(edge_index.size(1), dtype=bool), (edge_index[0].numpy(), edge_index[1].numpy())),
        shape=(num_roads, num_roads),
    )
    both = (adjacency + adjacency.T).astype(bool)
    reach = sp.identity(num_roads, dtype=bool, format="csr")
    for _ in range(hops):
        reach = (reach + reach @ both).astype(bool)
    return reach


def hop_rings(edge_index, num_roads, hops):
    """`rings[k][road]`: roads within `k` hops, inclusive."""
    reach = [neighbourhood(edge_index, num_roads, k) for k in range(hops + 1)]
    return [[matrix[road].indices for road in range(num_roads)] for matrix in reach]


def proximity_edges(points, k):
    """Each road linked both ways to its `k` nearest by midpoint; geography, not connectivity."""
    near = cKDTree(points).query(points, k + 1)[1]
    road = np.arange(len(points))[:, None]
    other = near != road  # a twin at the same midpoint may be listed before the road itself
    src, dst = np.broadcast_to(road, near.shape)[other], near[other]
    arcs = np.unique(np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1), axis=1)
    return torch.from_numpy(arcs).long()


def message_edges(mode, seed, edge_index, directed, points, k):
    """The graph a model passes messages over. Exposure, injection and targets always use
    the road graph. `permuted` relabels nodes (same edges, wrong roads), `none` drops
    every edge, `upstream` reverses `downstream` so a road hears from where its traffic goes."""
    if mode == "real":
        return edge_index
    if mode == "none":
        return edge_index[:, :0]
    if mode == "permuted":
        relabel = torch.from_numpy(np.random.default_rng(seed).permutation(len(points)))
        return relabel.to(edge_index.dtype)[edge_index]
    if mode == "proximity":
        return proximity_edges(points, k)
    return {"downstream": directed, "upstream": directed.flip(0)}[mode]
