"""The road graph: segment identity, crash matching, hops, topology ablation.

Nodes are Chicago traffic segments, linked when their OSM edges meet at an
intersection. One construction and one definition of a hop, so a coverage table
and an effect table can be read against each other.
"""

import json
import re
from collections import defaultdict
from itertools import combinations

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import pyarrow.dataset as ds
import scipy.sparse as sp
import torch
from pyproj import Transformer
from shapely.geometry import LineString
from shapely.strtree import STRtree

MATCH_LIMIT_M = 50  # a crash further than this from any road is attributed to none
# An OSM edge belongs to a segment when they share a street name, their headings
# are within 45 degrees, and 60% of five sample points lie inside a 40 m corridor.
CORRIDOR_M = 40
SUPPORT = 0.6
ABLATIONS = ("real", "permuted", "none")
GRAPH_FEATURES = ("degree", "betweenness")  # graph-derived, so an ablation leaves them stale


def _street(name):
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
    if words and words[0] in {"north", "south", "east", "west", "n", "s", "e", "w"}:
        words = words[1:]
    if words and words[-1] in {
        "avenue",
        "ave",
        "street",
        "st",
        "road",
        "rd",
        "boulevard",
        "blvd",
        "drive",
        "dr",
        "parkway",
        "pkwy",
        "court",
        "ct",
        "place",
        "pl",
    }:
        words = words[:-1]
    return " ".join(words)


def observed_segments(speeds_dir):
    """Segment ids with at least one published speed anywhere in the archive, so
    an OSM edge is never claimed by a segment with no outcome series."""
    dataset = ds.dataset(speeds_dir, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["segment_id"], filter=~ds.field("speed").is_null())
    return np.unique(table.column("segment_id").to_numpy())


def match_roads(segments_json, projected, keep):
    """Which traffic segment each OSM driving edge belongs to. A segment spans
    several edges; each edge takes the segment whose geometry best supports it."""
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
                }
            )
    if not matches:
        raise ValueError("no OSM edge matched a traffic segment")
    return pd.DataFrame(matches)


def match_crashes(crashes, projected, roads):
    """One row per crash with the segment it sits on, or why it has none.

    Matching runs against the full street network before restricting to
    monitored roads: snapping an unmonitored street's crash to the nearest
    monitored one would attribute a slowdown to a road that never had a crash.
    """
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
    """Segments as nodes, linked when their OSM edges share a junction. A link's
    weight is the mean of the two segment lengths, the distance for betweenness."""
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


def segment_tables(graph):
    """The `segments` and `edges` contract tables. Edges are emitted in both
    directions: message passing follows `edge_index` as given. Weighted
    betweenness depends on exact weight ties, so it moves at the 1e-2 level
    between builds that sum segment lengths in a different order."""
    nx.set_node_attributes(graph, dict(graph.degree()), "degree")
    betweenness = nx.betweenness_centrality(graph, weight="weight", normalized=True)
    nx.set_node_attributes(graph, betweenness, "betweenness")
    segments = pd.DataFrame.from_dict(dict(graph.nodes(data=True)), orient="index")
    segments.index.name = "segment_id"
    segments = segments.reset_index().sort_values("segment_id", ignore_index=True)
    both = {(int(u), int(v)) for u, v in graph.edges()}
    both |= {(v, u) for u, v in both}
    return segments, pd.DataFrame(sorted(both), columns=["src", "dst"])


def build_road_graph(data_dir, speeds_dir, crashes):
    """The frozen road graph and crash matching: `segments`, `edges`, `audit`.

    The street network is read from disk and never rebuilt: a fresh OSM download
    renumbers the nodes, so nothing built on it would be comparable with Run A.
    """
    street_graph = data_dir / "chicago_road_network.graphml"
    if not street_graph.is_file():
        raise FileNotFoundError(
            f"{street_graph} is the frozen street network; copy it in rather than rebuilding it"
        )
    projected = ox.project_graph(ox.load_graphml(street_graph))
    roads = match_roads(
        data_dir / "chicago-traffic-segments.json", projected, observed_segments(speeds_dir)
    )
    audit = match_crashes(crashes, projected, roads)
    segments, edges = segment_tables(segment_graph(roads))
    print(
        f"{len(segments):,} segments, {len(edges):,} arcs; crashes "
        + ", ".join(f"{k}={v:,}" for k, v in audit.match_status.value_counts().items())
    )
    return segments, edges, audit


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
    """Boolean `[roads, roads]` reachability within `hops` undirected hops, self
    included. Message passing is directed; contamination spreads undirected,
    because over-reaching is the safe error when excluding training data."""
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
    """`rings[k][road]`: roads within `k` hops, inclusive. The exclusive ring is
    `setdiff1d(rings[k][r], rings[k-1][r])`."""
    reach = [neighbourhood(edge_index, num_roads, k) for k in range(hops + 1)]
    return [[matrix[road].indices for road in range(num_roads)] for matrix in reach]


def ablate_edges(edge_index, num_roads, mode, seed):
    """`permuted` relabels the nodes, keeping the edge count and degree sequence
    and destroying only which road is which: a model that still wins never used
    the road network. `none` drops every edge and changes the available
    smoothing too, so it is a floor, not a clean contrast. `degree` and
    `betweenness` are not permuted, so ablation arms run with `length_m` only.
    Masking stays on the real graph so the arms share their samples; that leaks
    real adjacency into `x_mask`, weakly, which is why `permuted` is not a
    perfect null."""
    if mode == "real":
        return edge_index
    if mode == "none":
        return torch.zeros((2, 0), dtype=edge_index.dtype)
    relabel = torch.from_numpy(np.random.default_rng(seed).permutation(num_roads))
    return relabel.to(edge_index.dtype)[edge_index]
