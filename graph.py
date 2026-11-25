"""The road graph: OSM preparation, segment identity, crash matching, topology.

Nodes are Chicago traffic segments, linked when their OSM edges meet at an
intersection. One canonical construction, and one definition of a graph hop,
because a coverage table and an effect table built on different hop definitions
cannot be read against each other.
"""

from __future__ import annotations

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
import pyarrow.dataset as ds
import scipy.sparse as sp
import torch
from pyproj import Transformer
from shapely.geometry import LineString
from shapely.strtree import STRtree
from torch import Tensor

#: A crash further than this from its nearest road is not attributed to one.
MATCH_LIMIT_M = 50
#: Edge-to-segment matching: a shared street name, a heading within 45 degrees,
#: and 60% of five sample points inside a 40-metre corridor.
CORRIDOR_M = 40
SUPPORT = 0.6

#: `--graph-ablation` choices. See `ablate_edges` for why these three.
ABLATIONS = ("real", "permuted", "none")
#: Static features derived from the graph, so an ablation leaves them inconsistent.
GRAPH_FEATURES = ("degree", "betweenness")


def download_street_graph(data_dir: Path, overpass_url: str | None = None) -> Path:
    """Chicago's directed driving network. Record the download date with results."""
    if overpass_url:
        ox.settings.overpass_url = overpass_url
    path = Path(data_dir) / "chicago_road_network.graphml"
    ox.save_graphml(ox.graph_from_place("Chicago, Illinois, USA", network_type="drive"), path)
    return path


def _street(name: str) -> str:
    """A street name reduced to its distinctive part, for matching."""
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
    if words and words[0] in {"north", "south", "east", "west", "n", "s", "e", "w"}:
        words = words[1:]
    if words and words[-1] in {
        "avenue", "ave", "street", "st", "road", "rd", "boulevard", "blvd",
        "drive", "dr", "parkway", "pkwy", "court", "ct", "place", "pl",
    }:  # fmt: skip
        words = words[:-1]
    return " ".join(words)


def observed_segments(speeds_dir: Path) -> np.ndarray:
    """Segment ids with at least one published speed anywhere in the archive.

    Matching is restricted to these, so an OSM edge is never claimed by a
    segment that has no outcome series to forecast.
    """
    dataset = ds.dataset(speeds_dir, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["segment_id"], filter=~ds.field("speed").is_null())
    return np.unique(table.column("segment_id").to_numpy())


def match_roads(
    segments_json: Path, street_graph: nx.MultiDiGraph, keep: np.ndarray
) -> pd.DataFrame:
    """Which traffic segment each OSM driving edge belongs to.

    A segment spans several OSM edges, so each edge is assigned the one segment
    whose geometry best supports it: same street name, heading within 45
    degrees, and most of the edge inside a 40-metre corridor.
    """
    metadata = pd.DataFrame(json.loads(Path(segments_json).read_text()))
    metadata["segment_id"] = metadata.segmentid.astype(int)
    metadata = metadata.loc[metadata.segment_id.isin(keep)].copy()
    projected = ox.project_graph(street_graph)
    metadata["geometry"] = [
        LineString(
            [
                (float(row.start_lon), float(row._lif_lat)),
                (float(row._lit_lon), float(row._lit_lat)),
            ]
        )
        for _, row in metadata.iterrows()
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
        } - {""}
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
            _, offset, segment = min(candidates)
            matches.append(
                {
                    "edge_u": u,
                    "edge_v": v,
                    "edge_key": key,
                    "segment_id": segment,
                    "length_m": float(edge.get("length", 0.0)),
                }
            )
    roads = pd.DataFrame(matches)
    if roads.empty:
        raise ValueError("no OSM edge matched a traffic segment")
    return roads


def match_crashes(
    crashes: pd.DataFrame, street_graph: nx.MultiDiGraph, roads: pd.DataFrame
) -> pd.DataFrame:
    """One row per crash with the segment it sits on, or why it has none.

    Matching runs against the **full** street network before restricting to
    monitored roads: snapping an unmonitored street's crash to the nearest
    monitored one would attribute a slowdown to a road that never had a crash.
    The 79% lost at this stage is scope, not error -- the speed feed covers
    monitored arterials, not every Chicago street.
    """
    audit = crashes.reset_index(drop=True).copy()
    audit = audit.rename(columns={"timestamp": "crash_time"})
    latitude = pd.to_numeric(audit.latitude, errors="coerce")
    longitude = pd.to_numeric(audit.longitude, errors="coerce")
    usable = (
        latitude.between(-90, 90)
        & longitude.between(-180, 180)
        & ~((latitude == 0) & (longitude == 0))
    )
    audit["match_status"] = "invalid_coordinates"
    audit["distance_m"] = np.nan
    audit["segment_id"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
    if not usable.any():
        return audit

    projected = ox.project_graph(street_graph)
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


def segment_graph(roads: pd.DataFrame) -> nx.Graph:
    """Segments as nodes, linked when any of their OSM edges share a junction.

    A segment's length is the sum of its edges'. A link's weight is the mean of
    the two segment lengths, a midpoint-to-midpoint travel estimate used as the
    distance for betweenness.
    """
    length: dict[int, float] = defaultdict(float)
    touching: dict[int, set[int]] = defaultdict(set)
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
            if graph.has_edge(a, b):
                continue
            graph.add_edge(a, b, weight=max((length[a] + length[b]) / 2, 1.0))
    return graph


def segment_tables(graph: nx.Graph) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The `segments` and `edges` contract tables, with centrality.

    Betweenness is distance-weighted, so it ranks segments by how many shortest
    *distance* paths run through them. Edges are emitted in both directions:
    message passing follows `edge_index` as given, and one direction would
    starve half of every neighbourhood.
    """
    nx.set_node_attributes(graph, dict(graph.degree()), "degree")
    nx.set_node_attributes(
        graph,
        nx.betweenness_centrality(graph, weight="weight", normalized=True),
        "betweenness",
    )
    segments = pd.DataFrame.from_dict(dict(graph.nodes(data=True)), orient="index")
    segments.index.name = "segment_id"
    segments = segments.reset_index().sort_values("segment_id", ignore_index=True)
    both = {(int(u), int(v)) for u, v in graph.edges()}
    both |= {(v, u) for u, v in both}
    edges = pd.DataFrame(sorted(both), columns=["src", "dst"])
    return segments, edges


def build_edge_index(edges: pd.DataFrame, segment_ids: np.ndarray) -> Tensor:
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


def neighbourhood(edge_index: Tensor, num_roads: int, hops: int) -> sp.csr_matrix:
    """Boolean `[roads, roads]` reachability within `hops` undirected hops.

    Undirected and inclusive of self. Message passing follows the edges as
    given, but contamination spreads undirected: over-reaching is the safe
    error when excluding training data.
    """
    adjacency = sp.csr_matrix(
        (np.ones(edge_index.size(1), dtype=bool), (edge_index[0].numpy(), edge_index[1].numpy())),
        shape=(num_roads, num_roads),
    )
    both = (adjacency + adjacency.T).astype(bool)
    reach = sp.identity(num_roads, dtype=bool, format="csr")
    for _ in range(hops):
        reach = (reach + reach @ both).astype(bool)
    return reach


def hop_rings(edge_index: Tensor, num_roads: int, hops: int) -> list[list[np.ndarray]]:
    """`rings[k][road]`: every road within `k` undirected hops, self included.

    Inclusive, so an exclusive ring is `setdiff1d(rings[k][r], rings[k-1][r])`.
    """
    reach = [neighbourhood(edge_index, num_roads, k) for k in range(hops + 1)]
    return [[matrix[road].indices for road in range(num_roads)] for matrix in reach]


def ablate_edges(edge_index: Tensor, num_roads: int, mode: str = "real", seed: int = 0) -> Tensor:
    """The real graph, a relabelled one, or none, holding everything else fixed.

    This is the controlled test behind "does road connectivity help": a graph
    model can beat a non-graph one by averaging over *any* neighbours, which
    smooths noise whether or not they are the real ones.

    `permuted` shuffles the node labels, so the topology, the edge count and the
    degree sequence are identical and only the correspondence between structure
    and actual roads is gone. It is preferred over random rewiring, which would
    also move the degree sequence and can emit self-loops. `none` drops every
    edge, which changes the available smoothing as well as the topology, so read
    it as a floor rather than a clean contrast.

    **It isolates the edges, not the road network.** `degree` and `betweenness`
    are graph-derived node features and are not permuted, so under `permuted`
    they describe a graph the model no longer has. Run ablation arms with
    `--static-features length_m` only; `run.py` warns otherwise. Contamination
    masking and the window sample also stay on the real graph, deliberately, so
    the arms share their samples and splits -- which means `x_mask` carries real
    adjacency into the permuted arm. A scrambled graph cannot align with it, so
    the leak is weak, but it is why the arm is not a perfectly clean null.
    """
    if mode not in ABLATIONS:
        raise ValueError(f"unknown graph ablation {mode!r}; choose from {ABLATIONS}")
    if mode == "real":
        return edge_index
    if mode == "none":
        return torch.zeros((2, 0), dtype=edge_index.dtype)
    relabel = torch.from_numpy(np.random.default_rng(seed).permutation(num_roads))
    return relabel.to(edge_index.dtype)[edge_index]


def build_road_graph(
    data_dir: Path, speeds_dir: Path, crashes: pd.DataFrame, street_graph: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The frozen road graph and crash matching: `segments`, `edges`, `audit`.

    The street network is read from disk, never rebuilt, unless it is absent:
    rebuilding it from live OSM renumbers the nodes, so the graph is no longer
    the frozen one and no result built on it is comparable with Run A.
    """
    data_dir = Path(data_dir)
    street_graph = street_graph or data_dir / "chicago_road_network.graphml"
    if not Path(street_graph).is_file():
        print("WARNING: no frozen road network; rebuilding from live OSM. Node ids will")
        print("differ from Run A, so this is not the frozen graph.")
        download_street_graph(data_dir)
    network = ox.load_graphml(street_graph)
    roads = match_roads(
        data_dir / "chicago-traffic-segments.json", network, observed_segments(speeds_dir)
    )
    audit = match_crashes(crashes, network, roads)
    segments, edges = segment_tables(segment_graph(roads))
    print(f"{len(segments):,} segments, {len(edges):,} directed arcs")
    print("  " + "  ".join(f"{k}={v:,}" for k, v in audit.match_status.value_counts().items()))
    return segments, edges, audit
