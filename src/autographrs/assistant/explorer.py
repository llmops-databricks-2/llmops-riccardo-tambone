"""Bounded, read-only graph exploration of the approved collection."""

import itertools
import json
from typing import Literal

import numpy as np
from psycopg import sql
from pydantic import Field

from autographrs.assistant.models import NeighborArguments, StrictModel
from autographrs.assistant.tools import BibliographicTools
from autographrs.embeddings.lakebase import LakebasePgVectorManager, lakebase_schema, snapshot_table
from autographrs.embeddings.models import validate_vector

NODE_LIMIT = 1500
NODE_BATCH_SIZE = 500
CITATION_LIMIT = 500
TAG_EDGE_LIMIT = 2000


class ExplorerRequest(StrictModel):
    """Constrain explorer pages and never accept a collection identifier from the browser."""

    query: str = Field(default="", max_length=200)
    kind: Literal["all", "selected", "external", "unresolved"] = "all"
    after: str = Field(default="", max_length=514, pattern=r"^(?:|[01]\|[^\n]+)$")
    focus: str = Field(default="", max_length=512)
    k: int = Field(default=1, ge=1, le=5)
    relation: Literal["similarity", "citation", "tag"] = "similarity"


def _tag_edges(nodes: list[dict]) -> tuple[list[dict], bool]:
    edges = []
    for left, right in itertools.combinations(nodes, 2):
        tags = sorted(set(left.get("tags") or []) & set(right.get("tags") or []))
        if tags:
            if len(edges) == TAG_EDGE_LIMIT:
                return edges, True
            edges.append({"source": left["node_id"], "target": right["node_id"], "type": "tag", "tags": tags})
    return edges, False


def _similarity_edges(vectors: dict[str, list[float]], k: int) -> list[dict]:
    ids = sorted(vectors)
    if not ids:
        return []
    for vector in vectors.values():
        validate_vector(vector)
    if len({len(vector) for vector in vectors.values()}) != 1:
        raise ValueError("Explorer vectors have inconsistent dimensions")
    matrix = np.asarray([vectors[node] for node in ids], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    scores = matrix @ matrix.T
    pairs: dict[tuple[str, str], float] = {}
    for index, node in enumerate(ids):
        row = scores[index].copy()
        row[index] = -np.inf
        count = min(k, len(ids) - 1)
        if not count:
            continue
        cutoff = np.partition(row, -count)[-count]
        # IDs are already sorted, which breaks score ties deterministically.
        candidates = np.flatnonzero(row >= cutoff)
        ranked = sorted(candidates, key=lambda other: (-row[other], ids[other]))[:count]
        for other in ranked:
            pairs[tuple(sorted((node, ids[other])))] = float(row[other])
    return [
        {"source": left, "target": right, "type": "similarity", "score": score}
        for (left, right), score in sorted(pairs.items())
    ]


def _vectors(tools: BibliographicTools, node_ids: list[str]) -> dict[str, list[float]]:
    snapshot = tools.settings.snapshot
    if not node_ids or not snapshot.document_count:
        return {}
    config = tools.settings.config.model_copy(update={"search_timeout_seconds": 20})
    manager = LakebasePgVectorManager(config, tools.workspace)
    with manager.connect() as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        manager._check_fingerprint(cur, snapshot, tools.settings.fingerprint)
        cur.execute(
            sql.SQL(
                "SELECT payload->>'node_id' AS node_id, embedding::text AS vector FROM {} "
                "WHERE payload->>'node_id' = ANY(%s)"
            ).format(sql.Identifier(lakebase_schema(config), snapshot_table(snapshot.model_key, snapshot.snapshot_id))),
            (node_ids,),
        )
        vectors = {}
        visible_ids = set(node_ids)
        for row in cur.fetchall():
            node_id = row["node_id"]
            if node_id not in visible_ids or node_id in vectors:
                raise ValueError("Explorer snapshot returned unexpected or duplicate node IDs")
            vector = json.loads(row["vector"])
            validate_vector(vector, snapshot.dimension)
            vectors[node_id] = vector
        return vectors


def explore(tools: BibliographicTools, request: ExplorerRequest) -> dict:
    """Fetch a page of graph nodes and derive bounded, explicitly page-local relations."""
    rank, _, after = request.after.partition("|") if request.after else ("0", "", "")
    params = {"after": after, "rank": rank, "query": request.query, "kind": request.kind}
    order = "CASE WHEN kind = 'selected' THEN 0 ELSE 1 END"
    condition = (
        f"(:after = '' OR {order} > CAST(:rank AS INT) "
        f"OR ({order} = CAST(:rank AS INT) AND node_id > :after)) "
        "AND (:kind = 'all' OR kind = :kind) AND "
        "(:query = '' OR contains(lower(title), lower(:query)) "
        "OR contains(lower(coalesce(array_join(authors, ' '), '')), lower(:query)) "
        "OR contains(lower(coalesce(array_join(tags, ' '), '')), lower(:query)))"
    )
    fields = (
        "SELECT to_json(named_struct('node_id', node_id, 'kind', kind, 'title', title, "
        "'authors', authors, 'publication_year', publication_year, 'tags', tags)) AS payload "
    )
    neighborhood_truncated = False
    if request.focus:
        neighborhood = tools.neighbors(NeighborArguments(node_id=request.focus, direction="both", limit=99))
        neighborhood_truncated = neighborhood["truncated"]
        neighborhood_ids = sorted({request.focus, *(node["node_id"] for node in neighborhood["nodes"])})
        parameters = {f"node{i}": value for i, value in enumerate(neighborhood_ids)}
        placeholders = ", ".join(f":{key}" for key in parameters)
        nodes = tools.reader.read(
            f"{fields} FROM {tools.table('nodes')} WHERE node_id IN ({placeholders}) ORDER BY node_id LIMIT 100",
            parameters,
            limit=100,
        )
        if {node["node_id"] for node in nodes} != set(neighborhood_ids):
            raise ValueError("Explorer neighborhood contains missing or foreign nodes")
    else:
        nodes = []
        cursor = params
        while len(nodes) < NODE_LIMIT:
            batch = tools.reader.read(
                f"{fields} FROM {tools.table('nodes')} WHERE {condition} "
                f"ORDER BY {order}, node_id LIMIT {NODE_BATCH_SIZE}",
                cursor,
                limit=NODE_BATCH_SIZE,
            )
            nodes.extend(batch)
            if len(batch) < NODE_BATCH_SIZE:
                break
            cursor = {
                **params,
                "after": batch[-1]["node_id"],
                "rank": "0" if batch[-1]["kind"] == "selected" else "1",
            }
    ids = [node["node_id"] for node in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError("Explorer returned duplicate node IDs")
    more = False
    if len(nodes) == NODE_LIMIT and not request.focus:
        next_rank = "0" if nodes[-1]["kind"] == "selected" else "1"
        more = bool(
            tools.reader.read(
                f"SELECT to_json(named_struct('node_id', node_id)) AS payload FROM {tools.table('nodes')} "
                f"WHERE {condition} ORDER BY {order}, node_id LIMIT 1",
                {**params, "after": ids[-1], "rank": next_rank},
                limit=1,
            )
        )
    citations = []
    citation_truncated = False
    if ids and request.relation == "citation":
        id_params = {f"id{i}": value for i, value in enumerate(ids)}
        placeholders = ", ".join(f":{key}" for key in id_params)
        where = f"source_id IN ({placeholders}) AND target_id IN ({placeholders})"
        citations = tools.reader.read(
            "SELECT to_json(named_struct('edge_id',edge_id,'source',source_id,'target',target_id)) AS payload "
            f"FROM {tools.table('citations')} WHERE {where} ORDER BY edge_id LIMIT {CITATION_LIMIT}",
            id_params,
            limit=CITATION_LIMIT,
        )
        if len(citations) == CITATION_LIMIT:
            citation_truncated = bool(
                tools.reader.read(
                    f"SELECT to_json(named_struct('edge_id',edge_id)) AS payload FROM {tools.table('citations')} "
                    f"WHERE {where} AND edge_id > :edge_after ORDER BY edge_id LIMIT 1",
                    {**id_params, "edge_after": citations[-1]["edge_id"]},
                    limit=1,
                )
            )
    for edge in citations:
        edge["type"] = "citation"
    tag_edges, tag_truncated = _tag_edges(nodes) if request.relation == "tag" else ([], False)
    vectors = _vectors(tools, ids) if request.relation == "similarity" else {}
    return {
        "nodes": nodes,
        "edges": citations + tag_edges + _similarity_edges(vectors, request.k),
        "next_after": f"{next_rank}|{ids[-1]}" if more else None,
        "citation_truncated": citation_truncated,
        "tag_truncated": tag_truncated,
        "neighborhood_truncated": neighborhood_truncated,
        "focus": request.focus or None,
        "embedding_count": len(vectors) if request.relation == "similarity" else None,
        "k": request.k,
    }
