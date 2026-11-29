"""Verify bounded explorer relations, collection scoping and private HTTP access."""

from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient
from test_assistant import settings as settings
from test_embeddings import prepared_input as prepared_input

from autographrs.assistant.explorer import ExplorerRequest, _similarity_edges, _tag_edges, _vectors, explore
from autographrs.assistant.models import AssistantSettings
from autographrs.assistant.tools import BibliographicTools
from autographrs.assistant.web import create_app


def test_similarity_is_cosine_and_union_of_directed_neighbors() -> None:
    """Top-k uses cosine, deterministic ties and the union of each node's choices."""
    edges = _similarity_edges({"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1]}, 1)
    assert {(edge["source"], edge["target"]) for edge in edges} == {("a", "b"), ("b", "c")}
    assert edges[0]["score"] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        _similarity_edges({"a": [0, 0]}, 1)


def test_similarity_scales_to_500_nodes_and_uses_deterministic_ties() -> None:
    """All visible nodes participate, with deterministic nearest neighbors for identical vectors."""
    vectors = {f"n{i:03}": [1.0, 0.0] for i in range(500)}
    edges = _similarity_edges(vectors, 5)
    assert len({node for edge in edges for node in (edge["source"], edge["target"])}) == 500
    assert all(edge["score"] == pytest.approx(1.0) for edge in edges)
    assert {edge["source"] for edge in edges if edge["target"] == "n499"} == {"n000", "n001", "n002", "n003", "n004"}


def test_tag_edges_list_all_shared_tags_without_duplicate_pairs() -> None:
    """One tag edge represents all exact shared tags."""
    nodes = [
        {"node_id": "a", "tags": ["eeg", "brain", "eeg"]},
        {"node_id": "b", "tags": ["brain", "eeg"]},
        {"node_id": "c", "tags": []},
    ]
    assert _tag_edges(nodes) == ([{"source": "a", "target": "b", "type": "tag", "tags": ["brain", "eeg"]}], False)


def test_explorer_reads_approved_views_and_only_visible_vectors(settings: AssistantSettings) -> None:
    """Do not accept a client-selected run or calculate relations against hidden nodes."""
    tools = MagicMock(spec=BibliographicTools)
    tools.settings = settings
    tools.reader = MagicMock()
    tools.table.side_effect = lambda name: f"approved_{name}"
    tools.reader.read.return_value = [{"node_id": "a", "tags": ["eeg"]}, {"node_id": "b", "tags": ["eeg"]}]
    with patch("autographrs.assistant.explorer._vectors", return_value={"a": [1, 0], "b": [1, 1]}) as vectors:
        result = explore(tools, ExplorerRequest(k=1))
    vectors.assert_called_once_with(tools, ["a", "b"])
    assert {edge["type"] for edge in result["edges"]} == {"similarity"}
    assert "approved_nodes" in tools.reader.read.call_args_list[0].args[0]
    assert tools.reader.read.call_count == 1
    assert result["next_after"] is None


def test_explorer_reports_truncation(settings: AssistantSettings) -> None:
    """Full pages perform an additional probe and expose each truncation explicitly."""
    tools = MagicMock(spec=BibliographicTools)
    tools.settings = settings
    tools.reader = MagicMock()
    tools.table.side_effect = lambda name: name
    nodes = [{"node_id": f"n{i:03}", "kind": "selected", "tags": []} for i in range(500)]
    citations = [{"edge_id": f"e{i:03}", "source": "n000", "target": "n001"} for i in range(500)]
    tools.reader.read.side_effect = [nodes, [{"node_id": "more"}], citations, [{"edge_id": "more"}]]
    result = explore(tools, ExplorerRequest(relation="citation"))
    assert len(result["nodes"]) == 500
    assert result["next_after"] == "0|n499"
    assert result["citation_truncated"]
    assert result["embedding_count"] is None


def test_explorer_expands_citation_neighbors(settings: AssistantSettings) -> None:
    """Expansion retrieves metadata for the exact bounded neighbor set, not just the current page."""
    tools = MagicMock(spec=BibliographicTools)
    tools.settings = settings
    tools.reader = MagicMock()
    tools.table.side_effect = lambda name: name
    tools.neighbors.return_value = {"nodes": [{"node_id": "b"}], "truncated": True}
    tools.reader.read.side_effect = [
        [{"node_id": "a", "kind": "selected", "tags": []}, {"node_id": "b", "kind": "external", "tags": []}],
        [{"edge_id": "e", "source": "a", "target": "b"}],
    ]
    result = explore(tools, ExplorerRequest(focus="a", relation="citation"))
    assert result["neighborhood_truncated"]
    assert result["focus"] == "a"
    assert result["next_after"] is None
    assert tools.neighbors.call_args.args[0].node_id == "a"


@pytest.mark.parametrize("relation", ["citation", "tag", "similarity"])
def test_explorer_returns_only_selected_relation(settings: AssistantSettings, relation: str) -> None:
    """Each mode loads and returns only its selected semantics."""
    tools = MagicMock(spec=BibliographicTools)
    tools.settings = settings
    tools.reader = MagicMock()
    tools.table.side_effect = lambda name: name
    nodes = [{"node_id": "a", "tags": ["tag"]}, {"node_id": "b", "tags": ["tag"]}]
    tools.reader.read.side_effect = [nodes, [{"edge_id": "e", "source": "a", "target": "b"}]]
    with patch("autographrs.assistant.explorer._vectors", return_value={"a": [1, 0], "b": [1, 1]}) as vectors:
        result = explore(tools, ExplorerRequest(relation=relation))
    assert {edge["type"] for edge in result["edges"]} == {relation}
    assert tools.reader.read.call_count == (2 if relation == "citation" else 1)
    assert vectors.call_count == (1 if relation == "similarity" else 0)


def test_vectors_read_only_check_publication_and_reject_foreign_nodes(settings: AssistantSettings) -> None:
    """Use the App's Lakebase identity and validate the immutable publication before reading vectors."""
    tools = MagicMock(spec=BibliographicTools)
    tools.settings = settings
    tools.workspace = MagicMock()
    with patch("autographrs.assistant.explorer.LakebasePgVectorManager") as cls:
        manager = cls.return_value
        cursor = manager.connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        vector = [1.0] + [0.0] * (settings.snapshot.dimension - 1)
        import json

        cursor.fetchall.return_value = [{"node_id": "a", "vector": json.dumps(vector)}]
        assert _vectors(tools, ["a"]) == {"a": vector}
        manager._check_fingerprint.assert_called_once_with(cursor, settings.snapshot, settings.fingerprint)
        assert cursor.execute.call_args_list[0].args[0] == "SET TRANSACTION READ ONLY"
        assert cursor.execute.call_args_list[1].args[1] == (["a"],)
        cursor.fetchall.return_value = [{"node_id": "foreign", "vector": json.dumps(vector)}]
        with pytest.raises(ValueError, match="unexpected"):
            _vectors(tools, ["a"])


def test_private_graph_routes_validate_input_and_allow_only_owner(settings: AssistantSettings) -> None:
    """Graph endpoints use the existing access middleware and reject invalid bounds."""
    tools = MagicMock(spec=BibliographicTools)
    agent = MagicMock()
    app = create_app(settings, tools, agent)
    with TestClient(app, base_url=settings.app_url, raise_server_exceptions=False) as client:
        assert client.post("/api/graph", json={}).status_code == 403
        client.headers.update({"x-forwarded-user": "owner-id"})
        assert client.post("/api/graph", json={"k": 21}).status_code == 400
        assert client.post("/api/graph", json={"relation": "citation,tag"}).status_code == 400
        assert client.post("/api/graph", json={"run_id": "other"}).status_code == 400
        assert client.post("/api/graph/paper", json={"node_id": ""}).status_code == 400
        with patch("autographrs.assistant.web.explore", return_value={"nodes": [], "edges": []}):
            assert client.post("/api/graph", json={}).json() == {"nodes": [], "edges": []}
        assert "Graph explorer" in client.get("/").text
