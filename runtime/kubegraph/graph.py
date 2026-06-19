"""Kubernetes causal graph used as GraphRAG context for diagnosis.

The graph is intentionally data-driven: callers add live Kubernetes objects,
metrics and events as snapshots arrive. Query methods then retrieve local
subgraphs and ranked fault-propagation paths for the Observer.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
import math
import re
import time
from typing import Any, Iterable


class NodeKind(str, Enum):
    POD = "pod"
    SERVICE = "service"
    DEPLOYMENT = "deployment"
    NODE = "node"
    INGRESS = "ingress"
    CONFIG_MAP = "configmap"
    METRIC = "metric"
    EVENT = "event"
    NAMESPACE = "namespace"
    CONTAINER = "container"
    VOLUME = "volume"
    UNKNOWN = "unknown"


class EdgeKind(str, Enum):
    OWNS = "owns"
    SELECTS = "selects"
    ROUTES_TO = "routes_to"
    RUNS_ON = "runs_on"
    MOUNTS = "mounts"
    CONFIGURES = "configures"
    OBSERVED_ON = "observed_on"
    EMITS = "emits"
    CORRELATES_WITH = "correlates_with"
    DEPENDS_ON = "depends_on"
    PROPAGATES_TO = "propagates_to"


@dataclass(slots=True)
class GraphNode:
    node_id: str
    kind: NodeKind
    name: str
    namespace: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    @property
    def display_name(self) -> str:
        if self.namespace:
            return f"{self.kind.value}/{self.namespace}/{self.name}"
        return f"{self.kind.value}/{self.name}"


@dataclass(slots=True)
class GraphEdge:
    source: str
    target: str
    kind: EdgeKind
    weight: float = 1.0
    evidence: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class ResourceSnapshot:
    kind: str
    name: str
    namespace: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    owner_refs: list[dict[str, str]] = field(default_factory=list)
    selectors: dict[str, str] = field(default_factory=dict)
    node_name: str | None = None
    config_refs: list[str] = field(default_factory=list)
    ingress_backends: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MetricSample:
    name: str
    target_kind: str
    target_name: str
    namespace: str | None = None
    value: float | None = None
    unit: str | None = None
    timestamp: float = field(default_factory=time.time)
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class EventRecord:
    reason: str
    message: str
    involved_kind: str
    involved_name: str
    namespace: str | None = None
    type: str = "Normal"
    timestamp: float = field(default_factory=time.time)


class KubeGraph:
    """Mutable, queryable causal graph for Kubernetes diagnosis."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: dict[tuple[str, str, EdgeKind], GraphEdge] = {}
        self._out: dict[str, set[str]] = defaultdict(set)
        self._in: dict[str, set[str]] = defaultdict(set)

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, Any]) -> "KubeGraph":
        graph = cls()
        graph.build_from_kubernetes_snapshot(snapshot)
        return graph

    @classmethod
    def from_resources(cls, resources: Iterable[ResourceSnapshot | dict[str, Any]]) -> "KubeGraph":
        graph = cls()
        for resource in resources:
            graph.add_resource(resource)
        return graph

    @staticmethod
    def node_id(kind: str | NodeKind, name: str, namespace: str | None = None) -> str:
        kind_value = _kind(kind).value
        ns = namespace or "_cluster"
        return f"{kind_value}:{ns}:{name}"

    def add_node(
        self,
        kind: str | NodeKind,
        name: str,
        namespace: str | None = None,
        labels: dict[str, str] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> GraphNode:
        node_id = self.node_id(kind, name, namespace)
        node = self.nodes.get(node_id)
        if node is None:
            node = GraphNode(
                node_id=node_id,
                kind=_kind(kind),
                name=name,
                namespace=namespace,
                labels=dict(labels or {}),
                attributes=dict(attributes or {}),
            )
            self.nodes[node_id] = node
        else:
            node.labels.update(labels or {})
            node.attributes.update(attributes or {})
            node.updated_at = time.time()
        return node

    def add_edge(
        self,
        source: str,
        target: str,
        kind: str | EdgeKind,
        weight: float = 1.0,
        evidence: Iterable[str] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> GraphEdge:
        edge_kind = _edge_kind(kind)
        key = (source, target, edge_kind)
        edge = self.edges.get(key)
        if edge is None:
            edge = GraphEdge(
                source=source,
                target=target,
                kind=edge_kind,
                weight=float(weight),
                evidence=list(evidence or []),
                attributes=dict(attributes or {}),
            )
            self.edges[key] = edge
            self._out[source].add(target)
            self._in[target].add(source)
        else:
            edge.weight = max(edge.weight, float(weight))
            edge.evidence.extend(e for e in evidence or [] if e not in edge.evidence)
            edge.attributes.update(attributes or {})
            edge.updated_at = time.time()
        return edge

    def add_resource(self, resource: ResourceSnapshot | dict[str, Any]) -> GraphNode:
        """Add one Kubernetes object and infer structural relationships."""
        snap = _resource(resource)
        node = self.add_node(snap.kind, snap.name, snap.namespace, snap.labels, snap.attributes)

        if snap.namespace:
            ns = self.add_node(NodeKind.NAMESPACE, snap.namespace)
            self.add_edge(ns.node_id, node.node_id, EdgeKind.OWNS, evidence=["namespace membership"])

        for owner in snap.owner_refs:
            owner_kind = owner.get("kind", NodeKind.UNKNOWN.value)
            owner_name = owner.get("name")
            if not owner_name:
                continue
            owner_node = self.add_node(owner_kind, owner_name, snap.namespace)
            self.add_edge(owner_node.node_id, node.node_id, EdgeKind.OWNS, evidence=["ownerReferences"])

        if snap.node_name:
            worker = self.add_node(NodeKind.NODE, snap.node_name)
            self.add_edge(node.node_id, worker.node_id, EdgeKind.RUNS_ON, evidence=["spec.nodeName"])

        for config_name in snap.config_refs:
            cfg = self.add_node(NodeKind.CONFIG_MAP, config_name, snap.namespace)
            self.add_edge(cfg.node_id, node.node_id, EdgeKind.CONFIGURES, evidence=["config reference"])

        for backend_name in snap.ingress_backends:
            backend = self.add_node(NodeKind.SERVICE, backend_name, snap.namespace)
            self.add_edge(node.node_id, backend.node_id, EdgeKind.ROUTES_TO, evidence=["ingress backend"])

        if snap.selectors:
            for candidate in self.nodes.values():
                if candidate.namespace != snap.namespace:
                    continue
                if candidate.kind != NodeKind.POD:
                    continue
                if _labels_match(snap.selectors, candidate.labels):
                    self.add_edge(node.node_id, candidate.node_id, EdgeKind.SELECTS, evidence=["selector match"])

        if node.kind == NodeKind.POD:
            for candidate in self.nodes.values():
                if candidate.namespace != node.namespace:
                    continue
                if candidate.kind in {NodeKind.SERVICE, NodeKind.DEPLOYMENT}:
                    selector = candidate.attributes.get("selectors") or {}
                    if selector and _labels_match(selector, node.labels):
                        self.add_edge(candidate.node_id, node.node_id, EdgeKind.SELECTS, evidence=["selector match"])

        if snap.selectors:
            node.attributes["selectors"] = dict(snap.selectors)
        return node

    def add_metric(self, metric: MetricSample | dict[str, Any]) -> GraphNode:
        sample = _metric(metric)
        metric_name = f"{sample.name}:{sample.target_kind}:{sample.target_name}:{int(sample.timestamp)}"
        node = self.add_node(
            NodeKind.METRIC,
            metric_name,
            sample.namespace,
            sample.labels,
            {
                "metric": sample.name,
                "value": sample.value,
                "unit": sample.unit,
                "timestamp": sample.timestamp,
            },
        )
        target_id = self.node_id(sample.target_kind, sample.target_name, sample.namespace)
        target = self.nodes.get(target_id) or self.add_node(sample.target_kind, sample.target_name, sample.namespace)
        self.add_edge(node.node_id, target.node_id, EdgeKind.OBSERVED_ON, evidence=[sample.name])
        if sample.value is not None and _metric_is_suspicious(sample.name, sample.value):
            self.add_edge(target.node_id, node.node_id, EdgeKind.CORRELATES_WITH, weight=1.4, evidence=["suspicious metric"])
        return node

    def add_event(self, event: EventRecord | dict[str, Any]) -> GraphNode:
        record = _event(event)
        event_name = f"{record.reason}:{record.involved_kind}:{record.involved_name}:{int(record.timestamp)}"
        severity = 1.5 if record.type.lower() in {"warning", "error"} else 0.8
        node = self.add_node(
            NodeKind.EVENT,
            event_name,
            record.namespace,
            attributes={
                "reason": record.reason,
                "message": record.message,
                "type": record.type,
                "timestamp": record.timestamp,
            },
        )
        target_id = self.node_id(record.involved_kind, record.involved_name, record.namespace)
        target = self.nodes.get(target_id) or self.add_node(record.involved_kind, record.involved_name, record.namespace)
        self.add_edge(target.node_id, node.node_id, EdgeKind.EMITS, weight=severity, evidence=[record.reason, record.message])
        self._infer_event_propagation(target.node_id, record)
        return node

    def build_from_kubernetes_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Bulk-load resources, metrics and events from a telemetry snapshot."""
        for item in snapshot.get("resources", []):
            self.add_resource(item)
        for item in snapshot.get("metrics", []):
            self.add_metric(item)
        for item in snapshot.get("events", []):
            self.add_event(item)

    def neighbors(self, node_id: str, direction: str = "both") -> list[str]:
        if direction == "out":
            return sorted(self._out.get(node_id, set()))
        if direction == "in":
            return sorted(self._in.get(node_id, set()))
        return sorted(self._out.get(node_id, set()) | self._in.get(node_id, set()))

    def retrieve_context(
        self,
        symptoms: Iterable[str] | None = None,
        memories: Iterable[Any] | None = None,
        focus: Iterable[str] | None = None,
        max_hops: int = 2,
        top_n: int = 30,
    ) -> dict[str, Any]:
        """Return a symptom-biased diagnostic subgraph."""
        seeds = self._rank_seed_nodes(symptoms or [], memories or [], focus or [])
        if not seeds:
            seeds = [(node_id, 0.1) for node_id in list(self.nodes)[: min(5, len(self.nodes))]]

        visited: dict[str, float] = {}
        queue: deque[tuple[str, int, float]] = deque((node_id, 0, score) for node_id, score in seeds)
        while queue:
            node_id, depth, score = queue.popleft()
            if depth > max_hops:
                continue
            if score <= visited.get(node_id, -math.inf):
                continue
            visited[node_id] = score
            if depth == max_hops:
                continue
            for neighbor in self.neighbors(node_id):
                edge_score = self._edge_strength(node_id, neighbor)
                queue.append((neighbor, depth + 1, score * 0.72 + edge_score * 0.28))

        ranked = sorted(visited.items(), key=lambda item: item[1], reverse=True)[:top_n]
        node_ids = {node_id for node_id, _ in ranked}
        edges = [
            edge
            for edge in self.edges.values()
            if edge.source in node_ids and edge.target in node_ids
        ]
        return {
            "nodes": [self._node_payload(self.nodes[node_id], visited[node_id]) for node_id, _ in ranked],
            "edges": [self._edge_payload(edge) for edge in edges],
            "seeds": [node_id for node_id, _ in seeds],
        }

    def trace_dependencies(self, node_ref: str, max_hops: int = 3) -> list[list[str]]:
        """Trace upstream/downstream dependencies around one resource."""
        start = self._resolve_node_ref(node_ref)
        if not start:
            return []
        return self._paths_from(start, max_hops=max_hops, allowed=None, top_n=20)

    def fault_propagation_paths(
        self,
        symptoms: Iterable[str] | None = None,
        memories: Iterable[Any] | None = None,
        max_hops: int = 3,
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Rank likely causal chains from events/config/dependencies to affected resources."""
        seeds = self._rank_seed_nodes(symptoms or [], memories or [], [])
        starts = [node_id for node_id, _ in seeds] or list(self.nodes)[:5]
        paths: list[tuple[list[str], float]] = []
        allowed = {
            EdgeKind.CONFIGURES,
            EdgeKind.OWNS,
            EdgeKind.SELECTS,
            EdgeKind.RUNS_ON,
            EdgeKind.ROUTES_TO,
            EdgeKind.DEPENDS_ON,
            EdgeKind.PROPAGATES_TO,
            EdgeKind.EMITS,
            EdgeKind.CORRELATES_WITH,
        }
        for start in starts:
            for path in self._paths_from(start, max_hops=max_hops, allowed=allowed, top_n=10):
                paths.append((path, self._path_score(path)))
        paths.sort(key=lambda item: item[1], reverse=True)
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, ...]] = set()
        for path, score in paths:
            key = tuple(path)
            if key in seen:
                continue
            seen.add(key)
            deduped.append({
                "path": path,
                "display_path": [self.nodes[node_id].display_name for node_id in path if node_id in self.nodes],
                "score": score,
                "evidence": self._path_evidence(path),
            })
            if len(deduped) >= top_n:
                break
        return deduped

    def memory_biased_search(
        self,
        memories: Iterable[Any],
        max_hops: int = 3,
        alpha: tuple[float, float, float] = (0.5, 0.3, 0.2),
        top_n: int = 5,
    ) -> list[list[str]]:
        """Compatibility API used by the analytical pathway."""
        paths = self.fault_propagation_paths(memories=memories, max_hops=max_hops, top_n=top_n)
        return [item["display_path"] for item in paths]

    def chains(
        self,
        memories: Iterable[Any] | None = None,
        symptoms: Iterable[str] | None = None,
        max_hops: int = 3,
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        return self.fault_propagation_paths(symptoms=symptoms, memories=memories, max_hops=max_hops, top_n=top_n)

    def get_hints(self, memories: Iterable[Any], top_k: int = 5) -> list[str]:
        context = self.retrieve_context(memories=memories, max_hops=1, top_n=top_k)
        return [
            f"{node['kind']} {node['name']}: {', '.join(node.get('signals', [])[:3])}".strip()
            for node in context["nodes"]
        ]

    def _infer_event_propagation(self, target_id: str, record: EventRecord) -> None:
        text = f"{record.reason} {record.message}".lower()
        weight = 1.2 if any(term in text for term in _FAULT_TERMS) else 0.9
        for neighbor in self.neighbors(target_id):
            self.add_edge(target_id, neighbor, EdgeKind.PROPAGATES_TO, weight=weight, evidence=[record.reason])

    def _rank_seed_nodes(
        self,
        symptoms: Iterable[str],
        memories: Iterable[Any],
        focus: Iterable[str],
    ) -> list[tuple[str, float]]:
        terms = _terms(list(symptoms) + _memory_terms(memories) + list(focus))
        scores: list[tuple[str, float]] = []
        for node_id, node in self.nodes.items():
            haystack = " ".join([
                node.kind.value,
                node.name,
                node.namespace or "",
                " ".join(node.labels.values()),
                " ".join(str(v) for v in node.attributes.values()),
            ]).lower()
            score = sum(1.0 for term in terms if term in haystack)
            if node.kind in {NodeKind.EVENT, NodeKind.METRIC}:
                score += 0.2
            if score > 0:
                scores.append((node_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:10]

    def _paths_from(
        self,
        start: str,
        max_hops: int,
        allowed: set[EdgeKind] | None,
        top_n: int,
    ) -> list[list[str]]:
        paths: list[list[str]] = []
        queue: deque[list[str]] = deque([[start]])
        while queue and len(paths) < top_n * 4:
            path = queue.popleft()
            current = path[-1]
            if len(path) > 1:
                paths.append(path)
            if len(path) - 1 >= max_hops:
                continue
            for edge in self._incident_edges(current):
                if allowed is not None and edge.kind not in allowed:
                    continue
                nxt = edge.target if edge.source == current else edge.source
                if nxt in path:
                    continue
                queue.append(path + [nxt])
        paths.sort(key=self._path_score, reverse=True)
        return paths[:top_n]

    def _incident_edges(self, node_id: str) -> list[GraphEdge]:
        return [edge for edge in self.edges.values() if edge.source == node_id or edge.target == node_id]

    def _edge_strength(self, source: str, target: str) -> float:
        values = [
            edge.weight for edge in self.edges.values()
            if {edge.source, edge.target} == {source, target}
        ]
        return max(values) if values else 0.1

    def _path_score(self, path: list[str]) -> float:
        if len(path) < 2:
            return 0.0
        score = 0.0
        for left, right in zip(path, path[1:]):
            score += self._edge_strength(left, right)
        return score / (len(path) - 1)

    def _path_evidence(self, path: list[str]) -> list[str]:
        evidence: list[str] = []
        for left, right in zip(path, path[1:]):
            for edge in self.edges.values():
                if {edge.source, edge.target} == {left, right}:
                    evidence.extend(edge.evidence)
        return list(dict.fromkeys(evidence))[:8]

    def _resolve_node_ref(self, node_ref: str) -> str | None:
        if node_ref in self.nodes:
            return node_ref
        lowered = node_ref.lower()
        matches = [
            node_id for node_id, node in self.nodes.items()
            if lowered in node.name.lower() or lowered == node.display_name.lower()
        ]
        return matches[0] if matches else None

    def _node_payload(self, node: GraphNode, score: float) -> dict[str, Any]:
        signals = []
        if node.kind == NodeKind.EVENT:
            signals.extend([str(node.attributes.get("reason", "")), str(node.attributes.get("message", ""))])
        if node.kind == NodeKind.METRIC:
            signals.append(f"{node.attributes.get('metric')}={node.attributes.get('value')}")
        return {
            "id": node.node_id,
            "kind": node.kind.value,
            "name": node.name,
            "namespace": node.namespace,
            "labels": dict(node.labels),
            "attributes": dict(node.attributes),
            "score": score,
            "signals": [signal for signal in signals if signal],
        }

    def _edge_payload(self, edge: GraphEdge) -> dict[str, Any]:
        return {
            "source": edge.source,
            "target": edge.target,
            "kind": edge.kind.value,
            "weight": edge.weight,
            "evidence": list(edge.evidence),
            "attributes": dict(edge.attributes),
        }


def _kind(kind: str | NodeKind) -> NodeKind:
    if isinstance(kind, NodeKind):
        return kind
    normalized = str(kind).replace(" ", "").replace("_", "").lower()
    mapping = {
        "pods": NodeKind.POD,
        "pod": NodeKind.POD,
        "svc": NodeKind.SERVICE,
        "service": NodeKind.SERVICE,
        "services": NodeKind.SERVICE,
        "deployment": NodeKind.DEPLOYMENT,
        "deployments": NodeKind.DEPLOYMENT,
        "node": NodeKind.NODE,
        "nodes": NodeKind.NODE,
        "ingress": NodeKind.INGRESS,
        "ingresses": NodeKind.INGRESS,
        "configmap": NodeKind.CONFIG_MAP,
        "configmaps": NodeKind.CONFIG_MAP,
        "namespace": NodeKind.NAMESPACE,
        "container": NodeKind.CONTAINER,
        "volume": NodeKind.VOLUME,
        "metric": NodeKind.METRIC,
        "event": NodeKind.EVENT,
    }
    return mapping.get(normalized, NodeKind.UNKNOWN)


def _edge_kind(kind: str | EdgeKind) -> EdgeKind:
    if isinstance(kind, EdgeKind):
        return kind
    normalized = str(kind).lower()
    for item in EdgeKind:
        if item.value == normalized:
            return item
    return EdgeKind.DEPENDS_ON


def _resource(value: ResourceSnapshot | dict[str, Any]) -> ResourceSnapshot:
    if isinstance(value, ResourceSnapshot):
        return value
    meta = value.get("metadata", {}) if isinstance(value.get("metadata"), dict) else {}
    spec = value.get("spec", {}) if isinstance(value.get("spec"), dict) else {}
    return ResourceSnapshot(
        kind=value.get("kind", value.get("type", "unknown")),
        name=value.get("name", meta.get("name", "")),
        namespace=value.get("namespace", meta.get("namespace")),
        labels=value.get("labels", meta.get("labels", {})) or {},
        owner_refs=value.get("owner_refs", meta.get("ownerReferences", [])) or [],
        selectors=value.get("selectors", spec.get("selector", {})) or {},
        node_name=value.get("node_name", spec.get("nodeName")),
        config_refs=value.get("config_refs", value.get("configMaps", [])) or [],
        ingress_backends=value.get("ingress_backends", value.get("backends", [])) or [],
        attributes={k: v for k, v in value.items() if k not in {"metadata", "spec"}},
    )


def _metric(value: MetricSample | dict[str, Any]) -> MetricSample:
    if isinstance(value, MetricSample):
        return value
    return MetricSample(
        name=value.get("name", ""),
        target_kind=value.get("target_kind", value.get("kind", "unknown")),
        target_name=value.get("target_name", value.get("target", "")),
        namespace=value.get("namespace"),
        value=value.get("value"),
        unit=value.get("unit"),
        timestamp=value.get("timestamp", time.time()),
        labels=value.get("labels", {}) or {},
    )


def _event(value: EventRecord | dict[str, Any]) -> EventRecord:
    if isinstance(value, EventRecord):
        return value
    involved = value.get("involvedObject", {}) if isinstance(value.get("involvedObject"), dict) else {}
    return EventRecord(
        reason=value.get("reason", ""),
        message=value.get("message", ""),
        involved_kind=value.get("involved_kind", involved.get("kind", "unknown")),
        involved_name=value.get("involved_name", involved.get("name", "")),
        namespace=value.get("namespace", involved.get("namespace")),
        type=value.get("type", "Normal"),
        timestamp=value.get("timestamp", time.time()),
    )


def _labels_match(selector: dict[str, str], labels: dict[str, str]) -> bool:
    return all(labels.get(key) == value for key, value in selector.items())


def _metric_is_suspicious(name: str, value: float) -> bool:
    lowered = name.lower()
    if any(term in lowered for term in {"error", "restart", "latency", "throttle"}):
        return value > 0
    if "cpu" in lowered or "memory" in lowered:
        return value >= 0.8
    return False


def _terms(parts: Iterable[str]) -> list[str]:
    text = " ".join(str(part) for part in parts if part)
    return [term.lower() for term in re.findall(r"[a-zA-Z0-9_.-]{3,}", text)]


def _memory_terms(memories: Iterable[Any]) -> list[str]:
    terms: list[str] = []
    for memory in memories:
        for attr in ("canonical_symptoms", "symptoms", "fault_category", "resolution_strategy"):
            value = getattr(memory, attr, None)
            if isinstance(value, list):
                terms.extend(str(item) for item in value)
            elif value:
                terms.append(str(value))
        context = getattr(memory, "context", None)
        if isinstance(context, dict):
            terms.extend(str(v) for v in context.values())
    return terms


_FAULT_TERMS = {
    "backoff",
    "crash",
    "failed",
    "unhealthy",
    "oom",
    "timeout",
    "unavailable",
    "denied",
    "notfound",
}
