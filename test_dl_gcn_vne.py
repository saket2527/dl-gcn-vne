"""Interactively build substrate and virtual requests for DL-GCN-VNE."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch

import graph_u
from dl_vne import DEFAULT_CHECKPOINT, VNEEnvironment, load_policy


def _make_graph(
    nodes: int,
    undirected_edges: tuple[tuple[int, int], ...],
    cpu: tuple[float, ...],
    bandwidth: tuple[float, ...],
    delays: tuple[float, ...],
) -> graph_u.Graph:
    if len(cpu) != nodes:
        raise ValueError(f"Expected {nodes} CPU values, received {len(cpu)}.")
    if not (len(undirected_edges) == len(bandwidth) == len(delays)):
        raise ValueError("Each graph link must have exactly one bandwidth and delay value.")

    directed_edges = {
        (str(left), str(right))
        for edge in undirected_edges
        for left, right in (edge, edge[::-1])
    }
    parameters = graph_u.Parameters(1, 2, 1, 2, 0, 100, 0, 100, 1, 2, 1, 2, 1, 2)
    graph = graph_u.Graph(nodes, directed_edges, parameters)
    graph.node_weights.update({node: value for node, value in enumerate(cpu)})
    for (left, right), capacity, delay in zip(undirected_edges, bandwidth, delays):
        for source, target in ((left, right), (right, left)):
            graph.edge_weights[(str(source), str(target))] = capacity
            graph.delay[(str(source), str(target))] = delay
    return graph


def _make_interactive_graph(
    nodes: int,
    links: tuple[tuple[int, int], ...],
    *,
    substrate: bool,
) -> graph_u.Graph:
    if substrate:
        cpu = tuple(180 + node % 5 * 10 for node in range(nodes))
        bandwidth = tuple(70 + link % 5 * 10 for link in range(len(links)))
        delays = tuple(1 + link % 3 for link in range(len(links)))
    else:
        cpu = tuple(30 + node % 4 * 10 for node in range(nodes))
        bandwidth = tuple(20 + link % 6 for link in range(len(links)))
        delays = tuple(1 for _ in links)

    graph = _make_graph(nodes, links, cpu, bandwidth, delays)
    if substrate:
        graph.node_domains = {
            node: ("space", "air", "ground")[node % 3] for node in range(nodes)
        }
        graph.topology_name = "DL-GCN-VNE-interactive-substrate"
        graph.use_delay_routing = True
    return graph


def _prompt_integer(prompt: str, minimum: int, maximum: int | None = None) -> int:
    while True:
        value = input(prompt).strip()
        try:
            number = int(value)
        except ValueError:
            print("Enter a whole number.")
            continue
        if number < minimum or (maximum is not None and number > maximum):
            limit = (
                f"between {minimum} and {maximum}"
                if maximum is not None
                else f"at least {minimum}"
            )
            print(f"Enter a number {limit}.")
            continue
        return number


def _prompt_links(nodes: int, link_count: int, name: str) -> tuple[tuple[int, int], ...]:
    links: set[tuple[int, int]] = set()
    while len(links) < link_count:
        link_number = len(links) + 1
        value = input(
            f"{name} link {link_number} endpoints (1-{nodes}, e.g. 1 2): "
        ).split()
        if len(value) != 2:
            print("Enter exactly two node numbers.")
            continue
        try:
            left, right = (int(endpoint) - 1 for endpoint in value)
        except ValueError:
            print("Enter whole-number node endpoints.")
            continue
        if not (0 <= left < nodes and 0 <= right < nodes):
            print(f"Endpoints must be between 1 and {nodes}.")
            continue
        if left == right:
            print("A link must connect two different nodes.")
            continue
        edge = tuple(sorted((left, right)))
        if edge in links:
            print("That link was already entered.")
            continue
        links.add(edge)
    return tuple(sorted(links))


def _prompt_topologies() -> tuple[graph_u.Graph, list[graph_u.Graph]]:
    substrate_nodes = _prompt_integer("Number of substrate nodes: ", 1)
    maximum_substrate_links = substrate_nodes * (substrate_nodes - 1) // 2
    substrate_link_count = _prompt_integer(
        f"Number of substrate links (0-{maximum_substrate_links}): ",
        0,
        maximum_substrate_links,
    )
    substrate_links = _prompt_links(
        substrate_nodes, substrate_link_count, "Substrate"
    )
    substrate = _make_interactive_graph(
        substrate_nodes, substrate_links, substrate=True
    )

    request_count = _prompt_integer("Number of virtual network requests: ", 1)
    requests = []
    for request_number in range(1, request_count + 1):
        request_nodes = _prompt_integer(
            f"Request {request_number} number of nodes (1-{substrate_nodes}): ",
            1,
            substrate_nodes,
        )
        maximum_request_links = request_nodes * (request_nodes - 1) // 2
        request_link_count = _prompt_integer(
            f"Request {request_number} number of links "
            f"(0-{maximum_request_links}): ",
            0,
            maximum_request_links,
        )
        request_links = _prompt_links(
            request_nodes, request_link_count, f"Request {request_number}"
        )
        requests.append(
            _make_interactive_graph(
                request_nodes, request_links, substrate=False
            )
        )
    return substrate, requests


def _unique_bandwidth(graph: Any) -> dict[tuple[int, int], float]:
    return {
        tuple(sorted((int(left), int(right)))): float(value)
        for (left, right), value in graph.edge_weights.items()
        if int(left) < int(right)
    }


def _build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("dl_gcn_vne_test")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def run_test(
    substrate: graph_u.Graph,
    requests: list[graph_u.Graph],
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    log_file = (
        Path(log_path)
        if log_path is not None
        else Path(__file__).with_name("dl_gcn_vne_test.log")
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = _build_logger(log_file)
    try:
        torch.manual_seed(7)
        policy = load_policy(checkpoint, device="cpu")
        if policy.feature_dim != 7:
            raise ValueError(
                f"The interactive substrate provides 7 features, but the checkpoint expects "
                f"{policy.feature_dim}."
            )
        environment = VNEEnvironment(substrate, device="cpu")

        logger.info("Starting DL-GCN-VNE inference test; no other embedding algorithm is used.")
        logger.info("Checkpoint: %s", Path(checkpoint).resolve())
        logger.info(
            "Substrate: %d nodes, %d undirected links",
            substrate.nodes,
            len(_unique_bandwidth(substrate)),
        )
        for node in range(substrate.nodes):
            logger.info(
                "Substrate node %d: domain=%s CPU=%g",
                node, substrate.node_domains[node], substrate.node_weights[node],
            )
        for edge, capacity in _unique_bandwidth(substrate).items():
            logger.info(
                "Substrate link %s: bandwidth=%g delay=%g",
                edge, capacity, substrate.delay[(str(edge[0]), str(edge[1]))],
            )

        results = []
        for request_number, request in enumerate(requests, start=1):
            cpu_before = dict(environment.substrate.node_weights)
            bandwidth_before = _unique_bandwidth(environment.substrate)
            logger.info(
                "Request %d: begin embedding (%d virtual nodes, %d virtual links)",
                request_number, request.nodes, len(_unique_bandwidth(request)),
            )
            for node, demand in request.node_weights.items():
                logger.info("Request %d virtual node %d: CPU demand=%g", request_number, node, demand)
            for edge, demand in _unique_bandwidth(request).items():
                logger.info("Request %d virtual link %s: bandwidth demand=%g", request_number, edge, demand)

            success, _, info = environment.embed_request(request, policy, sample=False)
            logger.info(
                "Request %d result: %s",
                request_number,
                "ACCEPTED" if success else f"REJECTED ({info.get('reason', 'unknown reason')})",
            )
            for virtual_node, substrate_node in info.get("placement", {}).items():
                logger.info(
                    "Request %d placement: virtual node %d -> substrate node %d "
                    "(CPU %g -> %g; demand=%g)",
                    request_number,
                    virtual_node,
                    substrate_node,
                    cpu_before[substrate_node],
                    environment.substrate.node_weights[substrate_node],
                    request.node_weights[virtual_node],
                )
            for route in info.get("route_paths", []):
                logger.info(
                    "Request %d routing: virtual link %s -> substrate path %s "
                    "(bandwidth demand=%g)",
                    request_number,
                    route["virtual_edge"],
                    route["substrate_path"],
                    route["bandwidth_demand"],
                )
                for left, right in zip(route["substrate_path"], route["substrate_path"][1:]):
                    edge = tuple(sorted((left, right)))
                    logger.info(
                        "Request %d link resource: substrate link %s bandwidth %g -> %g",
                        request_number,
                        edge,
                        bandwidth_before[edge],
                        _unique_bandwidth(environment.substrate)[edge],
                    )
            if success:
                logger.info(
                    "Request %d metrics: revenue=%g node_cost=%g edge_cost=%g hops=%d delay=%g",
                    request_number,
                    info["revenue"],
                    info["node_cost"],
                    info["edge_cost"],
                    info["hops"],
                    info["total_delay"],
                )
            results.append({"accepted": success, **info})

        accepted = sum(result["accepted"] for result in results)
        logger.info("Final result: %d/%d virtual network requests embedded", accepted, len(requests))
        logger.info("Final substrate CPU: %s", environment.substrate.node_weights)
        logger.info("Final substrate link bandwidth: %s", _unique_bandwidth(environment.substrate))
        logger.info("DL-GCN-VNE interactive run completed.")
        return {"accepted": accepted, "total_requests": len(requests), "results": results, "log_file": log_file}
    except Exception:
        logger.exception("DL-GCN-VNE test failed.")
        raise
    finally:
        for handler in logger.handlers[:]:
            handler.flush()
            handler.close()
            logger.removeHandler(handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path(__file__).with_name("dl_gcn_vne_test.log"),
    )
    arguments = parser.parse_args()
    substrate, requests = _prompt_topologies()
    run_test(substrate, requests, arguments.checkpoint, arguments.log_file)


if __name__ == "__main__":
    main()
