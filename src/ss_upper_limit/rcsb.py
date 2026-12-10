from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_API_ROOT = "https://data.rcsb.org/rest/v1/core"
FILE_ROOT = "https://files.rcsb.org/download"


def _build_retry_adapter() -> HTTPAdapter:
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
        raise_on_status=False,
    )
    return HTTPAdapter(max_retries=retry)


class RCSBClient:
    def __init__(self, timeout_seconds: int = 60) -> None:
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        adapter = _build_retry_adapter()
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _get_json(self, url: str) -> dict[str, Any]:
        response = self.session.get(url, timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.json()

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self.session.post(SEARCH_URL, json=payload, timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.json()

    def search_assembly_identifiers(self, dataset_config: dict[str, Any]) -> list[str]:
        nodes: list[dict[str, Any]] = [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "exptl.method",
                    "operator": "exact_match",
                    "value": dataset_config["experimental_method"],
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_accession_info.initial_release_date",
                    "operator": "greater_or_equal",
                    "value": dataset_config["release_date_start"],
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_accession_info.initial_release_date",
                    "operator": "less_or_equal",
                    "value": dataset_config["release_date_end"],
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": dataset_config["resolution_max"],
                },
            },
        ]
        if dataset_config.get("protein_only", True):
            nodes.append(
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                        "operator": "exact_match",
                        "value": "Protein (only)",
                    },
                }
            )
        if dataset_config.get("monomer_only", True):
            nodes.extend(
                [
                    {
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": "pdbx_struct_assembly.oligomeric_details",
                            "operator": "contains_phrase",
                            "value": "monomeric",
                        },
                    },
                    {
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": "rcsb_assembly_info.polymer_entity_instance_count_protein",
                            "operator": "equals",
                            "value": dataset_config.get("protein_instance_count", 1),
                        },
                    },
                ]
            )

        page_size = int(dataset_config.get("page_size", 250))
        start = 0
        identifiers: list[str] = []
        total_count: int | None = None
        while total_count is None or start < total_count:
            payload = {
                "query": {
                    "type": "group",
                    "logical_operator": "and",
                    "nodes": nodes,
                },
                "return_type": "assembly",
                "request_options": {
                    "paginate": {"start": start, "rows": page_size},
                    "results_content_type": ["experimental"],
                },
            }
            data = self._post_json(payload)
            total_count = int(data.get("total_count", 0))
            result_set = data.get("result_set", [])
            if not result_set:
                break
            identifiers.extend(result["identifier"] for result in result_set)
            start += page_size
        return identifiers

    def fetch_entry(self, entry_id: str) -> dict[str, Any]:
        return self._get_json(f"{DATA_API_ROOT}/entry/{entry_id}")

    def fetch_assembly(self, entry_id: str, assembly_id: str) -> dict[str, Any]:
        return self._get_json(f"{DATA_API_ROOT}/assembly/{entry_id}/{assembly_id}")

    def fetch_polymer_entity(self, entry_id: str, entity_id: str) -> dict[str, Any]:
        return self._get_json(f"{DATA_API_ROOT}/polymer_entity/{entry_id}/{entity_id}")

    def download_cif(self, entry_id: str, output_path: str | Path) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        response = self.session.get(f"{FILE_ROOT}/{entry_id}.cif", timeout=self.timeout_seconds)
        response.raise_for_status()
        output.write_bytes(response.content)
        return output

