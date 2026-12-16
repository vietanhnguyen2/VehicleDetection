"""Checks for the generated Kaggle benchmark notebook."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_kaggle_benchmark_notebook import NOTEBOOK_NAME, build_notebook

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_notebook_is_deterministic_compiles_and_is_checked_in() -> None:
    first = build_notebook(ROOT)
    assert first == build_notebook(ROOT)
    ids = [cell["id"] for cell in first["cells"]]
    assert len(ids) == len(set(ids))

    roles = set()
    for cell in first["cells"]:
        roles.add(cell["metadata"]["vd_role"])
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        text = "".join(cell["source"])
        if cell["metadata"]["vd_role"] == "source":
            header, body = text.split("\n", 1)
            assert header.startswith("%%vd_module ")
            assert (ROOT / cell["metadata"]["vd_module"].replace(".", "/")).with_suffix(".py").is_file() or body
            compile(body, header, "exec")
        else:
            compile(text, cell["id"], "exec")

    assert {"loader", "settings", "resolve", "list", "run", "report"} <= roles
    manifest = first["metadata"]["vd_source_manifest"]
    assert {"src.cli.compare", "src.evaluation.model_benchmark"} <= set(manifest)

    checked_in = ROOT / "notebooks" / NOTEBOOK_NAME
    assert json.loads(checked_in.read_text(encoding="utf-8")) == first
