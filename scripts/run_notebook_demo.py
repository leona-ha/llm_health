#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Execute the analysis notebooks on the synthetic demo datasets.

This script runs:
    code/Psympact_Data_Preprocessing_And_Regression.ipynb
        with data/demo/psympact_synthetic.csv

    code/DigiHero_Descriptives_&_LLM_Use.ipynb
    code/DigiHero_Regression_Sensitivity_Mediation.ipynb
    code/DigiHero_Stratified_Analyses.ipynb
        with data/demo/digihero_synthetic.csv

The script does not modify the original notebooks. For each notebook, it writes a
patched, executed copy to:

    results/demo/executed_notebooks/

The patch fills DATA_PATH (and DATA_FILE, for backwards compatibility) with the
appropriate synthetic dataset path before execution.

Usage:
    python scripts/make_synthetic_data.py
    python scripts/run_notebook_demo.py

Optional:
    python scripts/run_notebook_demo.py --timeout 1200
    python scripts/run_notebook_demo.py --allow-errors
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


NOTEBOOKS = [
    {
        "name": "Psympact_Data_Preprocessing_And_Regression.ipynb",
        "dataset": "psympact_synthetic.csv",
        "label": "PSYMPACT",
    },
    {
        "name": "DigiHero_Descriptives_&_LLM_Use.ipynb",
        "dataset": "digihero_synthetic.csv",
        "label": "DigiHero",
    },
    {
        "name": "DigiHero_Regression_Sensitivity_Mediation.ipynb",
        "dataset": "digihero_synthetic.csv",
        "label": "DigiHero",
    },
    {
        "name": "DigiHero_Stratified_Analyses.ipynb",
        "dataset": "digihero_synthetic.csv",
        "label": "DigiHero",
    },
]


DATA_ASSIGNMENT_RE = re.compile(
    r"^(?P<indent>\s*)(?P<var>DATA_PATH|DATA_FILE)\s*=\s*(?P<value>.*?)(?P<comment>\s*#.*)?$",
    flags=re.MULTILINE,
)



DROP_TECHNICAL_COLUMNS_RE = re.compile(
    r"df\.drop\(\s*columns\s*=\s*\[\s*[\"']lfdn[\"']\s*,\s*[\"']v_1024[\"']\s*,\s*[\"']v_1026[\"']\s*,\s*[\"']v_1327[\"']\s*\]\s*,\s*inplace\s*=\s*True\s*\)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run selected analysis notebooks on the synthetic demo datasets."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root. Default: parent directory of scripts/.",
    )
    parser.add_argument(
        "--notebook-dir",
        type=Path,
        default=None,
        help="Directory containing the notebooks. Default: <repo-root>/code.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing synthetic CSV files. Default: <repo-root>/data/demo.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for executed notebook copies. Default: <repo-root>/results/demo/executed_notebooks.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1200,
        help="Execution timeout per cell in seconds. Default: 1200.",
    )
    parser.add_argument(
        "--kernel-name",
        type=str,
        default="python3",
        help="Jupyter kernel name. Default: python3.",
    )
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Continue notebook execution even if a cell raises an error. Not recommended for final checks.",
    )
    parser.add_argument(
        "--no-generate-data-if-missing",
        action="store_true",
        help="Do not call scripts/make_synthetic_data.py when synthetic CSVs are missing.",
    )
    return parser.parse_args()


def normalize_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    repo_root = args.repo_root.resolve()
    notebook_dir = (args.notebook_dir or repo_root / "code").resolve()
    data_dir = (args.data_dir or repo_root / "data" / "demo").resolve()
    output_dir = (args.output_dir or repo_root / "results" / "demo" / "executed_notebooks").resolve()
    return repo_root, notebook_dir, data_dir, output_dir


def generate_data_if_needed(repo_root: Path, data_dir: Path, disabled: bool = False) -> None:
    required = [data_dir / "digihero_synthetic.csv", data_dir / "psympact_synthetic.csv"]
    missing = [path for path in required if not path.exists()]

    if not missing:
        return

    if disabled:
        missing_list = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Synthetic demo files are missing and automatic generation is disabled:\n"
            f"{missing_list}\n"
            "Run: python scripts/make_synthetic_data.py"
        )

    generator = repo_root / "scripts" / "make_synthetic_data.py"
    if not generator.exists():
        raise FileNotFoundError(
            f"Synthetic data are missing and the generator script was not found: {generator}"
        )

    print("Synthetic demo files are missing. Generating them now...")
    subprocess.run([sys.executable, str(generator)], cwd=str(repo_root), check=True)

    still_missing = [path for path in required if not path.exists()]
    if still_missing:
        missing_list = "\n".join(f"  - {path}" for path in still_missing)
        raise FileNotFoundError(
            "Synthetic data generation finished, but these files are still missing:\n"
            f"{missing_list}"
        )


def patch_code_cell_source(source: str, dataset_path: Path) -> tuple[str, bool]:
    """Fill DATA_PATH/DATA_FILE placeholders in a code cell."""
    dataset_literal = f'r"{dataset_path.as_posix()}"'
    patched_any = False

    def replace_assignment(match: re.Match) -> str:
        nonlocal patched_any
        patched_any = True
        indent = match.group("indent") or ""
        var = match.group("var")
        return f"{indent}{var} = {dataset_literal}  # synthetic demo data path"

    source = DATA_ASSIGNMENT_RE.sub(replace_assignment, source)

    # Backwards-compatible patch for older PSYMPACT code. The synthetic dataset
    # contains the substantive PSYMPACT columns, not technical export columns.
    if DROP_TECHNICAL_COLUMNS_RE.search(source):
        patched_any = True
        source = DROP_TECHNICAL_COLUMNS_RE.sub(
            'df.drop(columns=["lfdn", "v_1024", "v_1026", "v_1327"], errors="ignore", inplace=True)',
            source,
        )

    return source, patched_any


def prepare_notebook(input_path: Path, output_path: Path, dataset_path: Path) -> None:
    nb = nbformat.read(input_path, as_version=4)
    patched_any = False

    for cell in nb.cells:
        if cell.get("cell_type") != "code":
            continue
        patched_source, patched_cell = patch_code_cell_source(cell.get("source", ""), dataset_path)
        if patched_cell:
            cell["source"] = patched_source
            patched_any = True

    setup_source = (
        "# Synthetic demo configuration injected by scripts/run_notebook_demo.py\n"
        "from pathlib import Path\n"
        f"PROJECT_ROOT = Path(r\"{input_path.parents[1].as_posix()}\")\n"
        f"DATA_PATH = Path(r\"{dataset_path.as_posix()}\")\n"
        "DATA_FILE = DATA_PATH\n"
        "print(f'Using synthetic demo data: {DATA_PATH}')\n"
    )

    # If the notebook already had a DATA_PATH/DATA_FILE assignment, insert the
    # setup cell as context while relying on patched cells to avoid later reset.
    # If it did not, this still makes DATA_PATH/DATA_FILE available to notebooks
    # that use these variables without defining them.
    nb.cells.insert(0, nbformat.v4.new_code_cell(setup_source))

    if not patched_any:
        print(
            f"Warning: no DATA_PATH/DATA_FILE assignment or known legacy data path was found in {input_path.name}. "
            "A setup cell was inserted, but the notebook must use DATA_PATH or DATA_FILE to read the demo data."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, output_path)


def execute_notebook(notebook_path: Path, repo_root: Path, timeout: int, kernel_name: str, allow_errors: bool) -> None:
    nb = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=kernel_name,
        allow_errors=allow_errors,
        resources={"metadata": {"path": str(repo_root)}},
    )
    client.execute()
    nbformat.write(nb, notebook_path)


def main() -> None:
    args = parse_args()
    repo_root, notebook_dir, data_dir, output_dir = normalize_paths(args)

    generate_data_if_needed(
        repo_root=repo_root,
        data_dir=data_dir,
        disabled=args.no_generate_data_if_missing,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running notebook demo with synthetic data")
    print(f"Repository root: {repo_root}")
    print(f"Notebook dir:    {notebook_dir}")
    print(f"Data dir:        {data_dir}")
    print(f"Output dir:      {output_dir}")
    print("")

    executed = []
    for item in NOTEBOOKS:
        notebook_name = item["name"]
        dataset_name = item["dataset"]
        label = item["label"]

        input_path = notebook_dir / notebook_name
        dataset_path = data_dir / dataset_name
        output_name = input_path.stem + "__synthetic_demo.ipynb"
        output_path = output_dir / output_name

        if not input_path.exists():
            raise FileNotFoundError(f"Notebook not found: {input_path}")
        if not dataset_path.exists():
            raise FileNotFoundError(f"Synthetic dataset not found: {dataset_path}")

        print(f"[{label}] Preparing {notebook_name}")
        prepare_notebook(input_path=input_path, output_path=output_path, dataset_path=dataset_path)

        print(f"[{label}] Executing {output_name}")
        execute_notebook(
            notebook_path=output_path,
            repo_root=repo_root,
            timeout=args.timeout,
            kernel_name=args.kernel_name,
            allow_errors=args.allow_errors,
        )
        print(f"[{label}] Saved executed notebook: {output_path.relative_to(repo_root)}")
        print("")
        executed.append(output_path)

    print("Notebook demo completed successfully.")
    print("Executed notebooks:")
    for path in executed:
        print(f"  - {path.relative_to(repo_root)}")
    print("")
    print("These executed notebooks use synthetic demonstration data only and do not reproduce manuscript estimates.")


if __name__ == "__main__":
    main()
