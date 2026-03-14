Mixed-Integer Nonlinear Optimization for Mars "Drop Tank" ConOps and Subsystem Design

This codebase accompanies the paper **"Global optimization of space mission concept of operations and systems design via mixed-integer nonlinear programming"** by M. Isaji, N. Gollins, and K. Ho, published in *Acta Astronautica* as an [open-access article](https://doi.org/10.1016/j.actaastro.2025.11.043).
While this public repository is maintained by [Masafumi Isaji](https://github.com/masaisaji), the underlying research was jointly conducted with [Nick Gollins](https://github.com/nickgollins) and [Prof. Koki Ho](https://ae.gatech.edu/directory/person/koki-ho).

# Installation

## Prerequisites

To build the environment and use the code in this repository, you will need to have the following installed:

- [`poetry`](https://python-poetry.org/docs/#installing-with-the-official-installer) for dependency management
- anaconda/miniconda (optional, for managing Python environments)
- optimization solvers of your choice. Depending on your usage, you might need multiple types of solvers installed (e.g., a MIP solver such as [Gurobi](https://support.gurobi.com/hc/en-us/articles/14799677517585-Getting-Started-with-Gurobi-Optimizer), [BARON](https://www.minlp.com/baron-downloads), [CPLEX](https://www.ibm.com/docs/en/icos/22.1.2?topic=cplex-installing), and a NLP solver like [IPOPT](https://coin-or.github.io/Ipopt/INSTALL.html))

*Gurobi and IPOPT are used by default*, but the MIP solver can be changed via `mip_solver_name` in `SolverParameters` in `src/run.py`.
IPOPT is currently the only supported NLP solver.

## Dependency Installation

With `conda`, run:

```sh
conda create -n mars-conops python=3.11 -y
conda activate mars-conops
poetry install
```

If `virtualenv` or a similar tool is preferred, create a new virtual environment with python 3.11 and run `poetry install`.
This repository also includes [alcoord](https://github.com/masaisaji/alcoord), an open-source codebase developed independently of this project, as a submodule (no separate installation is needed).

## Testing

Run tests to ensure that the package works correctly after installation:

```sh
pytest
```

Note that the test suit include both unit and integration/end-to-end tests, and actual optimization problems are solved.
If a MILP/MIQP solver other than Gurobi is used, please make sure to change the `mip_solver_name` argument in `tests/test_base_case.py` and `tests/test_global_solve.py`.

### (Optional) Legacy Version for Linux

On Linux, a legacy version lets you use `pygmo` and its compatible solvers (e.g., SNOPT) for continuous nonlinear programming (NLP) subproblems.
To install the dependency for this legacy version, run the `poetry` and `pytest` commands with `-E legacy` flag: `poetry install -E legacy` and `pytest -m legacy`.
This legacy version is unsupported on other platforms.

# Quick Start

1. (When using it for the first time) Set up the ``mars-conops`` environment by installing the required dependencies.
2. Activate ``mars-conops`` environment, move to `src` directory, and run ``run.py`` (after changing any parameters in it as needed) by running the following commands. The results will be printed in the terminal.

```sh
conda activate mars-conops
cd src
python run.py
```

# Cite this work

If you use or modify this codebase or the implemented algorithm for your publication, please cite the corresponding paper below.
This is an open-access article published in *Acta Astronautica*, available for free on the [publisher's official website](https://doi.org/10.1016/j.actaastro.2025.11.043).

```bib
@article{isaji_2026_mars_conops_minlp,
  title = {Global optimization of space mission concept of operations and systems design via mixed-integer nonlinear programming},
  author = {Isaji, Masafumi and Gollins, Nicholas and Ho, Koki},
  year = {2026},
  month = may,
  journal = {Acta Astronautica},
  publisher = {Elsevier},
  volume = {242},
  pages = {328--345},
  issn = {0094-5765},
  doi = {10.1016/j.actaastro.2025.11.043},
}
```

Please also refer to the paper for the specific computational experiment setup used to obtain the results presented therein.
Note that subtle differences in the setup, such as the choice of (sub)solvers, solver versions, and hardware configurations, may lead to different results.

# Acknowledgment

This research was supported by Jacobs Engineering Services and Science Capability Augmentation (ESSCA) contract through the NASA Marshall Space Flight Center Advanced Concepts Office.
