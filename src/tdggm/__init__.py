"""TDGGM: Grouped Two-Block ADMM for Template-Deviation Gaussian Graphical Models."""

from .admm import TDGGMResult, solve_tdggm_admm, tdggm_objective
from .dgp import TDGGMTruth, generate_tdggm_precision, sample_gaussian_data
from .operators import (
    BlockStructure,
    build_block_structure,
    build_template,
    check_C_Z_feasibility,
    proj_C_Z,
    proj_H_Z,
)

__all__ = [
    "BlockStructure",
    "TDGGMResult",
    "TDGGMTruth",
    "build_block_structure",
    "build_template",
    "check_C_Z_feasibility",
    "generate_tdggm_precision",
    "proj_C_Z",
    "proj_H_Z",
    "sample_gaussian_data",
    "solve_tdggm_admm",
    "tdggm_objective",
]
