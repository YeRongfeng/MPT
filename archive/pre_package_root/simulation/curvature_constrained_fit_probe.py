"""Train-only diagnostic entry point for the shared constrained fitter."""
from geometry.constrained_fit import geometry, optimize_controls, diagnostic_main
from geometry.constrained_fit import fit_constrained_path as probe


if __name__ == '__main__':
    diagnostic_main()
