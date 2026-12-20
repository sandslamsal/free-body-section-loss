# free-body-section-loss

Code and data for the study:

S. Lamsal and R. Bhandari. Free-body statics for reinforcement section loss
in concrete discontinuity regions: identifiability and detection. 2026.

Archived at https://doi.org/10.5281/zenodo.22086009

## What it does

Corrosion reduces the tie reinforcement of concrete discontinuity regions
such as dapped ends and corbels. Plane sections do not hold there, so no
lever arm converts measured strain into bar force. The code recovers the
section loss theta from moment equilibrium of a free body cut through the
member: the stresses computed from the measured strain balance the moment of
the support reaction. The tie force on the cut is

    T(theta) = T_c + rho_tie (1 - theta) S

with T_c the concrete part and S the integral of the bar stress over the tie
band, so theta follows from one linear equation, T(theta) = T_req, without
optimization.

## Contents

    oracle/        reference solver (cracked-membrane model, Newton
                   displacement control), the field generators and the
                   stored reference fields of a deep beam, each with the
                   residual it converged to
    scripts/       the identification, the error and detection studies,
                   and the figure scripts; figstyle.py sets the figure style
    figures/       result files behind the quoted numbers, and the figures
    validation/    femu/       comparison with finite-element model updating
                   corbel/     application to a corbel, with its own solver
                   davis2017/  corroded beams with fiber strain
    data/          published test data, not included (see below)

## Reproducing the results

    pip install -r requirements.txt

    python scripts/figdata.py                  # quantities of Figs. 2 to 5
    python scripts/make_figures.py             # Figs. 2 to 5
    python scripts/sawtooth.py                 # Fig. 6
    python scripts/sound_margin.py             # sound-tie range
    python scripts/two_cut_baseline.py         # two cuts, with a baseline reading
    python scripts/detection_three_models.py   # detection, three error models
    python scripts/make_pod_figure.py          # Fig. 7
    python scripts/make_error_terms_figure.py  # Fig. 8
    python scripts/make_wall_figure.py         # Fig. 9, needs data/
    python scripts/make_validation_figure.py   # Fig. 10

Every script states what it reads and writes at the top, and the result files
in `figures/` and `validation/` hold the numbers it prints. Run from the
repository root, except the scripts in `validation/davis2017/`, which run from
their own folder. The studies run in seconds to minutes from the stored
fields. Regenerating the fields (`oracle/generate_*.py`, then the
re-convergence of `validation/femu/phaseA_csfm.py` and `phaseA_fx.py`) takes
hours, as do the model-updating grids of `validation/femu/femu_grid.py` and
`phaseB_grid.py`, which are not included because of their size.

## Published test data

The comparisons with published tests use measurements that belong to their
authors. They are not included; place them in `data/` under these names.

    data_matlab.mat                   Fernandez (2023), strain field data of a
                                      fiber-instrumented wall element,
                                      https://doi.org/10.5878/r6t3-5w03
                                      (scripts/wall_strain.py builds the
                                      strain files the wall scripts read)
    2016_Desnerck_reinforcement_layout.xlsx
                                      Desnerck, Lees and Morley (2017),
                                      https://doi.org/10.17863/cam.13336
                                      (scripts/halfjoint_extract.py)
    bimschas2010_thesis.pdf           Bimschas (2010), ETH Zurich,
                                      https://doi.org/10.3929/ethz-a-006053449
                                      (scripts/bimschas_extract.py)
    davis2015_tables.csv              tables of Davis (2015), MASc thesis,
                                      Queen's University
                                      (scripts/davis2015_prism_identification.py)

`validation/davis2017/` reads, from its own folder, the accepted manuscript of
Davis, Hoult and Scott (2017), https://doi.org/10.1016/j.engstruct.2017.03.013,
as `davis2017_AM.pdf`, the thesis of Davis (2015) as `davis2015_thesis.pdf`,
and the figure images of the published article as `img/els_gr<n>_lrg.jpg`.

## Requirements

Python 3.10 or later, with numpy, scipy, matplotlib and torch (CPU).
`scripts/halfjoint_extract.py` also needs openpyxl, and
`validation/davis2017/` needs PyMuPDF and Pillow.

## License

MIT. See `LICENSE`.
