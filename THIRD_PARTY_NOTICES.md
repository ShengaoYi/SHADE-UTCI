# Third-party notices

## SOLWEIG-GPU

SOLWEIG-GPU: GPU-accelerated SOLWEIG model for urban thermal comfort simulation.
Copyright (C) 2022–2025 Harsh Kamath and Naveen Sudharsan.
Licensed under the GNU General Public License, version 3 or later.

This repository contains code derived from SOLWEIG-GPU:

- `shade_utci/solweig_utci.py`: unmodified copy of `solweig_gpu/calculate_utci.py` (UTCI polynomial approximation). SHADE-UTCI uses `utci_polynomial` from this file.
- `shade_utci/solar_shadow.py`: a batched PyTorch port of the ground-shadow part of `shadowingfunction_wallheight_23` in `solweig_gpu/solweig.py` (building and vegetation shadow for ground receptors). The differences from the original are listed in the module docstring.

SOLWEIG-GPU builds on SOLWEIG from the Urban Multi-scale Environmental Predictor (UMEP), developed by Fredrik Lindberg and colleagues and licensed under GPL-3.0.

Because of these derived parts, the whole repository is distributed under GPL-3.0-or-later (see `LICENSE`).
