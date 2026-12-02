# MFDS-PINN

Basic implementation of MFDS-PINN for sparse reconstruction of
two-dimensional unsteady flow and temperature fields around obstacles.

## Code

[MFDS.py](MFDS.py) contains the basic model, training, and evaluation
workflow, combining mixed-feature embeddings, causal temporal attention,
and a stream-function–pressure–stress formulation.


## Data

The reference data come from publicly available datasets on open-source
platforms and CFD simulations performed using **OpenFOAM**.

Datasets are not included in this repository. Running the code requires
compatible `.mat` or `.npz` input data.

## Release status

This repository provides the basic implementation. This repository provides the basic implementation of MFDS-PINN. The associated datasets and final source code are available upon reasonable request.
