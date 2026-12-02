# MFDS-PINN

Basic implementation of MFDS-PINN for sparse reconstruction of
two-dimensional unsteady flow and temperature fields around obstacles.

## Code

[MFDS.py](MFDS.py) contains the basic model, training, and evaluation
workflow, combining mixed-feature embeddings, causal temporal attention,
and a stream-function–pressure–stress formulation.


## Data

The isothermal circular-cylinder wake benchmark at Re = 180 uses
[CFDBench](https://github.com/luo-yining/CFDBench), cited as reference [33]
in the paper. The study also uses numerical simulation data.

- [Interpolated cylinder-flow data on Hugging Face](https://huggingface.co/datasets/chen-yingfa/CFDBench/tree/main/cylinder)
- [CFDBench raw data archive on Hugging Face](https://huggingface.co/datasets/chen-yingfa/CFDBench-raw)

Datasets are not included in this repository. Running the code requires
compatible `.mat` or `.npz` input data.

## Release status

This repository provides the basic implementation. This repository provides the basic implementation of MFDS-PINN. The associated datasets and final source code are available upon reasonable request.
