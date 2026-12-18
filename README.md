# Quantum Computing: QML and Variational Algorithms

This repository contains small Qiskit experiments in variational quantum algorithms, with a focus on quantum machine learning (QML) classifiers and the variational quantum eigensolver (VQE). The scripts are exploratory implementations intended to examine how parameterized circuits, observables, and classical optimization work together.

## Quantum machine learning

- **`QML_makemoons.py`** — builds a two-qubit variational classifier for a two-dimensional make-moons dataset. Features are encoded with single-qubit (R_x) rotations; a trainable (R_y) layer supplies circuit parameters, and a (ZZ) observable provides the scalar prediction. The parameters are optimized with COBYLA, and the script evaluates classification accuracy on a held-out test set.
- **`QML_xor.py`** — applies a related two-qubit circuit to a synthetic XOR-like dataset. It uses angle encoding, trainable rotations, a (ZZ) expectation value, and classical optimization to investigate a nonlinear binary classification task.

Both classifiers use Qiskit's statevector estimator, so these examples evaluate circuits through statevector simulation rather than execution on quantum hardware.

## Variational quantum eigensolver

- **`VQE.py`** — constructs parameterized circuits and minimizes the expectation value of spin Hamiltonians using a classical optimizer. It includes a two-qubit model with exchange and local-field terms, followed by a three-qubit nearest-neighbor spin-chain Hamiltonian. The script also compares the two-qubit variational result with the Hamiltonian's exact eigenvalues.

## Software

The scripts use Python, Qiskit, NumPy, and SciPy. The QML examples also use scikit-learn for dataset generation and splitting, and Matplotlib for visualization.

Run an individual experiment from the repository directory, for example:

```bash
python QML_makemoons.py
python QML_xor.py
python VQE.py
```

These are separate experiments; each script constructs and runs its own circuit and optimization routine.