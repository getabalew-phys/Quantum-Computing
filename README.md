# Quantum Computing

This repository contains my Qiskit experiments with quantum machine learning and variational algorithms. The current examples explore small parameterized circuits, their measurements, and the use of classical optimizers.

## Quantum machine learning

- **`QML_makemoons.py`** — a two-qubit variational classifier for the make-moons dataset. The features are encoded with (R_x) rotations, with trainable (R_y) gates and a (ZZ) observable used to produce predictions. The circuit parameters are optimized with COBYLA.
- **`QML_xor.py`** — a similar two-qubit classifier applied to an XOR-like dataset, using angle encoding, trainable rotations, and a (ZZ) expectation value.

Both examples use Qiskit's statevector estimator, so the results come from simulation rather than quantum hardware.

## Variational quantum eigensolver

- **`VQE.py`** — variational calculations for spin Hamiltonians. The script includes a two-qubit model with exchange and local-field terms, and a three-qubit nearest-neighbor spin chain. For the two-qubit case, the variational result is compared with the exact eigenvalues.

## Requirements and running

The scripts use Python, Qiskit, NumPy, and SciPy. The QML examples also use scikit-learn and Matplotlib.

Run an experiment from the repository directory:

```bash
python QML_makemoons.py
python QML_xor.py
python VQE.py
```

Each script runs as a separate experiment.