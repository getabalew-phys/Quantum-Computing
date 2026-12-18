# Quantum Computing: QML and Variational Algorithms

I use this repository to document my experiments with Qiskit and variational quantum algorithms, focusing on quantum machine learning (QML) classifiers and the variational quantum eigensolver (VQE). Through these implementations, I explore how parameterized quantum circuits, observables, and classical optimization work together.

## Quantum machine learning

- **`QML_makemoons.py`** — I implement a two-qubit variational classifier for a two-dimensional make-moons dataset. I encode the features with single-qubit (R_x) rotations, use a trainable (R_y) layer for the circuit parameters, and obtain the scalar prediction from a (ZZ) observable. I optimize the parameters with COBYLA and evaluate classification accuracy on a held-out test set.
- **`QML_xor.py`** — I apply a related two-qubit circuit to a synthetic XOR-like dataset. The implementation uses angle encoding, trainable rotations, a (ZZ) expectation value, and classical optimization to investigate a nonlinear binary classification task.

For both classifiers, I use Qiskit's statevector estimator. These examples therefore evaluate circuits through statevector simulation rather than execution on quantum hardware.

## Variational quantum eigensolver

- **`VQE.py`** — I construct parameterized circuits and minimize the expectation value of spin Hamiltonians using a classical optimizer. The script includes a two-qubit model with exchange and local-field terms, followed by a three-qubit nearest-neighbor spin-chain Hamiltonian. For the two-qubit case, I also compare the variational result with the Hamiltonian's exact eigenvalues.

## Software

I use Python, Qiskit, NumPy, and SciPy across these experiments. The QML examples also use scikit-learn for dataset generation and splitting, and Matplotlib for visualization.

Run an individual experiment from the repository directory, for example:

```bash
python QML_makemoons.py
python QML_xor.py
python VQE.py
```

These are separate experiments; each script constructs and runs its own circuit and optimization routine.