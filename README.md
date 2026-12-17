# Distributed Simon and offline Simon: reproducibility artifact

This artifact accompanies the finite-instance validation and logical resource comparisons for the revised manuscript *Distributed Simon's Algorithm with Less Per-Node Qubit Overhead and Its Application to Cryptanalysis*.

The artifact contains source code, archived outputs, exact finite checks, and a reproducibility runner. All cipher functions, permutations, and keys used in the experiments are artificially generated small instances. No experimental measurement of network latency, noisy hardware, or fault-tolerant quantum devices is included. The 128-bit examples are formula-based logical resource estimates, not statevector executions.

## Contents

| Location | Purpose |
|---|---|
| `experiments/qiskit_algorithm3.py` | Direct-XOR and hash-XOR phase sampling, full-register and shot-based tests |
| `experiments/compare_qiskit.py`, `reproduce_valid_A.py` | Small reconstructed Tan/Li–Qiu collection circuits, phase alternatives, and conditional Mode A example (Appendix A.1/Table 6) |
| `experiments/resource_scan.py` | Analytical resource-grid and normalized communication model |
| `experiments/offline_sim.py`, `offline_recovery.py`, `offline_multi_compact.py`, `verify_xor_oracle.py` | Offline Simon wavefront rank circuit, coherent phase and Grover tests, mask averaging, and recovery bank (Appendix A.2/Table 7) |
| `experiments/soem_check.py`, `soem_rank_dp.py`, `soem_endtoend.py` | SoEM22 projection enumeration, exact rank-probability calculation, and factored key-recovery simulation (Appendix A.3/Tables 8–9) |
| `experiments/check_*.py` | Standard-library finite mathematical and resource checks |
| `results/` | Original archived numerical outputs and available logs |
| `verify_artifact.py` | Integrity checks and reconstruction of the reported summary values |
| `run_experiments.py` | Reproduction runner, making a separate run directory without modifying archived results |

## Environment

A Python 3.12.16 environment was used with NumPy 2.5.5, Qiskit 2.6.3, and Qiskit Aer 0.18.4. Install dependencies from the pinned requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The environment and platform may affect the last floating-point digits and simulator runtime. Seeds are recorded in the scripts. Some circuit runs can require substantial RAM/time; the scripts use single-thread simulator options where configured.

## Fast checks and reproduction

The integrity check requires only Python's standard library and does **not** rerun quantum circuits:

```bash
python verify_artifact.py
```

Actual experiments, using the archived source and saving fresh outputs separately:

```bash
python run_experiments.py --suite math
python run_experiments.py --suite comparison
python run_experiments.py --suite offline
python run_experiments.py --suite soem
python run_experiments.py --suite resources
python run_experiments.py --suite simon
```

Use `--suite all` to run all experiment suites, or `--out <new-directory>` to choose a fresh output directory. The runner logs each command's stdout/stderr. The offline and SoEM22 suites preserve dependencies on prior outputs in their run directories.

## What the results establish

- The conditional two-worker comparison uses an explicitly chosen strict Simon function whose direct XOR aggregate has conditional collision bound 0. Register counts are logical allocation counts and exclude dedicated channels. Each state relocation is charged as a teleportation in the stated comparison, not as an experimentally timed physical network operation.
- Offline Simon table values are exact numerical mask-set averages from a fixed toy instance, cross-checked against selected actual Qiskit circuits. The explicit wavefront rank circuits and compact equivalent rank predicates are distinct implementations.
- SoEM22 enumeration covers 600 generated small instances and all relevant candidates/directions in each good offset. The small coherent search circuits use only four rank samples. Factored key recovery samples the actual Aer Born distribution and separately measures fresh recovery-bank circuits. The larger-sample probabilities and success lower bounds use exact binary-subspace dynamic programming and an analytical hybrid argument, not an end-to-end large-size coherent circuit.
- Formula-based comparisons are upper bounds for specified implementations. They neither establish physical runtime superiority nor replace the general correctness proofs.

## Paper / artifact link

For anonymous review, use only an approved anonymized supplement or repository link. A real GitHub URL and immutable release tag/commit should be inserted into the manuscript only after the repository has been created, verified, and its visibility is approved. This package deliberately excludes the manuscript, reviews, author metadata, and any credentials. Licensing and public release are to be approved by the authors; no license is asserted here.
