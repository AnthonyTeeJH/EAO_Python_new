# EAO Framework: Adversarial Co-evolution of Problems and Solvers

## 🚀 Overview
The **EAO Framework** is a research platform designed for the **Adversarial Co-evolution** of optimization problems and solvers. It creates a competitive cycle where:
- **Problem Generator**: Evolves difficult and deceptive landscapes to challenge the solvers.
- **Solver Generator**: Evolves robust algorithm strategies and configurations to overcome these landscapes.

---

## 🔄 The Adversarial Loop (`src/runner.py`)
The framework operates in two alternating phases:
1.  **Problem Evolution**: Fixed solvers, evolving landscapes (`ProblemChromosome`) to maximize difficulty.
2.  **Solver Evolution**: Fixed landscapes, evolving algorithm strategies (`SolverChromosome`) to minimize objective values.
3.  **Normalization**: Dynamic Min-Max scaling to stabilize performance comparison across diverse landscapes.

---

## 🧬 Architectural Components

### 1. Unified Problem Generation Engine (`src/problem_template/`)
Supports generating adversarial environments for different optimization domains:
- **SOP (Single-Objective)**: Rugged landscapes for scalar optimization.
- **MOP (Multi-Objective)**: Constrained landscapes (e.g., **DAS-CMOP**) with adjustable diversity and convergence barriers.
- **Automatic Truth Detection**: Includes built-in mechanisms to calculate precise theoretical optima (CPF/Global Optima) for performance benchmarking.

### 2. Self-Adaptive Solver Engine (`src/solver_template/`)
- **Strategy Evolution**: Instead of static parameters, the framework evolves the **algorithm's configuration** (mutation/crossover rates, selection pressure).
- **Adaptive Framework**: A bridge between legacy EA operators and the modern chromosome-based architecture.

### 3. Performance & Evaluation Layer (`src/evaluators/`)
- **Numba JIT**: High-speed evaluation of mathematical kernels.
- **Parallel Evaluators**: Multi-core support for simultaneous population processing.
- **Structured Logging**: Generation-level data export for detailed experimental analysis.

---

## 🎬 Code Trace Guide

| Feature | Key Files to Trace |
| :--- | :--- |
| **Main Orchestration** | `src/main.py`, `src/runner.py` |
| **Problem Logic** | `src/problem_template/` (`CMOP_generator.py`, `comp_problem_numba.py`) |
| **Solver Strategies** | `src/solver_template/` (`solver_chromosome.py`, `EA_self_adaptive_framework.py`) |
| **Fitness & Scaling** | `src/evaluators/evaluator.py` |
| **Visual Diagnostics** | `scratch/` (e.g., `plot_cmop.py`) |

---

## 🛠️ Project Evolution
1.  **Foundations**: Implementation of the adversarial loop and experimental logging.
2.  **Efficiency**: Performance overhaul with Numba and parallel processing.
3.  **Advanced Landscapes**: Integration of precision multi-objective generators and theoretical front detection.

---
*This framework provides a high-performance environment for studying the co-evolutionary dynamics of optimization.*

## Solver team benchmark validation

Run every saved round winner on all 30 CEC2014 functions or the archived randomly
sampled 10D/30D problem sets, with 30 independent runs per problem, then compare
teams with the archived reference results:

```powershell
py -3.15 -m src.benchmark run --experiment results\exp_2026-11-03_01-18-08 --dimension 10 --workers 2
```

See [validation/README.md](validation/README.md) for 30D experiments, checkpoints,
sampled suites (`--suite sampled`), resuming, output formats, and comparison rules.
