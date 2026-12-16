<h1 align="center">Warm Starts from Known Designs for<br>Gravitational-Wave Detector Optimization</h1>

<p align="center">
<b>Ioannis Chalkiadakis &nbsp;·&nbsp; Katerina Pastra</b><br>
<b>Institute for Language and Speech Processing, Athena Research Center, Greece</b>
</p>

<p align="center">
<a href="https://doi.org/10.5281/zenodo.25296263"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25296263.svg" alt="DOI: 10.5281/zenodo.25296263"></a>
</p>

Code, [technical report](https://doi.org/10.5281/zenodo.25296263) and [poster](poster.pdf) of our entry (Codabench team: `giannischalk`) to [Learn2Design 2026](https://github.com/artificial-scientist-lab/Learn2Design-2026), a NeurIPS 2026 Competition Track challenge. Official result: **top 10 of 110 teams** in the final round (10th, mean loss −0.458), and **7th of the top ten** in the organizers' extended evaluation on 50 topologies (mean loss −0.461). See the [official results](https://github.com/artificial-scientist-lab/Learn2Design-2026/tree/main/competition_data/round4).

## Learn2Design 2026

A NeurIPS competition on algorithms that **tune gravitational-wave detectors**.

**Gravitational waves** are tiny ripples in spacetime, produced by events such as colliding black holes. They are detected with **interferometers**: laser light is split, sent along different paths and recombined, and its **interference** reveals tiny changes in the path lengths, such as those caused by a passing wave.

**Topology:** which optical component, and in which orientation, sits at each position of the grid (below). It is given and fixed.

**Loss:** a differentiable simulator condenses the sensitivity of a design across frequencies into one number, so gradients are available. Lower is better; **0** matches the competition's human-designed reference, **below 0** beats it. Designs must respect physical limits, such as on power, to count.

**The task:** for an unseen topology, choose its about 200 settings so as to minimize the loss, with **4 hours on one H100 GPU per topology**; algorithms are evaluated on **10 topologies**.

**Why it is hard:** the loss is a **non-convex** function of about 200 settings, and **extremely sensitive**: a tiny change in the starting point, of only 10⁻⁸, can lead to a very different result.

## A topology

<p align="center"><img src="topology.png" alt="A topology: a 3 x 3 grid of cells with 12 ports around it" width="620"></p>

Every topology is a 3 × 3 grid of cells, each with a beamsplitter and 4 mirrors, and 12 ports around it. The competition gives the topology; the algorithm chooses its **about 200 settings**: how much each mirror reflects, its fine position and mass, the laser powers, the squeezing and the distances.

## How it works

**Idea:** an experienced physicist would not tune a new detector from scratch, but would start from designs that already work. The organizers provide about **30,000 optimized designs**, from a 360,000 GPU-hour search; we transfer the best of them onto the new topology and let gradient-based optimization adapt them.

**1. Transfer.** Take the best designs (**donors**) of the **16 best topologies** (a number set by the time budget). A donor's useful parts may line up with the new topology only after the grid is turned or mirrored, so we copy each one in all **8 rotations and reflections**, and fill the settings it lacks at random, **twice**: 16 × 8 × 2 = **256 starts**.

**2. Keep the best.** Which start will work best is not known in advance, so all 256 are optimized briefly and only the best continue: **256 → 48 → 8**.

**3. Keep improving.** The best 8 continue until the time budget ends.

![Transfer of donor designs and successive halving](method.png)

*Topology renderings: Learn2Design 2026 documentation.*

### Our optimizer: full-matrix Adam

**Why:** the settings are **coupled**: the best value of one depends on the others. In a cavity of two mirrors, what matters is their combined position, so moving one changes the best position of the other.

**What:** Adam keeps **one number per setting** and gives each setting its own step size. Full-matrix Adam keeps **one number per pair of settings** (a 200 × 200 table) that records whose gradients rise and fall together, and moves those settings together. It builds on full-matrix AdaGrad (Duchi et al., 2011).

**How we confirmed it:** at 90 designs we computed the second derivatives of the loss (the Hessian), which show how the effect of one setting changes when another changes. Almost every setting that matters, a median of **93%**, is strongly coupled to at least one other. From the same starts, full-matrix Adam beat Adam over 1,500 steps on **9 of 10** topologies.

**In detail** (Section 2.2 of the [report](https://doi.org/10.5281/zenodo.25296263)):

- Gradients are clipped to norm at most 1.
- We keep moving averages, with Adam's decay and bias correction, of the gradient, of its square, and of the full D × D matrix of gradient outer products (D ≈ 200).
- **Direction:** the averaged gradient multiplied by the inverse square root of that matrix, computed exactly by eigendecomposition at every step, with damping proportional to its mean eigenvalue.
- **Step length:** taken from Adam. Direction from the full matrix and length from Adam is a combination known as grafting (Agarwal et al., 2020).
- Each trajectory keeps its own optimizer state, so parallel trajectories are never coupled.

## Results: the starting designs matter

Same algorithm and time; only the 16 starting designs change.

| Test topology | 16 best (ours) | Next 16 | 16 random |
|:---:|:---:|:---:|:---:|
| 1 | **−0.62** | −0.28 | +0.13 |
| 2 | **−0.50** | −0.20 | +0.13 |
| 3 | **−0.54** | −0.40 | +0.12 |
| 4 | **−0.59** | −0.46 | −0.02 |
| 5 | **−0.16** | +0.04 | +0.22 |
| 6 | **−0.60** | −0.12 | −0.06 |
| 7 | −0.49 | **−0.50** | +0.15 |
| 8 | **−0.44** | −0.20 | +0.15 |
| 9 | **−0.51** | −0.19 | +0.14 |
| 10 | **−0.48** | −0.30 | +0.16 |
| Mean | −0.49 | −0.26 | +0.11 |

Loss per test topology; best in bold. Our runs: A100 GPU, competition time budget (not the official evaluation).

## Summary

**Findings**

- With the **best known designs**, the loss was **below 0 on all 10 test topologies** in our runs, and lower than with the next 16 on 9 of 10 and with random designs on all 10.
- **The winning start is rarely the obvious one.** The transfer whose components line up best with the target gave the final design on only 1 of 10 topologies, and on 5 of 10 the final design came from the second random fill. This supports keeping all of them.
- From the same starts, over 1,500 steps, **full-matrix Adam** beat standard Adam on 9 of 10 topologies.

**Open questions**

- What makes a particular transfer succeed is still unknown.
- Using more donors and fills would need more compute.
- The hyperparameters were set by hand; tuning them could help.

## Code

- `submission.py`: the algorithm as submitted for the final evaluation; only the header comment was rewritten
- `l2d_bank_f64.npz`: the donor designs, derived from the Learn2Design 2026 dataset (see `DATASET_LICENSE.txt`)
- `requirements.txt`: empty, as submitted; no dependencies beyond the competition environment

The code runs inside the competition benchmark (`dfbench`). Set up the environment as in the [organizers' instructions](https://github.com/artificial-scientist-lab/Learn2Design-2026/blob/main/docs/submission.md), put the three files above in `submission.zip`, and run from their repository:

```bash
python tools/validate_submission.py submission.zip --run-local --max-time-seconds 300
```

Omit `--max-time-seconds` to use the official four-hour budget.

## How to cite

Chalkiadakis, I., & Pastra, K. (2026). *Warm Starts from Known Designs for Gravitational-Wave Detector Optimization*. Zenodo. https://doi.org/10.5281/zenodo.25296263

```bibtex
@misc{chalkiadakis2026warm,
  title     = {Warm Starts from Known Designs for Gravitational-Wave Detector Optimization},
  author    = {Chalkiadakis, Ioannis and Pastra, Katerina},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25296263},
  url       = {https://doi.org/10.5281/zenodo.25296263}
}
```

## Acknowledgments and references

We thank the Learn2Design 2026 organizers for the simulator, the dataset and the evaluation.

- J. Klimesch, L. Sefa, S. Basu, P. Kanagasabapathi, S. Arlt, X. Gu, T. Christie, C. Doumont, A. Freise, R. Adhikari, P. Hennig, M. Krenn. *Learn2Design 2026: A Physics Experiment Design Competition for Gravitational-Wave Detectors*, 2026. https://github.com/artificial-scientist-lab/Learn2Design-2026
- M. Krenn, Y. Drori, R. X. Adhikari. *Digital Discovery of Interferometric Gravitational Wave Detectors*. Physical Review X 15, 021012 (2025). https://doi.org/10.1103/PhysRevX.15.021012

```bibtex
@misc{learn2design2026,
  title  = {Learn2Design 2026: A Physics Experiment Design Competition for Gravitational-Wave Detectors},
  author = {Klimesch, Jonathan and Sefa, Laurin and Basu, Soham and Kanagasabapathi, Priya and Arlt, S{\"o}ren and Gu, Xuemei and Christie, Thomas and Doumont, Colin and Freise, Andreas and Adhikari, Rana and Hennig, Philipp and Krenn, Mario},
  year   = {2026},
  url    = {https://github.com/artificial-scientist-lab/Learn2Design-2026}
}

@article{krenn2025digital,
  title   = {Digital Discovery of Interferometric Gravitational Wave Detectors},
  author  = {Krenn, Mario and Drori, Yehonathan and Adhikari, Rana X.},
  journal = {Physical Review X},
  volume  = {15},
  pages   = {021012},
  year    = {2025},
  doi     = {10.1103/PhysRevX.15.021012}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The donor bank is derived from the Learn2Design 2026 dataset, also under the MIT License (see `DATASET_LICENSE.txt`).
