# Warm Starts from Known Designs for Gravitational-Wave Detector Optimization

Ioannis Chalkiadakis, Katerina Pastra  
Institute for Language and Speech Processing, Athena Research Center, Greece

Code of our entry (Codabench team: `giannischalk`) to [Learn2Design 2026](https://github.com/artificial-scientist-lab/Learn2Design-2026), a NeurIPS 2026 Competition Track challenge on the design of gravitational-wave detectors.

## Results

- **10th of 110** in the final round (mean loss −0.458; lower is better)
- **7th** in the organizers' extended evaluation of the ten leading entries on 50 topologies (mean loss −0.461)

Official results: [competition_data/round4](https://github.com/artificial-scientist-lab/Learn2Design-2026/tree/main/competition_data/round4)

## Method

We start from known designs (donors): the best designs of the 16 lowest-loss topologies in the Differometor-30k dataset. Each donor is transferred to the target topology through 8 geometric variants of the grid (rotations and reflections), and parameters with no donor value are set randomly, twice, giving 256 warm starts. The starts are screened with successive halving, and each one is optimized with a full-matrix variant of Adam.

![Method: transfer of donor designs and successive halving](method.png)

*Topology renderings: Learn2Design 2026 documentation.*

A one-page overview is in the [poster](poster.pdf).

## The starting designs matter

Same algorithm and time; only the 16 starting designs change. These are our own runs on 10 test topologies (A100 GPU, competition time budget), not the official evaluation. Loss per topology, lower is better; best in bold.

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

## Files

- `submission.py`: the algorithm as submitted for the final evaluation; only the header comment was rewritten
- `l2d_bank_f64.npz`: the donor designs, derived from the Learn2Design 2026 dataset (see `DATASET_LICENSE.txt`)
- `requirements.txt`: empty, as submitted; no dependencies beyond the competition environment
- `poster.pdf`, `method.png`: poster of the method and the diagram shown above

## Running

The code runs inside the competition benchmark (`dfbench`). Set up the environment as in the [organizers' instructions](https://github.com/artificial-scientist-lab/Learn2Design-2026/blob/main/docs/submission.md), put `submission.py`, `l2d_bank_f64.npz` and `requirements.txt` in `submission.zip`, and run from their repository:

```bash
python tools/validate_submission.py submission.zip --run-local --max-time-seconds 300
```

Omit `--max-time-seconds` to use the official four-hour budget.

## License

The code is released under the MIT License (see `LICENSE`). The donor bank is derived from the Learn2Design 2026 dataset, also under the MIT License (see `DATASET_LICENSE.txt`).
