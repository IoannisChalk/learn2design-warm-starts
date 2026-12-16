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

## Files

- `submission.py`: the algorithm as submitted for the final evaluation; only the header comment was rewritten
- `l2d_bank_f64.npz`: the donor designs, derived from the Learn2Design 2026 dataset (see `DATASET_LICENSE.txt`)
- `requirements.txt`: empty, as submitted; no dependencies beyond the competition environment

## Running

The code runs inside the competition benchmark (`dfbench`). Set up the environment as in the [organizers' instructions](https://github.com/artificial-scientist-lab/Learn2Design-2026/blob/main/docs/submission.md), put the three files above in `submission.zip`, and run from their repository:

```bash
python tools/validate_submission.py submission.zip --run-local --max-time-seconds 300
```

Omit `--max-time-seconds` to use the official four-hour budget.

## License

The code is released under the MIT License (see `LICENSE`). The donor bank is derived from the Learn2Design 2026 dataset, also under the MIT License (see `DATASET_LICENSE.txt`).
