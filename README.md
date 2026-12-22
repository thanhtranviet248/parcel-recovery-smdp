# When to wait, reattempt, redirect or return

Code and aggregated results for the paper *When to Wait, Reattempt, Redirect or Return: A Semi-Markov Decision Model for E-commerce Delivery Recovery* (Thanh Viet Tran, WU Vienna).

Run every script from the repository root with Python 3.12. Install the packages with `pip install -r requirements.txt`. Each script states its usage in its first lines.

## Data

The empirical part (Section 4) uses the JD.com records of the 2020 MSOM Data-Driven Research Challenge (Shen et al. 2024). The licence does not allow redistribution, so the records are not in this repository. Members of the MSOM Society can obtain them through INFORMS. Put the delivery and order files in `data/raw/jd_msom2020/`.

All other experiments use simulated or computed data only and need no input files.

## Scripts and paper sections

| Paper | Script | Output |
|---|---|---|
| Fig. 1 (state machine) | `analysis/state_machine_figure.py` | `docs/figures/` |
| Section 4, evidence from JD.com | `analysis/h1_elapsed_time.py`, `analysis/h1_deadline_check.py` | `results/h1/` |
| Section 5, single parcel | `analysis/single_parcel.py`, `analysis/single_parcel_check.py` | `results/single_parcel/` |
| Section 6, shared capacity | `analysis/fleet.py` (model), `analysis/fleet_checks.py`, `analysis/fleet_experiments.py` | `results/fleet/` |
| Section 6.6, strength of the fall, cut-offs, wrong curves | `analysis/fleet_sensitivity.py` | `results/fleet/sensitivity.json` |
| Section 7, three zones (exact) | `analysis/route_exact.py`, `analysis/route_checks.py`, `analysis/route_random.py`, `analysis/route_stress.py` | `results/route/` |
| Section 7, 20 to 60 zones | `analysis/route_large.py`, `analysis/route_large_run.py`, `analysis/route_large_fine.py`, `analysis/route_large_fine_compare.py`, `analysis/route_large_summary.py` | `results/route_large/` |
| Section 7, reinforcement learning | `analysis/route_rl.py`, `analysis/route_queue.py`, `analysis/route_rl_summary.py` | `results/route_large/rl*/` |
| Appendix A, numerical checks of the propositions | `analysis/proof_checks.py`, `analysis/ordering_counterexample.py`, `analysis/ordering_ordered_types.py` | `results/proofs/` |
| Result figures | `paper_elsevier/figures/make_figures.py` | `paper_elsevier/figures/` |

The design of the large-tour and learning experiments was written before any result was seen: `docs/large_route_design.md`.

Most experiments are exact or use fixed random seeds. The learning runs take several hours each on a CPU.

## Licence

MIT, see `LICENSE`.
