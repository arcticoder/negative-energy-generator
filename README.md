# negative-energy-generator

Research code for modelling negative-energy and "dark fluid" configurations in semiclassical gravity: Alcubierre-type warp-bubble fluid models, semiclassical backreaction in 1+1D, lattice QFT sweeps, a feedback-control simulation, and uncertainty-quantification (UQ) scripts. It also contains hardware-readiness and instrumentation notes for prototype devices.

**Status: simulation and theory code. No negative-energy source has been built or measured.** Energy-condition violations shown here (for example ANEC violations in the dark-fluid model) are properties of the model's assumed stress-energy, not experimental results. Claims in the older docs, such as "FULLY OPERATIONAL", "VALIDATED" and "100% constraint satisfaction", describe the software's own tests and the author's runs, not physical performance.

## Layout

| Area | Location | Notes |
|---|---|---|
| Dark-fluid models | `src/simulation/dark_fluid.py` | Fluid and warp-bubble stress-energy models |
| Backreaction and lattice QFT | `src/simulation/backreaction.py`, `src/simulation/lattice_qft.py` | Semiclassical metric evolution and lattice field solver |
| Control | `src/control/` | Feedback-control simulation (including H-infinity examples) |
| Hardware | `src/hardware/`, `src/hardware_instrumentation/`, `src/hardware_ensemble.py` | Hardware-readiness and instrumentation models; no device control |
| Validation and UQ | `src/validation/`, `src/analysis/`, `run_validation.py` | Validation and UQ scripts |
| Scripts and demos | `scripts/`, `examples/` | Command-line demos |
| Tests | `tests/`, `pytest.ini` | Pytest suite |

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` includes PyTorch and other large dependencies. Install only what you need if you only want the dark-fluid scripts.

## Running

```bash
# Dark-fluid demonstration
python scripts/dark_fluid_demo.py

# Warp-bubble dark-fluid UQ analysis
python scripts/dark_fluid_warp_drive_uq.py --rho0 -1.5 --R_values 1.0 2.0 --sigma_values 0.2 0.5

# Semiclassical backreaction demo and its UQ report
python scripts/backreaction_demo.py
python scripts/backreaction_uq_report.py

# Lattice QFT sweep and time evolution
python scripts/lattice_sweep_demo.py
python scripts/dynamic_evolution_demo.py

# Test suite
pytest
```

## Limitations

- The dark-fluid and warp-bubble models are parameter-driven. Results change with the chosen density, radius and width values, as the UQ scripts show.
- Semiclassical backreaction and lattice calculations are simplified (for example 1+1D). They do not establish behaviour in 3+1D.
- The control simulations use simulated plants. They say nothing about a physical device.
- Nothing here has been reviewed for safety, and the hardware modules are not connected to real equipment.

## Related repositories

- [energy](https://github.com/arcticoder/energy): Meta-repo for the arcticoder research set.
- [casimir-anti-stiction-metasurface-coatings](https://github.com/arcticoder/casimir-anti-stiction-metasurface-coatings): Casimir-related coating simulations.
- [lorentz-violation-pipeline](https://github.com/arcticoder/lorentz-violation-pipeline): Lorentz-violation analysis.

## Licence

This repository does not include a LICENSE file. Ask the author before reusing the code.
