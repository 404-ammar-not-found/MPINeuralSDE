# PINODE-MIC

Physics-Informed Neural ODE with Multiple Initial Condition curriculum learning for dynamical systems.  
Benchmarked on the Lotka–Volterra predator-prey system.

## Methods

| Key | Description |
|---|---|
| NN | Plain neural ODE |
| PINN | + physics residual loss |
| MIC | + multiple initial condition curriculum |
| MPINODE | Physics + MIC (proposed) |
| Structured | Parametric LV with 4 learnable coefficients (UDE baseline) |

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

## Usage

```bash
# Train all five methods (default config)
python run.py

# Train specific methods
python run.py --methods MPINODE Structured

# Run ablation studies then train main methods
python run.py --ablations all

# Re-plot from existing checkpoints (no training)
python run.py --replot-only

# Regenerate manuscript figures from logs
python run_plot.py
python run_plot.py --from-logs ./logs ./plots
```

## Package structure

```
pinode_mic/
├── config.py       # Config dataclass, constants
├── models.py       # LotkaVolterra, ODEFuncMLP, StructuredLV
├── data.py         # ODE integration, IC sampling, Hamiltonian
├── losses.py       # Data loss, physics loss
├── train.py        # Training loops, ablation runners
├── evaluate.py     # Model evaluation, checkpoint reloading
├── cli.py          # CLI entry points
└── plot/
    ├── style.py       # Matplotlib style, color palettes, figure sizes
    ├── rollout.py     # Phase portraits, time-series grids
    ├── figures.py     # Main figure orchestrator (plot_all)
    ├── composites.py  # Composite/summary figures
    ├── legacy.py      # Legacy checkpoint loading
    └── runner.py      # Standalone plot runner (from-logs mode)
```

## License

MIT
