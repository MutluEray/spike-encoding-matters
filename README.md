# How much of a spiking result is the spike encoder?

Four spike encoders (rate, latency, delta, learned) and three small spiking networks compared on forearm EMG from 22 people, with the same input grid, tuning budget and spike budgets.

**Result:** swapping the encoder moved accuracy by up to 5.0 points, swapping the network by 0.6 (four pinch gestures, chance 25%, session 3 scored once). No spiking system averaged higher than a simple non-spiking classifier (68.0%).

Project page with an interactive demo: https://mutlueray.github.io/projects/spike-encoding-matters.html

![Encoder swap against network swap](figures/fig_swap.png)

## Run it

CPU only. Needs Python 3.10 or later.

```
python3 -m pip install numpy scikit-learn matplotlib torch
curl -L -o Pinch.zip "https://zenodo.org/records/3194792/files/Pinch.zip?download=1"
python3 check_data.py
python3 check_encoders.py
python3 train.py
python3 analyse.py
python3 stress_test.py
python3 make_figures.py
python3 export_demo.py
```

`train.py` runs 195 small fits (35 minutes on an Apple M2 with 4 workers) and can be stopped and resumed.

| File | What it does |
|---|---|
| `check_data.py` | Checks the download, cuts the trials, runs the non-spiking baseline on validation |
| `encoders.py`, `learned_encoder.py` | The four encoders |
| `check_encoders.py` | Tests that encoders are causal and meet their spike budgets |
| `snn.py`, `train.py` | The three networks and all training, with early stopping |
| `analyse.py` | Scores session 3 and applies the pre-specified rules |
| `stress_test.py` | Checks added after the test: could the rules give the same answer by chance? |
| `make_figures.py` | The two figures |
| `export_demo.py`, `demo.html` | Data and page of the interactive demo (needs `demo_data.js` beside it) |

## Verdicts

| Claim, written before any result | Verdict |
|---|---|
| Swapping the encoder changes accuracy more than swapping the network | Supported: 5.0 against 0.6 points at 240 spikes |
| No encoder is good enough on both accuracy and speed at every budget | Trade-off, but weak evidence: the rule also finds no winner in 74% of label shuffles |
| A learned encoder beats the best fixed one | Unresolved: -3.3 points (95% interval -8.3 to +1.6) |

## Limits

One dataset of healthy people, known users in a new session, one small network family. Spike counts stand in for cost; nothing was measured on hardware. The recordings are labelled 200 Hz, but trial lengths do not match the dataset's description, so decision times are given in samples. Encoder settings and pass rules were changed once before training, when trials turned out shorter than described: the window went from 400 to 240 samples and the spike budgets were scaled with it.

## Data

[EMG from forearm datasets for hand gestures recognition](https://doi.org/10.5281/zenodo.3194792), Institute of Neuroinformatics, University of Zurich and ETH Zurich, CC BY 4.0. Not included here.
