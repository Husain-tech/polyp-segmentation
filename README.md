# Polyp segmentation on Kvasir-SEG

This experiment compares a fixed location mask, an RGB-only pixel network and a network that also uses local colour and position. It uses 880 training frames and evaluates every one of the 120 held-out frames.

## Run
With Python 3.12, run these commands from this folder. The script downloads the two data files on first use and saves scores.png and cases.png alongside them.

```sh
python -m pip install -r requirements.txt
python experiment.py
```

The two neural networks stop at 25 epochs by design. A convergence warning is expected. Mean Dice to three decimal places is 0.031 (location), 0.000 (RGB) and 0.309 (context). The context model had zero foreground overlap on 16 frames.

Dataset: [Kvasir-SEG, Jha et al.](https://datasets.simula.no/kvasir-seg/) · [Data mirror and splits](https://huggingface.co/datasets/kowndinya23/Kvasir-SEG).
