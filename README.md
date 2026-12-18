# Can an LSTM add two numbers?

Given `27+57=`, the model generated `83` and stopped correctly. The expected answer was `84`. A single wrong digit is enough to make the entire answer unusable.

In this ISCTE MSc group experiment, we trained a character-level LSTM on synthetic addition problems with operands up to two digits. We measured two different tasks.

| Evaluation | Validation result |
| --- | ---: |
| Predict an answer token with the correct prefix supplied | 97.44% |
| Generate the entire answer and stop correctly | 587/638 (92.01%) |

The second measure feeds the model its own predictions. All 638 generations terminated, but 51 contained an incorrect answer. We selected epoch 59 using the same validation split, so these results do not estimate performance on an untouched test set or longer numbers.

![Loss and accuracy during training](training_curves.png)

## Check the result without training

Run `python evaluate.py` from the repository root. It recomputes each sum and checks the end-of-sequence flag in the [saved predictions](autoregressive_predictions.json). The nine hand-picked examples are excluded.

## Train from scratch

```bash
python -m pip install -r requirements.txt
jupyter lab addition.ipynb
```

Run all cells in order. [task3.py](task3.py) contains the data generator, model and training utilities adapted from the course toolkit. The [notebook](addition.ipynb) documents the experiment in Portuguese. New runs write to `outputs/`, separate from the [original training history](training_results.json).
