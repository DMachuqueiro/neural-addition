import json
from pathlib import Path

rows = json.loads(Path('autoregressive_predictions.json').read_text())['validation']
correct = 0
for row in rows:
    a, b = map(int, row['problem'].rstrip('=').split('+'))
    hit = row['answer'] == str(a + b) and row['eos_reached']
    assert hit == row['correct']
    correct += hit
print(f'Exact match including EOS: {correct}/{len(rows)} ({correct/len(rows):.2%})')
