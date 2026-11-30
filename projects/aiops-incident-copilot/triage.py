import csv
from pathlib import Path

def triage(row):
    rules = {'latency_ms': 100, 'packet_loss_pct': 2, 'cpu_pct': 85}
    return [key for key, limit in rules.items() if float(row[key]) > limit]

if __name__ == '__main__':
    with Path(__file__).with_name('telemetry.csv').open() as f:
        for row in csv.DictReader(f):
            print(row['device'], triage(row))
