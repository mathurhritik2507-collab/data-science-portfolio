import csv
from pathlib import Path

def validate(rows):
    seen = set()
    issues = []
    for i, row in enumerate(rows, 2):
        key = row['id'].strip()
        if not key or key in seen:
            issues.append((i, 'missing or duplicate ID'))
        seen.add(key)
        try:
            if not float(row['amount']) >= 0:
                raise ValueError()
        except ValueError:
            issues.append((i, 'invalid amount'))
    return issues

if __name__ == '__main__':
    with Path(__file__).with_name('sample.csv').open() as f:
        for issue in validate(csv.DictReader(f)):
            print(*issue)
