"""Recreate the training comparison table or list every failed check. CPU only."""
import argparse
import json
from pathlib import Path
from statistics import median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failures', action='store_true', help='Include short runs and only failed guards')
    args = p.parse_args()
    studies = json.loads(Path(__file__).with_name('comparisons.json').read_text())
    print('| Study | Variant | Runs | Median s | Delta vs baseline | Numerical check |')
    print('| --- | --- | ---: | ---: | ---: | --- |')
    for study in studies:
        if 'arms' not in study:
            continue
        name = study['study']
        if not args.failures and not name.endswith(' / ab'):
            continue
        arms = study['arms']
        baseline = arms[study['baseline']]['median_of_run_medians_s']
        for label, row in arms.items():
            passed = row.get('quality_guard_pass')
            if args.failures and passed is not False:
                continue
            times = row['run_medians_s']
            typical = row['median_of_run_medians_s']
            # The source rounded both the individual times and their median.
            if abs(median(times) - typical) > 0.00101:
                raise ValueError((name, label, times, typical))
            check = {None: '—', True: 'pass', False: 'fail'}[passed]
            print(f'| {name} | {label} | {len(times)} | {typical:.4f} | '
                  f'{100*(typical/baseline-1):+.2f}% | {check} |')


if __name__ == '__main__':
    main()
