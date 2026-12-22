"""Extend a completed original run with the same-query replication."""
import argparse
from reproduce import ROOT, call, prepare
from compare import compare, read

STAGES = ('audit', 'cross', 'cross_score', 'train', 'prepare', 'predict', 'score', 'mask', 'budget')


def verify():
    call(['-m', 'unittest', 'discover', '-s', 'replication_tests', '-v'])
    actual = {
        'audit': read('results/r5/audit.json')['combined'],
        'discovery': read('results/r5/cross_scores.json')['report'],
        'development': read('results/r5/fit_scores.json')['report'],
        'partition': read('results/r5/new_partition.json')['stats'],
        'replication': read('results/r5/new_scores.json')['report'],
        'mask': read('results/r5/mask.json')['report'],
        'budget': read('results/r5/budget.json')['report'],
    }
    compare(read('evidence/replication.json'), actual, 'replication')
    print('All seven replication summaries match.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fetch', 'run', 'test'])
    args = parser.parse_args()
    prepare(args.action == 'fetch', 'configs/replication_inputs.json')
    if args.action == 'fetch':
        return
    prepare(False)
    if not (ROOT / 'results/r3/vectors.json').exists():
        raise FileNotFoundError('Run reproduce.py fetch and reproduce.py run before replication.py run.')
    if args.action == 'run':
        if (ROOT / 'results/r5').exists():
            raise FileExistsError('Keep the existing results/r5 directory. Use test or a new checkout.')
        for stage in STAGES:
            print('running', stage, flush=True)
            call(['src/r5_' + stage + '.py'])
    verify()


if __name__ == '__main__':
    main()
