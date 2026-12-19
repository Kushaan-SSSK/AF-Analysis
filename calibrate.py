"""Re-tune the two mode thresholds on a lab's own labelled recordings.

The trained model is not changed, only its thresholds. A re-tuned threshold is
kept only if it does better than the shipped one when each mouse is left out of
the tuning in turn. Prepare the recordings with prepare_dataset.py first so each
one has a rhythm label.

    python calibrate.py --dataset path/to/dataset --lab XX
    python predict.py recordings/*.txt --model models/af_model_xx.joblib

See "Using the software on a new lab's data" in the README.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import pandas as pd

from af_ekg import analyze_recording, load_model
from af_ekg.model import MODES, SENSITIVE_RECALL, choose_threshold, threshold_for_recall

MIN_PER_CLASS = 10


def score_recording(job):
    recording_id, path, model = job
    try:
        analysis = analyze_recording(path, model)
    except ValueError as error:
        print(f'Skipped {recording_id}: {error}')
        return None
    return {'recording_id': recording_id, **analysis.scores}


def tuned_threshold(scores, mode, recall=SENSITIVE_RECALL):
    """Threshold from one lab's scores, chosen by the same rule as in training."""
    by_id = scores.set_index('recording_id')[mode]
    if mode == 'balanced':
        return choose_threshold(scores.assign(cohort='lab'), by_id)
    return threshold_for_recall(scores, by_id, recall)


def new_thresholds(scores, recall=SENSITIVE_RECALL):
    return {mode: tuned_threshold(scores, mode, recall) for mode in MODES}


def balanced_accuracy(af_label, called):
    return 0.5 * (called[af_label == 1].mean() + (~called[af_label == 0]).mean())


def held_out_check(scores, mode, shipped, recall=SENSITIVE_RECALL):
    """Balanced accuracy of the shipped and the re-tuned threshold, re-tuning without one mouse at a time.

    Returns None when leaving a mouse out would leave no AF or no non-AF recordings to tune on.
    """
    called = pd.Series(False, index=scores.index)
    for rows in scores.groupby('animal').groups.values():
        rest = scores.drop(rows)
        if rest.af_label.nunique() < 2:
            return None
        called[rows] = scores.loc[rows, mode] >= tuned_threshold(rest, mode, recall)
    return balanced_accuracy(scores.af_label, scores[mode] >= shipped), balanced_accuracy(scores.af_label, called)


def calls(scores, mode, threshold):
    called = scores[mode] >= threshold
    af, not_af = scores.af_label == 1, scores.af_label == 0
    return (f'{int((called & af).sum())}/{int(af.sum())} AF found, '
            f'{int((~called & not_af).sum())}/{int(not_af.sum())} non-AF cleared')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True, help='folder with recordings.csv')
    parser.add_argument('--lab', help='use only this lab code from recordings.csv')
    parser.add_argument('--model', type=Path, default=Path('models/af_model.joblib'))
    parser.add_argument('--recall', type=float, default=SENSITIVE_RECALL, help='recall target of the sensitive mode')
    parser.add_argument('--out', type=Path, help='default: models/af_model_<lab>.joblib')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true',
                        help=f'save with fewer than {MIN_PER_CLASS} recordings per class and keep both re-tuned thresholds')
    args = parser.parse_args()

    if not (args.dataset / 'recordings.csv').exists():
        raise SystemExit(f'No recordings.csv in {args.dataset}. Run prepare_dataset.py first.')
    table = pd.read_csv(args.dataset / 'recordings.csv', dtype={'animal_id': str})
    table = table[table.used_in_model == 'yes']
    if args.lab:
        table = table[table.lab.str.upper() == args.lab.upper()]
    if table.empty:
        raise SystemExit('No labelled recordings found. Check --dataset and --lab.')

    model = load_model(args.model)
    jobs = [(r.recording_id, args.dataset / r.file, model) for r in table.itertuples()]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for row in pool.map(score_recording, jobs) if row]
    table = table.assign(af_label=table.af_label.astype(int), animal=table.animal_id.fillna(table.recording_id))
    scores = pd.DataFrame(rows).merge(table[['recording_id', 'animal', 'af_label']], on='recording_id')

    n_af, n_not_af = int(scores.af_label.sum()), int((scores.af_label == 0).sum())
    if n_af == 0 or n_not_af == 0:
        raise SystemExit(f'Need both AF and non-AF recordings (found {n_af} AF, {n_not_af} non-AF).')
    too_few = min(n_af, n_not_af) < MIN_PER_CLASS
    if too_few:
        print(f'Warning: only {n_af} AF and {n_not_af} non-AF recordings. With fewer than {MIN_PER_CLASS} of each, '
              'the new thresholds can be far off.')

    print(f'\n{len(scores)} recordings from {scores.animal.nunique()} mice ({n_af} AF, {n_not_af} non-AF)')
    thresholds = {}
    for mode in MODES:
        shipped, new = model['thresholds'][mode], tuned_threshold(scores, mode, args.recall)
        print(f'\n{mode}')
        print(f'  shipped threshold {shipped:.3f}: {calls(scores, mode, shipped)}')
        print(f'  re-tuned          {new:.3f}: {calls(scores, mode, new)} (tuned on these recordings)')
        check = held_out_check(scores, mode, shipped, args.recall)
        if check is None:
            keep_new = args.force
            print('  Too few mice to check the re-tuned threshold on mice it was not tuned on.')
        else:
            keep_new = args.force or check[1] > check[0]
            print(f'  Re-tuning without one mouse at a time: balanced accuracy {check[1]:.2f}, '
                  f'against {check[0]:.2f} with the shipped threshold.')
        thresholds[mode] = new if keep_new else shipped
        print(f'  Keeping the {"re-tuned" if keep_new else "shipped"} threshold.')
    if too_few and not args.force:
        raise SystemExit(f'\nNot saved. Label at least {MIN_PER_CLASS} AF and {MIN_PER_CLASS} non-AF recordings, '
                         'or use --force.')

    lab = args.lab.lower() if args.lab else args.dataset.name.lower()
    out = args.out or args.model.with_name(f'af_model_{lab}.joblib')
    calibrated = {**model, 'thresholds': thresholds,
                  'calibrated_on': {'dataset': str(args.dataset), 'lab': args.lab, 'recordings': len(scores),
                                    'af': n_af, 'not_af': n_not_af, 'recall_target': args.recall}}
    joblib.dump(calibrated, out)
    scores.round(4).to_csv(out.with_suffix('.scores.csv'), index=False)
    print(f'\nSaved {out}. Score new recordings with: python predict.py ... --model {out}')


if __name__ == '__main__':
    main()
