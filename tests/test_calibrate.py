import sys
from pathlib import Path

import joblib
import pandas as pd

import calibrate
import prepare_dataset
import train
from af_ekg.model import assign_cohorts
from conftest import write_export

SHIPPED = Path(__file__).resolve().parents[1] / 'models' / 'af_model.joblib'


def test_new_thresholds_follow_the_training_rules():
    scores = pd.DataFrame({'recording_id': list('abcdef'), 'af_label': [0, 0, 0, 1, 1, 1],
                           'balanced': [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
                           'sensitive': [0.1, 0.2, 0.6, 0.5, 0.8, 0.9]})
    thresholds = calibrate.new_thresholds(scores, recall=1.0)
    assert 0.3 < thresholds['balanced'] <= 0.7
    assert thresholds['sensitive'] == 0.5


def test_held_out_check_prefers_the_threshold_that_works_on_left_out_mice():
    scores = pd.DataFrame({'recording_id': list('abcdefgh'), 'animal': list('abcdefgh'),
                           'af_label': [0, 0, 0, 0, 1, 1, 1, 1],
                           'balanced': [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]})
    shipped_accuracy, retuned_accuracy = calibrate.held_out_check(scores, 'balanced', shipped=0.95)
    assert shipped_accuracy == 0.5 and retuned_accuracy > 0.8
    shipped_accuracy, retuned_accuracy = calibrate.held_out_check(scores, 'balanced', shipped=0.5)
    assert shipped_accuracy == 1.0 and retuned_accuracy <= 1.0


def test_calibration_changes_thresholds_but_not_the_model(tmp_path, monkeypatch, ecg):
    exports = tmp_path / 'exports'
    exports.mkdir()
    for i, irregular in enumerate([True, True, False, False]):
        x = ecg(seconds=45, irregular=irregular, seed=i)
        write_export(exports / f'mouse{i}_Export.txt', x, 0.6 * x)
    sheet = pd.DataFrame({'original_filename': [f'mouse{i}' for i in range(4)], 'animal_id': list('1234'),
                          'rhythm': ['AF', 'AF', 'Sinus rhythm', 'Sinus rhythm']})
    for column in prepare_dataset.METADATA_COLUMNS:
        sheet[column] = sheet.get(column, '')
    sheet.to_csv(tmp_path / 'meta.csv', index=False)
    dataset = tmp_path / 'dataset'
    monkeypatch.setattr(sys, 'argv', ['prepare_dataset.py', '--exports', str(exports), '--metadata',
                                      str(tmp_path / 'meta.csv'), '--lab', 'xy', '--out', str(dataset)])
    prepare_dataset.main()

    out = tmp_path / 'af_model_xy.joblib'
    monkeypatch.setattr(sys, 'argv', ['calibrate.py', '--dataset', str(dataset), '--lab', 'XY',
                                      '--model', str(SHIPPED), '--out', str(out), '--workers', '1', '--force'])
    calibrate.main()

    shipped, calibrated = joblib.load(SHIPPED), joblib.load(out)
    assert calibrated['features'] == shipped['features']
    assert joblib.hash(calibrated['pipeline']) == joblib.hash(shipped['pipeline'])
    assert calibrated['calibrated_on']['recordings'] == 4
    assert set(calibrated['thresholds']) == {'balanced', 'sensitive'}
    assert (tmp_path / 'af_model_xy.scores.csv').exists()


def test_new_labs_get_their_own_cohort_only_when_large_enough():
    rows = [('JJ', 'j1', 0), ('SF', 's1', 1), ('MS', 'm1', 0)]
    rows += [('BIG', f'b{i}', i % 2) for i in range(10)]
    rows += [('TINY', 't1', 0), ('TINY', 't2', 1)]
    recordings = pd.DataFrame(rows, columns=['lab', 'animal', 'af_label'])
    cohorts = assign_cohorts(recordings)
    assert list(cohorts[:3]) == ['jj', 'sf_ms', 'sf_ms']
    assert set(cohorts[recordings.lab == 'BIG']) == {'big'}
    assert set(cohorts[recordings.lab == 'TINY']) == {'sf_ms'}


def test_cache_extracts_only_recordings_it_does_not_have(tmp_path, monkeypatch):
    cache = tmp_path / 'windows.csv'
    pd.DataFrame({'recording_id': ['A', 'A'], 'window_idx': [0, 1]}).to_csv(cache, index=False)
    requested = []

    def fake_build(databank, recordings, workers, noise_step):
        requested.extend(recordings.recording_id)
        return pd.DataFrame({'recording_id': list(recordings.recording_id), 'window_idx': 0})

    monkeypatch.setattr(train, 'build_windows', fake_build)
    recordings = pd.DataFrame({'recording_id': ['A', 'B']})
    windows = train.cached_windows(tmp_path, recordings, cache, 1, True)
    assert requested == ['B']
    assert sorted(windows.recording_id) == ['A', 'A', 'B']
    assert sorted(pd.read_csv(cache).recording_id) == ['A', 'A', 'B']


def test_too_few_recordings_are_not_saved_without_force(tmp_path, monkeypatch):
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    pd.DataFrame({'recording_id': ['XY-001', 'XY-002'], 'lab': 'XY', 'file': ['a.txt', 'b.txt'],
                  'animal_id': ['1', '2'], 'af_label': [1, 0], 'used_in_model': 'yes'}).to_csv(dataset / 'recordings.csv', index=False)
    scored = iter([{'recording_id': 'XY-001', 'balanced': 0.9, 'sensitive': 0.9},
                   {'recording_id': 'XY-002', 'balanced': 0.1, 'sensitive': 0.2}])
    monkeypatch.setattr(calibrate, 'ProcessPoolExecutor', lambda workers: _Serial())
    monkeypatch.setattr(calibrate, 'score_recording', lambda job: next(scored))
    out = tmp_path / 'af_model_xy.joblib'
    monkeypatch.setattr(sys, 'argv', ['calibrate.py', '--dataset', str(dataset), '--model', str(SHIPPED),
                                      '--out', str(out)])
    try:
        calibrate.main()
    except SystemExit as stop:
        assert 'Not saved' in str(stop)
    assert not out.exists()


class _Serial:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, function, jobs):
        return map(function, jobs)
