"""Synthetic regression checks; no participant recordings required."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
import numpy as np
from setting import Session, Event, load_config, save_data
from preproc import broadband, epoch, power, reject_bad_epochs, crop_normalize, run_preprocess


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = replace(load_config(), PROJECT_PATH=Path(self.tmp.name),
                              OUT_PATH=Path(self.tmp.name), PARTICIPANT_ID='01', SESSION_ID='01',
                              EVENT_ID={'stim': 1}, EPOCH_TMIN=-.2, EPOCH_TMAX=.4,
                              EPOCH_PADDING=.7, FREQ_BAND_DICT={'alpha': [9, 10, 11], 'gamma': [35, 40, 45]},
                              FREQ_BAND=['alpha', 'gamma'])
        t = np.arange(4000) / 200
        self.session = Session(Path('.'), [np.stack([np.sin(2*np.pi*10*t), np.sin(2*np.pi*40*t)])],
                               200, ['A1', 'A2'], ['seeg', 'seeg'], np.array([0]), 'recording_start',
                               events=[Event(.1, 0, 'stim', 1), Event(5, 0, 'stim', 1),
                                       Event(10, 0, 'stim', 1), Event(10.8, .1, 'BAD seizure')])

    def test_independent_bands_and_identity(self):
        original = self.session.data[0].copy()
        np.testing.assert_array_equal(broadband(self.session, self.config).bands['broadband'][0], original)
        result = broadband(self.session, replace(self.config, SIGNAL_BANDS=['alpha', 'gamma']))
        a, g = result.bands['alpha'][0][:, 500:-500], result.bands['gamma'][0][:, 500:-500]
        self.assertGreater(np.std(a[0]), 100*np.std(a[1]))
        self.assertGreater(np.std(g[1]), 100*np.std(g[0]))
        np.testing.assert_array_equal(self.session.data[0], original)

    def test_epoch_reject_crop_and_ids(self):
        result = epoch(self.session, self.config)
        self.assertEqual([x['trial_id'] for x in result.trials], [1, 2])
        self.assertEqual(result.drop_log[0]['trial_id'], 0)
        result = reject_bad_epochs(result, self.config)
        self.assertEqual([x['trial_id'] for x in result.trials], [1])
        result = crop_normalize(result, self.config)
        self.assertEqual(result.bands['broadband'].shape, (1, 2, 121))
        np.testing.assert_allclose(result.bands['broadband'][0], self.session.data[0][:, 960:1081])

    def test_power_padding_and_reference(self):
        from mne.time_frequency import tfr_array_morlet
        result = reject_bad_epochs(epoch(self.session, self.config), self.config)
        transformed = power(result, self.config)
        expected = tfr_array_morlet(result.bands['broadband'], 200, [9, 10, 11],
                                   n_cycles=7, zero_mean=True, output='power', verbose=False).mean(axis=2)
        np.testing.assert_allclose(transformed.bands['alpha'], expected)
        cropped = crop_normalize(transformed, self.config)
        self.assertGreater(cropped.bands['alpha'][0, 0].mean(), 100*cropped.bands['alpha'][0, 1].mean())
        with self.assertRaisesRegex(ValueError, 'padding'):
            power(epoch(self.session, replace(self.config, EPOCH_PADDING=0)), self.config)

    def test_normalize_and_files(self):
        cfg = replace(self.config, preproc_pipeline=['epoch', 'reject_bad_epochs', 'power', 'crop_normalize'],
                      NORMALIZATION='db', BASELINE=(-.2, 0))
        result, outputs = run_preprocess(cfg, self.session)
        folder = Path(self.tmp.name) / 'sub-01' / 'ses-01'
        self.assertEqual({x.name for x in folder.iterdir()}, {'neural_alpha.npz', 'neural_gamma.npz', 'info.json'})
        info = json.loads((folder/'info.json').read_text())
        self.assertEqual(info['preprocessing_steps'], cfg.preproc_pipeline)
        self.assertEqual(info['trials'][0]['trial_id'], 1)
        self.assertEqual(info['units'], 'dB')
        self.assertEqual(len(info['time']), 121)
        with np.load(folder/'neural_alpha.npz', allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['epochs'], result.bands['alpha'])
        with self.assertRaises(FileExistsError):
            save_data(result, cfg)
        self.assertEqual(len(outputs), 4)

    def test_review_csv_and_gaps(self):
        cfg = replace(self.config, BAD_EPOCHS_CSV='review.csv')
        (Path(self.tmp.name)/'review.csv').write_text('trial_id,criterion\n1,reviewed\n')
        clean = replace(self.session, events=self.session.events[:3])
        result = reject_bad_epochs(epoch(clean, cfg), cfg)
        self.assertEqual(result.trials[0]['trial_id'], 2)
        gap = replace(clean, data=[clean.data[0][:, :1000], clean.data[0][:, :1000]],
                      segment_start_us=np.array([0, 10_000_000]), segment_duration_s=[5, 5],
                      events=[Event(3, 0, 'stim', 1), Event(7, 0, 'stim', 1), Event(10.1, 0, 'stim', 1)])
        result = epoch(gap, cfg)
        self.assertEqual([x['trial_id'] for x in result.trials], [0])
        self.assertEqual(len(result.drop_log), 2)

if __name__ == '__main__':
    unittest.main()
