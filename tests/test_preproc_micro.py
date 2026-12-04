"""Checks for preservation, sample coordinates, and complete validation reports."""
import csv
import io
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setting import Session, Event, load_config
import preproc_micro as micro


class MicroTests(unittest.TestCase):
    def test_prompt_polls_without_worker_input_hooks(self):
        stream = io.StringIO('keep\n')
        with patch('sys.stdin', stream), patch('sys.stdout', io.StringIO()), \
             patch('select.select', side_effect=[([], [], []), ([stream], [], [])]), \
             patch('matplotlib.pyplot.pause') as pause, \
             patch('builtins.input', side_effect=AssertionError('Do not invoke native input hooks')):
            self.assertEqual(micro._prompt('Decision: '), 'keep')
        pause.assert_called_once_with(.05)

    def test_prompt_preserves_enter_and_reports_closed_input(self):
        for text, expected in [('\n', ''), ('bad\r\n', 'bad'), ('', None)]:
            stream = io.StringIO(text)
            with patch('sys.stdin', stream), patch('sys.stdout', io.StringIO()), \
                 patch('select.select', return_value=([stream], [], [])):
                if expected is None:
                    with self.assertRaises(EOFError):
                        micro._prompt('Decision: ')
                else:
                    self.assertEqual(micro._prompt('Decision: '), expected)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = replace(load_config(), OUT_PATH=Path(self.tmp.name),
                              PARTICIPANT_ID='test', SESSION_ID='cut', DATA_PATH=Path(self.tmp.name))
        self.config.MICRO = deepcopy(self.config.MICRO)
        self.config.MICRO.update(files=['A.ncs', 'B.ncs'], review_all=False)
        fs = 20000.
        t = np.arange(20000) / fs
        x = np.array([np.sin(2*np.pi*20*t)+np.sin(2*np.pi*2000*t), np.zeros(len(t))])
        self.session = Session(Path(self.tmp.name), [x.copy(), x.copy()], fs,
                               ['A', 'B'], ['seeg', 'seeg'], np.array([0, 2000000]),
                               'recording_start', events=[Event(2.1, 0, 'event')])

    def test_report_exports_only_removals_without_figures(self):
        session = replace(self.session, metadata={
            'micro_branch': 'lfp', 'micro_quality_bads': ['B'],
            'channel_source_files': {'B': 'B.ncs'}})
        with patch('matplotlib.figure.Figure', side_effect=AssertionError('No figures')):
            result = micro.report_micro_preprocessing(session, self.config, original=self.session)
        path = Path(result.metadata['micro_channels_to_remove_csv'])
        with path.open() as stream:
            self.assertEqual(list(csv.DictReader(stream)),
                             [dict(channel='B', file='B.ncs', decision='to_remove')])
        self.assertEqual([p.name for p in path.parent.iterdir()], ['channels_to_remove.csv'])
        session.metadata['micro_quality_bads'] = []
        micro.report_micro_preprocessing(session, self.config)
        with path.open() as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])

    def test_lfp_preserves_input_and_gaps(self):
        self.config.MICRO['lfp_workflow'] = ['filter_lfp', 'resample_lfp']
        original = self.session.data[0].copy()
        result, _ = micro.run_lfp_preprocessing(self.config, self.session, save=False)
        np.testing.assert_array_equal(original, self.session.data[0])
        np.testing.assert_array_equal(result.segment_start_us, [0, 2000000])
        self.assertEqual(result.sfreq, 1000)
        self.assertEqual(result.data[0].shape, (2, 1000))
        self.assertEqual(result.events[0].segment, 1)
        self.assertEqual(result.events[0].sample, 100)
        self.assertLess(np.std(result.data[0][0, 200:-200]), .9)
        self.assertGreater(np.std(result.data[0][0, 200:-200]), .5)

    def test_spike_band_attenuates_low_frequency(self):
        result = micro.filter_spike_band(self.session, self.config)
        x = result.data[0][0, 1000:-1000]
        t = np.arange(1000,19000) / self.session.sfreq
        low = abs(np.mean(x*np.exp(-2j*np.pi*20*t)))
        high = abs(np.mean(x*np.exp(-2j*np.pi*2000*t)))
        self.assertLess(low, .01)
        self.assertGreater(high, .4)

    def test_quality_marks_but_does_not_remove(self):
        import matplotlib.pyplot as plt
        def select_channel(session, config, rows):
            review = micro._MicroQualityReview(session, config, rows)
            self.addCleanup(plt.close, review.fig)
            # Select B in the actual overview controller, rather than a terminal prompt.
            review._validate(None)  # Keep group A and advance to B.
            review._click(SimpleNamespace(button=1, inaxes=review.axes[0]))
            review._validate(None)
            return review.rows
        with patch.object(micro, '_review_micro_channels', side_effect=select_channel):
            reviewed = micro.assess_micro_quality(self.session, self.config)
        self.assertEqual(reviewed.channel_names, ['A','B'])
        self.assertEqual(reviewed.metadata['micro_quality_bads'], ['B'])
        with open(reviewed.metadata['micro_artifact_csv']) as stream:
            annotation = next(csv.DictReader(stream))
        self.assertEqual(annotation['annotation'], 'to_remove')
        self.assertEqual(annotation['channel'], 'B')
        reviewed.bad_channels = ['A']  # unrelated marks must not be removed
        result = micro.remove_bads(reviewed, self.config)
        self.assertEqual(result.channel_names, ['A'])
        np.testing.assert_array_equal(result.data[0][0], self.session.data[0][0])
        reused = micro.assess_micro_quality(self.session, self.config)
        self.assertEqual(reused.metadata['micro_quality_bads'], ['B'])

    def test_group_navigation_preserves_selection_and_shows_full_recording(self):
        import matplotlib.pyplot as plt
        session = replace(self.session, channel_names=['LA1', 'LAH1'])
        rows = [dict(channel=n, issues='', decision='keep') for n in session.channel_names]
        original = session.data[0].copy()
        review = micro._MicroQualityReview(session, self.config, rows)
        self.addCleanup(plt.close, review.fig)
        self.assertEqual([prefix for prefix, _ in review.groups], ['LA', 'LAH'])
        self.assertEqual(review.axes[0].get_xlim(), (0., 3.))
        traces = review.axes[0].lines
        self.assertEqual(len(traces), 2)
        self.assertLess(traces[0].get_xdata().max(), 1.)
        self.assertGreaterEqual(traces[1].get_xdata().min(), 2.)
        review._click(SimpleNamespace(button=1, inaxes=review.axes[0]))
        self.assertEqual(review.rows[0]['decision'], 'to_remove')
        self.assertEqual(rows[0]['decision'], 'keep')
        review._validate(None)
        self.assertFalse(review.accepted)
        self.assertEqual(review.group_index, 1)
        self.assertEqual(review.axes[0].get_xlim(), (0., 3.))
        review._previous(None)
        self.assertEqual(review.rows[0]['decision'], 'to_remove')
        review._click(SimpleNamespace(button=1, inaxes=review.axes[0]))
        self.assertEqual(review.rows[0]['decision'], 'keep')
        review._click(SimpleNamespace(button=3, inaxes=review.axes[0]))
        self.assertEqual(review.rows[0]['decision'], 'keep')
        review._validate(None)
        review._validate(None)
        self.assertTrue(review.accepted)
        np.testing.assert_array_equal(session.data[0], original)

    def test_channels_with_same_letters_share_one_group(self):
        import matplotlib.pyplot as plt
        session = replace(self.session, channel_names=['LA1', 'LA2'])
        rows = [dict(channel=n, issues='', decision='keep') for n in session.channel_names]
        review = micro._MicroQualityReview(session, self.config, rows)
        self.addCleanup(plt.close, review.fig)
        self.assertEqual(review.groups, [('LA', [0, 1])])
        self.assertEqual(len(review.axes), 2)
        review._click(SimpleNamespace(button=1, inaxes=review.axes[1]))
        review._validate(None)
        self.assertTrue(review.accepted)
        self.assertEqual([r['decision'] for r in review.rows], ['keep', 'to_remove'])

    def test_overview_retains_brief_extrema(self):
        signal = np.zeros(10000)
        signal[123], signal[4567], signal[-1] = 100., -200., 300.
        indices, values = micro._preview_extrema(signal, 0, len(signal), 200)
        self.assertTrue({123, 4567, 9999}.issubset(set(indices)))
        np.testing.assert_array_equal(values, signal[indices])
        self.assertTrue(np.all(np.diff(indices) >= 0))

    def test_closing_grid_without_save_does_not_publish_decisions(self):
        import matplotlib.pyplot as plt
        self.config.MICRO['review_all'] = True
        original_factory = micro._MicroQualityReview
        def closed_review(session, config, rows):
            review = original_factory(session, config, rows)
            review._click(SimpleNamespace(button=1, inaxes=review.axes[0]))
            review._cancel(None)
            return review
        with patch('matplotlib.pyplot.get_backend', return_value='macosx'), \
             patch('matplotlib.pyplot.show'), \
             patch.object(micro, '_MicroQualityReview', side_effect=closed_review):
            with self.assertRaisesRegex(RuntimeError, 'without saving'):
                micro.assess_micro_quality(self.session, self.config)
        self.assertFalse((micro._directory(self.config) / 'channel_quality.csv').exists())
        plt.close('all')

    def test_legacy_labels_reused_and_explicit_review_can_revise(self):
        path = micro._directory(self.config) / 'channel_quality.csv'
        micro._write_csv(path, ['channel', 'file', 'noise_mad_uv', 'flat_fraction',
                               'rail_fraction', 'issues', 'decision'],
                         [dict(channel='A', decision='bad'), dict(channel='B', decision='keep')])
        with patch.object(micro, '_review_micro_channels') as overview:
            result = micro.assess_micro_quality(self.session, self.config)
            overview.assert_not_called()
        self.assertEqual(result.metadata['micro_quality_bads'], ['A'])
        self.config.MICRO['review_again'] = True
        def revise(session, config, rows):
            rows[0]['decision'], rows[1]['decision'] = 'keep', 'to_remove'
            return rows
        with patch.object(micro, '_review_micro_channels', side_effect=revise):
            result = micro.assess_micro_quality(self.session, self.config)
        self.assertEqual(result.metadata['micro_quality_bads'], ['B'])
        with path.open() as stream:
            self.assertEqual([r['decision'] for r in csv.DictReader(stream)], ['keep', 'to_remove'])

    def test_validation_checks_all_files_before_raising(self):
        self.config.MICRO['files'] = ['bad.ncs','A.ncs','also_bad.ncs']
        one = replace(self.session, data=[x[:1] for x in self.session.data],
                      channel_names=['A'], channel_types=['seeg'])
        with patch.object(micro, 'load_ncs', side_effect=[ValueError('broken'), (one,self.config), OSError('missing')]) as loader:
            with self.assertRaisesRegex(ValueError, 'Validation completed'):
                micro.load_micro(self.config)
        self.assertEqual(loader.call_count, 3)
        path = micro._directory(self.config) / 'input_validation.csv'
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r['status'] for r in rows], ['error','ok','error'])
        self.assertIn('broken', rows[0]['message'])

    def test_removal_annotations_cover_all_original_samples_and_preserve_intervals(self):
        session = replace(self.session, metadata={'micro_quality_bads': ['A'],
                          'channel_source_files': {'A': 'A.ncs'}})
        path = micro._directory(self.config) / 'artifact_annotations.csv'
        interval = dict(recording='cut', channel='B', file='B.ncs', start_sample=19990,
                        end_sample=20010, annotation='technical', original_sfreq=20000.)
        micro._write_csv(path, micro._MICRO_ARTIFACT_FIELDS, [interval])
        result = micro.annotate_micro_artifacts(session, self.config)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['annotation'], 'technical')
        removal = rows[1]
        self.assertEqual(removal['channel'], 'A')
        self.assertEqual(removal['annotation'], 'to_remove')
        self.assertEqual((int(removal['start_sample']), int(removal['end_sample'])), (0, 40000))
        self.assertEqual(removal['file'], 'A.ncs')
        self.assertEqual(float(removal['original_sfreq']), 20000.)
        np.testing.assert_array_equal(result.data[0], self.session.data[0])
        # Running the second branch must not duplicate removal annotations.
        micro.annotate_micro_artifacts(result, self.config)
        with path.open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)
        # Deselecting a channel removes only its whole-recording removal row.
        result.metadata['micro_quality_bads'] = []
        micro.annotate_micro_artifacts(result, self.config)
        with path.open() as stream:
            remaining = list(csv.DictReader(stream))
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]['annotation'], 'technical')

    def test_both_branches_save_with_one_review_and_no_terminal_prompts(self):
        self.config.MICRO['review_all'] = True
        def select(session, config, rows):
            rows[1]['decision'] = 'to_remove'
            return rows
        with patch.object(micro, '_review_micro_channels', side_effect=select) as overview, \
             patch.object(micro, '_prompt', side_effect=AssertionError('No terminal review')), \
             patch('builtins.input', side_effect=AssertionError('No terminal review')):
            lfp, _ = micro.run_lfp_preprocessing(self.config, self.session)
            spike, _ = micro.run_single_unit_preprocessing(self.config, self.session)
            self.assertEqual(overview.call_count, 1)
        self.assertEqual(lfp.sfreq, 1000.)
        self.assertEqual(spike.sfreq, self.session.sfreq)
        for result in (lfp, spike):
            self.assertEqual(result.metadata['micro_quality_bads'], ['B'])
            with open(result.metadata['micro_artifact_csv']) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['annotation'], 'to_remove')
            self.assertEqual(rows[0]['channel'], 'B')
            self.assertEqual(int(rows[0]['end_sample']), 40000)
        for branch in ('lfp', 'spike'):
            directory = micro._directory(self.config, branch)
            self.assertEqual({p.name for p in directory.iterdir()},
                             {'neural.npz', 'info.json', 'channels_to_remove.csv'})
            with (directory / 'channels_to_remove.csv').open() as stream:
                self.assertEqual([r['channel'] for r in csv.DictReader(stream)], ['B'])
        self.assertTrue(list(Path(self.tmp.name).glob('micro/lfp/sub-*/ses-*/neural.npz')))
        self.assertTrue(list(Path(self.tmp.name).glob('micro/spike/sub-*/ses-*/neural.npz')))

    def test_reject_annotation_after_filtering_and_invalid_workflow(self):
        self.config.MICRO['lfp_workflow'] = ['filter_lfp', 'annotate_micro_artifacts']
        with self.assertRaisesRegex(ValueError, 'Review and annotate'):
            micro.run_lfp_preprocessing(self.config, self.session, save=False)
        self.config.MICRO['spike_workflow'] = ['resample_lfp']
        with self.assertRaises(ValueError):
            micro.run_single_unit_preprocessing(self.config, self.session, save=False)


if __name__ == '__main__':
    unittest.main()
