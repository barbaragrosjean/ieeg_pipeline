"""Conservative microwire preprocessing; parameters come from config.MICRO.

Sessions retain microvolts and acquisition gaps. Artifact coordinates are
zero-based acquired-sample indices (gaps do not add samples), end exclusive.
"""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import csv

import numpy as np
from setting import load_ncs, output_directory, save_data


def _disk_array(shape):
    """Temporary disk-backed float64 array; removed when its last view is freed."""
    import tempfile
    import weakref
    handle = tempfile.NamedTemporaryFile(prefix='micro-', suffix='.npy', delete=False)
    path = Path(handle.name)
    handle.close()
    array = np.lib.format.open_memmap(path, mode='w+', dtype='float64', shape=shape)
    weakref.finalize(array, path.unlink, missing_ok=True)
    return array


def _channelwise(session, operation):
    """Limit intermediate filtering allocations to one channel at a time."""
    arrays = []
    for segment in session.data:
        first = operation(segment[0])
        result = _disk_array((segment.shape[0], len(first)))
        result[0] = first
        del first
        for index in range(1, segment.shape[0]):
            result[index] = operation(segment[index])
        result.flush()
        arrays.append(result)
    return arrays


def _settings(config):
    return config.MICRO


def _directory(config, kind='review'):
    current = replace(config, OUT_PATH=Path(config.OUT_PATH) / 'micro' / kind)
    return output_directory(None, current)


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_micro_recording(config):
    """Check every selected file; write diagnostics before returning loaded channels.

    Readable channels remain available for inspection. load_micro refuses to
    assemble an incomplete or misaligned recording, after all files are checked.
    """
    options = _settings(config)
    root = Path(options.get('data_path') or config.DATA_PATH).expanduser()
    if not root.is_absolute():
        root = Path(config.PROJECT_PATH) / root
    files = options.get('files', [])
    if not files:
        raise ValueError('Set MICRO[files] explicitly; do not mix micro and macro files')
    rows, channels = [], []
    reference = None
    seen = set()
    for filename in files:
        path = root / filename
        name = options.get('channel_map', {}).get(Path(filename).name, path.stem)
        try:
            if name in seen:
                raise ValueError(f'Duplicate channel name: {name}')
            seen.add(name)
            current = replace(config, DATA_PATH=path.parent, NCS_FILES=[path.name],
                              NCS_CHANNEL_MAP={path.name: name}, CHANNEL_TYPE_OVERRIDES={})
            session, _ = load_ncs(current)
            if not session.data or any(x.shape[1] == 0 for x in session.data):
                raise ValueError('Empty recording')
            if any(not np.isfinite(channel).all() for x in session.data for channel in x):
                raise ValueError('Nonfinite samples; repair explicitly before filtering')
            expected = options.get('expected_sfreq')
            if expected is not None and not np.isclose(session.sfreq, expected):
                raise ValueError(f'Expected {expected} Hz, found {session.sfreq} Hz')
            if reference is None:
                reference = session
            elif (session.sfreq != reference.sfreq
                  or not np.array_equal(session.segment_start_us, reference.segment_start_us)
                  or [x.shape[1] for x in session.data] != [x.shape[1] for x in reference.data]):
                raise ValueError('Sampling rate, timestamps or segment lengths differ from first valid channel')
            session.channel_names = [name]
            stored = []
            for segment in session.data:
                array = _disk_array(segment.shape)
                array[:] = segment
                array.flush()
                stored.append(array)
            session.data = stored
            channels.append(session)
            rows.append(dict(file=str(path), channel=name, status='ok', message=''))
        except Exception as exc:  # Complete the inventory even when a reader fails.
            rows.append(dict(file=str(path), channel=name, status='error',
                             message=f'{type(exc).__name__}: {exc}'))
            print(f'{path.name}: {exc}')
    report = _directory(config) / 'input_validation.csv'
    _write_csv(report, ['file', 'channel', 'status', 'message'], rows)
    return rows, channels


def load_micro(config):
    """Load one explicitly selected, synchronized NCS microwire recording."""
    rows, channels = validate_micro_recording(config)
    if any(row['status'] == 'error' for row in rows):
        raise ValueError(f'Validation completed; review {_directory(config) / "input_validation.csv"}')
    first = channels[0]
    metadata = deepcopy(first.metadata)
    metadata['channel_source_files'] = {s.channel_names[0]: s.source_files[0] for s in channels}
    metadata['micro_original_sfreq'] = first.sfreq
    metadata['micro_original_segment_sizes'] = [x.shape[1] for x in first.data]
    arrays = []
    for i, segment in enumerate(first.data):
        array = _disk_array((len(channels), segment.shape[1]))
        for index, channel in enumerate(channels):
            array[index] = channel.data[i][0]
        array.flush()
        arrays.append(array)
    result = replace(first, data=arrays,
                     channel_names=[s.channel_names[0] for s in channels],
                     channel_types=[s.channel_types[0] for s in channels],
                     source_files=list(dict.fromkeys(f for s in channels for f in s.source_files)),
                     headers=[s.headers[0] for s in channels], metadata=metadata)
    return result, config


def _show_channel(session, config, index, problematic=False):
    """One navigable window; x coordinates remain original sample indices."""
    import matplotlib.pyplot as plt
    options = _settings(config)
    if 'agg' == plt.get_backend().lower() or 'inline' in plt.get_backend().lower():
        raise RuntimeError('Interactive review needs a GUI backend, e.g. %matplotlib qt')
    fig = plt.figure('Microwire review', figsize=tuple(options['figure_size']))
    fig.clear()
    ax = fig.add_subplot(111)
    offset = 0
    for segment in session.data:
        stride = max(1, int(np.ceil(segment.shape[1] / options['preview_points'])))
        samples = np.arange(0, segment.shape[1], stride)
        ax.plot(offset + samples, segment[index, samples],
                color='red' if problematic else 'black', linewidth=.5)
        offset += segment.shape[1]
    ax.set(xlabel='Original acquired sample index (gaps excluded)', ylabel='Voltage (µV)',
           title=session.channel_names[index])
    ax.set_xlim(0, min(offset, options['review_window_s'] * session.sfreq))
    fig.tight_layout()
    plt.show(block=False)
    plt.pause(.1)
    return fig, ax


def _prompt(message):
    """Keep terminal input and GUI event handling on the main thread.

    Calling input() on a worker can invoke macOS's native GUI input hook
    on that worker and terminate Python. Poll stdin instead.
    """
    import select
    import sys
    import matplotlib.pyplot as plt
    if sys.platform == 'win32':  # select() on Windows accepts sockets only.
        return input(message)
    print(message, end='', flush=True)
    while True:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], .05)
        except (OSError, ValueError, TypeError):
            # Notebook input streams may not expose a selectable descriptor.
            return input()
        if ready:
            answer = sys.stdin.readline()
            if not answer:
                raise EOFError('Input closed during microwire review')
            return answer.rstrip('\r\n')
        plt.pause(.05)


def _preview_extrema(signal, left, right, limit):
    """Reduce drawing cost while retaining each display bin's min/max samples."""
    values = signal[left:right]
    if len(values) <= limit:
        return np.arange(left, right), values
    width = int(np.ceil(len(values) / max(1, limit // 2)))
    count = len(values) // width
    blocks = values[:count * width].reshape(count, width)
    starts = np.arange(count) * width
    indices = np.sort(np.column_stack((starts + blocks.argmin(axis=1),
                                       starts + blocks.argmax(axis=1))), axis=1).ravel()
    tail = values[count * width:]
    if len(tail):
        indices = np.r_[indices, count * width + np.sort([tail.argmin(), tail.argmax()])]
    return left + indices, values[indices]


class _MicroQualityReview:
    """Review complete recordings one electrode-prefix group at a time."""

    def __init__(self, session, config, rows):
        import re
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button
        self.session = session
        self.config = config
        self.rows = deepcopy(rows)
        self.accepted = False
        grouped = {}
        for index, row in enumerate(rows):
            match = re.match(r'[A-Za-z]+', row['channel'])
            prefix = match.group() if match else row['channel'].rstrip('0123456789')
            grouped.setdefault(prefix, []).append(index)
        self.groups = list(grouped.items())
        self.group_index = 0
        self.duration = max(start + data.shape[1] / session.sfreq
                            for start, data in zip(session.segment_onsets, session.data))
        self.fig = plt.figure(num='Microwire channel selection', figsize=(14, 9))
        self.axes = []
        self.status = self.fig.text(.08, .045, '')
        self.previous_button = Button(self.fig.add_axes([.49, .025, .13, .045]), 'Previous group')
        self.next_button = Button(self.fig.add_axes([.65, .025, .2, .045]), 'Validate and next')
        self.cancel_button = Button(self.fig.add_axes([.88, .025, .09, .045]), 'Cancel')
        self.previous_button.on_clicked(self._previous)
        self.next_button.on_clicked(self._validate)
        self.cancel_button.on_clicked(self._cancel)
        self.fig.canvas.mpl_connect('button_press_event', self._click)
        self._draw_group()

    def _style(self, index):
        row, ax = self.rows[index], self.index_axes[index]
        removed = row['decision'] in ('bad', 'to_remove')
        color = 'crimson' if removed else ('darkorange' if row['issues'] else 'black')
        ax.set_facecolor('#ffe5e5' if removed else ('#fff5df' if row['issues'] else 'white'))
        ax.set_title(row['channel'] + (' [to_remove]' if removed else ''),
                     color=color, fontsize=9, loc='left', pad=2)
        for line in ax.lines:
            if line.get_gid() == 'micro_trace':
                line.set_color(color)

    def _draw_group(self):
        for ax in self.axes:
            ax.remove()
        prefix, indices = self.groups[self.group_index]
        grid = self.fig.add_gridspec(len(indices), 1, left=.08, right=.98,
                                      bottom=.14, top=.88, hspace=.65)
        self.axes = []
        self.index_axes = {}
        self.channel_axes = {}
        limit = max(200, int(_settings(self.config)['preview_points'] /
                             (len(indices) * len(self.session.data))))
        for position, index in enumerate(indices):
            ax = self.fig.add_subplot(grid[position, 0],
                                       sharex=self.axes[0] if self.axes else None)
            self.axes.append(ax)
            self.index_axes[index] = ax
            self.channel_axes[ax] = index
            for onset, segment in zip(self.session.segment_onsets, self.session.data):
                samples, voltage = _preview_extrema(segment[index], 0, segment.shape[1], limit)
                ax.plot(onset + samples / self.session.sfreq, voltage,
                        linewidth=.45, gid='micro_trace')
            ax.set_xlim(0, self.duration)
            ax.set_ylabel('µV', fontsize=8)
            ax.tick_params(labelsize=8, labelbottom=position == len(indices) - 1)
            self._style(index)
        self.axes[-1].set_xlabel('Time from recording start (s)')
        self.fig.suptitle(f'{self.config.PARTICIPANT_ID} / {self.config.SESSION_ID} — '
                          f'{prefix}: group {self.group_index + 1}/{len(self.groups)}\n'
                          'Full recording. Click a channel to toggle to_remove; validate to continue.\n'
                          'Red = to_remove; amber = automatic flag only. Individual voltage scales.',
                          fontsize=11)
        last = self.group_index == len(self.groups) - 1
        self.next_button.label.set_text('Validate and finish' if last else 'Validate and next')
        self.previous_button.set_active(self.group_index > 0)
        self.status.set_text(f"{sum(r['decision'] in ('bad', 'to_remove') for r in self.rows)} "
                             'channels labeled to_remove')
        self.fig.canvas.draw_idle()

    def _click(self, event):
        if event.button != 1 or event.inaxes not in self.channel_axes:
            return
        toolbar = getattr(self.fig.canvas.manager, 'toolbar', None)
        if toolbar is not None and toolbar.mode:
            return
        index = self.channel_axes[event.inaxes]
        row = self.rows[index]
        row['decision'] = 'keep' if row['decision'] in ('bad', 'to_remove') else 'to_remove'
        self._style(index)
        self.status.set_text(f"{row['channel']}: {row['decision']} — "
                             f"{row['issues'] or 'no automatic flags'}")
        self.fig.canvas.draw_idle()

    def _validate(self, _):
        import matplotlib.pyplot as plt
        if self.group_index == len(self.groups) - 1:
            self.accepted = True
            plt.close(self.fig)
        else:
            self.group_index += 1
            self._draw_group()

    def _previous(self, _):
        if self.group_index > 0:
            self.group_index -= 1
            self._draw_group()

    def _cancel(self, _):
        import matplotlib.pyplot as plt
        plt.close(self.fig)


def _review_micro_channels(session, config, rows):
    import matplotlib.pyplot as plt
    if plt.get_backend().lower() == 'agg' or 'inline' in plt.get_backend().lower():
        raise RuntimeError('Microwire review needs a GUI backend; run from a terminal or use %matplotlib qt')
    review = _MicroQualityReview(session, config, rows)
    try:
        plt.show(block=True)
        if not review.accepted:
            raise RuntimeError('Channel review closed without saving; preprocessing stopped')
        return review.rows
    finally:
        plt.close(review.fig)


def assess_micro_quality(session, config):
    """Review full recordings by electrode prefix and record removal annotations.

    High amplitude and epileptic transients alone never mark a channel bad.
    Existing decisions are reused unless MICRO[review_again] is true.
    """
    options = _settings(config)
    path = _directory(config) / 'channel_quality.csv'
    fields = ['channel', 'file', 'noise_mad_uv', 'flat_fraction', 'rail_fraction',
              'issues', 'decision']
    rows = []
    if path.exists():
        with path.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if [r['channel'] for r in rows] != session.channel_names:
            raise ValueError('Saved quality review does not match this channel selection')
    else:
        print(f'Assessing technical quality for {len(session.channel_names)} microwires...', flush=True)
        for index, name in enumerate(session.channel_names):
            x = (session.data[0][index] if len(session.data) == 1 else
                 np.concatenate([s[index] for s in session.data]))
            noise = np.median(np.abs(x - np.median(x))) / .6745
            differences = np.concatenate([np.diff(s[index]) for s in session.data])
            flat = np.mean(differences == 0) if len(differences) else 1.
            rail = max(np.mean(x == x.min()), np.mean(x == x.max()))
            issues = []
            if flat >= options['flat_fraction']:
                issues.append('flat/repeated samples')
            if rail >= options['rail_fraction']:
                issues.append('possible clipping; inspect acquisition range')
            if options['noise_mad_uv'] is not None and noise > options['noise_mad_uv']:
                issues.append('high robust amplitude; may be physiological')
            row = dict(channel=name, file=session.metadata.get('channel_source_files', {}).get(name, ''),
                       noise_mad_uv=noise, flat_fraction=flat, rail_fraction=rail,
                       issues='; '.join(issues), decision='keep')
            rows.append(row)
    if (not path.exists() and (options['review_all'] or any(r['issues'] for r in rows))) or options.get('review_again', False):
        rows = _review_micro_channels(session, config, rows)
    if not path.exists() or options.get('review_again', False):
        _write_csv(path, fields, rows)
    result = replace(session, metadata=deepcopy(session.metadata))
    result.metadata['micro_quality_bads'] = [r['channel'] for r in rows if r['decision'] in ('bad', 'to_remove')]
    result.metadata['micro_quality_csv'] = str(path)
    return _sync_micro_removal_annotations(result, config)


_MICRO_ARTIFACT_FIELDS = ['recording', 'channel', 'file', 'start_sample', 'end_sample',
                          'annotation', 'original_sfreq']


def _sync_micro_removal_annotations(session, config):
    """Persist whole-channel selections while preserving existing interval labels.

    Full-channel removals span all original acquired samples, end exclusive;
    timestamp gaps do not count as acquired samples.
    """
    if session.sfreq != session.native_sfreq:
        raise ValueError('Annotate original samples before resampling')
    path = _directory(config) / 'artifact_annotations.csv'
    count = sum(x.shape[1] for x in session.data)
    rows = []
    fields = list(_MICRO_ARTIFACT_FIELDS)
    if path.exists():
        with path.open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            fields.extend(key for key in reader.fieldnames or [] if key not in fields)
            for row in reader:
                managed = (row.get('annotation') == 'to_remove'
                           and row.get('channel') in session.channel_names
                           and row.get('recording') == str(config.SESSION_ID)
                           and row.get('start_sample') == '0'
                           and row.get('end_sample') == str(count))
                if not managed:
                    rows.append(row)
    bads = set(session.metadata.get('micro_quality_bads', []))
    for name in session.channel_names:
        if name in bads:
            rows.append(dict(recording=config.SESSION_ID, channel=name,
                             file=session.metadata.get('channel_source_files', {}).get(name, ''),
                             start_sample=0, end_sample=count, annotation='to_remove',
                             original_sfreq=session.native_sfreq))
    _write_csv(path, fields, rows)
    result = replace(session, metadata=deepcopy(session.metadata))
    result.metadata['micro_artifact_csv'] = str(path)
    return result


def annotate_micro_artifacts(session, config):
    """Save the validated grouped review as full-recording to_remove labels.

    No additional terminal prompts. Review first if this stage is run alone.
    """
    if 'micro_quality_bads' not in session.metadata:
        session = assess_micro_quality(session, config)
    return _sync_micro_removal_annotations(session, config)


def remove_bads(session, config):
    """Remove only channels explicitly marked bad by assess_micro_quality."""
    bads = set(session.metadata.get('micro_quality_bads', []))
    keep = [i for i, name in enumerate(session.channel_names) if name not in bads]
    if not keep:
        raise ValueError('Quality decisions would remove every channel')
    arrays = []
    for segment in session.data:
        array = _disk_array((len(keep), segment.shape[1]))
        for index, source in enumerate(keep):
            array[index] = segment[source]
        arrays.append(array)
    return replace(session, data=arrays,
                   channel_names=[session.channel_names[i] for i in keep],
                   channel_types=[session.channel_types[i] for i in keep],
                   bad_channels=[n for n in session.bad_channels if n not in bads],
                   channel_positions={n: p for n, p in session.channel_positions.items() if n not in bads},
                   metadata={**deepcopy(session.metadata), 'micro_removed_channels': sorted(bads)})


def reference_micro(session, config):
    """Retain acquisition reference, or explicitly subtract reference channels.

    Each configured group lists target channels and reference channels. Known
    quality bads cannot contribute. No implicit grouping or bipolar pairs.
    """
    options = _settings(config)
    mode = options['reference']
    if mode == 'acquisition':
        return session
    if mode not in ('median', 'average'):
        raise ValueError('MICRO reference must be acquisition, median or average')
    groups = options['reference_groups']
    if not groups:
        raise ValueError('Additional referencing requires explicit reference_groups')
    data = []
    for segment in session.data:
        array = _disk_array(segment.shape)
        for index in range(segment.shape[0]):
            array[index] = segment[index]
        data.append(array)
    used = set()
    bads = set(session.metadata.get('micro_quality_bads', []))
    for group in groups:
        targets = group['channels']
        if used.intersection(targets):
            raise ValueError('Reference target groups must not overlap')
        used.update(targets)
        refs = [n for n in group['references'] if n not in bads]
        if not refs:
            raise ValueError('No usable reference channels in group')
        target_indices = [session.channel_names.index(n) for n in targets]
        ref_indices = [session.channel_names.index(n) for n in refs]
        operation = np.median if mode == 'median' else np.mean
        for original, result in zip(session.data, data):
            for start in range(0, original.shape[1], options['chunk_samples']):
                stop = start + options['chunk_samples']
                reference = operation(original[ref_indices, start:stop], axis=0)
                for index in target_indices:
                    result[index, start:stop] -= reference
    return replace(session, data=data)


def _filter(session, low, high, order):
    from scipy import signal
    if low is None and high is None:
        return session
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError('Filter order must be a positive integer')
    cutoffs = [v for v in (low, high) if v is not None]
    if any(not np.isfinite(v) or not 0 < v < session.sfreq / 2 for v in cutoffs):
        raise ValueError('Filter cutoffs must be positive and below Nyquist')
    if low is not None and high is not None and low >= high:
        raise ValueError('High-pass cutoff must be below low-pass cutoff')
    kind = 'bandpass' if len(cutoffs) == 2 else ('highpass' if low is not None else 'lowpass')
    sos = signal.butter(order, cutoffs if len(cutoffs) == 2 else cutoffs[0],
                        btype=kind, fs=session.sfreq, output='sos')
    if any(not np.isfinite(channel).all() for x in session.data for channel in x):
        raise ValueError('Nonfinite samples cannot be filtered')
    return replace(session, data=_channelwise(session, lambda x: signal.sosfiltfilt(sos, x)))


def filter_lfp(session, config):
    options = _settings(config)
    return _filter(session, options['lfp_high_pass_hz'], options['lfp_low_pass_hz'], options['filter_order'])


def filter_spike_band(session, config):
    options = _settings(config)
    return _filter(session, options['spike_high_pass_hz'], options['spike_low_pass_hz'], options['filter_order'])


def remove_micro_line_noise(session, config):
    """Optional Butterworth bandstops; no frequencies removed by default."""
    from scipy import signal
    options = _settings(config)
    for center in options['notch_hz']:
        width = options['notch_width_hz']
        if not np.isfinite(width) or width <= 0 or not 0 < center-width/2 < center+width/2 < session.sfreq/2:
            raise ValueError('Invalid notch band')
        sos = signal.butter(options['filter_order'], [center-width/2, center+width/2],
                            btype='bandstop', fs=session.sfreq, output='sos')
        session = replace(session, data=_channelwise(session, lambda x: signal.sosfiltfilt(sos, x)))
    return session


def resample_lfp(session, config):
    from scipy import signal
    options = _settings(config)
    target = options['lfp_sfreq']
    if target is None or target == session.sfreq:
        return session
    high = options['lfp_low_pass_hz']
    if not np.isfinite(target) or target <= 0 or high is None or target <= 2 * high:
        raise ValueError('LFP output rate must exceed twice the configured low-pass cutoff')
    ratio = (Fraction(str(target)) / Fraction(str(session.sfreq))).limit_denominator(10000)
    rate = session.sfreq * ratio.numerator / ratio.denominator
    if not np.isclose(rate, target, rtol=1e-10, atol=0):
        raise ValueError('Cannot represent requested resampling ratio')
    result = replace(session,
                     data=_channelwise(session, lambda x: signal.resample_poly(
                         x, ratio.numerator, ratio.denominator, padtype='line')),
                     sfreq=rate, events=deepcopy(session.events))
    result.map_events()
    return result


def report_micro_preprocessing(session, config, original=None):
    """Export only explicit removal decisions; never create preview figures."""
    path = _directory(config, session.metadata['micro_branch']) / 'channels_to_remove.csv'
    bads = set(session.metadata.get('micro_quality_bads', []))
    sources = session.metadata.get('channel_source_files', {})
    _write_csv(path, ['channel', 'file', 'decision'],
               [dict(channel=name, file=sources.get(name, ''), decision='to_remove')
                for name in sorted(bads)])
    result = replace(session, metadata=deepcopy(session.metadata))
    result.metadata['micro_channels_to_remove_csv'] = str(path)
    return result


def _run(config, session, branch, save):
    options = _settings(config)
    handlers = {f.__name__: f for f in (assess_micro_quality, annotate_micro_artifacts,
                remove_bads, reference_micro, filter_lfp, filter_spike_band,
                remove_micro_line_noise, resample_lfp, report_micro_preprocessing)}
    steps = list(options[branch + '_workflow'])
    allowed = set(handlers) - ({'filter_spike_band'} if branch == 'lfp' else {'filter_lfp', 'resample_lfp'})
    if any(step not in allowed for step in steps) or len(steps) != len(set(steps)):
        raise ValueError('Unknown, repeated or incompatible microwire workflow step')
    for review in ('assess_micro_quality', 'annotate_micro_artifacts'):
        if review in steps and any(s in steps[:steps.index(review)] for s in
                                  ('filter_lfp', 'filter_spike_band', 'resample_lfp', 'reference_micro',
                                   'remove_micro_line_noise', 'remove_bads')):
            raise ValueError('Review and annotate original data before signal processing')
    if 'resample_lfp' in steps and ('filter_lfp' not in steps or steps.index('filter_lfp') > steps.index('resample_lfp')):
        raise ValueError('filter_lfp must precede resample_lfp')
    if session is None:
        session, _ = load_micro(config)
    result = replace(session, metadata=deepcopy(session.metadata), events=deepcopy(session.events))
    import hashlib
    result.metadata.update(micro_branch=branch, micro_parameters=deepcopy(options),
                           micro_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination_config = replace(config, OUT_PATH=Path(config.OUT_PATH) / 'micro' / branch)
    destination = output_directory(result, destination_config)
    if save and any((destination / n).exists() for n in ('neural.npz', 'info.json')):
        raise FileExistsError(f'Output already exists in {destination}')
    outputs = []
    for step in steps:
        input_rate = result.sfreq
        result = (report_micro_preprocessing(result, config, original=session)
                  if step == 'report_micro_preprocessing' else handlers[step](result, config))
        result.metadata.setdefault('processing_history', []).append({
            'step': step, 'input_FS': input_rate, 'output_FS': result.sfreq})
        result.metadata.setdefault('preprocessing_steps', []).append(step)
        outputs.append(step)
    if save:
        save_data(result, destination_config)
    return result, outputs


def run_lfp_preprocessing(config, session=None, *, save=True):
    """Execute MICRO[lfp_workflow], preserving the original input Session."""
    return _run(config, session, 'lfp', save)


def run_single_unit_preprocessing(config, session=None, *, save=True):
    """Execute MICRO[spike_workflow]; no spike detection or sorting."""
    return _run(config, session, 'spike', save)
