"""Preprocessing functions and an explicitly configured pipeline runner."""
from dataclasses import replace
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import csv
import re

import numpy as np
from setting import load_data, save_data, output_directory, attach_coordinates

def bipolar_reference(session, config):
    """Return a new bipolar Session plus its source-contact mapping.

    V_(A1-A2)(t) = V_A2(t) - V_A1(t), matching MATLAB diff(data, 1, 1).
    Pair only numeric neighbors within an identical letter prefix. For example,
    A1/A2 is valid; A2/A4 and A8/B1 are not. Input order is irrelevant.
    Configured non-SEEG/ECoG auxiliary channels are not paired.
    A bipolar pair is flagged bad if either original contact is flagged bad.
    """
    electrodes = {}
    for index, name in enumerate(session.channel_names):
        match = re.fullmatch(r'([A-Za-z]+)(\d+)', name)
        if (match is None or config.CHANNEL_TYPE_OVERRIDES.get(name, session.channel_types[index])
                not in ('seeg', 'ecog')):
            continue
        prefix, number = match.group(1), int(match.group(2))
        contacts = electrodes.setdefault(prefix, {})
        if number in contacts:
            raise ValueError(f'Ambiguous contact number for {name}; check duplicate labels')
        contacts[number] = index
    pairs = []
    for prefix in sorted(electrodes):
        contacts = electrodes[prefix]
        for number in sorted(contacts):
            if number + 1 in contacts:
                left, right = contacts[number], contacts[number + 1]
                pairs.append((left, right))
    if not pairs:
        raise ValueError('No consecutive intracranial contacts found for bipolar referencing')
    names = [f'{session.channel_names[left]}-{session.channel_names[right]}'
             for left, right in pairs]
    data = []
    for segment in session.data:
        bipolar = np.empty((len(pairs), segment.shape[1]), dtype=np.float64)
        for row, (left, right) in enumerate(pairs):
            np.subtract(segment[right], segment[left], out=bipolar[row])
        data.append(bipolar)
    bads = [name for name, (left, right) in zip(names, pairs)
            if session.channel_names[left] in session.bad_channels
            or session.channel_names[right] in session.bad_channels]
    mapping = [{'channel': name, 'negative_contact': session.channel_names[left],
                'positive_contact': session.channel_names[right]}
               for name, (left, right) in zip(names, pairs)]
    used = {i for pair in pairs for i in pair}
    unpaired = [name for i, name in enumerate(session.channel_names) if i not in used]
    positions = {name: ((np.asarray(session.channel_positions[session.channel_names[left]])
                         + np.asarray(session.channel_positions[session.channel_names[right]])) / 2).tolist()
                 for name, (left, right) in zip(names, pairs)
                 if session.channel_names[left] in session.channel_positions
                 and session.channel_names[right] in session.channel_positions}
    metadata = deepcopy(session.metadata)
    metadata.update(bipolar_mapping=mapping, unpaired_channels=unpaired,
                    reference='positive_contact minus negative_contact (A2 - A1)',
                    coordinate_method='midpoint of original contacts')
    return replace(session, channel_names=names, data=data, bad_channels=bads, metadata=metadata,
                   channel_types=[session.channel_types[left] for left, _ in pairs],
                   channel_positions=positions, decision_csv=None), mapping, unpaired

def _variance_scores(variance):
    """MATLAB zscore(abs(values - median(values))), using sample SD."""
    def distance_z(values):
        distances = np.abs(values - np.median(values))
        sd = distances.std(ddof=1) if len(values) > 1 else 0.0
        return ((distances - distances.mean()) / sd if sd > 0
                else np.zeros_like(values))

    z = distance_z(variance)
    inverse_z = np.zeros_like(variance)
    positive = variance > 0
    if positive.any():
        # A common scale leaves z scores unchanged and avoids overflow in 1/v.
        inverse = variance[positive].min() / variance[positive]
        inverse_z[positive] = distance_z(inverse)
    return z, inverse_z

def variance_outliers(data, threshold):
    """MATLAB variance-distance rule plus its inverse-variance extension.

    Pool acquired samples across segments, using var(data, 0, 2)'s N-1
    denominator. Flag abs(zscore(abs(v - median(v)))) > threshold, and the
    same rule on 1/v for positive variances. Zero variance is always proposed.
    This is an outlier-score threshold, not a percentile or a Gaussian test.
    """
    if threshold is None or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('VARIANCE_Z_THRESHOLD must be positive and finite')
    total = sum(x.shape[1] for x in data)
    if total < 2 or not data or data[0].shape[0] == 0:
        raise ValueError('At least one channel and two samples are required')
    if any(not np.isfinite(x).all() for x in data):
        raise ValueError('Channel variance requires finite samples')
    mean = sum(x.mean(axis=1) * x.shape[1] for x in data) / total
    variance = sum(x.var(axis=1) * x.shape[1]
                   + x.shape[1] * (x.mean(axis=1) - mean)**2 for x in data) / (total - 1)
    if not np.isfinite(variance).all():
        raise ValueError('Channel variance is nonfinite')
    z, inverse_z = _variance_scores(variance)
    mask = (np.abs(z) > threshold) | (np.abs(inverse_z) > threshold) | (variance == 0)
    return variance, z, mask

def preprocess(session, config):
    """GMNUM segment-wise detrend, demean, Butterworth filtering, then resample."""
    from scipy import signal
    fs = float(session.sfreq)
    order, high = config.FILTER_ORDER, config.HIGH_PASS_HZ
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError('FILTER_ORDER must be a positive integer')
    if high is not None and (not np.isfinite(high) or not 0 < high < fs / 2):
        raise ValueError('HIGH_PASS_HZ must be positive and below input Nyquist')
    centers = config.NOTCH_HZ
    centers = [] if centers is None else ([centers] if np.isscalar(centers) else list(centers))
    width = config.NOTCH_WIDTH_HZ
    if centers and (width is None or not np.isfinite(width) or width <= 0):
        raise ValueError('Specify a positive NOTCH_WIDTH_HZ')
    filters = ([] if high is None else
               [signal.butter(order, high, btype='highpass', fs=fs, output='sos')])
    for center in centers:
        if not np.isfinite(center) or not 0 < center - width / 2 < center + width / 2 < fs / 2:
            raise ValueError(f'Notch band around {center} Hz is outside input Nyquist')
        filters.append(signal.butter(order, [center - width / 2, center + width / 2],
                                     btype='bandstop', fs=fs, output='sos'))
    target = fs if config.FS_out is None else float(config.FS_out)
    if not np.isfinite(target) or target <= 2 * (high or 0):
        raise ValueError('FS_out must be finite and above twice HIGH_PASS_HZ')
    ratio = (Fraction(str(target)) / Fraction(str(fs))).limit_denominator(10000)
    actual_rate = fs * ratio.numerator / ratio.denominator
    if max(ratio.numerator, ratio.denominator) > 10000 or not np.isclose(actual_rate, target, rtol=1e-10, atol=0):
        raise ValueError('Requested sampling rates need an impractically large resampling ratio')
    for index, data in enumerate(session.data):
        if data.shape[1] < 2 or not np.isfinite(data).all():
            raise ValueError(f'Invalid data in segment {index}')
        try:
            for sos in filters:
                signal.sosfiltfilt(sos, np.zeros(data.shape[1]))
        except ValueError as exc:
            raise ValueError(f'Segment {index} is too short for configured filters') from exc
    processed = []
    for data in session.data:
        x = signal.detrend(data, axis=-1, type='linear')
        x -= x.mean(axis=-1, keepdims=True)
        for sos in filters:
            x = signal.sosfiltfilt(sos, x, axis=-1)
        if ratio.numerator != ratio.denominator:
            x = signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1,
                                     window=('kaiser', 5.0), padtype='line')
        processed.append(np.asarray(x, dtype=np.float64))
    result = replace(session, data=processed, sfreq=actual_rate,
                     events=deepcopy(session.events), metadata=deepcopy(session.metadata))
    result.map_events()
    result.metadata['filter_parameters'] = {
        'detrend': 'linear', 'demean': True, 'design': 'Butterworth', 'design_order': order,
        'phase': 'forward-backward', 'padding': 'scipy default odd',
        'high_pass_hz': high, 'notch_hz': centers, 'notch_width_hz': width,
        'input_sfreq': fs, 'output_sfreq': actual_rate,
        'resampling': None if ratio.numerator == ratio.denominator else {
            'method': 'resample_poly', 'up': ratio.numerator, 'down': ratio.denominator,
            'window': ['kaiser', 5.0], 'padtype': 'line'},
    }
    return result

def read_exclusions(path, criteria=None):
    """Read name,criterion CSVs; also accept LB name-only or electrode,label CSVs."""
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        name_key = 'name' if 'name' in fields else 'electrode'
        if name_key not in fields:
            raise ValueError(f'{path}: expected name or electrode column')
        criterion_key = 'criterion' if 'criterion' in fields else ('label' if 'label' in fields else None)
        allowed = criteria
        if criterion_key == 'label' and allowed is None:
            allowed = ['OOB', 'LSN', 'WM', 'VENT']
        records = []
        for row in reader:
            name = row[name_key].strip()
            reason = row[criterion_key].strip() if criterion_key else 'listed_bad_channel'
            if not name or not reason:
                raise ValueError(f'{path}: channel name and criterion cannot be blank')
            if allowed is None or reason in allowed:
                records.append({'name': name, 'criterion': reason})
    return records

def _write_exclusions(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['name', 'criterion'])
        writer.writeheader()
        writer.writerows(rows)
    return path

def _review_channel(session, index, criterion):
    """Plot one proposed channel; show at most 10,000 display samples per segment."""
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots()
    for onset, data in zip(session.segment_onsets, session.data):
        stride = max(1, int(np.ceil(data.shape[1] / 10000)))
        samples = np.arange(0, data.shape[1], stride)
        axis.plot(onset + samples / session.sfreq, data[index, samples], linewidth=.5)
    axis.set(xlabel='Time (s)', ylabel='Signal (µV)',
             title=f'{session.channel_names[index]}: {criterion} (display may be decimated)')
    plt.show(block=False)
    plt.pause(.1)
    try:
        while True:
            decision = input(f'Exclude {session.channel_names[index]} ({criterion})? [y/n]: ').strip().lower()
            if decision in ('y', 'n'):
                return decision == 'y'
    finally:
        plt.close(figure)

def gross_channel_removal(session, config):
    """Review iterative MATLAB/inverse-variance proposals and export a CSV.

    Statistics are recomputed on retained channels after confirmed exclusions.
    Signals remain unchanged here; remove_bad applies the exported decisions.
    """
    path = output_directory(session, config) / 'gross_exclusions.csv'
    if path.exists():
        raise FileExistsError(f'{path} exists; reuse it via BAD_CHANNEL_CSVS instead of repeating review')
    threshold = config.VARIANCE_Z_THRESHOLD
    variance, _, _ = variance_outliers(session.data, threshold)
    mode = getattr(config, 'GROSS_REVIEW_MODE', 'interactive')
    if mode not in ('interactive', 'automatic'):
        raise ValueError('GROSS_REVIEW_MODE must be interactive or automatic')
    retained = np.ones(len(variance), dtype=bool)
    rows, decisions = [], []
    iteration = 0
    while retained.any():
        iteration += 1
        indices = np.flatnonzero(retained)
        z, inverse_z = _variance_scores(variance[indices])
        mask = ((np.abs(z) > threshold) | (np.abs(inverse_z) > threshold)
                | (variance[indices] == 0))
        removed = []
        for local in np.flatnonzero(mask):
            index = indices[local]
            reason = ('zero_variance' if variance[index] == 0 else
                      'variance_outlier' if abs(z[local]) > threshold else 'inverse_variance_outlier')
            excluded = mode == 'automatic' or _review_channel(session, index, reason)
            decisions.append({'name': session.channel_names[index], 'criterion': reason,
                              'excluded': excluded, 'variance_uv2': float(variance[index]),
                              'z': float(z[local]), 'inverse_z': float(inverse_z[local]),
                              'iteration': iteration})
            if excluded:
                removed.append(index)
                rows.append({'name': session.channel_names[index], 'criterion': reason})
        if not removed:
            break
        if len(removed) == len(indices):
            raise ValueError('Gross-channel decisions would exclude every channel; CSV not written')
        retained[removed] = False
        if mode == 'interactive':
            while True:
                answer = input('Recompute outliers on retained channels? [y/n]: ').strip().lower()
                if answer in ('y', 'n'):
                    break
            if answer == 'n':
                break
    _write_exclusions(path, rows)
    return {'csv': path, 'decisions': decisions, 'mode': mode, 'threshold': threshold,
            'method': 'matlab_variance_distance_and_inverse_variance', 'iterations': iteration}

def epilepsy_removal(session, config):
    """Export supplied epilepsy-channel decisions; this is not an IED detector."""
    source = getattr(config, 'EPILEPSY_CHANNEL_CSV', None)
    if source is None:
        raise ValueError('Set EPILEPSY_CHANNEL_CSV to reviewed channel decisions, or omit epilepsy_removal')
    rows = read_exclusions(Path(config.PROJECT_PATH) / source)
    known = set(session.channel_names)
    for pair in session.metadata.get('bipolar_mapping', []):
        known.update((pair['negative_contact'], pair['positive_contact']))
    unknown = {row['name'] for row in rows} - known
    if unknown:
        raise ValueError(f'Epilepsy CSV contains unknown channels: {sorted(unknown)}')
    path = _write_exclusions(output_directory(session, config) / 'epilepsy_exclusions.csv', rows)
    return {'csv': path, 'source': str(source), 'decisions': rows, 'method': 'provided_channel_decisions'}

def remove_bad(session, config, path_to_csv=None):
    """Apply CSV exclusions, including source contacts of an existing bipolar pair."""
    paths = ([path_to_csv] if path_to_csv is not None else
             list(getattr(config, 'BAD_CHANNEL_CSVS', []) or [])
             + list(session.metadata.get('exclusion_csvs', [])))
    if not paths:
        raise FileNotFoundError('No bad-channel CSV supplied or created by a review step')
    rows = []
    for path in dict.fromkeys(map(str, paths)):
        resolved = Path(config.PROJECT_PATH) / path
        for row in read_exclusions(resolved, getattr(config, 'EXCLUSION_CRITERIA', None)):
            rows.append({**row, 'source': str(resolved)})
    mapping = {pair['channel']: (pair['negative_contact'], pair['positive_contact'])
               for pair in session.metadata.get('bipolar_mapping', [])}
    known = set(session.channel_names) | {name for pair in mapping.values() for name in pair}
    previously_removed = {row['name'] for row in session.metadata.get('excluded_channels', [])}
    unknown = {row['name'] for row in rows} - known - previously_removed
    if unknown:
        raise ValueError(f'Exclusion CSV contains unknown channels: {sorted(unknown)}')
    remove = {row['name'] for row in rows}
    indices = [i for i, name in enumerate(session.channel_names)
               if name not in remove and not (set(mapping.get(name, ())) & remove)]
    if not indices:
        raise ValueError('Exclusion CSVs would remove every channel')
    names = [session.channel_names[i] for i in indices]
    metadata = deepcopy(session.metadata)
    exclusions = metadata.setdefault('excluded_channels', [])
    for name in session.channel_names:
        if name not in names:
            reasons = [row for row in rows if row['name'] == name or row['name'] in mapping.get(name, ())]
            exclusions.append({'name': name, 'reasons': reasons})
    return replace(session, data=[data[indices].copy() for data in session.data], channel_names=names,
                   channel_types=[session.channel_types[i] for i in indices],
                   channel_positions={name: xyz for name, xyz in session.channel_positions.items() if name in names},
                   bad_channels=[name for name in session.bad_channels if name in names], metadata=metadata)

def _analysis(session):
    from setting import AnalysisData
    if isinstance(session, AnalysisData):
        return session
    return AnalysisData(session, {'broadband': session.data}, metadata=deepcopy(session.metadata))

def broadband(session, config):
    """Return unchanged voltage or independently bandpass each selected band."""
    from scipy.signal import butter, sosfiltfilt
    result = _analysis(session)
    if result.times is not None or result.representation != 'voltage':
        raise ValueError('Apply broadband to continuous voltage before epoching')
    selected = config.SIGNAL_BANDS
    if selected is None:
        return result
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('SIGNAL_BANDS must contain distinct band names, or be None')
    bands, definitions = {}, {}
    for name in selected:
        frequencies = np.asarray(config.FREQ_BAND_DICT[name], dtype=float)
        low, high = float(frequencies.min()), float(frequencies.max())
        if not 0 < low < high < result.sfreq / 2:
            raise ValueError(f'Invalid band limits for {name}: {low}, {high}')
        sos = butter(config.FILTER_ORDER, [low, high], btype='bandpass', fs=result.sfreq, output='sos')
        bands[name] = [sosfiltfilt(sos, x, axis=-1) for x in result.source.data]
        definitions[name] = [low, high]
    metadata = deepcopy(result.metadata)
    metadata['bandpass'] = {'limits_hz': definitions, 'order': config.FILTER_ORDER,
                           'phase': 'zero', 'design': 'Butterworth SOS'}
    return replace(result, bands=bands, metadata=metadata)

def _power_parameters(config, sfreq):
    selected = config.POWER_BANDS if config.POWER_BANDS is not None else config.FREQ_BAND
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Select distinct POWER_BANDS')
    parameters = {}
    grid = np.asarray(config.FREQS, dtype=float)
    widths = np.asarray(config.BWIDTH, dtype=float)
    if grid.size != widths.size or np.any(widths <= 0) or not np.all(np.isfinite(widths)):
        raise ValueError('FREQS and positive BWIDTH must have matching lengths')
    for name in selected:
        freqs = np.asarray(config.FREQ_BAND_DICT[name], dtype=float)
        if freqs.ndim != 1 or not freqs.size or not np.all((freqs > 0) & (freqs < sfreq / 2)):
            raise ValueError(f'Invalid power frequencies for {name}')
        if grid.size:
            indices = []
            for frequency in freqs:
                matches = np.flatnonzero(np.isclose(grid, frequency))
                if len(matches) != 1:
                    raise ValueError(f'Frequency {frequency} must occur once in FREQS')
                indices.append(matches[0])
            weights = widths[indices]
            cycles = 2 * freqs / weights
        else:
            weights = np.ones(len(freqs))
            cycles = np.full(len(freqs), config.MORLET_N_CYCLES)
        if not np.all(np.isfinite(cycles) & (cycles > 0)):
            raise ValueError('Morlet cycles must be finite and positive')
        parameters[name] = (freqs, cycles, weights / weights.sum())
    return parameters

def power(session, config):
    """Linear Morlet power, frequency-averaged per band; no trial averaging."""
    from mne.time_frequency import morlet, tfr_array_morlet
    result = _analysis(session)
    if result.representation != 'voltage' or set(result.bands) != {'broadband'}:
        raise ValueError('Power requires unbandpassed voltage; omit band-selecting broadband')
    parameters = _power_parameters(config, result.sfreq)
    bands, definitions = {}, {}
    support = 0.0
    for name, (freqs, cycles, weights) in parameters.items():
        wavelets = morlet(result.sfreq, freqs, n_cycles=cycles, zero_mean=True)
        margin = max((len(w) - 1) / (2 * result.sfreq) for w in wavelets)
        support = max(support, margin)
        if result.times is not None:
            lo, hi = config.EPOCH_TMIN, config.EPOCH_TMAX
            if result.times[0] + margin > lo + 1e-9 or result.times[-1] - margin < hi - 1e-9:
                raise ValueError(f'{name} needs at least {margin:.4f} s of epoch padding on each side')
        arrays = result.bands['broadband']
        batches = [arrays] if result.times is not None else [x[None] for x in arrays]
        transformed = []
        for batch in batches:
            if max(map(len, wavelets)) > batch.shape[-1]:
                raise ValueError('Recording/epoch is shorter than the Morlet wavelet')
            # Accumulate one frequency at a time to limit intermediate memory.
            average = np.zeros(batch.shape, dtype=float)
            for frequency, n_cycles, weight in zip(freqs, cycles, weights):
                average += weight * tfr_array_morlet(
                    batch, result.sfreq, [frequency], n_cycles=n_cycles,
                    zero_mean=True, use_fft=True, output='power', n_jobs=1, verbose=False)[:, :, 0]
            transformed.append(average)
        bands[name] = transformed[0] if result.times is not None else [x[0] for x in transformed]
        definitions[name] = {'frequencies_hz': freqs.tolist(), 'n_cycles': cycles.tolist(),
                             'weights': weights.tolist()}
    metadata = deepcopy(result.metadata)
    metadata.update(power={'method': 'Morlet', 'zero_mean': True, 'bands': definitions},
                    analysis_units='uV^2 (wavelet power; not PSD)', wavelet_margin_seconds=support,
                    power_computed_on_epochs=result.times is not None)
    return replace(result, bands=bands, representation='power', metadata=metadata)

def epoch(session, config):
    """Extract padded windows within acquisition segments; preserve event indices."""
    result = _analysis(session)
    if result.times is not None:
        raise ValueError('Data are already epoched')
    lo, hi, padding = config.EPOCH_TMIN, config.EPOCH_TMAX, config.EPOCH_PADDING
    if lo is None or hi is None or not np.isfinite([lo, hi, padding]).all() or lo >= hi or padding < 0:
        raise ValueError('Set finite EPOCH_TMIN < EPOCH_TMAX and nonnegative EPOCH_PADDING')
    first = int(np.floor((lo - padding) * result.sfreq))
    last = int(np.ceil((hi + padding) * result.sfreq))
    times = np.arange(first, last + 1) / result.sfreq
    selected = config.EPOCH_EVENT_IDS
    if selected is None:
        selected = list((config.EVENT_ID or {}).values())
    if not selected:
        raise ValueError('Set EPOCH_EVENT_IDS or EVENT_ID explicitly')
    source = result.source
    source = replace(source, events=deepcopy(source.events))
    original_ids = {id(event): index for index, event in enumerate(source.events)}
    source.map_events(config.EVENT_ID)
    trials, dropped = [], list(result.drop_log)
    bands = {name: [] for name in result.bands}
    for event in source.events:
        index = original_ids[id(event)]
        if event.code not in selected and event.description not in selected:
            continue
        seg = event.segment
        start, stop = event.sample + first, event.sample + last + 1
        margin = result.metadata.get('wavelet_margin_seconds', 0) * result.sfreq
        if seg < 0 or start < margin or stop > source.data[seg].shape[-1] - margin:
            dropped.append({'trial_id': index, 'reason': 'acquisition_boundary_or_transform_edge'})
            continue
        for name, arrays in result.bands.items():
            bands[name].append(arrays[seg][:, start:stop])
        trials.append({'trial_id': index, 'description': event.description, 'code': event.code,
                       'onset': event.onset, 'segment': seg, 'sample': event.sample,
                       'sample_onset': float(source.segment_onsets[seg] + event.sample / result.sfreq)})
    if not trials:
        raise ValueError('No epochs remain after event selection and boundary checks')
    metadata = deepcopy(result.metadata)
    metadata['epoch'] = {'tmin': lo, 'tmax': hi, 'padding': padding}
    return replace(result, bands={name: np.stack(x) for name, x in bands.items()},
                   times=times, trials=trials, drop_log=dropped, metadata=metadata)

def reject_bad_epochs(session, config):
    """Reject whole padded trials from BAD annotations or explicit review CSVs."""
    result = _analysis(session)
    if result.times is None:
        raise ValueError('reject_bad_epochs requires epoch first')
    margin = config.ARTIFACT_MARGIN
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('ARTIFACT_MARGIN must be nonnegative and finite')
    intervals = [(e.onset, e.duration, e.description) for e in result.source.events
                 if e.description.upper().startswith('BAD')]
    if not result.metadata.get('power_computed_on_epochs', False):
        margin += result.metadata.get('wavelet_margin_seconds', 0)
    decisions = {}
    for field in ('BAD_INTERVALS_CSV', 'BAD_EPOCHS_CSV'):
        path = getattr(config, field)
        if path is None:
            continue
        with (Path(config.PROJECT_PATH) / path).open(newline='') as stream:
            for row in csv.DictReader(stream):
                if field == 'BAD_INTERVALS_CSV':
                    intervals.append((float(row['onset']), float(row['duration']), row['criterion']))
                else:
                    decisions[int(row['trial_id'])] = row['criterion']
    known = {trial['trial_id'] for trial in result.trials} | {row['trial_id'] for row in result.drop_log}
    if set(decisions) - known:
        raise ValueError('BAD_EPOCHS_CSV contains unknown trial IDs')
    if any(not np.isfinite([onset, duration]).all() or duration < 0 for onset, duration, _ in intervals):
        raise ValueError('Bad intervals require finite onset and nonnegative duration')
    keep, dropped = [], list(result.drop_log)
    for index, trial in enumerate(result.trials):
        start = trial['sample_onset'] + result.times[0] - margin
        stop = trial['sample_onset'] + result.times[-1] + margin
        reasons = [reason for onset, duration, reason in intervals if onset <= stop and onset + duration >= start]
        if trial['trial_id'] in decisions:
            reasons.append(decisions[trial['trial_id']])
        if reasons:
            dropped.append({'trial_id': trial['trial_id'], 'reason': reasons})
        else:
            keep.append(index)
    if not keep:
        raise ValueError('All epochs were rejected')
    metadata = deepcopy(result.metadata)
    metadata['epoch_rejection'] = {'artifact_margin_seconds': margin, 'intervals': intervals,
                                   'review_decisions': decisions, 'window': 'padded epoch'}
    return replace(result, bands={name: x[keep] for name, x in result.bands.items()},
                   trials=[result.trials[i] for i in keep], drop_log=dropped, metadata=metadata)

def crop_normalize(session, config):
    """Optional per-trial baseline normalization, then remove analysis margins."""
    result = _analysis(session)
    if result.times is None:
        raise ValueError('crop_normalize requires epochs')
    method = config.NORMALIZATION
    if method not in (None, 'mean', 'zscore', 'ratio', 'percent', 'db'):
        raise ValueError('Unknown NORMALIZATION')
    if result.metadata.get('cropped'):
        raise ValueError('Epochs have already been cropped/normalized')
    valid_margin = (result.metadata.get('wavelet_margin_seconds', 0)
                    if result.metadata.get('power_computed_on_epochs', False) else 0)
    valid = ((result.times >= result.times[0] + valid_margin - 1e-9) &
             (result.times <= result.times[-1] - valid_margin + 1e-9))
    crop = (result.times >= config.EPOCH_TMIN - 1e-9) & (result.times <= config.EPOCH_TMAX + 1e-9)
    if not crop.any() or np.any(crop & ~valid):
        raise ValueError('Requested crop includes unsupported transform edges')
    baseline = None
    if method:
        if config.BASELINE is None or len(config.BASELINE) != 2:
            raise ValueError('Specify BASELINE=(start, end) for normalization')
        lo, hi = config.BASELINE
        if not np.isfinite([lo, hi]).all() or lo > hi or lo < result.times[0] + valid_margin or hi > result.times[-1] - valid_margin:
            raise ValueError('Baseline must lie inside the supported epoch window')
        baseline = (result.times >= lo - 1e-9) & (result.times <= hi + 1e-9)
        if baseline.sum() < 2:
            raise ValueError('Baseline needs at least two samples')
        if method in ('ratio', 'percent', 'db') and result.representation != 'power':
            raise ValueError('Ratio, percent, and dB normalization require power')
    bands = {}
    for name, x in result.bands.items():
        y = x
        if method:
            mean = x[..., baseline].mean(axis=-1, keepdims=True)
            if method == 'mean':
                y = x - mean
            elif method == 'zscore':
                std = x[..., baseline].std(axis=-1, keepdims=True)
                if np.any(std == 0):
                    raise ValueError('Cannot z-score a constant baseline')
                y = (x - mean) / std
            else:
                if np.any(mean <= 0):
                    raise ValueError('Power baseline must be positive')
                y = x / mean
                if method == 'percent':
                    y = 100 * (y - 1)
                elif method == 'db':
                    if np.any(y <= 0):
                        raise ValueError('dB requires strictly positive power')
                    y = 10 * np.log10(y)
        bands[name] = y[..., crop].copy()
    metadata = deepcopy(result.metadata)
    metadata.update(normalization={'method': method, 'baseline': config.BASELINE, 'scope': 'per_trial'},
                    cropped=True)
    if method in ('zscore', 'ratio', 'percent', 'db'):
        metadata['analysis_units'] = {'zscore': 'dimensionless', 'ratio': 'dimensionless', 'percent': '%', 'db': 'dB'}[method]
    return replace(result, bands=bands, times=result.times[crop], metadata=metadata)

def run_preprocess(config, session=None, *, save=True):
    """Execute configured steps in order, then save band archives and shared metadata."""
    handlers = {'preprocess': preprocess, 'gross_channel_removal': gross_channel_removal,
                'bipolar_reference': bipolar_reference, 'epilepsy_removal': epilepsy_removal,
                'remove_bad': remove_bad, 'remove_bad_channels': remove_bad,
                'broadband': broadband, 'power': power, 'epoch': epoch,
                'reject_bad_epochs': reject_bad_epochs, 'crop_normalize': crop_normalize}
    steps = list(config.preproc_pipeline)
    for step in steps:
        if step not in handlers:
            raise ValueError(f'Unknown preprocessing step {step!r}')
    continuous = {'preprocess', 'gross_channel_removal', 'bipolar_reference', 'epilepsy_removal', 'remove_bad', 'remove_bad_channels'}
    analysis_started = False
    for index, step in enumerate(steps):
        if analysis_started and step in continuous:
            raise ValueError(f'{step} must precede broadband, power, and epoch')
        analysis_started |= step not in continuous
        if step == 'crop_normalize' and index != len(steps) - 1:
            raise ValueError('crop_normalize must be the final step')
    if any(step in steps for step in ('epoch')) and steps[-1] != 'crop_normalize':
        raise ValueError('Epoched pipelines must end with crop_normalize')
    if session is None:
        session, config = load_data(config)
    session = attach_coordinates(session, config)
    session = replace(session, metadata=deepcopy(session.metadata))
    if save:
        destination = output_directory(session, config)
        if any((destination / name).exists() for name in ('neural.npz', 'info.json')):
            raise FileExistsError(f'Output already exists in {destination}')
    outputs = []
    for step in steps:
        input_rate = session.sfreq
        result = handlers[step](session, config)
        if step == 'bipolar_reference':
            session, mapping, unpaired = result
        elif step in ('gross_channel_removal', 'epilepsy_removal'):
            session.metadata.setdefault('exclusion_csvs', []).append(str(result['csv']))
            session.metadata.setdefault('review_decisions', {})[step] = result
        else:
            session = result
        session.metadata.setdefault('preprocessing_steps', []).append(step)
        session.metadata.setdefault('processing_history', []).append({
            'step': step, 'input_FS': input_rate, 'output_FS': session.sfreq,
            'parameters': deepcopy(session.metadata.get('filter_parameters')) if step == 'preprocess' else None})
        outputs.append((step, result))
    if save:
        save_data(session, config)
    return session, outputs
