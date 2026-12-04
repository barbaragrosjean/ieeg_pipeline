# ieeg_pipeline

## Configuration and loading

Keep a `config.py` in each project. Shared code receives the explicitly loaded
configuration. Use Python 3.10+ and install the dependencies:

```sh
python -m pip install -r requirements.txt
```

```python
from setting import load_config, load_data

config = load_config('/absolute/path/to/project/config.py')
session, config = load_data(config)
```

`load_bids(config)` and `load_ncs(config)` are also available directly from `setting`. `PROJECT_PATH` is relative to the configuration file; `OUT_PATH` and
`DATA_PATH` are relative to `PROJECT_PATH`. Absolute paths are supported. Loading
Python configuration executes code, so use trusted configuration files.

### BIDS

```python
data_format = 'bids'
DATA_PATH = 'data/BIDS'
TASK = 'learning'
BIDS_ENTITIES = {'subject': '01', 'session': '01', 'run': '01'}
```

Select **one recording**, using entity labels without prefixes such as `sub-`.
Additional BIDS entities (e.g. `acquisition`, `extension`) can disambiguate the
selection. Multiple matches produce an error. Reading uses MNE-BIDS and its
supported iEEG readers. Events, bad-channel labels, channel types, and available
electrode coordinates are imported. Coordinates remain in meters and their
coordinate frame is recorded in `session.metadata`.

Explicit `BAD_ACQ_SKIP` intervals are excluded from signal arrays, preserving
their elapsed time. `BAD boundary`/`EDGE boundary` annotations split segments.
Other bad intervals remain in the signal and event/annotation list. Unknown,
unmarked acquisition gaps cannot be reconstructed. Non-voltage channels such
as digital stimulus channels are excluded with a warning; event metadata comes
from annotations/BIDS sidecars rather than automatic trigger decoding.

### NCS

```python
data_format = 'ncs'
DATA_PATH = 'recordings/session01/macro'
NCS_FILES = []  # All .ncs files directly in DATA_PATH; or an explicit list
NCS_EVENT_FILES = ['../Events.nev']  # Relative to DATA_PATH
NCS_CHANNEL_MAP = {'CSC1.ncs': 'A1', 'CSC2.ncs': 'A2'}  # Optional
NCS_DEFAULT_CHANNEL_TYPE = 'seeg'
CHANNEL_TYPE_OVERRIDES = {}  # Optional final channel name -> type, e.g. ECG -> ecg
```

Without a map, channel names come from NCS headers. Explicit maps use exact
filenames, including `.ncs`. If `NCS_EVENT_FILES` is empty, only NEV files directly
in `DATA_PATH` are discovered; parent folders are not searched automatically.
Missing event files produce an empty event list and a warning.

Neo reads and calibrates each selected NCS channel, including its `InputInverted`
polarity correction. Acquisition gaps remain separate; adjacent segments differing by at most 1 µs
(timestamp resolution) are joined to avoid filtering each clock-rounding split.
Uniform sample times within a segment can differ slightly from record timestamps.
Invalid tail samples in partial
records are not treated as acquired data. Selected channels must have matching
sampling rates, segment starts, and segment lengths. Mismatches fail rather than
silently cropping, padding, or resampling channels. Select a synchronized group
using `NCS_FILES` when a folder contains incompatible streams. Data are loaded
into memory; this is not a streaming loader.

Standard NEV files are read independently so events in gaps or outside the
recording are retained. The original microsecond timestamp, unsigned 16-bit TTL
bitmask, acquisition event ID, and description are preserved. TTL patterns are
not automatically interpreted as task conditions. NCS files do not provide
anatomical coordinates or reviewed bad-channel decisions; these remain empty
until supplied by a later metadata/review stage.

### Common output

Both loaders return `(session, config)`. The configuration object is returned unchanged.
The shared `Session` dataclass contains:

| Field | Meaning |
| --- | --- |
| `data` | List of float64 arrays, channels × samples, in microvolts |
| `sfreq`, `native_sfreq` | Sampling frequency in Hz; unchanged during loading |
| `channel_names`, `channel_types` | Aligned channel labels and types |
| `segment_start_us` | Segment starts in microseconds on the source time axis |
| `segment_onsets` | Segment starts in seconds relative to the first acquired sample |
| `time_origin` | `recording_start` for BIDS; `neuralynx_clock` for NCS |
| `events` | List of `Event` objects using the same fields for both formats |
| `bad_channels` | Channel labels marked bad in available metadata |
| `channel_positions` | Available coordinates in meters, keyed by channel name |
| `source_files`, `headers`, `metadata` | Provenance and source-specific information |

An `Event` has an onset/duration in seconds relative to the first acquired sample,
a description, optional task code, and zero-based `segment`/`sample` indices.
Events outside acquisition have both indices set to `-1`. Within acquisition,
onsets map to the nearest sample (half-sample ties go forward, with the final
sample as the upper bound). Durations are retained even if an event spans a gap.
Original NCS timestamps and TTLs occupy separate optional fields; BIDS events
leave them unset. Source clocks are not assumed to be synchronized across datasets.

`EVENT_ID` may map descriptions to explicit task codes, overriding source codes
for those descriptions. Unmapped events remain present; NCS task codes remain
`None` unless supplied. The legacy `config.events` field is not used by these
loaders. The loaders use the native sampling rate from the recording; `FS_in`
and `FS_out` do not override it or trigger resampling. No filtering, rereferencing, epoching, or task-specific event processing
occurs in either loader.

## Preprocessing

```python
from setting import load_config
from preproc import run_preprocess

config = load_config('/path/to/project/config.py')
session, step_outputs = run_preprocess(config)
```

The runner loads once and executes `preproc_pipeline` in its exact listed order.
It saves neural archives and a shared `info.json` under
`OUT_PATH/sub-<PARTICIPANT_ID>/ses-<SESSION_ID>/`. BIDS IDs can be inherited;
NCS requires explicit IDs. A BIDS recording without a session label uses
`ses-nosession`. One selected recording is processed at a time; multiple runs
are not automatically merged. Existing final files are never overwritten.

The neural archive contains `segment_000`, `segment_001`, etc., each a
channels-by-samples array. All continuous segments remain in one archive.
For band outputs, archives are named `neural_<band>.npz`. Epoched archives
contain `epochs` with axes trial × channel × sample. Unfiltered broadband uses
`neural.npz`. Only selected representations are saved.
`info.json` contains full per-segment time arrays, FS/native FS, ordered steps,
filter/resampling parameters, coordinate space and units, channel names/types,
events and updated indices, exclusions/reasons, review decisions, bipolar
mappings, run/segment boundaries, source identifiers/headers, software versions,
and source-code hashes. Missing coordinates and metadata are JSON null.

`preprocess()` follows GMNUM: linear detrend, demean, zero-phase Butterworth
optional high-pass (`HIGH_PASS_HZ=None` disables it), then sequential Butterworth bandstop filters. `FILTER_ORDER=4` is the
prototype design order; forward/backward filtering increases the effective
order. Configure `HIGH_PASS_HZ`, `NOTCH_HZ` (e.g. `[50, 100, 150]`), and
`NOTCH_WIDTH_HZ`. An empty notch list disables notches. These example frequencies
are not study-specific recommendations. Requested bands outside input Nyquist
are rejected. `FS_out=None` retains the rate; otherwise polyphase resampling
with anti-alias filtering follows the GMNUM filtering sequence. Acquisition
start times and durations stay unchanged. Each segment is processed separately;
filters never span gaps. Very short segments fail explicitly.

### CSV exclusions

All exclusion outputs have only these columns:

```csv
name,criterion
A2,artifact
A4,reviewed_epilepsy
```

- `gross_channel_removal`: uses the calculation in Mattia's `MainPipeline.m`:
  sample variance `v`, `d = abs(v - median(v))`, then `zscore(d)` with sample SD.
  Channels with `abs(z) > VARIANCE_Z_THRESHOLD` (default 2.33) are proposed.
  The same calculation on inverse variance adds sensitivity to low-variance
  channels; zero-variance channels are proposed separately. `VARIANCE_PERCENTILE`
  is no longer used. This is not a fixed-percentage or Gaussian significance rule.
  `GROSS_REVIEW_MODE='interactive'` plots each proposed channel and requests
  confirmation. After exclusions, the user can recompute scores on retained
  channels, as in the MATLAB cleaning loop. `automatic` repeats until stable.
  Only confirmed decisions are written to `gross_exclusions.csv`; the input
  signal is unchanged until `remove_bad`. Metadata records both scores and the
  iteration. This heuristic does not establish the cause of abnormal variance.
- `epilepsy_removal`: reads `EPILEPSY_CHANNEL_CSV` containing reviewed decisions
  and writes only `epilepsy_exclusions.csv`. It does not detect epileptiform
  activity automatically. Omit this step when no such review is available.
- `remove_bad_channels` (also named `remove_bad`): reads `BAD_CHANNEL_CSVS` and CSVs
  produced by preceding review stages, then removes matching channels in memory.
  Missing CSV inputs raise an error; a header-only CSV is valid (no exclusions).
  `EXCLUSION_CRITERIA=None` applies every listed criterion; a list selects only
  matching criteria. LB `name`-only lists are accepted. LB `electrode,label`
  anatomy tables default to OOB/LSN/WM/VENT exclusions, avoiding removal of every
  listed electrode. Relative CSV paths resolve against PROJECT_PATH.

Review stages never save neural data or modify signal arrays. Their CSVs are the
only extra files beyond the final neural/info pair. Existing review CSVs are not
overwritten; reuse them through `BAD_CHANNEL_CSVS` and omit the review step.
Existing CSVs and neural outputs are not regenerated by a criterion change.
Use a new output directory for a fresh review with the new criterion.

To remove contacts before referencing, place `remove_bad_channels` before
`bipolar_reference` in your list. Pairs require consecutive contact numbers:
a missing A2 never produces an A1–A3 pair. Coordinates are contact midpoints.
The sign convention remains **A2 minus A1**, recorded in metadata. If exclusions
are applied after referencing, an excluded source contact removes every bipolar
pair containing it. Unpaired channels are recorded in metadata.

Optional `ELECTRODES_CSV` provides `name` (or `electrode`), `x`, `y`, `z`.
Set `COORDINATE_SPACE` and `COORDINATE_UNITS` (`m`, `cm`, or `mm`); positions are
converted to meters. The CSV is attached before preprocessing/referencing.
Without it, available BIDS coordinates are retained and missing NCS coordinates
remain unknown.

### Bands, epochs, rejection, and power

For band-limited voltage:

```python
SIGNAL_BANDS = ['Alpha', 'Low_Beta']  # None retains full voltage
EPOCH_TMIN = -0.5
EPOCH_TMAX = 1.0
EPOCH_PADDING = 0.5
EVENT_ID = {'stimulus': 1}
preproc_pipeline = [
    'preprocess', 'remove_bad_channels', 'bipolar_reference',
    'broadband', 'epoch', 'reject_bad_epochs', 'crop_normalize',
]
```

For power, omit `broadband` and place `power` between `reject_bad_epochs` and
`crop_normalize`. Select `POWER_BANDS`, or leave it `None` to use `FREQ_BAND`.
Every stage executes in the configured order. Continuous preprocessing and
permanent channel exclusions precede analysis stages; `crop_normalize` must
finish an epoched pipeline. `epoching` is an alias for `epoch`.

`broadband` filters continuous data separately for each selected band using
zero-phase Butterworth filters. Band edges are the minimum and maximum values
in `FREQ_BAND_DICT[name]`. With `SIGNAL_BANDS=None`, voltage is unchanged.
`power` requires full voltage, not already bandpassed signals. It computes
zero-mean Morlet power and averages frequencies within each band without
averaging trials. It is wavelet power, not a power spectral density.
When `FREQS` and `BWIDTH` are supplied, all selected frequencies must occur in
`FREQS`; cycles are `2 * frequency / bandwidth`, and frequency weights are
proportional to bandwidth, following the LB implementation. Otherwise,
`MORLET_N_CYCLES` is used with equal frequency weights. There is no implicit
logarithm or normalization.

`epoch` uses `EPOCH_EVENT_IDS` (codes or descriptions), or `EVENT_ID` values.
Windows include both endpoints on the sample grid plus `EPOCH_PADDING` on both
sides. Events/windows outside an acquired segment are dropped; gaps are never
bridged. Original zero-based event indices become `trial_id`; retained trials
are never renumbered. Metadata includes original and sample-aligned onsets,
retained IDs, and reasons for dropped trials.

Morlet power after epoching requires sufficient padding for the full wavelet
support: approximately `5 * n_cycles / (2*pi*frequency)` seconds on each side.
The implementation checks the actual sampled wavelet length and fails if
padding is insufficient. Low frequencies can require several seconds.
Continuous power is also supported; subsequent epoch extraction excludes
wavelet-contaminated recording edges.

`reject_bad_epochs` removes whole padded trials overlapping annotations whose
description begins with `BAD` (case-insensitive), or either optional CSV:

- `BAD_INTERVALS_CSV`: `onset,duration,criterion`, in seconds from the first
  acquired sample, including elapsed acquisition gaps.
- `BAD_EPOCHS_CSV`: `trial_id,criterion`, using original event indices.

No seizure detector is assumed. Rejection never removes channels.
`ARTIFACT_MARGIN` expands the interval used for rejection to account for spread
from earlier continuous filtering. This margin is study-specific; it is not
automatically estimated for IIR filters. Filtering is channel-wise, but bipolar
referencing combines two contacts. Removing a trial cannot reverse artifact
spread into neighboring times. Acquisition-edge IIR transients likewise require
appropriate analysis margins/review.

`crop_normalize` optionally applies per-trial, per-channel baseline normalization
before cropping to `EPOCH_TMIN:EPOCH_TMAX`. Set `BASELINE=(start, end)` and
`NORMALIZATION` to `mean` (subtract baseline mean), `zscore` (subtract mean and
divide by population standard deviation), `ratio`, `percent`, or `db`.
The last three require power: respectively `P/mean(P_baseline)`,
`100*(P/mean(P_baseline)-1)`, and `10*log10(P/mean(P_baseline))`.
`None` only crops. Unsupported baseline windows and zero denominators fail
explicitly. Baseline samples can be outside the final crop but must lie inside
the valid transform window.

The runner returns an `AnalysisData` object after an analysis stage, with
`bands`, `times`, `trials`, `drop_log`, `metadata`, and the originating `source`
Session. Shared metadata records band definitions, power settings, baseline,
representation, units, trial identities, and output shapes. Continuous-only
pipelines retain the original Session return type.

Run synthetic analysis checks with:

```sh
python -m unittest discover -s tests -v
```

`run_preprocess(..., save=False)` allows in-memory processing without the final
neural/info write; configured review stages still write their CSVs.


References:
- [MNE-BIDS reader](https://mne.tools/mne-bids/stable/generated/mne_bids.read_raw_bids.html)
- [Neuralynx binary file formats](https://neuralynx.fh-co.com/wp-content/uploads/2023/05/NeuralynxDataFileFormats.pdf)
- [SciPy sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)
- [SciPy resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)

### Microwire preprocessing

`preproc_micro.py` reuses `setting.Session` (microvolts, separate acquisition
segments). Dataset settings live in `config.MICRO`. Select NCS files explicitly;
never mix sampling rates or include macrocontacts. `load_micro(config)` returns
`(session, config)`. `run_lfp_preprocessing(config, session)` and
`run_single_unit_preprocessing(config, session)` return `(result, steps)` and
save separate `OUT_PATH/micro/{lfp,spike}/sub-*/ses-*` archives. The latter
produces spike-band voltage only, not sorted units.

For the epilepsy dataset, run `src/prepare_micro.py --check` to list inventory
selections, then `src/prepare_micro.py --seizure P079_S001 --branch lfp` (or
`spike`/`both`) using the scientific Python environment. The module belongs
beside the existing shared `preproc.py`; this checkout has no `src` directory.

Channel review displays one group of microwires at a time, grouped by the full
leading-letter prefix (`LA1`–`LA8`, then `LAH1`–`LAH8`, and so on). Each channel
shows the complete recording, with acquisition gaps preserved on the elapsed-time
axis. Click a trace panel to toggle `keep` / `to_remove`; selected channels turn
red. Amber panels indicate automatic quality flags, not automatic exclusions.
Click **Validate and next** to advance to the next group, then **Validate and
finish** after the last group. **Previous group** allows revisions. There are no
time-window sliders or Shorter/Longer controls. Each trace uses its own voltage
scale; display reduction preserves each time bin's minimum and maximum samples.
Stored signals are unchanged by review. Cancel or closing the window stops
processing without saving the current review.

This review is part of both preprocessing branches through
`assess_micro_quality` and `annotate_micro_artifacts`; no terminal channel or
artifact prompts follow group validation. Review requires a GUI Matplotlib
backend; in notebooks use `%matplotlib qt` with its dependencies installed.
All GUI event handling runs on the main thread.

Validated `to_remove` labels are saved in
`OUT_PATH/micro/review/sub-*/ses-*/artifact_annotations.csv`. Each whole-channel
row records the session, channel, source file, `start_sample=0`,
`end_sample=<total original acquired samples>`, `annotation=to_remove`, and
original sampling rate. Sample bounds are zero-based and end exclusive; gaps
add no acquired samples. These indices must not be used directly on resampled
LFP data. Existing interval annotations are preserved, and running both branches
does not duplicate removal rows. Quality metrics and decisions also remain in
`channel_quality.csv`. Legacy `bad` decisions are recognized as `to_remove`.

Each LFP or spike-band session output contains one `neural.npz` archive for all
selected electrodes (separate arrays preserve acquisition segments), `info.json`
for channel names, sampling rates, events and timing, and `channels_to_remove.csv`
listing only explicitly selected removal channels. An empty selection produces a
header-only CSV. No diagnostic figures or preview images are generated or saved;
the interactive channel-selection window remains available. Review audit CSVs
remain in the shared `micro/review` directory. Existing output files are not
modified or deleted by this change.

Labels alone retain the signal. Add `remove_bads` after review to exclude labeled
channels from the saved signals. Existing decisions are reused. To reopen the
grouped review and revise labels without processing or overwriting signal
outputs, run `src/prepare_micro.py --seizure P079_S001 --review`.
No amplitude-based automatic exclusion, interpolation, ICA, detrending or
whitening is applied.

Every selected file is checked before a load error is raised. Unreadable or
misaligned files are reported rather than silently omitted. Each workflow
starts from the original recording, with independent branch outputs and a
saved settings snapshot. Default LFP processing is 0.5–200 Hz at 1 kHz;
spike-band processing is 300–6000 Hz at the native rate. Acquisition reference
is retained and line-noise removal is disabled by default. Set explicit
reference groups if additional referencing is needed.

Temporary disk-backed arrays limit RAM allocations, but require substantial
free temporary disk space for full recordings. Filtering is per channel and
per acquisition segment. Microwire `info.json` uses `time: null` rather than
storing enormous time lists: reconstruct each segment's time as
`start_seconds + arange(shape[1]) / FS`. Original data remain unchanged.
