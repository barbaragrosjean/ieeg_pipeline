"""Event indices and channel coordinates for saved pipeline metadata."""
import csv
import warnings

import numpy as np


def get_event_index(info, description='seizure_onset', segment=0):
    """Return one zero-based sample index within the selected saved segment.

    Use the saved event mapping rather than onset * FS, which ignores gaps.
    Missing, ambiguous, or out-of-bounds events raise ValueError.
    """
    if not isinstance(segment, (int, np.integer)) or not 0 <= segment < len(info['segments']):
        raise ValueError('Select a valid segment index')
    matches = [event for event in info['events']
               if event['description'] == description and event['segment'] == segment]
    if len(matches) != 1:
        raise ValueError(f'Expected one {description!r} event in segment {segment}; found {len(matches)}')
    sample = matches[0]['sample']
    if not isinstance(sample, (int, np.integer)) or not 0 <= sample < info['segments'][segment]['shape'][-1]:
        raise ValueError('Event sample is outside the saved segment')
    return int(sample)


def get_mni_coordinates(info, electrodes_csv=None, *, electrodes_mat=None,
                        channel_type='saved', return_names=False):
    """Return (channels, 3) MNI coordinates in millimeters for selected channels.

    Read ElecXYZMNIRaw and labels from a LeGUI v7.3 Electrodes.mat,
    saved MNI coordinates, or an explicit LeGUI export with columns
    Name,xMNI,yMNI,zMNI (millimeters). For bipolar channels, use the midpoint
    of both source contacts from bipolar_mapping. Missing coordinates stay
    NaN and issue a warning; native coordinates are never relabeled as MNI.
    channel_type='saved' preserves neural row order and bipolar midpoints.
    'macro' or 'micro' selects source contacts using LeGUI's one-based
    DepthElecRaw/MicroElecRaw indices; this requires electrodes_mat. These
    selections are not row-aligned to saved neural data. Explicit exclusions
    are omitted; a bad macrocontact does not establish a bad microwire.
    return_names=True returns (coordinates, labels); otherwise only the array.
    """
    if electrodes_mat is not None and electrodes_csv is not None:
        raise ValueError('Supply either Electrodes.mat or a CSV, not both')
    if channel_type not in ('saved', 'macro', 'micro'):
        raise ValueError('channel_type must be saved, macro, or micro')
    if channel_type != 'saved' and electrodes_mat is None:
        raise ValueError('Macro/micro selection requires LeGUI Electrodes.mat')
    excluded = {row['name'] for row in info.get('excluded_channels', [])}
    names = list(info['electrode_names'])
    positions = {}
    if electrodes_mat is not None:
        import h5py
        with h5py.File(electrodes_mat, 'r') as source:
            # MATLAB/HDF5 dimensions are reversed; labels share draw-order.
            xyz = source['ElecXYZMNIRaw'][()].T
            references = source['ElecMapRaw'][()].T[:, 0]
            labels = [''.join(chr(int(c)) for c in source[ref][()].ravel()).split(' (')[0].strip()
                      for ref in references]
            if xyz.shape != (len(labels), 3):
                raise ValueError('MNI coordinates do not match the LeGUI contact labels')
            if len(set(labels)) != len(labels):
                raise ValueError('Duplicate LeGUI contact labels')
            positions = dict(zip(labels, xyz))
            if channel_type != 'saved':
                key = 'DepthElecRaw' if channel_type == 'macro' else 'MicroElecRaw'
                dataset = source[key]
                indices = np.array([]) if dataset.attrs.get('MATLAB_empty', 0) else dataset[()].ravel()
                if (not np.isfinite(indices).all() or np.any(indices != np.floor(indices))
                        or np.any(indices < 1) or np.any(indices > len(labels))):
                    raise ValueError(f'Invalid LeGUI contact indices in {key}')
                names = [labels[int(i) - 1] for i in indices if labels[int(i) - 1] not in excluded]
    mapping = {pair['channel']: (pair['negative_contact'], pair['positive_contact'])
               for pair in info.get('bipolar_mapping', [])}
    # Never drop coordinate rows alone: that would misalign them with neural data.
    # Saved channels already exclude bad contacts; reject inconsistent metadata.
    for name in names:
        if name in excluded or excluded.intersection(mapping.get(name, ())):
            raise ValueError(f'Saved channel {name} includes a confirmed exclusion')
    coordinates = np.full((len(names), 3), np.nan)
    if electrodes_csv is None and electrodes_mat is None:
        saved = info.get('electrode_coordinates')
        saved = [None] * len(names) if saved is None else saved
        if len(saved) != len(names):
            raise ValueError('Saved coordinates do not match the channel count')
        has_coordinates = any(xyz is not None and np.isfinite(np.asarray(xyz, dtype=float)).any()
                              for xyz in saved)
        if has_coordinates:
            if not str(info.get('space') or '').lower().startswith('mni'):
                raise ValueError('Saved coordinates are not explicitly in MNI space')
            scale = {'m': 1000., 'cm': 10., 'mm': 1.}.get(info.get('coordinate_units'))
            if scale is None:
                raise ValueError('Saved coordinates require units m, cm, or mm')
            for index, xyz in enumerate(saved):
                if xyz is not None:
                    xyz = np.asarray(xyz, dtype=float)
                    if xyz.shape != (3,):
                        raise ValueError(f'Expected three coordinates for {names[index]}')
                    if np.isfinite(xyz).all():
                        coordinates[index] = xyz * scale
    else:
        if electrodes_csv is not None:
            with open(electrodes_csv, newline='', encoding='utf-8-sig') as stream:
                reader = csv.DictReader(stream)
                if not {'Name', 'xMNI', 'yMNI', 'zMNI'} <= set(reader.fieldnames or []):
                    raise ValueError('LeGUI CSV requires Name, xMNI, yMNI, zMNI columns')
                for row in reader:
                    name = row['Name'].split(' (')[0].strip()
                    if name in positions:
                        raise ValueError(f'Duplicate electrode coordinate: {name}')
                    positions[name] = np.array([float(row[key]) if row[key].strip() else np.nan
                                                for key in ('xMNI', 'yMNI', 'zMNI')])
        for index, name in enumerate(names):
            if name in positions:
                xyz = positions[name]
            elif name in mapping and all(contact in positions for contact in mapping[name]):
                left, right = mapping[name]
                xyz = (positions[left] + positions[right]) / 2
            else:
                continue
            if np.isfinite(xyz).all():
                coordinates[index] = xyz
    missing = np.count_nonzero(~np.isfinite(coordinates).all(axis=1))
    if missing:
        warnings.warn(f'MNI coordinates missing for {missing}/{len(names)} channels; returning NaN rows',
                      stacklevel=2)
    return (coordinates, names) if return_names else coordinates
