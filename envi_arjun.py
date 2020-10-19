import logging
from pathlib import Path

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

FIELDS = [
    'samples',
    'lines',
    'bands',
    'wavelength',
    'interleave',
    'data type'
    ]


def read_header(fpath, process = True) -> dict:
    with open(fpath, 'r') as fp:
        lines = fp.readlines()

    HDR = {}
    reading = False

    for line in lines:
        # logger.debug(f'Line: {line}')
        if not reading:
            parts = [s.strip() for s in line.split('=')]
            try:
                key, value = parts
                if key not in FIELDS:
                    continue

                if value.startswith('{'):
                    reading = True
                    reading_vals = [value.strip()]
                    reading_key = key
                    logger.info(f"Reading {key}={reading} from {value}")
                else:
                    HDR[key] = value
                    logger.info(f'Read "{key}" = "{value}"')
            except ValueError:
                logger.debug('Invalid header entry')

        else:
            line = line.strip()
            reading_vals.append(line.strip())
            if line.endswith('}'):
                HDR[reading_key] = ' '.join(reading_vals)
                logger.info(f'Done reading "{key}" = "{value}"')
                reading = False
                del reading_key, reading_vals

    if process:
        return _process_envi_fields(HDR)
    else:
        return HDR


def _process_envi_fields(HDR: dict) -> dict:
    lines, samples, bands = [int(HDR[_]) for _ in (
        'lines',
        'samples',
        'bands')
                             ]
    interleave = HDR['interleave']

    if interleave == 'bil':
        shape = (lines, bands, samples)
        dims = ('Y', 'W', 'X')

    elif interleave == 'bip':
        shape = (lines, samples, bands)
        dims = ('Y', 'X', 'W')

    elif interleave == 'bsq':
        shape = (bands, samples, lines)
        dims = ('W', 'X', 'Y')

    data_type = int(HDR['data type'])
    if data_type == 8:
        dtype = 'uint8'
    elif data_type > 8:
        dtype = 'uint16'

    wavelength_arr = HDR['wavelength']
    # remove the { & } at the start and end, and interpret as float
    wavelengths = np.array([
        float(_) for _ in wavelength_arr[1:-1].split(',')])

    HDR['wavelength'] = wavelengths
    HDR['shape'] = shape
    HDR['dtype'] = dtype
    HDR['dims'] = dims

    return HDR


def load_envi(header_file, data_file = None, data_suffix = '.dat') -> xr.DataArray:
    logger.info(f'Loading ENVI from {header_file}')
    header = read_header(header_file, process=True)

    header_file = Path(header_file)
    if not data_file:
        data_file = header_file.with_suffix(data_suffix)
    else:
        data_file = Path(data_file)

    if not data_file.is_file():
        raise FileNotFoundError(f'Could not find {data_file}')

    _mmmap_params = dict(dtype=header['dtype'], mode='r', shape=header['shape'])
    logger.debug(f'Memmap with {_mmmap_params}')
    cube_array = np.memmap(data_file, **_mmmap_params)

    cube = xr.DataArray(cube_array, dims=header['dims'],
                        coords=dict(W=header['wavelength']))
    logger.debug(f'Loaded cube: {cube}')
    return cube
# test

load_envi(header_file, data_file = None, data_suffix = '.dat') -> xr.DataArray: