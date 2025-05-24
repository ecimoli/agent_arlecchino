
import os.path
import sys, os
import h5py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.axes_style('whitegrid');
import gc


#del X
#del X_all
#del X_stdz
#del Im_L1
gc.collect()
from pathlib import Path

def PlotSpectraAndMean(Spectra, Wv, fignum):
    ### Spectra is NBands x NSamps
    mu = np.mean(Spectra, axis=1)
    print(np.shape(mu))
    plt.figure(fignum)
    plt.plot(Wv, Spectra, 'c')
    plt.plot(Wv, mu, 'r')
    plt.show()
    return mu

def find_nearest(array, value):
    # Find nearest idx and val of value in array
    idx = (np.abs(array - value)).argmin()
    return idx, array[idx]

def create_dirs(path):
    if path[-1] != '/':
        path = os.path.dirname(path)
    if not (os.path.isdir(path)):
        os.makedirs(path)

def traverse_datasets(hdf_file):
    ' Function found on internet for parsing HDF5 files'

    def h5py_dataset_iterator(g, prefix=''):
        for key in g.keys():
            item = g[key]
            path = f'{prefix}/{key}'
            if isinstance(item, h5py.Dataset):  # test for dataset
                yield (path, item)
            elif isinstance(item, h5py.Group):  # test for group (go down)
                yield from h5py_dataset_iterator(item, path)

    for path, _ in h5py_dataset_iterator(hdf_file):
        yield path
