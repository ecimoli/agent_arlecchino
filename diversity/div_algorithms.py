import multiprocessing as mp
import argparse

import numpy as np
from sklearn.neighbors import KernelDensity
from scipy.spatial import ConvexHull
import os
from scipy.spatial import distance
import subprocess
import sys
import time
import xarray as xr
import dask.array as da
# %% import HSS modules

# %%
start = time.time()
np.set_printoptions(suppress=True)


def calculate_kde(rescale_option="normalise", cutoff_percentile=(0.5, 99.5), kernel_size=3, bandwidth=0.05,
                  prob_thresh=2, voxel_size=10, in_dir=None):
    """
    This function acts as a wrapper around the main processing workflow. It parses the key input variables to a subprocess
    that executes via the command line. This allows for the workflow to be more easily imported and reused in other scripts.
    It also allows for more control over the input variables without needing to alter the main script body, which can lead
    to errors.

    :param rescale_option: Method to use for image scaling. Available options are given in 'norm_options' list. String.
    :param cutoff_percentile: Lower and upper bounds to use when rescaling to pre-defined range. Input values must be floats. Tuple.
    :param kernel_size: Size of the kernel used in the density estimator. Kernel will be nxn pixels. Integer.
    :param bandwidth: Bandwidth value to use in the density estimator. Controls the degree of smoothing. Float.
    :param prob_thresh: Minimum value taken as acceptable in the final trait probability distribution. Float or integer.
    :param voxel_size: Size of the voxel space to generate, represents the number of intervals to sample in the distribution space. Integer
    :param in_dir: Path to directory containing the required input files. Will also be used as the output subdirectory.
    :return:
    """
    # check that the rescaling option is valid
    norm_options = ["normalise", "cutoff", "rescale", "standardise"]
    if not rescale_option in norm_options:
        raise ValueError("Invalid rescaling option, please select from %s" % norm_options)
    if in_dir == None:
        # have to give a folder
        raise ValueError("in_dir (input folder) must be given")
    else:
        # replace all back slashes with a forward slash, removes issues with escapes
        in_dir = in_dir.replace('\\', '/')
    # parse the arguments to the main function that will run by a command line subprocess (see main doc for info)
    subprocess.run(
        [sys.executable, "Processing.py", rescale_option, str(cutoff_percentile[0]), str(cutoff_percentile[1]),
         str(kernel_size), str(bandwidth), str(voxel_size), str(prob_thresh), in_dir])
    return


def generate_voxel(voxel_size, min, max, ndim):
    """
    Generates a 3D voxel space that represents regularly spaced intervals along a dimension.
    Values represent each possible combination of values between the number of input axes.

    :param voxel_size:
    :param ndim: number of input variables (number of input files originally)
    :return: Array. N-dimensional array
    """
    voxrange = np.linspace(min, max, voxel_size + 1)
    voxmesh = np.array(np.meshgrid(*[voxrange] * ndim))
    voxgrid = voxmesh.T.reshape(-1, ndim)
    return voxgrid, voxmesh


def generate_ndcell_xr(n_cells, min, max, ndim, trait_names):
    """
    Generates a 3D voxel space that represents regularly spaced intervals along a dimension.
    Values represent each possible combination of values between the number of input axes.

    :param voxel_size:
    :param ndim: number of input variables (number of input files originally)
    :return: Array. N-dimensional array
    """
    cells_range = np.linspace(min, max, n_cells + 1)
    cells_label = np.linspace(min, (n_cells + 1) ** ndim, (n_cells + 1) ** ndim)
    gridmesh = np.array(np.meshgrid(*[cells_range] * ndim))
    cells = gridmesh.T.reshape(-1, ndim)
    cells_xr = xr.DataArray(cells, dims=['nd_cell', 'traits'],
                            coords={'nd_cell': cells_label, 'traits': trait_names})
    return cells_xr


def kernel_density(kernel, kernel_bandwidth, voxgrid):
    """
    Calculates the kernel density estimate and returns the log density for each pixel in each voxel interval

    :param kernel: Array. Kernel to calculate the density for
    :param kernel_bandwidth: Float/Integer. Factor used to smooth the KDE
    :param voxgrid: Array. Voxel space representing a sample of the probability space, density is fit through this space
    :return: Array. Log density for each pixel in each voxel interval
    """
    kde = KernelDensity(kernel='gaussian', bandwidth=kernel_bandwidth)
    holding_array = np.zeros((voxgrid.shape[0], kernel.shape[-1]))
    # Keeping the for loop here is marginally faster than using apply_along_axis, so it's here for now
    for pix in list(range(kernel.shape[-1])):
        sub_array = kernel[:, :, pix].T
        kde.fit(sub_array)
        holding_array[:, pix] = np.exp(kde.score_samples(voxgrid))
    # this will return an array where the columns represent the pixels, and the rows are the densities across the voxel
    return holding_array


def kernel_density_xr(kernels_xr, cells_xr, bandwidth):
    """
    Calculates the kernel density estimate and returns the log density for each pixel in each voxel interval

    :param kernel: Array. Kernel to calculate the density for
    :param kernel_bandwidth: Float/Integer. Factor used to smooth the KDE
    :param voxgrid: Array. Voxel space representing a sample of the probability space, density is fit through this space
    :return: Array. Log density for each pixel in each voxel interval
    """
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
    kernel_group = kernels_xr.groupby('gridcell', squeeze=True)
    kernel_pix = kernel_group.map(kde.fit)
    kde.fit(kernel_pix)
    density_pix = np.exp(kde.score_samples(cells_xr))

    # this will return an array where the columns represent the pixels, and the rows are the densities across the voxel
    return density_pix


def kernel_density_pix_nan(kernel_group, cells_xr, bandwidth, n_nan):
    """
    Calculates the kernel density estimate and returns the log density for each pixel in each voxel interval

    :param kernel: Array. Kernel to calculate the density for
    :param kernel_bandwidth: Float/Integer. Factor used to smooth the KDE
    :param voxgrid: Array. Voxel space representing a sample of the probability space, density is fit through this space
    :return: Array. Log density for each pixel in each voxel interval
    """
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
    if np.count_nonzero(np.isnan(kernel_group)) > n_nan:
        return np.full(len(cells_xr), np.nan)
    else:
        kernel_group[np.isnan(kernel_group)] = 0.01
        kde.fit(kernel_group)
        density_pix = np.exp(kde.score_samples(cells_xr))
        # this will return an array where the columns represent the pixels, and the rows are the densities across the voxel
        return density_pix

def kernel_density_pix(kernel_group, cells_xr, bandwidth):
    """
    Calculates the kernel density estimate and returns the log density for each pixel in each voxel interval

    :param kernel: Array. Kernel to calculate the density for
    :param kernel_bandwidth: Float/Integer. Factor used to smooth the KDE
    :param voxgrid: Array. Voxel space representing a sample of the probability space, density is fit through this space
    :return: Array. Log density for each pixel in each voxel interval
    """
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)

    kde.fit(kernel_group)
    density_pix = np.exp(kde.score_samples(cells_xr))
    # this will return an array where the columns represent the pixels, and the rows are the densities across the voxel
    return density_pix

def kernel_density_pix_nan(kernel_group, cells_xr, bandwidth):
    """
    Calculates the kernel density estimate and returns the log density for each pixel in each voxel interval

    :param kernel: Array. Kernel to calculate the density for
    :param kernel_bandwidth: Float/Integer. Factor used to smooth the KDE
    :param voxgrid: Array. Voxel space representing a sample of the probability space, density is fit through this space
    :return: Array. Log density for each pixel in each voxel interval
    """
    kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
    print(type(kernel_group))
    # kernel_group = np.asarray(kernel_group)
    # kernel_group = kernel_group.map(lambda x: x.dropna(dim='window'))
    # kernel_group = kernel_group.dropna(dim='window')
    kde.fit(kernel_group)
    density_pix = np.exp(kde.score_samples(cells_xr))
    # this will return an array where the columns represent the pixels, and the rows are the densities across the voxel
    return density_pix

def drop_nans(block):
    # Create a boolean mask of where NaN values are located in the block
    mask = np.isnan(block)
    # Use the mask to filter out the NaN values in the block
    return block[~mask]

# Create a random Dask array with some NaN values
x = da.from_array(np.random.random((10, 10)), chunks=(5, 5))
x[2, 2] = np.nan

# Use map_blocks to apply the `drop_nans` function to every block in the Dask array
y = x.map_blocks(drop_nans, dtype=x.dtype)

def kde_fric_pix(density_pix, norm=None, prob_thresh=None):
    """
    Calculates the functional richness index

    :param density: Array. Calculated kernel density estimate for a pixel given as a log density
    :param prob: User defined probability threshold
    :return: Float. Functional Richness value for pixel
    """
    if prob_thresh is None:
        prob_thresh = 0

    richness_pix = np.count_nonzero(density_pix > prob_thresh)
    fric_cell = richness_pix / np.count_nonzero(density_pix > 0)
    fric_perc = (richness_pix / np.count_nonzero(density_pix > 0)) * 100

    if norm is None:
        return richness_pix
    elif norm == 1:
        return fric_cell
    elif norm == 100:
        return fric_perc


def kde_feve_pix(density_pix, ndim, n_cells, prob_thresh=None):
    """
    Calculatues functional evenness
    :param density: Array. Calculated kernel density estimate for a pixel given as a log density
    :param n_cells: Integer. number of dimensions in the voxel space
    :return: Float. Function evenness estimate
    """
    if prob_thresh is None:
        prob_thresh = 0

    # every pixel has a value in each of the 1331 combination s
    cell_dim = 1 / n_cells
    cell_density = (cell_dim ** ndim * density_pix.T)

    # create an imaginary trait distribution occupying the same functional volume with uniform probabilities throughout.
    cell_non_zero = cell_dim * (np.count_nonzero(density_pix.T > prob_thresh, axis=0).astype(float) ** -1)
    cell_non_zero = cell_non_zero[np.newaxis]
    # create an array with the values repeated from cell_non_zero along the y axis
    cell_constants = np.repeat(cell_non_zero, cell_density.shape[-1], axis=0)
    # overlap between the TPD of the considered unit and the imaginary trait distribution
    min_values = np.minimum(cell_density, cell_constants)
    evenness_pix = np.sum(min_values, axis=0)
    return evenness_pix

def kde_fdiv_pix(density_pix, cells_xr, ndim, n_cells, prob_thresh=None):
    """
    Calculates the functional diversity for a pixel based on the probability density function
    See calculate fde for description of parameters
    """
    if prob_thresh is None:
        prob_thresh = 0

    # density_pix[density_pix < float(prob_thresh)] = 0 # TODO check if this makes sense or remove
    mask = density_pix != 0

    cell_dim = 1 / n_cells
    cell_density = cell_dim ** ndim * density_pix

    # find the center of gravity for the hypervolume grid space
    gravity = np.average(cells_xr[mask[0, :], :], axis=0,
                         weights=density_pix[mask])  # TODO check if weights are ok, density or cell density?
    # calculate distance between each cell and the center of gravity (Carmona 2019 eq 5)
    # creates a tile of replicates of the center of gravity that matches the number of pixels in the kernel
    # that are above the threshold
    eucdist_pix_kernel = distance.cdist(cells_xr[mask[0, :], :],
                                        np.tile(gravity, (cells_xr[mask[0, :], :].shape[0], 1)))
    # Carmona 2019 eq 6
    mean_dist_pix_kernel = np.mean(eucdist_pix_kernel[:, 0])
    # Carmona 2019 eq 7
    delta_diff = np.sum(cell_density[mask] * (eucdist_pix_kernel[:, 0] - mean_dist_pix_kernel))
    # Carmona 2019 eq 8
    delta_diff_abs = np.sum(cell_density[mask] * np.abs((eucdist_pix_kernel[:, 0] - mean_dist_pix_kernel)))
    # final divergence metric  Carmona 2019 eq 9
    divergence_pix = (delta_diff + mean_dist_pix_kernel) / (delta_diff_abs + mean_dist_pix_kernel)
    return divergence_pix


def calculate_kde_fric(density, norm=None, prob_thresh=None):
    """
    Calculates the functional richness index

    :param density: Array. Calculated kernel density estimate for a pixel given as a log density
    :param prob: User defined probability threshold
    :return: Float. Functional Richness value for pixel
    """
    if prob_thresh is None:
        prob_thresh = 0

    if norm is None:
        fric = density.where(density > prob_thresh).count(axis=0)
    elif norm == 1:
        fric = density.where(density > prob_thresh).count(axis=0) / np.count_nonzero(density > 0, axis=0)
    elif norm == 100:
        fric = (density.where(density > prob_thresh).count(axis=0) / np.count_nonzero(density > 0, axis=0)) * 100

    return fric


def calculate_kde_feve(density, ndim, n_cells, prob_thresh=None):
    """
    Calculatues functional evenness
    :param density: Array. Calculated kernel density estimate for a pixel given as a log density
    :param n_cells: Integer. number of dimensions in the voxel space
    :return: Float. Function evenness estimate
    """
    if prob_thresh is None:
        prob_thresh = 0

    # convert to nan any

    # density[density < prob_thresh] = 0 # TODO verify if this makes sense

    # every pixel has a value in each of the 1331 combination s
    cell_dim = 1 / n_cells
    cell_density = cell_dim ** ndim * density.T  # TODO verify if cell_dim needs to account for dimensionality

    # create an imaginary trait distribution occupying the same functional volume with uniform probabilities throughout.
    cell_non_zero = cell_dim ** ndim * (np.count_nonzero(density.T > prob_thresh, axis=1).astype(float) ** -1)
    cell_non_zero = cell_non_zero[:, np.newaxis]
    # create an array with the values repeated from cell_non_zero along the y axis
    cell_constants = np.repeat(cell_non_zero, cell_density.shape[-1], axis=1)
    # overlap between the TPD of the considered unit and the imaginary trait distribution
    min_values = np.minimum(cell_density, cell_constants)
    summed = np.sum(min_values, axis=1)
    return summed


def calculate_kde_fdiv(density, ndim, n_cells, cells_xr, prob_thresh=None, old_dim=None):
    """
    Calculates the functional diversity for a pixel based on the probability density function
    See calculate fde for description of parameters
    """
    if prob_thresh is None:
        prob_thresh = 0

    # density[density < float(prob_thresh)] = 0 # TODO check this makes sense
    mask = density >= prob_thresh

    cell_dim = 1 / n_cells
    cell_density = cell_dim ** ndim * density

    # find the center of gravity for the hypervolume grid space
    gravity = np.zeros((ndim, density.shape[-1]))
    mean_dist = []
    divergence = []
    # Keeping the for loop here is marginally faster than using apply_along_axis, so it's here for now
    for pix in list(range(density.shape[-1])):
        gravity[:, pix] = np.average(cells_xr[mask[:, pix]], axis=0, weights=density[
            mask[:, pix], pix])  # TODO check if weights are ok, density or cell density?
        # calculate distance between each cell and the center of gravity (Carmona 2019 eq 5)
        # creates a tile of replicates of the center of gravity that matches the number of pixels in the kernel
        # that are above the threshold
        eucdist_pix_kernel = distance.cdist(cells_xr[mask[:, pix]],
                                            np.tile(gravity[:, pix], (cells_xr[mask[:, pix]].shape[0], 1)))
        # Carmona 2019 eq 6
        mean_dist_pix_kernel = np.mean(eucdist_pix_kernel[:, 0])
        # Carmona 2019 eq 7
        delta_diff = np.sum(cell_density[mask[:, pix], pix] * (eucdist_pix_kernel[:, 0] - mean_dist_pix_kernel))
        # Carmona 2019 eq 8
        delta_diff_abs = np.sum(
            cell_density[mask[:, pix], pix] * np.abs((eucdist_pix_kernel[:, 0] - mean_dist_pix_kernel)))
        # final divergence metric  Carmona 2019 eq 9
        divergence_pix = (delta_diff + mean_dist_pix_kernel) / (delta_diff_abs + mean_dist_pix_kernel)
        divergence.append(divergence_pix)
    if old_dim is None:
        combined = xr.concat(divergence, dim='gridcell')
    else:
        combined = xr.concat(divergence, dim='gridcell')
        combined = combined.assign_coords(gridcell=old_dim.set_names(["latitude", "longitude"]))

    return combined


# TODO add dissimilarity matrix
'''
# Dissimilary matrix to measure association between spectral diversity original proxies of diversity
# We assessed the association between species spectral, functional and phylogenetic distance using spectral,
# functional and phylogenetic dissimilarity matrices. The spectral dissimilarity matrix
# was based on Manhattan distances among species' mean spectra acquired at the leaf level.

# Diversity metrics 
# We calculated spectral, functional and phylogenetic diversity based on qD(TM)40, which uses a dissimilarity matrix and
# a community matrix of species presence/absence or abundance weights as input
# data. Defined as a quantity of distance, qD(TM) calculates the effective number of
# spectrally, functionally or phylogenetically distinct units in a community (which
# can be species, other phylogenetic or functional groups, individuals or image
# pixels) based on the number of units, the regularity (evenness) and dispersion
# of their distribution in mathematical space (see below).I shall make it
'''


# TODO add other metrics

def convex_hull_fric(stack, colormap=None):
    if colormap is None:
        colormap = None

    fig = plt.figure()

    x = stack[:, :, 0].flatten()
    y = stack[:, :, 1].flatten()
    z = stack[:, :, 2].flatten()

    array_tuple = (x, y, z)
    traits_flatten = np.vstack(array_tuple).T

    hull = ConvexHull(traits_flatten)
    # find centroid
    cx = np.mean(hull.points[hull.vertices, 0])
    cy = np.mean(hull.points[hull.vertices, 1])
    cz = np.mean(hull.points[hull.vertices, 2])


def convex_hull_feve(stack, colormap=None):
    if colormap is None:
        colormap = None

    fig = plt.figure()

    x = stack[:, :, 0].flatten()
    y = stack[:, :, 1].flatten()
    z = stack[:, :, 2].flatten()

    array_tuple = (x, y, z)
    traits_flatten = np.vstack(array_tuple).T

    hull = ConvexHull(traits_flatten)


def convex_hull_fdiv(stack, colormap=None):
    if colormap is None:
        colormap = None

    fig = plt.figure()

    x = stack[:, :, 0].flatten()
    y = stack[:, :, 1].flatten()
    z = stack[:, :, 2].flatten()

    array_tuple = (x, y, z)
    traits_flatten = np.vstack(array_tuple).T

    hull = ConvexHull(traits_flatten)


# Rossi et all
# Convex hull
# volume
# (CHV)
# CHV calculates the volume of
# pixels forming a convex hull,
# using the first three principal
# components of the reflectance
# data.
# Dahlin (2016)
#
# Coefficient
# of variation
# (CV)
# CV calculates the ratio between
# the standard deviation and the
# mean of the reflectance value
# at a specific wavelength,
# averaged over all wavelengths.
# Wang, Gamon,
# Cavender-Bares,
# et al. (2018)
#
# Spectral
# species
# richness
# Defines the number of spectral
# species based on clustering of
# the reflectance signal.Feret and Asner
# (2014)


if __name__ == '__main__':
    # set up an argument parser for the cmd line execution (sorry :()
    parser = argparse.ArgumentParser(description='Parser for key variables to use')
    parser.add_argument('rescale_method', type=str, help='Method you want to use to rescale')
    parser.add_argument('cutoff', nargs="+", action='append', help='Cutoff threshold for normalisation as a tuple')
    parser.add_argument('kernel_size', type=int)
    parser.add_argument('bandwidth', type=float, help='bandwidth for kernel density estimation (smoothing parameter)')
    parser.add_argument('voxel_size', type=int, help='size of the 3d voxel, i.e. number of points to sample in the kde')
    parser.add_argument('prob_threshold', type=int, help='base probability threshold for TPD')
    parser.add_argument('input_folder', type=str, help='folder containing input datasets')
    args = parser.parse_args()
    print(args)

    # write the args to variables which we can use in processing
    kernel_size = int(args.kernel_size)
    bandwidth = float(args.bandwidth)
    voxel_size = int(args.voxel_size)
    scaling_method = args.rescale_method
    # unpack and convert to a tuple of floats
    cutoff = tuple(float(x) for x in args.cutoff[0])
    prob_thresh = float(args.prob_threshold)
    in_dir = args.input_folder
    if not os.path.exists(os.path.join(in_dir, 'out')):
        os.mkdir(os.path.join(in_dir, 'out'))
    # run the data management subroutine to get the data ready to process
    from diversity import data_manager

    data, profile = data_manager.prepare_datasets(in_dir, scaling_method, cutoff, kernel_size)

    # generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
    voxel = generate_voxel(voxel_size, data[0].shape[0])
    # Create a pool to run process
    pool = mp.Pool(processes=mp.cpu_count())  # this pool will have the same number of processes as we have CPUs
    # this notation unpacks the list and sends the tuple of arguments to a subprocess operating on a CPU node
    log_density = pool.starmap(kernel_density, [(x, bandwidth, voxel) for x in data])
    # calculate the key functional traits and write to raster files
    functional_richness = pool.starmap(calculate_fric, [(x, prob_thresh) for x in log_density])
    data_manager.write_files_out(functional_richness, profile, kernel_size,
                                 os.path.join(in_dir, 'out', 'functional_richness.tif'))
    functional_evenness = pool.starmap(calculate_fre, [(x, voxel_size) for x in log_density])
    data_manager.write_files_out(functional_evenness, profile, kernel_size,
                                 os.path.join(in_dir, 'out', 'functional_evenness.tif'))
    functional_diversity = pool.starmap(calculate_fdev, [(x, prob_thresh, voxel, kernel_size) for x in log_density])
    data_manager.write_files_out(functional_diversity, profile, kernel_size,
                                 os.path.join(in_dir, 'out', 'functional_diversity.tif'))
    print("Completed processing in %.3f seconds" % (time.time() - start))
    # close off multiprocessing pool
    pool.close()
