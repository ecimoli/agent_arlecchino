import multiprocessing as mp
import argparse
import numpy as np
import DataManager
from sklearn.neighbors import KernelDensity
import os
from scipy.spatial import distance

import time

start = time.time()
np.set_printoptions(suppress=True)


def generate_voxel(voxel_size, ndim):
    """
    Generates a 3D voxel space that represents regularly spaced intervals along a dimension.
    Values represent each possible combination of values between the number of input axes.

    :param voxel_size:
    :param ndim: number of input variables (number of input files originally)
    :return: Array. N-dimensional array
    """
    voxrange = np.linspace(0., 1., voxel_size + 1)  # TODO this needs to accept different ranges of values
    voxgrid = np.array(np.meshgrid(*[voxrange] * ndim)).T.reshape(-1, ndim)
    return voxgrid


def kernel_density(kernel, kernel_bandwidth, voxgrid):
    """
    Calculates the kernel density estimate and returns the log density for each pixel in each voxel interval

    :param kernel: Array. Kernel to calculate the density for
    :param kernel_bandwidth: Float/Integer. Factor used to smooth the KDE
    :param voxgrid: Array. Voxel space representing a sample of the probability space, density is fit through this space
    :return: Array. Log density for each pixel in each voxel inerval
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


def calculate_fric(density, prob):
    """
    Calculates the functional richness index

    :param density: Array. Calculated kernel density estimate for a pixel given as a log density
    :param prob: User defined probability threshold
    :return: Float. Functional Richness value for pixel
    """
    fric = np.count_nonzero(density > prob, axis=0) / np.count_nonzero(density > 0, axis=0)
    return fric


def calculate_fre(density, voxel_size):
    """
    Calculatues functional evenness
    :param density: Array. Calculated kernel density estimate for a pixel given as a log density
    :param voxel_size: Integer. number of dimensions in the voxel space
    :return: Float. Function evenness estimate
    """
    # every pixel has a value in each of the 1331 combinations
    cell_dim = 1 / voxel_size
    cell_density = cell_dim * density.T  # This gives you a 2d array?
    cell_non_zero = cell_dim * (np.count_nonzero(density.T > 0, axis=1).astype(float) ** -1)
    cell_non_zero = cell_non_zero[:, np.newaxis]
    # create an array with the values repeated from cell_non_zero along the y axis
    cell_constants = np.repeat(cell_non_zero, cell_density.shape[-1], axis=1)
    min_values = np.minimum(cell_density, cell_constants)
    summed = np.sum(min_values, axis=1)
    return summed


def calculate_fdev(density, prob_threshold, voxel, kernel_dim):
    """
    Wrapper function for calculating the functional diversity.

    :param density: Array. Probability density function for the nxn kernel around a pixel
    :param prob_threshold: Integer or Float, User defined threshold for 'valid' pixels
    :param voxel: Array. n dimensional voxel space sampled from the KDE function
    :param kernel_dim: Integer. Size of the nxn kernel surrounding the pixel used to calculate the KDE
    :return: List of Floats. Functional diversity metric.
    """
    valid_density = np.apply_along_axis(diversity_calculator, 0, density, prob_threshold, voxel, kernel_dim)
    return valid_density


def diversity_calculator(density, prob_threshold, voxel, kernel_dim):
    """
    Calculates the functional diversity for a pixel based on the probability density function
    See calculate fde for description of parameters
    """
    valid_density = np.where(density >= prob_threshold)
    # find the center of gravity for the voxel space
    gravity = np.mean(voxel[valid_density], axis=0)
    # calculate distance between the pixel and the center of gravity
    eucdist = distance.cdist(voxel[valid_density], gravity.reshape(1, gravity.shape[0]))
    mean_dist = np.mean(eucdist)
    delta_diff = np.sum(np.abs(eucdist - mean_dist) / (kernel_dim ** 2))
    # final diversity metric
    diversity = mean_dist / (delta_diff + mean_dist)
    return diversity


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
    data, profile = DataManager.prepare_datasets(in_dir, scaling_method, cutoff, kernel_size)

    # generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
    voxel = generate_voxel(voxel_size, data[0].shape[0])

    # Create a pool to run process
    pool = mp.Pool(processes=mp.cpu_count())  # this pool will have the same number of processes as we have CPUs
    # this notation unpacks the list and sends the tuple of arguments to a subprocess operating on a CPU node
    log_density = pool.starmap(kernel_density, [(x, bandwidth, voxel) for x in data])
    # calculate the key functional traits and write to raster files
    functional_richness = pool.starmap(calculate_fric, [(x, prob_thresh) for x in log_density])
    DataManager.write_files_out(functional_richness, profile, kernel_size,
                                os.path.join(in_dir, 'out', 'functional_richness.tif'))
    functional_evenness = pool.starmap(calculate_fre, [(x, voxel_size, ) for x in log_density])
    DataManager.write_files_out(functional_evenness, profile, kernel_size,
                                os.path.join(in_dir, 'out', 'functional_evenness.tif'))
    functional_diversity = pool.starmap(calculate_fdev, [(x, prob_thresh, voxel, kernel_size) for x in log_density])
    DataManager.write_files_out(functional_diversity, profile, kernel_size,
                                os.path.join(in_dir, 'out', 'functional_diversity.tif'))
    print("Completed processing in %.3f seconds" % (time.time() - start))
    # close off multiprocessing pool
    pool.close()
