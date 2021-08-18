# upper level script to keep things clean
import sys
import subprocess
#import the module that will do the data managements

def calculate_kde(rescale_option="normalise", cutoff_percentile=(0.5,99.5), kernel_size=9, bandwidth=0.05, \
                  prob_thresh=2, voxel_size=10, in_dir=None):
# def calculate_kde(rescale_option, cutoff_percentile, kernel_size, bandwidth, \
#                   prob_thresh, voxel_size, in_dir):
    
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
    #check that the rescaling option is valid
    norm_options = ["normalise", "cutoff", "rescale", "standardise"]
    if not rescale_option in norm_options:
        raise ValueError("Invalid rescaling option, please select from %s" %norm_options)
    if in_dir==None:
        #have to give a folder
        raise ValueError("in_dir (input folder) must be given")
    else:
        #replace all back slashes with a forward slash, removes issues with escapes
        in_dir = in_dir.replace('\\', '/')
    #parse the arguments to the main function that will run by a command line subprocess (see main doc for info)
    subprocess.run([sys.executable, "Processing.py", rescale_option, str(cutoff_percentile[0]),str(cutoff_percentile[1]), str(kernel_size), str(bandwidth), str(voxel_size), str(prob_thresh), in_dir])
    return

