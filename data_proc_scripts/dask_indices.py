# -*- coding: utf-8 -*-
"""
@author:         Arko Lucieer
@organization:   TerraLuma (University of Tasmania)
@detail:         This script is an example of processing hyperspectral imagery with
                 with xarray and dask for parallel processing and efficient memory management

@created:        6 July 2021
@modified:       6 July 2021
@version:        20210607

@change:         NA
"""

from pathlib import Path
import time
import rasterio
import rioxarray as rio
# import requests
import matplotlib.pyplot as plt
import xarray as xr
import dask
from dask.distributed import Client, progress
# from dask.diagnostics import ProgressBar
# from dask.diagnostics import Profiler, ResourceProfiler, CacheProfiler
# from dask.diagnostics import visualize
from dask.distributed import performance_report

from skimage.segmentation import slic

indir = Path(r"C:\Data2\20210107_Riveaux")
# img_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub.dat'
img_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol.dat'
out_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_ndvi.tif'
daskreport_name = indir / 'dask-report.html'

WRITE_TIF = False

if __name__ == '__main__':
    # freeze_support()

    # pbar = ProgressBar()
    # pbar.register()

    # dask web interface: http://distributed.dask.org/en/latest/web.html
    client = Client(processes=False)
    print(client)
    print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
    input("Press Enter to continue...")
    t0 = time.perf_counter()

    # rasterio properties
    # https://automating-gis-processes.github.io/CSC18/lessons/L6/reading-raster.html
    # https://rasterio.readthedocs.io/en/stable/quickstart.html
    with rasterio.open(img_name) as src:
        nbands = src.count
        ncols = src.width
        nrows = src.height
        print(src.profile)

    # open xarray with chunks creates a dask array
    xda = rio.open_rasterio(img_name, chunks={'band': 1, 'x': 3000, 'y': 3000})
    print(xda)
    # ds = ds.to_dataset("hyper")
    # ds.isel(band=102).hyper.plot(robust=True,cmap='viridis')

    t1 = time.perf_counter()
    tdiff = t1 - t0
    print("It took %.3f second to read the file" % (tdiff))

    # ds = ds.where(ds >= 0.0)
    # ds = ds.where(ds <= 1.0)

    nir = xda.sel(band=135)
    red = xda.sel(band=94)
    ndvi = (nir - red) / (nir + red)

    # Example of calculating mean reflectance using all bands
    # ndvi = ds.mean(dim='band')
    print('projected dataset size (Gb): ', ndvi.nbytes / 1e9)
    print(ndvi)

    with performance_report(filename=daskreport_name):
        # ndvi = client.persist(ndvi)
        ndvi = client.compute(ndvi)
        new_xda = ndvi.result()
        plt.figure()
        im = new_xda.plot.imshow(cmap='BrBG')  # , vmin=0.3, vmax=1)
        plt.axis('equal')
        plt.show()

    if WRITE_TIF:
        new_xda.rio.write_crs(xda.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        new_xda.rio.update_encoding(xda.encoding, inplace=True)
        print(new_xda.attrs, new_xda.encoding, new_xda.rio.crs, new_xda.rio.nodata)
        new_xda.rio.to_raster(out_name)

        # Create COG:
        # In [1]: ! rio cogeo create in.tif in_COG.tif
        # visualisze COG in browser
        # In [2]: ! rio viz file.tif

        # Testing  creation of COG Geotiff programmatically
        # from rasterio.io import MemoryFile
        # #from rasterio.transform import from_bounds

        # from rio_cogeo.cogeo import cog_translate
        # from rio_cogeo.profiles import cog_profiles
        # src_profile = dict(
        #     driver="GTiff",
        #     dtype="float32",
        #     count=1,
        #     height=nrows,
        #     width=ncols,
        #     crs=xda.rio.crs,
        #     transform=xda.rio.transform)
        # with MemoryFile() as memfile:
        #     with memfile.open(**src_profile) as mem:
        #         # Populate the input file with numpy array
        #         mem.write(new_xda)

        #         dst_profile = cog_profiles.get("deflate")
        #         cog_translate(
        #             mem,
        #             "my-output-cog.tif",
        #             dst_profile,
        #             in_memory=True,
        #             quiet=True,
        #         )

    # with performance_report(filename="dask-report.html"):
    # with client.get_task_stream(plot='save', filename='task-stream.html') as ts:

    # with Profiler() as prof, ResourceProfiler() as rprof, CacheProfiler() as cprof:
    #     #ndvi = ndvi.compute()
    #     #ndvi = ndvi.persist()
    #     #ndvi.plot.imshow()
    #     #ndvi2d = ndvi.squeeze()
    #     plt.figure()
    #     ndvi = ndvi.compute()
    #     im = ndvi.plot.imshow(cmap='BrBG', vmin=0.3, vmax=1)
    #     plt.axis('equal')
    #     plt.show()
    #     visualize([prof, rprof, cprof])

    # doubleds = ds.astype(float)
    # segments = slic(doubleds, n_segments=100, compactness=10)
    # result2 = segments.compute()
    # im = segments.plot.imshow(cmap='viridis', vmin=-0.5, vmax=1)

    t2 = time.perf_counter()
    tdiff = t2 - t0
    print("It took %.3f second for this code to run" % (tdiff))

