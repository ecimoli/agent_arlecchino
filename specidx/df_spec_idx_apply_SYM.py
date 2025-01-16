# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""
__version__ = '0.1'

import numpy as np
from dask.distributed import performance_report
from specidx.hyperspec_idx_wrap import *
from modules.spec_func import *
from modules.utilities_xr import *

# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress")
file_name = "2019_2018_ice_cores_means_refl"
spectra_file = folder_in / str(file_name + ".csv")  #

outfile = outfile_csv = folder_in / "2019_spec_idx_add.csv" # select your output file

# define folder and file reference vector to normalize image
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\STS_processing")
ref_file = ref_folder_in / "2019_STS_WR.csv"

# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_'+ file_name)):
    os.mkdir(os.path.join(folder_in, 'out_' + file_name))

data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress" + file_name)

daskreport_name = folder_in / 'dask-report.html'
# %% Set variables

# define if nan are converted to zeroes or viceversa
zero2nan = True
nan2zero = False

#define if image whould be normalized by a reference wavelength
ref_norm = 0

# define if smoothing
smoothing = 1
savgol_window = 9
savgol_polyorder = 1

# define if cropping
cropping = 1
w1_crop = 400
w2_crop = 810

first_derivative = 1
second_derivative = 1

multi_bands = [475, 560, 668, 717, 842]  # define bands of multispectral image.

# select a list of indices (tune wavelengths to your liking below)
index_list = ['NDI_587_621', 'R1_487', 'R2_508', 'R3_710', 'R4_730', 'R5_548', 'R6_531', 'SR_487_630', 'SR_508_630', 'SR_487_675', 'SR_508_675','NDI_621_587', 'NDI2_517_449', 'NDI3_fuco_499_509', 'NDVI', 'MSAVI2', 'GIT_THREEBAND_CHL', 'GIT_THREEBAND_CAR', 'GIT_THREEBAND_ANT', 'CRI1', 'CRI2',
              'TO', 'AUC', 'LAUC', 'ANMB_chla', 'ANMB_dddt', 'ANCB', 'ANCB_507_556', 'PRI_canopy', 'PRI_leaf', 'triPRI', 'CCI', 'ARI1', 'ARI2',
              'MTVI2', 'PSRI', 'SIPI', 'RGRI', 'PSSRa', 'PSSRb', 'PSSRc', 'REIP', 'Datt_Ccar', 'Datt_Cab', 'Car_ratio', 'PCKG_443_676',
              'dR1_487', 'dR2_508', 'dR3_710', 'dR4_730', 'dR5_548', 'dR_SR1_487_630', 'dR_SR2_508_630', 'dR_SR3_487_675', 'dR_SR4_508_675', 'dR_NDI1_dddt_487_675',
              'dR_NDI2_dddt_508_630', 'dR_NDI_fuco_499_509', 'dR_PRI_canopy', 'dR_PRI_leaf',
              'ddR_1_487', 'ddR_2_508', 'ddR_3_710', 'ddR_4_730', 'ddR_5_548', 'ddR_SR1_487_630',
              'ddR_SR2_508_630', 'ddR_SR3_487_675', 'ddR_SR4_508_675', 'ddR_NDI1_dddt_487_675',
              'ddR_NDI2_dddt_508_630', 'ddR_NDI_fuco_499_509', 'ddR_PRI_canopy', 'ddR_PRI_leaf']

# %% import data
# dask web interface: http://distributed.dask.org/en/latest/web.html
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
t0 = time.perf_counter()

spectra_df = pd.read_csv(spectra_file, sep=',', index_col=0)
spectra_df = spectra_df.transpose()
index_stack = pd.DataFrame()

# time check
t1 = time.perf_counter()
tdiff = t1 - t0
print("It took %.3f second to read the file" % (tdiff))

#%% filtering / averaging
#
# # Remove rows where the index name contains 'top2'
# spectra_df = spectra_df[~spectra_df.index.to_series().str.contains('top2')]
#
# # Create 'group' column based on the condition
# spectra_df['group'] = spectra_df.index.to_series().apply(lambda x: x[:2] if spectra_df.index.get_loc(x) < 11 else x[:3])
#
# # Keep all rows whose indexes are part of a group with at least three members
# spectra_df = spectra_df.groupby('group').filter(lambda x: len(x) >= 3)
#
# # Group by the 'group' column and multiply the columns
# multiplied_dataset = spectra_df.groupby('group').prod()
#
# # Sort the multiplied_dataset DataFrame by the original index order
# multiplied_dataset = multiplied_dataset.loc[sorted(multiplied_dataset.index, key = lambda x: list(spectra_df.index).index(x))]
#
# # Drop the 'group' column from the spectra_dataset DataFrame
# spectra_df = spectra_df.drop(columns='group')
#
# multiplied_dataset.to_csv(folder_in / "2019_2018_ice_cores_means_integrated.csv")
#
# spectra_df = multiplied_dataset*10

#%% filter samples
#
# samp_file = folder_in / "CE18_19_samples_integrated.xlsx"
#
# samp_array = pd.read_excel(samp_file, index_col=0)
#
# samp_array = samp_array[~samp_array.index.to_series().str.contains('top2')]
#
# # Create 'group' column based on the condition
# samp_array['group'] = samp_array.index.to_series().apply(lambda x: x[:2] if samp_array.index.get_loc(x) < 11 else x[:3])
#
# # Keep all rows whose indexes are part of a group with at least three members
# samp_array = samp_array.groupby('group').filter(lambda x: len(x) >= 3)
#
# # Group by the 'group' column and sum the numeric columns
# num_samp_array = samp_array.groupby('group').sum()
#
# # Sort the num_samp_array DataFrame by the original index order
# num_samp_array = num_samp_array.loc[sorted(num_samp_array.index, key = lambda x: list(samp_array.index).index(x))]
#
# # Group by 'group' column and substitute string columns with the first non-null value in the group
# string_samp_array = samp_array.select_dtypes(include=[object]).groupby('group').first()
#
# # Sort the string_samp_array DataFrame by the original index order
# string_samp_array = string_samp_array.loc[sorted(string_samp_array.index, key = lambda x: list(samp_array.index).index(x))]
#
# string_samp_array = string_samp_array['Location_label']
#
# # Concatenate the results
# samp_array = pd.concat([num_samp_array, string_samp_array], axis=1)
#
# samp_array.to_excel(folder_in / "CE18_19_samples_final_2_integrated.xlsx")

# %%  preprocessing for xarray
with performance_report(filename=daskreport_name):
    if cropping == 1:
        spectra_df = spectra_df.dropna(axis=1, how='all')
        minb = min(spectra_df.columns, key=lambda x: abs(x - w1_crop))
        maxb = min(spectra_df.columns, key=lambda x: abs(x - w2_crop))
        minbi = np.where(spectra_df.columns == minb)[0][0]
        maxbi = np.where(spectra_df.columns == maxb)[0][0]
        spectra_df = spectra_df.iloc[:, minbi:maxbi]

    if ref_norm == 1:
        ref_spectra = pd.read_csv(ref_file, sep=',', index_col=0)
        norm_spectra_df = ref_norm_xr(spectra_df, ref_spectra, dim=None)
        # outputs a copy of the pre-processed array

        norm_spectra_df.isel(wavelength=80).plot()
        ref_spectra.plot()
        spectra_df.isel(x=400, y=600).plot()
        norm_spectra_df.isel(x=400, y=600).plot()
        spectra_df = norm_spectra_df

    if smoothing == 1:
        # apply savgol filter
        spectra_df_smooth = savgol_filter(spectra_df, savgol_window, polyorder=savgol_polyorder) # more parameters can be addedd e.g., derivatives
        spectra_df_smooth = pd.DataFrame(data=spectra_df_smooth, columns=spectra_df.columns, index=spectra_df.index)  # 1st row as the column names
        # show a smoothed example
        spectra_df_smooth.T.plot()
        spectra_df.T.plot()

        spectra_df = spectra_df_smooth
    # convert zeros or nans
    if nan2zero:
        spectra_df.fillna(0)  # convert nans to zeros
    elif zero2nan:
        spectra_df = spectra_df.where(spectra_df != 0)  # convert zeros to nans

# time check
t2 = time.perf_counter()
tdiff = t2 - t0
print("It took %.3f second for this code to run" % (tdiff))

# %% Spectral derivatives computation
if first_derivative == 1:
    # calculate derivative spectra
    # 1st derivative
    spectra_dR_df = spectra_df.diff(axis=1)
    spectra_dR_df = spectra_dR_df.iloc[:, 1:]
    spectra_dR_df.T.plot()
    if second_derivative == 1:
        # 2nd derivative
        spectra_ddR_df = spectra_dR_df.diff(axis=1)
        spectra_ddR_df = spectra_ddR_df.iloc[:, 1:]
        spectra_ddR_df[0:20].T.plot()

# %% APPLY SPECTRAL INDICES REFL/TRANS
with performance_report(filename=daskreport_name):
    if 'R1_487' in index_list:
        R1_487_proc = f_R(spectral_array=spectra_df, w1=487)

    if 'R2_508' in index_list:
        R2_508_proc = f_R(spectral_array=spectra_df, w1=508)

    if 'R3_710' in index_list:
        R3_710_proc = f_R(spectral_array=spectra_df, w1=710)

    if 'R4_730' in index_list:
        R4_730_proc = f_R(spectral_array=spectra_df, w1=730)

    if 'R5_548' in index_list:
        R5_548_proc = f_R(spectral_array=spectra_df, w1=548)

    if 'R6_531' in index_list:
        R6_531_proc = f_R(spectral_array=spectra_df, w1=531)

    if 'SR_487_630' in index_list:
        SR_487_630_proc = f_SR(spectra_df, w1=487, w2=630,  client=client)

    if 'SR_508_630' in index_list:
        SR_508_630_proc = f_SR(spectra_df, w1=508, w2=630,  client=client)

    if 'SR_487_675' in index_list:
        SR_487_675_proc = f_SR(spectra_df, w1=487, w2=675,  client=client)

    if 'SR_508_675' in index_list:
        SR_508_675_proc = f_SR(spectra_df, w1=508, w2=675,  client=client)

    if 'NDI_587_621' in index_list:
        NDI_587_621_proc = f_NDI(spectral_array=spectra_df, w1=587, w2=621)

    if 'NDI2_517_449' in index_list:
        NDI2_517_449_proc = f_NDI(spectral_array=spectra_df, w1=517, w2=449)

    if 'NDI_621_587' in index_list:
        NDI_621_587_proc = f_NDI(spectral_array=spectra_df, w1=621, w2=587)

    if 'NDI3_fuco_499_509' in index_list:
        NDI3_fuco_499_509_proc = f_NDI(spectral_array=spectra_df, w1=499, w2=509)

    if 'NDVI' in index_list:
        NDVI_proc = f_NDVI(spectral_array=spectra_df, w1=550, w2=800)  # Other NDVIs 490:570  800:550  750:705

    if 'MSAVI2' in index_list:
        MSAVI2_proc = f_MSAVI2(spectral_array=spectra_df, w1=670, w2=800, client=client)

    if 'GIT_THREEBAND_CHL' in index_list:
        GIT_THREEBAND_CHL_proc = f_GIT_THREE_BAND(spectral_array=spectra_df, w1a=540, w1b=560, w2a=760, w2b=800,
                                                  w3a=760, w3b=800, client=client)

    if 'GIT_THREEBAND_CAR' in index_list:
        GIT_THREEBAND_CAR_proc = f_GIT_THREE_BAND(spectral_array=spectra_df,  w1a=510, w1b=520, w2a=690, w2b=710,
                                                  w3a=760, w3b=800, client=client)

    if 'GIT_THREEBAND_ANT' in index_list:
        GIT_THREEBAND_ANT_proc = f_GIT_THREE_BAND(spectral_array=spectra_df, w1a=530, w1b=570, w2a=690, w2b=710, w3a=760, w3b=800,
                                                   client=client)
    if 'CRI1' in index_list:
        CRI1_proc = f_CRI(spectral_array=spectra_df, w1=510, w2=550, client=client)

    if 'CRI2' in index_list:
        CRI2_proc = f_CRI(spectral_array=spectra_df, w1=510, w2=670,  client=client)

    if 'TO' in index_list:
        TO_proc = f_TO(spectral_array=spectra_df, w1=550, w2=670, w3=700, w4=800, client=client)

    if 'AUC' in index_list:
        AUC_proc = f_AUC(spectral_array=spectra_df, w1=650, w2=700, client=client)

    if 'LAUC' in index_list:
        LAUC_proc = f_LAUC(spectral_array=spectra_df, w1=650, w2=700,  client=client)

    if 'ANMB_chla' in index_list:
        ANMB_chla_proc = f_ANMB(spectral_array=spectra_df, w1=650, w2=700,  client=client)

    if 'ANMB_dddt' in index_list:
        ANMB_dddt_proc = f_ANMB(spectral_array=spectra_df, w1=507, w2=556,  client=client)

    if 'ANCB' in index_list:
        ANCB_proc = f_ANCB(spectral_array=spectra_df, w1=650, w2=700, client=client, constant_band=677)

    if 'ANCB_507_556' in index_list:
        ANCB_507_556_proc = f_ANCB(spectral_array=spectra_df, w1=507, w2=556, client=client, constant_band=530)

    if 'PRI_canopy' in index_list:
        PRI_canopy_proc = f_PRI(spectral_array=spectra_df, w1=531, w2=550,  client=client)

    if 'PRI_leaf' in index_list:
        PRI_leaf_proc = f_PRI(spectral_array=spectra_df, w1=531, w2=570,  client=client)

    if 'triPRI' in index_list:
        triPRI_proc = f_triPRI(spectral_array=spectra_df, w1=487, w2=508, w3=630, client=client)

    if 'triPRI2' in index_list:
        triPRI_proc = f_triPRI(spectral_array=spectra_df, w1=450, w2=490, w3=508, client=client)

    if 'triPRI3' in index_list:
        triPRI_proc = f_triPRI(spectral_array=spectra_df, w1=490, w2=520, w3=545, client=client)

    if 'triPRI4' in index_list:
        triPRI_proc = f_triPRI(spectral_array=spectra_df, w1=490, w2=520, w3=545, client=client)

    if 'triPRI5' in index_list:
        triPRI_proc = f_triPRI(spectral_array=spectra_df, w1=490, w2=520, w3=545, client=client)

    if 'CCI' in index_list:
        CCI_proc = f_CCI(spectral_array=spectra_df, w1=531, w2=645, client=client)

    if 'ARI1' in index_list:
        ARI1_proc = f_ARI1(spectral_array=spectra_df, w1=550, w2=700, client=client)

    if 'ARI2' in index_list:
        ARI2_proc = f_ARI2(spectral_array=spectra_df, w1=550, w2=700, w3=800,  client=client)

    if 'MTVI2' or 'MCARI2' in index_list:
        MTVI2_proc = f_MTVI2(spectral_array=spectra_df, w1=550, w2=670, w3=800,  client=client)

    if 'PSRI' in index_list:
        PSRI_proc = f_PSRI(spectral_array=spectra_df, w1=500, w2=678, w3=750, client=client)

    if 'SIPI' in index_list:
        SIPI_proc = f_SIPI(spectral_array=spectra_df, w1=445, w2=680, w3=800,  client=client)

    if 'RGRI' in index_list:
        RGRI_proc = f_RGRI(spectral_array=spectra_df, w1=699, w2=599, client=client)

    if 'Car_ratio' in index_list:
        Car_ratio_proc = f_RGRI(spectral_array=spectra_df, w1=570, w2=515, client=client)

    if 'PRI_norm' in index_list:
        PRI_norm_proc = f_PRI_norm(spectral_array=spectra_df, w1=531, w2=570, w3=670, w4=700, w5=800, client=client)

    if 'PSSRa' in index_list:
        PSSRa_proc = f_SR(spectral_array=spectra_df, w1=680, w2=800, client=client)

    if 'PSSRb' in index_list:
        PSSRb_proc = f_SR(spectral_array=spectra_df, w1=652, w2=800, client=client)

    if 'PSSRc' in index_list:
        PSSRc_proc = f_SR(spectral_array=spectra_df, w1=470, w2=800, client=client)

    if 'REIP' in index_list:
        REIP_proc = f_REIP(spectral_array=spectra_df, w1=670, w2=700, w3=740, w4=780, client=client)

    if 'Datt_Cab' in index_list:
        Datt_Cab_proc = f_Datt_Cab(spectral_array=spectra_df, w1=680, w2=710, w3=850, client=client)

    if 'Datt_Ccar' in index_list:
        Datt_Ccar_proc = f_Datt_Car(spectral_array=spectra_df, w1=550, w2=708, w3=672, client=client)

    if 'PCKG_443_676' in index_list:
        PCKG_443_676_proc = f_SR(spectral_array=spectra_df, w1=676, w2=443, client=client)

# %% APPLY SPECTRAL INDICES TO FIRST DERIVATIVE

    if 'dR1_487' in index_list:
        dR1_487_proc = f_R(spectra_dR_df, w1=487, client=client)

    if 'dR2_508' in index_list:
        dR2_508_proc = f_R(spectra_dR_df, w1=508, client=client)

    if 'dR3_710' in index_list:
        dR3_710_proc = f_R(spectra_dR_df, w1=710, client=client)

    if 'dR4_730' in index_list:
        dR4_730_proc = f_R(spectra_dR_df, w1=730, client=client)

    if 'dR5_548' in index_list:
        dR5_548_proc = f_R(spectra_dR_df, w1=548, client=client)

    if 'dR5_531' in index_list:
        dR5_548_proc = f_R(spectra_dR_df, w1=531, client=client)

    if 'dR_SR1_487_630' in index_list:
        dR_SR1_487_630_proc = f_SR(spectra_dR_df, w1=487, w2=630,  client=client)

    if 'dR_SR2_508_630' in index_list:
        dR_SR2_508_630_proc = f_SR(spectra_dR_df, w1=508, w2=630,  client=client)

    if 'dR_SR3_487_675' in index_list:
        dR_SR3_487_675_proc = f_SR(spectra_dR_df, w1=487, w2=675,  client=client)

    if 'dR_SR4_508_675' in index_list:
        dR_SR4_508_675_proc = f_SR(spectra_dR_df, w1=508, w2=675,  client=client)

    if 'dR_NDI1_dddt_487_675' in index_list:
        dR_NDI1_dddt_487_675_proc = f_NDI(spectra_dR_df, w1=487, w2=675)

    if 'dR_NDI2_dddt_508_630' in index_list:
        dR_NDI2_dddt_508_630_proc = f_NDI(spectra_dR_df, w1=508, w2=630)

    if 'dR_NDI_fuco_499_509' in index_list:
        dR_NDI_fuco_499_509_proc = f_NDI(spectra_dR_df, w1=499, w2=509)

    if 'dR_PRI_canopy' in index_list:
        dR_PRI_canopy_proc = f_PRI(spectra_dR_df, w1=531, w2=550,  client=client)

    if 'dR_PRI_leaf' in index_list:
        dR_PRI_leaf_proc = f_PRI(spectra_dR_df, w1=531, w2=570,  client=client)

# %% APPLY SPECTRAL INDICES TO SECOND DERIVATIVE

    if 'ddR_1_487' in index_list:
        ddR_1_487_proc = f_R(spectra_ddR_df, w1=487, client=client)

    if 'ddR_2_508' in index_list:
        ddR_2_508_proc = f_R(spectra_ddR_df, w1=508, client=client)

    if 'ddR_3_710' in index_list:
        ddR_3_710_proc = f_R(spectra_ddR_df, w1=710, client=client)

    if 'ddR_4_730' in index_list:
        ddR_4_730_proc = f_R(spectra_ddR_df, w1=730, client=client)

    if 'ddR_5_548' in index_list:
        ddR_5_548_proc = f_R(spectra_ddR_df, w1=548, client=client)

    if 'ddR_SR1_487_630' in index_list:
        ddR_SR1_487_630_proc = f_SR(spectra_ddR_df, w1=487, w2=630,  client=client)

    if 'ddR_SR2_508_630' in index_list:
        ddR_SR2_508_630_proc = f_SR(spectra_ddR_df, w1=508, w2=630,  client=client)

    if 'ddR_SR3_487_675' in index_list:
        ddR_SR3_487_675_proc = f_SR(spectra_ddR_df, w1=487, w2=675,  client=client)

    if 'ddR_SR4_508_675' in index_list:
        ddR_SR4_508_675_proc = f_SR(spectra_ddR_df, w1=508, w2=675,  client=client)

    if 'ddR_NDI1_dddt_487_675' in index_list:
        ddR_NDI1_dddt_487_675_proc = f_NDI(spectra_ddR_df, w1=487, w2=675)

    if 'ddR_NDI2_dddt_508_630' in index_list:
        ddR_NDI2_dddt_508_630_proc = f_NDI(spectra_ddR_df, w1=508, w2=630)

    if 'ddR_NDI_fuco_499_509' in index_list:
        ddR_NDI_fuco_499_509_proc = f_NDI(spectra_ddR_df, w1=499, w2=509)

    if 'ddR_PRI_canopy' in index_list:
        ddR_PRI_canopy_proc = f_PRI(spectra_ddR_df, w1=531, w2=550,  client=client)

    if 'ddR_PRI_leaf' in index_list:
        ddR_PRI_leaf_proc = f_PRI(spectra_ddR_df, w1=531, w2=570,  client=client)


# %% Merge indices in single dataframe

for idx in index_list:
    print(idx + "_proc")
    index_stack = pd.concat([index_stack, vars()[idx + "_proc"]], axis=1)

index_stack.to_csv(outfile_csv)

