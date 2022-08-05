
import seaborn as sns
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import math
import numpy as np
from scipy.optimize import curve_fit

in_dir = Path(r"F:\scale_area_dataset")
file_merge = in_dir / "processing_record_area_FD_merge.xlsx"  #
sheet_to_df_map = pd.read_excel(file_merge, sheet_name='Eve_correct')

fig, ax = plt.subplots()

polyline_UAS = np.linspace(0, 14, 100)
polyline_plane = np.linspace(6, 62, 100)

# Define Function to calculate the exponential with constants a and b
def power_law(x, a, b):
    return a*np.power(x, b)

def log_law(x, a, b, c): # x-shifted log
    return a*np.log(x + b) + c
#%%
# UAS points
plt.scatter(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S1_Mean'][0:10],  marker='.', color='tab:purple', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S2_Mean'][0:10],  marker='.', color='darkgoldenrod', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S3_Mean'][0:10],  marker='.', color='tab:green', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S4_Mean'][0:10],  marker='.', color='tab:blue', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['T1_Mean'][0:10],  marker='.', color='tab:red', alpha=0.5, label='line with select markers')

#
plt.plot(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S1_Mean'][0:10], color='tab:purple', alpha=0.8)
plt.plot(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S2_Mean'][0:10], color='darkgoldenrod', alpha=0.8)
plt.plot(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S3_Mean'][0:10], color='tab:green', alpha=0.8)
plt.plot(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['S4_Mean'][0:10], color='tab:blue', alpha=0.8)
plt.plot(sheet_to_df_map['Win_size(m)'][0:10], sheet_to_df_map['T1_Mean'][0:10], color='tab:red', alpha=0.8)

# polynomial fit
# model_UAS_1 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S1_Mean'][0:9], 4))
# model_UAS_2 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S2_Mean'][0:9], 4))
# model_UAS_3 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S3_Mean'][0:9], 4))
# model_UAS_4 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S4_Mean'][0:9], 4))
# model_UAS_5 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['T1_Mean'][0:9], 4))
#
# plt.plot(polyline_UAS, model_UAS_1(polyline_UAS), color='tab:purple')
# plt.plot(polyline_UAS, model_UAS_2(polyline_UAS), color='darkgoldenrod')
# plt.plot(polyline_UAS, model_UAS_3(polyline_UAS), color='tab:green')
# plt.plot(polyline_UAS, model_UAS_4(polyline_UAS), color='tab:blue')
# plt.plot(polyline_UAS, model_UAS_5(polyline_UAS), color='tab:red')


# logarithmic fit

# pars_UAS_1, cov_UAS_1 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S1_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_UAS_2, cov_UAS_2 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S2_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_UAS_3, cov_UAS_3 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S3_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_UAS_4, cov_UAS_4 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S4_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_UAS_5, cov_UAS_5 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['T1_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
#
# plt.plot(polyline_UAS, log_law(polyline_UAS, pars_UAS_1[0], pars_UAS_1[1]), color='tab:purple')
# plt.plot(polyline_UAS, log_law(polyline_UAS, pars_UAS_2[0], pars_UAS_2[1]), color='darkgoldenrod')
# plt.plot(polyline_UAS, log_law(polyline_UAS, pars_UAS_3[0], pars_UAS_3[1]), color='tab:green')
# plt.plot(polyline_UAS, log_law(polyline_UAS, pars_UAS_4[0], pars_UAS_4[1]), color='tab:blue')
# plt.plot(polyline_UAS, log_law(polyline_UAS, pars_UAS_5[0], pars_UAS_5[1]), color='tab:red')

# pseudo plane points
plt.scatter(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S1_Mean'][10:25],  marker='s', s=8, color='tab:purple', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S2_Mean'][10:25],  marker='s', s=8, color='darkgoldenrod', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S3_Mean'][10:25],  marker='s', s=8, color='tab:green', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S4_Mean'][10:25],  marker='s', s=8, color='tab:blue', alpha=0.5, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['T1_Mean'][10:25],  marker='s', s=8, color='tab:red', alpha=0.5, label='line with select markers')

# polynomial fit
model_plane_1 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S1_Mean'][10:24], 4))
model_plane_2 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S2_Mean'][10:24], 4))
model_plane_3 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S3_Mean'][10:24], 4))
model_plane_4 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S4_Mean'][10:24], 4))
model_plane_5 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['T1_Mean'][10:24], 4))
#
plt.plot(polyline_plane, model_plane_1(polyline_plane), '--', color='tab:purple', alpha=0.8)
plt.plot(polyline_plane, model_plane_2(polyline_plane), '--', color='darkgoldenrod', alpha=0.8)
plt.plot(polyline_plane, model_plane_3(polyline_plane), '--', color='tab:green', alpha=0.8)
plt.plot(polyline_plane, model_plane_4(polyline_plane), '--', color='tab:blue', alpha=0.8)
plt.plot(polyline_plane, model_plane_5(polyline_plane), '--', color='tab:red', alpha=0.8)



# logarithmic fit

# pars_plane_1, cov_plane_1 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S1_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_plane_2, cov_plane_2 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S2_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_plane_3, cov_plane_3 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S3_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_plane_4, cov_plane_4 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S4_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
# pars_plane_5, cov_plane_5 = curve_fit(f=log_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['T1_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
#
# plt.plot(polyline_plane, log_law(polyline_plane, pars_plane_1[0], pars_plane_1[1]), color='tab:purple')
# plt.plot(polyline_plane, log_law(polyline_plane, pars_plane_2[0], pars_plane_2[1]), color='darkgoldenrod')
# plt.plot(polyline_plane, log_law(polyline_plane, pars_plane_3[0], pars_plane_3[1]), color='tab:green')
# plt.plot(polyline_plane, log_law(polyline_plane, pars_plane_4[0], pars_plane_4[1]), color='tab:blue')
# plt.plot(polyline_plane, log_law(polyline_plane, pars_plane_5[0], pars_plane_5[1]), color='tab:red')
#
# # pseudo sat points
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S1_Mean'][25],  marker='o', color='tab:purple', alpha=0.4, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S2_Mean'][25],  marker='o', color='darkgoldenrod', alpha=0.4, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S3_Mean'][25],  marker='o', color='tab:green',alpha=0.4, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S4_Mean'][25],  marker='o', color='tab:blue', alpha=0.4, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['T1_Mean'][25],  marker='o', color='tab:red', alpha=0.4, label='line with select markers')

# # pseudo sat points no mask
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S1_no_mask_Mean'][25],  marker='>', color='tab:purple', alpha=0.7, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S2_no_mask_Mean'][25],  marker='>', color='darkgoldenrod', alpha=0.7, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S3_no_mask_Mean'][25],  marker='>', color='tab:green',alpha=0.7, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S4_no_mask_Mean'][25],  marker='>', color='tab:blue', alpha=0.7, label='line with select markers')
plt.scatter(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['T1_no_mask_Mean'][25],  marker='>', color='tab:red', alpha=0.7, label='line with select markers')



# power law
fig, ax = plt.subplots()

# power law

polyline_UAS = np.linspace(0, 14, 100)
polyline_plane = np.linspace(0, 14, 100)


pars_UAS_1, cov_UAS_1 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S1_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_UAS_2, cov_UAS_2 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S2_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_UAS_3, cov_UAS_3 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S3_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_UAS_4, cov_UAS_4 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['S4_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_UAS_5, cov_UAS_5 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][0:10], ydata=sheet_to_df_map['T1_Mean'][0:10], p0=[0, 0], bounds=(-np.inf, np.inf))

plt.plot(polyline_UAS, power_law(polyline_UAS, pars_UAS_1[0], pars_UAS_1[1]), color='tab:purple', alpha=0.5)
plt.plot(polyline_UAS, power_law(polyline_UAS, pars_UAS_2[0], pars_UAS_2[1]), color='darkgoldenrod', alpha=0.5)
plt.plot(polyline_UAS, power_law(polyline_UAS, pars_UAS_3[0], pars_UAS_3[1]), color='tab:green', alpha=0.5)
plt.plot(polyline_UAS, power_law(polyline_UAS, pars_UAS_4[0], pars_UAS_4[1]), color='tab:blue', alpha=0.5)
plt.plot(polyline_UAS, power_law(polyline_UAS, pars_UAS_5[0], pars_UAS_5[1]), color='tab:red', alpha=0.5)

pars_plane_1, cov_plane_1 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S1_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_plane_2, cov_plane_2 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S2_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_plane_3, cov_plane_3 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S3_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_plane_4, cov_plane_4 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['S4_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))
pars_plane_5, cov_plane_5 = curve_fit(f=power_law, xdata=sheet_to_df_map['Win_size(m)'][10:24], ydata=sheet_to_df_map['T1_Mean'][10:24], p0=[0, 0], bounds=(-np.inf, np.inf))

plt.plot(polyline_plane, power_law(polyline_plane, pars_plane_1[0], pars_plane_1[1]), '--',color='tab:purple')
plt.plot(polyline_plane, power_law(polyline_plane, pars_plane_2[0], pars_plane_2[1]), '--',color='darkgoldenrod')
plt.plot(polyline_plane, power_law(polyline_plane, pars_plane_3[0], pars_plane_3[1]), '--', color='tab:green')
plt.plot(polyline_plane, power_law(polyline_plane, pars_plane_4[0], pars_plane_4[1]), '--',color='tab:blue')
plt.plot(polyline_plane, power_law(polyline_plane, pars_plane_5[0], pars_plane_5[1]), '--',color='tab:red')

#  print SAR data

# Get the standard deviations of the parameters (square roots of the # diagonal of the covariance)
stdevs_UAS_1 = np.sqrt(np.diag(cov_UAS_1))
stdevs_UAS_2 = np.sqrt(np.diag(cov_UAS_2))
stdevs_UAS_3 = np.sqrt(np.diag(cov_UAS_3))
stdevs_UAS_4 = np.sqrt(np.diag(cov_UAS_4))
stdevs_UAS_5 = np.sqrt(np.diag(cov_UAS_5))

stdevs_plane_1 = np.sqrt(np.diag(cov_plane_1))
stdevs_plane_2 = np.sqrt(np.diag(cov_plane_2))
stdevs_plane_3 = np.sqrt(np.diag(cov_plane_3))
stdevs_plane_4 = np.sqrt(np.diag(cov_plane_4))
stdevs_plane_5 = np.sqrt(np.diag(cov_plane_5))

# Print stats of traits
slope_values_UAS = (pars_UAS_1[1], pars_UAS_2[1], pars_UAS_3[1], pars_UAS_4[1], pars_UAS_5[1])
slope_values_plane = (pars_plane_1[1], pars_plane_2[1], pars_plane_3[1], pars_plane_4[1], pars_plane_5[1])
stdevs_values_UAS = (stdevs_UAS_1[1], stdevs_UAS_2[1], stdevs_UAS_3[1], stdevs_UAS_4[1], stdevs_UAS_5[1])
stdevs_values_plane = (stdevs_plane_1[1], stdevs_plane_2[1], stdevs_plane_3[1], stdevs_plane_4[1], stdevs_plane_5[1])
print(*slope_values_UAS, sep=',')
print(*slope_values_plane, sep=',')
print(*stdevs_values_UAS, sep=',')
print(*stdevs_values_plane, sep=',')

