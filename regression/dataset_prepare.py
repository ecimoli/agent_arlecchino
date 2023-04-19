# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""
# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import numpy as np
from scipy.signal import savgol_filter
from pathlib import Path
import time
import numpy as np
import scipy.stats
import os
import matplotlib.pyplot as plt
import pandas as pd
from numpy import genfromtxt
from pathlib import Path
import spectral.io.envi as envi
from scipy.stats import binned_statistic
import math
from sklearn.linear_model import LinearRegression
from scipy.signal import savgol_filter
from datetime import datetime, date
# %% import dataframes

# define folders
data_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
spec_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
idx_file = data_folder_in / "2019_2018_spec_idx.csv"
samp_file = data_folder_in / "CE18_19_samples.xlsx"

# import files
spec_array = pd.read_csv(spec_file, sep=',', index_col=0).T
idx_array = pd.read_csv(idx_file, sep=',', index_col=0)
samp_array = pd.read_excel(samp_file, index_col=0)

# Plot spectral examples
spec_array[120:130].T.plot()

# Drop NaNs
spec_array = spec_array.dropna(axis=1, how='all')

# Smoothing
spec_array_smooth = savgol_filter(spec_array, 9,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_smooth = pd.DataFrame(data=spec_array_smooth, columns=spec_array.columns,
                                 index=spec_array.index)  # 1st row as the column names
# Plot smoothed example
spec_array_smooth.T.plot()
spec_array.T.plot()
spec_array = spec_array_smooth

# cropping
minb = min(spec_array.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array.columns, key=lambda x: abs(x - 720))
minbi = np.where(spec_array.columns == minb)[0][0]
maxbi = np.where(spec_array.columns == maxb)[0][0]
spec_array = spec_array.iloc[:, minbi:maxbi]

# %% Remove samples/rows from dataframe such as outliers, NaNs, missing/bad samples
# test 2018
# spec_array = spec_array[:-119]
# samp_array = samp_array[:-119]
# idx_array = idx_array[:-119]
#
# # test 2019
# spec_array = spec_array[-119:]
# samp_array = samp_array[-119:]
# idx_array = idx_array[-119:]

# remove missing samples
spec_array = spec_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
samp_array = samp_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
idx_array = idx_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)

# remove outliers bad samples
spec_array = spec_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
samp_array = samp_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
idx_array = idx_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)

# calculate derivative spectra
# 1st derivative
dR_array = spec_array.diff(axis=1)
dR_array = dR_array.iloc[:, 1:]
dR_array.T.plot()
# 2nd derivative
ddR_array = dR_array.diff(axis=1)
ddR_array = ddR_array.iloc[:, 1:]
ddR_array[115:130].T.plot()

# DD+DT:chla and PPC:PSC remove samples/rows from analyses
spec_array_acp = spec_array[samp_array['DD+DT:chla'].notna()]
dR_array_acp = dR_array[samp_array['DD+DT:chla'].notna()]
ddR_array_acp = ddR_array[samp_array['DD+DT:chla'].notna()]
samp_array_acp = samp_array[samp_array['DD+DT:chla'].notna()]
idx_array_acp = idx_array[samp_array['DD+DT:chla'].notna()]

# Fuco:chla remove samples/rows from analyses
spec_array_fuc = spec_array[samp_array['Fuco:chla'].notna()]
dR_array_fuc = dR_array[samp_array['DD+DT:chla'].notna()]
ddR_array_fuc = ddR_array[samp_array['DD+DT:chla'].notna()]
samp_array_fuc = samp_array[samp_array['Fuco:chla'].notna()]
idx_array_fuc = idx_array[samp_array['Fuco:chla'].notna()]

# %% Preliminary plotting
# settings sns parameters
sns.set()
sns.set_theme(style='white')
sns.set_context("paper", font_scale=1.5)
sns.cubehelix_palette(as_cmap=True, reverse=True)

panels_palette = {
    'red': 'red',
    'green': 'green',
    'blue': 'blue',
    'grey': 'grey',
    'black': 'black',
    'natural': 'paleturquoise',
}

colors = ['dimgray', 'grey', 'blue', 'purple']
labels = ['bottom (0-3 cm)', 'Legend 2', 'Legend 3', 'Legend 4']

core_sections = ["abovetop", "top", "middle", "bottom"]

panels_treatments = ['natural', "red", "green", "blue", "black", 'grey']
# %% plot selected spectrums
spec_array[115:130].T.plot()
plt.legend([], [], frameon=False)

# add spectrums means plus minus std both radiance and transmittance
result = pd.concat([samp_array, spec_array], axis=1)

# all bottoms
result.loc['mean_bottom_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'bottom')].std(axis=0)

result.loc['mean_bottom_red'] = result.loc[
    (result['Location_label'] == 'red') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_red'] = result.loc[(result['Location_label'] == 'red') & (result['Cut_label'] == 'bottom')].std(
    axis=0)
result.loc['mean_bottom_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'bottom')].std(axis=0)

result.loc['mean_bottom_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'bottom')].std(axis=0)

result.loc['mean_bottom_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'bottom')].std(axis=0)

result.loc['mean_bottom_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'bottom')].std(axis=0)

# all middles

# all tops

# all above tops
result.loc['mean_natural_middle'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_natural_middle'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'middle')].std(axis=0)

sns.lineplot(data=result, x='mean_natural', y='std_natural', hue="region", style="event")

result.loc[(result['Location_label'] == 'natural')]

# Draw plot with error band and extra formatting to match seaborn style
fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(9, 5))
ax.plot(result.columns[37:194], result.loc['mean_natural'][37:194], label='signal mean')
ax.plot(result.columns[37:194], result.loc['mean_natural'][37:194] - result.loc['std_natural'][37:194],
        color='tab:blue', alpha=0.1)
ax.plot(result.columns[37:194], result.loc['mean_natural'][37:194] + result.loc['std_natural'][37:194],
        color='tab:blue', alpha=0.1)
ax.fill_between(result.columns[37:194], lower, upper, alpha=0.2)
ax.set_xlabel('timepoint')
ax.set_ylabel('signal')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.show()


# %% plot under-ice panels data
# Trios

# HI

# %% Histplots
# chla and log chla
fig, axes = plt.subplots(nrows=1, ncols=2)
axes[0].set_title('Chl-a(mg/m2) all 173 core sections (2018/2019)')
axes[1].set_title('log(Chl-a(mg/m2) all 173 core sections (2018/2019)')
sns.histplot(data=samp_array, x='Chl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack",
             ax=axes[0])
sns.histplot(data=samp_array, x='logChl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack",
             ax=axes[1])

# hplc data
fig, axes = plt.subplots(nrows=1, ncols=3)
axes[0].set_title('48 HPLC cores section 2019')
axes[1].set_title('48 HPLC cores2019')
axes[2].set_title('48 HPLC cores2019')
sns.histplot(data=samp_array_acp, x='DD+DT:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[0])
sns.histplot(data=samp_array_fuc, x='Fuco:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[2])
sns.histplot(data=samp_array_acp, x='PPC:PSC', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[1])

# %% season time analyses of natural

samp_array['Date'] = pd.to_datetime(samp_array['Date']).dt.date
natural_rows = samp_array[samp_array['Location_label'] == 'natural']
# season boxplot
fig, axes = plt.subplots(nrows=1, ncols=2)
sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Field_camp', hue='Field_camp', dodge=False, ax=axes[0])
# date progression boxplot
sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Date', hue='Field_camp', dodge=False, ax=axes[1])

# %% OBSERVATIONS BY CORE SECTIONS
# total natural and panels

fig, axes = plt.subplots(nrows=2, ncols=2)

ax1 = sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r',  order=core_sections, dodge=False,
            ax=axes[0, 0])
ax2 = sns.boxplot(data=samp_array, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 1])
ax3 = sns.boxplot(data=samp_array, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',  order=core_sections, dodge=False,
            ax=axes[1, 0])
ax4 = sns.boxplot(data=samp_array, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',  order=core_sections, dodge=False,
            ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')
fig.legend(labels, loc='lower right', bbox_to_anchor=(1,-0.1), ncol=len(labels), bbox_transform=fig.transFigure)
# plt.figlegend(loc='upper center',bbox_to_anchor=(0.85,0.25))


# only natural
natural_rows = samp_array[samp_array['Location_label'] == 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
ax1 = sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 0])
ax2 = sns.boxplot(data=natural_rows, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 1])
ax3 = sns.boxplot(data=natural_rows, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[1, 0])
ax4 = sns.boxplot(data=natural_rows, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# only panels
panels_rows = samp_array[samp_array['Location_label'] != 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
ax1 = sns.boxplot(data=panels_rows, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r',
            order=core_sections, dodge=False, ax=axes[0, 0])
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', palette=panels_palette, order=core_sections, linewidth=0, ax=axes[0, 0])
ax2 =sns.boxplot(data=panels_rows, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r',
            order=core_sections, dodge=False, ax=axes[0, 1])
# Add in points to show each observation
sns.stripplot(x='PPC:PSC', y='Cut_label', data=panels_rows, size=4, hue='Location_label', palette=panels_palette,
            order=core_sections, linewidth=0, ax=axes[0, 1])
ax3 = sns.boxplot(data=panels_rows, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',
            order=core_sections, dodge=False, ax=axes[1, 0])
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', palette=panels_palette,
              order=core_sections, linewidth=0, ax=axes[1, 0])
# Add in points to show each observation
ax4 = sns.boxplot(data=panels_rows, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',
            order=core_sections, dodge=False, ax=axes[1, 1])
sns.stripplot(x='Fuco:chla', y='Cut_label', data=panels_rows, size=4, hue='Location_label', palette=panels_palette,
              order=core_sections, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# %% OBSERVATIONS BY LIGHT TREATMENTS

# chla
fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array[samp_array['Cut_label'] == 'bottom']
ax1 = sns.boxplot(data=bottom_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette , dodge=False,
            ax=axes[0, 0])
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array[samp_array['Cut_label'] == 'middle']
ax2 = sns.boxplot(data=middle_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette , dodge=False,
            ax=axes[0, 1])
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=middle_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array[samp_array['Cut_label'] == 'top']
ax3 = sns.boxplot(data=top_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette, dodge=False,
            ax=axes[1, 0])
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=top_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array[samp_array['Cut_label'] == 'abovetop']
ax4 = sns.boxplot(data=abovetop_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette, dodge=False,
            ax=axes[1, 1])
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')


# %% OBSERVATIONS BY LIGHT TREATMENTS

# dddt
fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'bottom']
bottom_rows = bottom_rows[bottom_rows['Location_label'] != 'green']
ax1 = sns.boxplot(data=bottom_rows, x='DD+DT:chla', y='Location_label', hue='Location_label',  order=panels_treatments, palette=panels_palette , dodge=False,
            ax=axes[0, 0])
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette, linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'middle']
middle_rows = middle_rows[middle_rows['Location_label'] != 'green']
ax2 = sns.boxplot(data=middle_rows, x='DD+DT:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 1])
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla',  y='Location_label', data=middle_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'top']
top_rows = top_rows[top_rows['Location_label'] != 'green']
ax3 = sns.boxplot(data=top_rows, x='DD+DT:chla', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette, dodge=False,
            ax=axes[1, 0])
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla',  y='Location_label', data=top_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'abovetop']
abovetop_rows = abovetop_rows[abovetop_rows['Location_label'] != 'green']
ax4 = sns.boxplot(data=abovetop_rows, x='DD+DT:chla', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette, dodge=False,
            ax=axes[1, 1])
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla',  y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[1, 1])


ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# %% OBSERVATIONS BY LIGHT TREATMENTS PCSC

fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'bottom']
bottom_rows = bottom_rows[bottom_rows['Location_label'] != 'green']
ax1 = sns.boxplot(data=bottom_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 0])
# Add in points to show each observation
sns.stripplot(x='PPC:PSC', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'middle']
middle_rows = middle_rows[middle_rows['Location_label'] != 'green']
ax2 = sns.boxplot(data=middle_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 1])
# Add in points to show each observation
sns.stripplot(x='PPC:PSC',  y='Location_label', data=middle_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'top']
top_rows = top_rows[top_rows['Location_label'] != 'green']
ax3 = sns.boxplot(data=top_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 0])
# Add in points to show each observation
sns.stripplot(x='PPC:PSC',  y='Location_label', data=top_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'abovetop']
abovetop_rows = abovetop_rows[abovetop_rows ['Location_label'] != 'green']
ax4 = sns.boxplot(data=abovetop_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 1])
# Add in points to show each observation
sns.stripplot(x='PPC:PSC',  y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# %% OBSERVATIONS BY LIGHT TREATMENTS fuco

fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'bottom']
bottom_rows = bottom_rows[bottom_rows['Location_label'] != 'green']
ax1 = sns.boxplot(data=bottom_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 0])
# Add in points to show each observation
sns.stripplot(x='Fuco:chla', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'middle']
middle_rows = middle_rows[middle_rows['Location_label'] != 'green']
ax2 = sns.boxplot(data=middle_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 1])
# Add in points to show each observation
sns.stripplot(x='Fuco:chla',  y='Location_label', data=middle_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'top']
top_rows = top_rows[top_rows['Location_label'] != 'green']
ax3 = sns.boxplot(data=top_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 0])
# Add in points to show each observation
sns.stripplot(x='Fuco:chla',  y='Location_label', data=top_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'abovetop']
abovetop_rows = abovetop_rows[abovetop_rows ['Location_label'] != 'green']
ax4 = sns.boxplot(data=abovetop_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 1])
# Add in points to show each observation
sns.stripplot(x='Fuco:chla',  y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# %% TRANSECT 6 stats
# KDE plots
sns.kdeplot(data=samp_array, x='Chl-a(mg/m2)', hue=samp_array['Location_label', 'Cut_label'], multiple="stack", )

transect6 = samp_array.tail(14)
transect6 = transect6.drop(labels=['C85mid', 'C85top', 'C90mid', 'C90top'], axis=0)
sns.kdeplot(data=transect6, x='Chl-a(mg/m2)',
            fill=True, common_norm=False, palette="crest",
            alpha=.5, linewidth=0)


# %% Prepare datasets linear regression
ln_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
ln_folder_out = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress")

ln_chla_spectra = pd.concat([samp_array, idx_array], axis=1)
ln_chla_spectra = pd.concat([ln_chla_spectra, np.log(ln_chla_spectra['Chl-a(mg/m2)']).rename('logChl-a(mg/m2)')],
                            axis=1)
ln_chla_spectra.to_csv(ln_folder_out / "ln_chla_idx.csv")

ln_dddt_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_dddt_spectra.to_csv(ln_folder_out / "ln_dddt_idx.csv")

ln_pcsc_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_pcsc_spectra.to_csv(ln_folder_out / "ln_pcsc_idx.csv")

ln_fuc_spectra = pd.concat([samp_array_fuc, idx_array_fuc], axis=1)
ln_fuc_spectra.to_csv(ln_folder_out / "ln_fuc_idx.csv")

# %% Prepare datasets RFM
rfm_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
rfm_folder_out = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\rfm_regress")

# chl-a
rfm_chla_spectra = pd.concat(
    [samp_array['logChl-a(mg/m2)'], spec_array.iloc[:, 90:150], idx_array[['LAUC_650_700', 'ANMB_650_700', 'R_710']]],
    axis=1)
rfm_chla_spectra.to_csv(rfm_folder_out / "rfm_chla_spectra.csv")

# DDDT
rfm_dddt_spectra = pd.concat([samp_array_acp['DD+DT:chla'], spec_array_acp], axis=1)
rfm_dddt_spectra.to_csv(rfm_folder_out / "rfm_dddt_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'], dR_array_acp], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_dddt_dR_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'], ddR_array_acp, idx_array_acp[list(idx_array_acp.columns)]], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_dddt.csv")

# PPC:PSC
rfm_pcsc_spectra = pd.concat([samp_array_acp['PPC:PSC'], spec_array_acp], axis=1)
rfm_pcsc_spectra.to_csv(rfm_folder_out / "rfm_pcsc_spectra.csv")

rfm_pcsc_dR_spectra = pd.concat([samp_array_acp['PPC:PSC'], dR_array_acp], axis=1)
rfm_pcsc_dR_spectra.to_csv(rfm_folder_out / "rfm_pcsc_dR_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['PPC:PSC'], ddR_array_acp, idx_array_acp[list(idx_array_acp.columns)]], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_pcsc.csv")

# Fuco
rfm_fuc_spectra = pd.concat([samp_array_fuc['Fuco:chla'], spec_array_fuc], axis=1)
rfm_fuc_spectra.to_csv(rfm_folder_out / "rfm_fuc_spectra.csv")

rfm_fuc_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'], dR_array_fuc], axis=1)
rfm_fuc_dR_spectra.to_csv(rfm_folder_out / "rfm_fuc_dR_spectra.csv")
