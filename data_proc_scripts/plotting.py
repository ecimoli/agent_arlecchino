

import seaborn as sns
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import math
import numpy as np

in_dir = Path(r"F:\scale_area_dataset")
file_tumba = in_dir / "processing_record_area_FD_merge.xlsx"  #

fig, ax = plt.subplots()

sheet_to_df_map = pd.read_excel(file_tumba, sheet_name='Ric')
file_merge = in_dir / "processing_record_area_FD_merge.xlsx"  #

fig, ax = plt.subplots()

sheet_to_df_map = pd.read_excel(file_merge, sheet_name='Ric')

# UAS
plt.plot(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S2_Mean'][0:9],  marker='.', color='tab:orange',label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S3_Mean'][0:9],  marker='.', color='tab:green',label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['S4_Mean'][0:9],  marker='.', color='tab:blue',label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][0:9], sheet_to_df_map['T1_Mean'][0:9],  marker='.', color='tab:red',label='line with select markers')

fig, ax = plt.subplots()

sheet_to_df_map = pd.read_excel(file_merge, sheet_name='Ric')

# pseudo plane
plt.plot(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S1_Mean'][10:25],  marker='x', color='tab:pink', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S2_Mean'][10:25],  marker='x', color='tab:orange', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S3_Mean'][10:25],  marker='x', color='tab:green', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['S4_Mean'][10:25],  marker='x', color='tab:blue', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][10:25], sheet_to_df_map['T1_Mean'][10:25],  marker='x', color='tab:red', label='line with select markers')

# pseudo sat
plt.plot(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S1_Mean'][25],  marker='>', color='tab:pink', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S2_Mean'][25],  marker='>', color='tab:orange', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S3_Mean'][25],  marker='>', color='tab:green', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['S4_Mean'][25],  marker='>', color='tab:blue', label='line with select markers')
plt.plot(sheet_to_df_map['Win_size(m)'][25], sheet_to_df_map['T1_Mean'][25],  marker='>', color='tab:red', label='line with select markers')


# models

# plane
model_plane_1 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S1_Mean'][10:24], 4))
model_plane_2 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S2_Mean'][10:24], 4))
model_plane_3 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S3_Mean'][10:24], 4))
model_plane_4 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S4_Mean'][10:24], 4))
model_plane_5 = np.poly1d(np.polyfit(sheet_to_df_map['Win_size(m)'][10:24], sheet_to_df_map['S4_Mean'][10:24], 4))
polyline = np.linspace(1, 60, 50)
plt.plot(polyline, model(polyline), color='tab:pink')
