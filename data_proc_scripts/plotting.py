

import seaborn as sns
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt





in_dir = Path(r"R:\SET\Spatial Science\UAV\users\Emiliano")
file_tumba = in_dir / "processing_record_area_FD_tumba_final.xlsx"  #

sheet_to_df_map = pd.read_excel(file_tumba, index_col=0, sheet_name='Eve')

sns.scatterplot(x='Win_size(m)', y='T1_Mean', data=sheet_to_df_map, hue='Platform', ec=None)

sns.lineplot(x='Area(m2)', y='T1_Mean', data=sheet_to_df_map, hue='Platform')

plt.plot('Win_size(m)', 'T1_Mean', data=sheet_to_df_map, hue='Platform', style='y', ec=None)

