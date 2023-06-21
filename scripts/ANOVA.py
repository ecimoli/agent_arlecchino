import path
import pandas as pd
import statsmodels.api as sm
import seaborn as sns

dataframe_path = Path(r"C:\Users\ecimoli\Dropbox\PostDoc_UTAS_Terraluma\Writing\1_Biodiversity_mapping_UAS_1\Figure_7_trait_composites_details")
dataframe = dataframe_path / "gradients_NvS.csv"  # nan_mask_utility map output
data = pd.read_csv(dataframe)
# Reshape data into long format
data_long = pd.melt(data, var_name='Population', value_name='Trait')
# Perform ANOVA
model = sm.formula.ols('Trait ~ C(Population)', data=data_long).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print(anova_table)
# %% Preliminary plotting
# settings sns parameters
sns.set()
sns.set_theme(style='white')
sns.set_context("paper", font_scale=1.5)
sns.cubehelix_palette(as_cmap=True, reverse=True)
# Plot the results using boxplot
sns.boxplot(x='Population', y='Trait', data=data_long, palette='Greys_r')
