# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES
import seaborn as sns
import matplotlib.pyplot as plt
plt.style.use('classic')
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
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score
# Import necessary libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
# Import necessary libraries for random_plotting
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# %% Read data
# define folders
data_folder_in = Path(r"E:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress_onlybot\new_try")
data_folder_out = Path(r"E:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress_onlybot\new_try")

# data

dataset_file = data_folder_in /'CE18_19_ML_data.xlsx'

dataset = pd.read_excel(dataset_file, index_col=0)


# chla_file = data_folder_in / "ln_chla_idx_add.csv"
# fuc_file = data_folder_in / "ln_fuc_idx_add.csv"
# dddt_file = data_folder_in / "ln_dddt_idx_add.csv"
# pcsc_file = data_folder_in / "ln_pcsc_idx_add.csv"
#
outfile_csv_chla = data_folder_out / "chla_ln_regress_results.csv"
outfile_csv_dddt = data_folder_out / "dddt_ln_regress_results.csv"
outfile_csv_fuco = data_folder_out / "fuco_ln_regress_results.csv"
outfile_csv_pcsc = data_folder_out / "pcsc_ln_regress_results.csv"

# # import files
# chla_df = pd.read_csv(chla_file, sep=',', index_col=0)
# fuc_df = pd.read_csv(fuc_file, sep=',', index_col=0)
# dddt_df = pd.read_csv(dddt_file, sep=',', index_col=0)
# pcsc_df = pd.read_csv(pcsc_file, sep=',', index_col=0)

# define colours and labels

# Define custom color palette
panels_palette = {
    'red': 'firebrick',
    'green': 'forestgreen',
    'blue': 'royalblue',
    'grey': 'grey',
    'black': 'dimgray',
    'natural': 'powderblue',
}

#%% Filter only bottoms
chla_df = dataset[
    (dataset['Cut_label'] == 'bottom') &
    (pd.to_numeric(dataset['logChl-a(mg/m2)'], errors='coerce').notnull())
]

fuc_df = dataset[
    (dataset['Cut_label'] == 'bottom') &
    (dataset['Field_camp'] == 'CE2019_K043') &
    (pd.to_numeric(dataset['Fuco:chla'], errors='coerce').notnull())
]

dddt_df = dataset[
    (dataset['Cut_label'] == 'bottom') &
    (dataset['Field_camp'] == 'CE2019_K043') &
    (pd.to_numeric(dataset['DD+DT:chla'], errors='coerce').notnull())
]

pcsc_df = dataset[
    (dataset['Cut_label'] == 'bottom') &
    (dataset['Field_camp'] == 'CE2019_K043') &
    (pd.to_numeric(dataset['PPC:PSC'], errors='coerce').notnull())
]
# %% CHLA Variable Linear idx regression

all_r2 = []
all_intercepts = []
all_coefs = []
idx_list = chla_df.columns[39:]
for idx in idx_list:
    print(idx)
    model = LinearRegression().fit(chla_df[[idx]], np.log(chla_df[['Chl-a(mg/m2)']]))
    r2 = model.score(chla_df[[idx]], np.log(chla_df[['Chl-a(mg/m2)']]))
    all_r2.append(r2)
    all_intercepts.append(model.intercept_)
    all_coefs.append(model.coef_)
    print(r2)

# merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs'], index=idx_list)
# output csv file
idx_ln_regress.to_csv(outfile_csv_chla)

# Plot outputs
plt.scatter(np.log(chla_df[['Chl-a(mg/m2)']]), chla_df[['LAUC_650_700']], color="black")

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(np.log(chla_df[['Chl-a(mg/m2)']]), chla_df[['ANCB_650_700']])

ax.set_xlabel('index', fontsize=14)
ax.set_ylabel('Pigment', fontsize=14)
ax.set_title('linear regression', fontsize=18)

y = np.log(chla_df[['Chl-a(mg/m2)']]).values
x = chla_df[['ANCB_650_700']].values
types = chla_df.index
for i, txt in enumerate(types):
    ax.annotate(txt, (y[i], x[i]), xytext=(10, 10), textcoords='offset points')

# %% Improved figure chl-a
fig = plt.figure()
fig.patch.set_facecolor('xkcd:white')
label_colors = chla_df['Location_label'].map(panels_palette)

# Create scatter plot with hue based on labels
sns.scatterplot(data=chla_df, x='LAUC_650_700', y='logChl-a(mg/m2)', hue='Location_label', palette=panels_palette, s=60, alpha=0.8, edgecolor='none', legend=False)

# Overlay regression line
sns.regplot(data=chla_df, x='LAUC_650_700', y='logChl-a(mg/m2)', scatter=False, line_kws={"color": "darkgrey"})

# Add ticks
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)

# %% PCSC Variable Linear idx regression
all_r2 = []
all_intercepts = []
all_coefs = []
idx_list = pcsc_df.columns[39:]
for idx in idx_list:
    print(idx)
    model = LinearRegression().fit(pcsc_df[[idx]], pcsc_df[['PPC:PSC']])
    r2 = model.score(pcsc_df[[idx]], pcsc_df[['PPC:PSC']])
    all_r2.append(r2)
    all_intercepts.append(model.intercept_)
    all_coefs.append(model.coef_)
    print(r2)

# merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs'], index=idx_list)
# output csv file
idx_ln_regress.to_csv(outfile_csv_pcsc)

# Plot outputs
plt.scatter(np.log(pcsc_df[['PPC:PSC']]), pcsc_df[['SR_508_675']], color="black")

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(np.log(pcsc_df[['PPC:PSC']]), pcsc_df[['SR_508_675']])

ax.set_xlabel('index', fontsize=14)
ax.set_ylabel('Pigment', fontsize=14)
ax.set_title('linear regression', fontsize=18)

y = np.log(pcsc_df[['PPC:PSC']]).values
x = pcsc_df[['NDI_517_449']].values
types = pcsc_df.index
for i, txt in enumerate(types):
    ax.annotate(txt, (y[i], x[i]), xytext=(10, 10), textcoords='offset points')

# Map labels to colors from custom palette
label_colors = pcsc_df['Location_label'].map(panels_palette)

fig = plt.figure()
fig.patch.set_facecolor('xkcd:white')
label_colors = chla_df['Location_label'].map(panels_palette)

# Create scatter plot with hue based on labels
sns.scatterplot(data=pcsc_df, x='NDI_487_675', y='PPC:PSC', hue='Location_label', palette=panels_palette, s=60, alpha=0.9, edgecolor='none', legend=False)

# Overlay regression line
sns.regplot(data=pcsc_df, x='NDI_487_675', y='PPC:PSC', scatter=False, line_kws={"color": "darkgrey"})

# Add ticks
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()

# %% DDDT Variable Linear idx regression

all_r2 = []
all_intercepts = []
all_coefs = []
idx_list = dddt_df.columns[39:]
for idx in idx_list:
    print(idx)
    model = LinearRegression().fit(dddt_df[[idx]], dddt_df[['DD+DT:chla']])
    r2 = model.score(dddt_df[[idx]], dddt_df[['DD+DT:chla']])
    all_r2.append(r2)
    all_intercepts.append(model.intercept_)
    all_coefs.append(model.coef_)
    print(r2)

# merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs'], index=idx_list)
# output csv file
idx_ln_regress.to_csv(outfile_csv_dddt)

# Plot outputs best performing model
plt.scatter(dddt_df[['NDI_517_449']], dddt_df[['triPRI']], color="black")

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(dddt_df[['NDI_517_449']], dddt_df[['triPRI']])

ax.set_xlabel('index', fontsize=14)
ax.set_ylabel('Pigment', fontsize=14)
ax.set_title('linear regression', fontsize=18)

y = dddt_df[['DD+DT:chla']].values
x = dddt_df[['NDI_517_449']].values
types = dddt_df.index
for i, txt in enumerate(types):
    ax.annotate(txt, (y[i], x[i]), xytext=(10, 10), textcoords='offset points')

fig = plt.figure()
fig.patch.set_facecolor('xkcd:white')
# Map labels to colors from custom palette
label_colors = dddt_df['Location_label'].map(panels_palette)

# Create scatter plot with hue based on labels
sns.scatterplot(data=dddt_df, x='NDI_487_675', y='DD+DT:chla', hue='Location_label', palette=panels_palette, s=70, alpha=0.8, edgecolor='none', legend=False)

# Overlay regression line
sns.regplot(data=dddt_df, x='NDI_487_675', y='DD+DT:chla', scatter=False, line_kws={"color": "darkgrey"})

# Add ticks
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()

# %% FUCO Variable Linear idx regression

all_r2 = []
all_intercepts = []
all_coefs = []
idx_list = fuc_df.columns[39:]
for idx in idx_list:
    print(idx)
    model = LinearRegression().fit(fuc_df[[idx]], fuc_df[['Fuco:chla']])
    r2 = model.score(fuc_df[[idx]], fuc_df[['Fuco:chla']])
    all_r2.append(r2)
    all_intercepts.append(model.intercept_)
    all_coefs.append(model.coef_)
    print(r2)

# merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs'], index=idx_list)
# output csv file
idx_ln_regress.to_csv(outfile_csv_fuco)

# Plot outputs
plt.scatter((fuc_df[['Fuco:chla']]), fuc_df[['SR_508_675']], color="black")

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter((fuc_df[['Fuco:chla']]), fuc_df[['SR_508_675']])

ax.set_xlabel('index', fontsize=14)
ax.set_ylabel('Pigment', fontsize=14)
ax.set_title('linear regression', fontsize=18)

y = np.log(fuc_df[['Fuco:chla']]).values
x = fuc_df[['SR_508_675']].values
types = chla_df.index

fig = plt.figure()
fig.patch.set_facecolor('xkcd:white')
# Map labels to colors from custom palette
label_colors = fuc_df['Location_label'].map(panels_palette)

# Create scatter plot with hue based on labels
sns.scatterplot(data=fuc_df, x='NDI_487_675', y='Fuco:chla', hue='Location_label', palette=panels_palette, s=70, alpha=0.8, edgecolor='none', legend=False)

# Overlay regression line
sns.regplot(data=fuc_df, x='NDI_487_675', y='Fuco:chla', scatter=False, line_kws={"color": "darkgrey"})

# Add ticks
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.show()

#%% create a SVM model class

# Prepare the data
# Assuming specific columns to be used for prediction are 'PRI_531_570.1', 'SR_508_675', 'LAUC_650_700'
columns_to_use = ['PRI_531_570.1', 'SR_508_675', 'LAUC_650_700']

# Combine dataframes
combined_df = pd.concat([chla_df, fuc_df, dddt_df])

# Filter to ensure only two classes: 'natural' and 'panel'
combined_df = combined_df[combined_df['Surface_desc'].isin(['natural', 'panel'])]

# Select features and target
X = combined_df[columns_to_use]
y = combined_df['Surface_desc']

# Encode target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train the Support Vector Classifier
svc_model = SVC(kernel='linear')
svc_model.fit(X_train, y_train)

# Make predictions
y_pred = svc_model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)

print(f'Accuracy: {accuracy}')
print('Classification Report:')
print(report)

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.show()

# Plot decision boundary (only for 2D data)
def plot_decision_boundary(X, y, model, title):
    # Create a mesh grid
    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))

    # Predict the function value for the whole grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot the contour and training examples
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, edgecolors='k', marker='o', cmap=plt.cm.coolwarm)
    plt.xlabel(X.columns[0])
    plt.ylabel(X.columns[1])
    plt.title(title)
    plt.show()

# Ensure the data has only two features for decision boundary plot
if X_train.shape[1] == 2:
    plot_decision_boundary(X_train, y_train, svc_model, 'SVC Decision Boundary')
else:
    print("Decision boundary plot is only available for 2D data.")