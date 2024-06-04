
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestRegressor

# %% Read data

data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ML_data_all")
data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ML_data_all")

dataset_file = data_folder_in /'CE18_19_ML_data.xlsx'
dataset_file_integrated = data_folder_in /'CE18_19_ML_data_integrated.csv'

dataset = pd.read_excel(dataset_file, index_col=0)
dataset_integrated = pd.read_csv(dataset_file_integrated, sep=',', index_col=0)

#%% extract labels chl-a
predictors = dataset.columns[272::]
samples = dataset.index[0::]

# Define the column and row intervals you want to extract
column_interval = [272, 339]  # Example: [0, 4] for columns 0 to 4
row_interval = [0, 172]  # Example: [2, 5] for rows 2 to 5

# Extract the specified column and row intervals
data = dataset.iloc[row_interval[0]:row_interval[1]+1, column_interval[0]:column_interval[1]+1].values

num_vars = np.shape(data)[1] - 1
num_samples = np.shape(data)[0]
X = data[:, 1:num_vars + 1]
y = dataset.loc[:, 'logChl-a(mg/m2)'].values
print(num_vars, num_samples)

outfile_csv = data_folder_in / "rfm_chla_coeff.csv"  # select your output file with model info
outmodel = 'model_rfm_chla.pkl'

# Set output file
f = open('performance_rfm_chla.csv', 'w')


#%% extract labels chl-a integrated
predictors = dataset_integrated.columns[272::]
samples = dataset_integrated.index[0::]

# Define the column and row intervals you want to extract
column_interval = [272, 339]  # Example: [0, 4] for columns 0 to 4
row_interval = [0, 172]  # Example: [2, 5] for rows 2 to 5

# Extract the specified column and row intervals
data = dataset_integrated.iloc[row_interval[0]:row_interval[1]+1, column_interval[0]:column_interval[1]+1].values

num_vars = np.shape(data)[1] - 1
num_samples = np.shape(data)[0]
X = data[:, 1:num_vars + 1]
y = dataset.loc[:, 'logChl-a(mg/m2)'].values
print(num_vars, num_samples)

outfile_csv = data_folder_in / "rfm_chla_coeff_integrated.csv"  # select your output file with model info
outmodel = 'model_rfm_chla_integrated.pkl'

# Set output file
f = open('performance_rfm_chla_integrated.csv', 'w')

#%% extract labels dddt

dataset_dddt = dataset[dataset['DD+DT:chla'].notna()] # filter dataset
predictors = dataset_dddt.columns[272::] # select predictors by column number
samples = dataset_dddt.index[0::] # select samples by index number

# Define the column and row intervals you want to extract
column_interval = [272, 339]  # Example: [0, 4] for columns 0 to 4
row_interval = [0, 49]  # Example: [2, 5] for rows 2 to 5

# Extract the specified column and row intervals
data = dataset_dddt.iloc[row_interval[0]:row_interval[1]+1, column_interval[0]:column_interval[1]+1].values

num_vars = np.shape(data)[1] - 1
num_samples = np.shape(data)[0]
X = data[:, 1:num_vars + 1]
y = dataset_dddt.loc[:, 'DD+DT:chla'].values
print(num_vars, num_samples)

outfile_csv = data_folder_in / "rfm_dddt_coeff.csv"  # select your output file with model info
outmodel = 'model_rfm_dddt.pkl'

# Set output file
f = open('performance_rfm_dddt.csv', 'w')

#%% extract labels pcsc
dataset_pcsc = dataset[dataset['PPC:PSC'].notna()] # filter dataset
predictors = dataset_pcsc.columns[272::] # select predictors by column number
samples = dataset_pcsc.index[0::] # select samples by index number

# Define the column and row intervals you want to extract
column_interval = [272, 339]  # Example: [0, 4] for columns 0 to 4
row_interval = [0, 172]  # Example: [2, 5] for rows 2 to 5

# Extract the specified column and row intervals
data = dataset_pcsc.iloc[row_interval[0]:row_interval[1]+1, column_interval[0]:column_interval[1]+1].values

num_vars = np.shape(data)[1] - 1
num_samples = np.shape(data)[0]
X = data[:, 1:num_vars + 1]
y = dataset_pcsc.loc[:, 'PPC:PSC'].values
print(num_vars, num_samples)

outfile_csv = data_folder_in / "rfm_pcsc_coeff.csv"  # select your output file with model info
outmodel = 'model_rfm_pcsc.pkl'

# Set output file
f = open('performance_rfm_pcsc.csv', 'w')

#%% extract labels fuc
dataset_fuco = dataset[dataset['Fuco:chla'].notna()] # filter dataset
predictors = dataset_fuco.columns[272::] # select predictors by column number
samples = dataset_fuco.index[0::] # select samples by index number

# Define the column and row intervals you want to extract
column_interval = [272, 339]  # Example: [0, 4] for columns 0 to 4
row_interval = [0, 172]  # Example: [2, 5] for rows 2 to 5

# Extract the specified column and row intervals
data = dataset.iloc[row_interval[0]:row_interval[1]+1, column_interval[0]:column_interval[1]+1].values

num_vars = np.shape(data)[1] - 1
num_samples = np.shape(data)[0]
X = data[:, 1:num_vars + 1]
y = dataset_fuco.loc[:, 'Fuco:chla'].values
print(num_vars, num_samples)

outfile_csv = data_folder_in / "rfm_fuco_coeff.csv"  # select your output file with model info
outmodel = 'model_rfm_fuco.pkl'

# Set output file
f = open('performance_rfm_fuc.csv', 'w')

# %% RUN REGRESSION MODEL
# Seperate data in inputs and results

# print(num_vars)
# print(num_sites)
# print(X.shape)
# print(y.shape)

num_iterations = 10
best_score = 0.0
best_rmse = 99.0
best_r2 = 0.0

percent_training = 75.0 / 100

rmses = np.zeros(num_iterations)

for itera in range(0, num_iterations):
    # print(itera)
    # Create empty arrays for training and testing data
    x_train = np.zeros((num_samples, num_vars))
    x_test = np.zeros((num_samples, num_vars))
    y_train = np.zeros((num_samples))
    y_test = np.zeros((num_samples))
    # Randomly select the training and testing data
    test_count = 0
    train_count = 0
    for site in range(0, num_samples):

        a = np.random.uniform(0, 1, 1)

        if a > percent_training:
            x_test[test_count, 0:num_vars] = X[site, 0:num_vars]
            y_test[test_count] = y[site]
            test_count = test_count + 1
        else:
            x_train[train_count, 0:num_vars] = X[site, 0:num_vars]
            y_train[train_count] = y[site]
            train_count = train_count + 1

    x_test = x_test[0:test_count, :]
    x_train = x_train[0:train_count, :]
    y_test = y_test[0:test_count]
    y_train = y_train[0:train_count]

    # fit a random forest model to the data
    n_estimators = 250
    min_estimators = 250
    model = RandomForestRegressor(warm_start=False, oob_score=True, max_features="auto", n_jobs=-1)
    #            f.write(str(current_comb))
    #            f.write("\n")
    # Loop through varying number estimators
    # for i in range(min_estimators, n_estimators+1,10):

    model.set_params(n_estimators=512)

    model.fit(x_train, y_train)
    importances = model.feature_importances_

    # make predictions
    expected = y_test
    predicted = model.predict(x_test)

    # summarize the fit of the model
    rmse = np.sqrt(np.mean((predicted - expected) ** 2))
    rmses[itera] = rmse
    # output results of this run
    # f.write("%f %f %d %d " % (rmse, model.score(x_test_use,y_test), t, i))
    f.write("%f,%f,%d,%d\n" % (rmse, model.score(x_test, y_test), itera, train_count))
    if (model.score(x_test, y_test) > best_score):
        best_score = model.score(x_test, y_test)
        best_model = model
        best_x_test = x_test
        best_y_test = y_test
        print(itera)

    # f.write("     ")
    print(rmse, model.score(x_test, y_test), itera)
    # for j in range(x_train.shape[1]):
    #     f.write("%f, " % (importances[j]))
    #     f.write("\n")

f.close()

joblib.dump(best_model, outmodel)

print(np.mean(rmses))

model = best_model
importances = model.feature_importances_
expected = best_y_test
predicted = model.predict(best_x_test)

#%% Print results

# Plot feature importances
plt.figure(figsize=(12, 8))
plt.bar(range(len(model.feature_importances_)), model.feature_importances_)
plt.xlabel('Feature Index')
plt.ylabel('Feature Importance')
plt.title('Feature Importances')

# Add predictor labels at the bottom
plt.xticks(range(len(predictors)), predictors, rotation=90)

plt.tight_layout()
plt.show()

# Plot sampled vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(expected, predicted)
plt.plot([min(y), max(y)], [min(y), max(y)], linestyle='--', color='red')  # Plot the identity line
plt.xlabel('Sampled Values')
plt.ylabel('Predicted Values')
plt.title('Sampled vs Predicted Values')
plt.grid(True)
plt.show()

len(y)
len(predicted)

# %% SAVE RESULTS
# print(rmse)
# print(best_score)
f = open('results_chla.csv', 'w')
# f.write(expected)
# f.write(predicted)

# %% RUN CLASS MODEL
