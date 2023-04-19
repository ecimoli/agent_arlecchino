import csv
import os
import numpy as np
import scipy
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
# import spectral.io.envi as envi
# from osgeo import gdal

# from numpy import genfromtxt

# from sklearn.datasets import make_classification
# from sklearn.ensemble import ExtraTreesClassifier
# from sklearn.externals import joblib

# Random Forest Classification
# from sklearn import datasets
# from sklearn import metrics
import joblib
from sklearn.ensemble import RandomForestRegressor

# import itertools

# %% Read data

# define folders
data_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\rfm_regress")
spec_file = data_folder_in / "rfm_pcsc.csv"
outfile_csv = data_folder_in / "rfm_pcsc_coeff.csv"  # select your output file with model info
# import files
os.chdir(data_folder_in)
dataframe = pd.read_csv(spec_file, sep=',', index_col=0)

# extract labels
predictors = dataframe.columns[1::]
samples = dataframe.index[1::]

dataframe.drop(columns=dataframe.columns[0], axis=1, inplace=True)
# convert to numpy
data = np.genfromtxt('rfm_pcsc.csv', delimiter=',', skip_header=1)
#data = np.genfromtxt('rfm_input.csv', delimiter=',', skip_header=1)
data = np.delete(data, 0, 1)

outmodel = 'model_rfm_pcsc.pkl'

# %% RUN MODEL

# Seperate data in inputs and results
num_vars = np.shape(data)[1] - 1
num_sites = np.shape(data)[0]
X = data[:, 1:num_vars + 1]
y = data[:, 0]
print(num_vars, num_sites)

# print(num_vars)
# print(num_sites)
# print(X.shape)
# print(y.shape)

# Set output file
f = open('performance_rfm_pcsc.csv', 'w')

num_iterations = 10
best_score = 0.0
best_rmse = 99.0
best_r2 = 0.0

percent_training = 75.0 / 100

rmses = np.zeros(num_iterations)

for itera in range(0, num_iterations):
    # print(itera)
    # Create empty arrays for training and testing data
    x_train = np.zeros((num_sites, num_vars))
    x_test = np.zeros((num_sites, num_vars))
    y_train = np.zeros((num_sites))
    y_test = np.zeros((num_sites))
    # Randomly select the training and testing data
    test_count = 0
    train_count = 0
    for site in range(0, num_sites):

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

# model = best_model
# importances = model.feature_importances_
# expected = best_y_test
# predicted = model.predict(best_x_test)

# predicted_test = model.predict(X_t)

# ground=predicted_test[0:int(predicted_test.shape[0]/2)]
# sky=predicted_test[int(predicted_test.shape[0]/2):]
# rmse_test = np.sqrt(np.mean((ground - sky )**2))

# print(rmse_test)
# slope, intercept, r_value, p_value, std_err = scipy.stats.linregress(ground,sky)
# print(r_value)
# a, b = np.polyfit(ground,sky, 1)
# plt.scatter(ground,sky)
# plt.plot(ground, a*ground+b)
# plt.show()


# rmse = np.sqrt(np.mean((predicted - expected )**2))


# print(rmse)
# print(best_score)
f = open('results_pcsc.csv', 'w')
# f.write(expected)
# f.write(predicted)


# for j in range(expected.shape[0]):
#     f.write("%f,%f\n" % (expected[j], predicted[j]))


# for j in range(int(predicted_test.shape[0]/2)):
#    print(j,j+24)
# f.write("%s,%f,%f,%f\n" % ("test",predicted_test[j],predicted_test[j+29],sponges[j]))

# f.write("\n")
# for j in range(X.shape[1]):
#         f.write("%d. feature %d (%f)\n" % (j + 1, indices[j], importances[indices[j]]))

dataframe.loc['importances'] = importances

row_to_plot = dataframe.loc['importances']

# create a barplot of the row
plt.bar(row_to_plot.index, row_to_plot.values)

plt.xticks(rotation=90)

# add labels and title to the plot
plt.xlabel('Columns')
plt.ylabel('Values')
plt.title('Barplot of a single row')


# fig = plt.figure()
# ax = plt.axes()

# #x_ax = np.linspace(1, 227, 227)
# x_ax= var_labels
# ax.plot(x_ax, importances);

# plt.show()
