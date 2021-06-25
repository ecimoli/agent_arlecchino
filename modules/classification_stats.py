# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:30:23 2020

@author: ecimoli
"""


#%%
# K-means clustering

(m, c) = kmeans(spec_array, 5, 30)

view = imshow(m, (30, 20, 10), classes=gt)

# plot cluster centers

for i in range(c.shape[0]):
     plt.plot(c[i])
   

#%% ##########################################################################

# PCA

# Save the first 10 principal components of an image

pc = principal_components(spec_array)

# Display covariance matrix 
v = imshow(pc.cov)

# Select eigenvalues variance range

pc_red = pc.reduce(fraction=0.9)

for i in range(pc_red.eigenvectors.shape[0]):
     plt.plot(bands,pc_red.eigenvectors[:,i])
     
# plot specific components loadings
     
n_pc = 3   
plt.plot(bands,pc.eigenvectors[:,0:n_pc])    

# plot image loading 


# Visualize 

xdata = pc.transform(spec_array)
spy.settings.WX_GL_DEPTH_SIZE = 16
w = spy.view_nd(xdata[:,:,:3])

pcdata = pc.reduce(num=10).transform(data)
envi.save_image('pcimage.hdr', pcdata, dtype=np.float32)


#%% ##########################################################################

# Spectral Angular Mapper (SAM)

#%% ##########################################################################

# Gaussian Maximum Likelihood Classification


#%% ##########################################################################