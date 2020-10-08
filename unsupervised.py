# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 14:44:08 2020

@author: ecimoli
"""

>>> # Save the first 10 principal components of an image
data = open_image('92AV3C.lan').load()
from spectral import principal_components
pc = principal_components(envi_data)
pcdata = pc.reduce(num=10).transform(data)
envi.save_image('pcimage.hdr', pcdata, dtype=np.float32)


