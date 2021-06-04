# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 20:36:55 2019

@author: d_turner & e_cimoli

"""

#%% ##########################################################################
# IMPORT STATEMENTS

import numpy as np
import math
import spectral_functions as specf

#%% ##########################################################################
# SPECTRAL INDICES FUNCTION
     
def f_NDI(spectral_array,bands,w1,w2):
    
# Normalized difference index, same as NDVI, but applied on any preferred band following pearson correlation surface for example

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    # wl = wavelength to use for variable in index formula
    # w2 = wavelength to use for variable in index formula

    # find array index of selected target bands
    temp=[abs(x-w1) for x in bands]
    w1_index=temp.index(min(temp))
    temp=[abs(x-w2) for x in bands]
    w2_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    ndi=np.zeros(rows,dtype=float)
    ndi[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            ndi[r]=(w2-w1)/(w2+w1)
            
    if spectral_array.ndim == 3: 
       ndi = np.reshape(ndi, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return ndi
    else: 
       return ndi


#%% ##########################################################################
    
def f_NDVI(spectral_array,bands,w1,w2):

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    # w1 = wavelength to use for RED variable of formula
    # w2 = wavelength to use for NIR variable of formula

    # find array index of selected target bands
    temp=[abs(x-w1) for x in bands]
    w1_index=temp.index(min(temp))
    temp=[abs(x-w2) for x in bands]
    w2_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    ndvi=np.zeros(rows,dtype=float)
    ndvi[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            ndvi[r]=(w2-w1)/(w2+w1)
            
    if spectral_array.ndim == 3: 
       ndvi = np.reshape(ndvi, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return ndvi
    else: 
       return ndvi
   
#%% ##########################################################################
   
def f_GIT_THREE_BAND(spectral_array,bands,w1a,w1b,w2a,w2b,w3a,w3b):
    
#  from Gitelson et al 2006
#  Multiplying the difference ( Rl1^-1 – Rl2^-1) by Rl3, we have the model that may isolate absorption of the pigment of interest
#  To find the optimal spectral bands l1, l2, and l3 in the
#  model, we used a stepwise technique based on linear
#  regression of the model vs. content of the pigment of
#  interest.    
    
     if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
     else:
       unfold_spec = spectral_array
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    # wl = wavelength to use for variable in index formula
    # w2 = wavelength to use for variable in index formula
    # w3 = wavelength to use for variable in index formula

    # find array index of selected target bands
     temp=[abs(x-w1a) for x in bands]
     w1a_index=temp.index(min(temp))
     temp=[abs(x-w1b) for x in bands]
     w1b_index=temp.index(min(temp))
        
     temp=[abs(x-w2a) for x in bands]
     w2a_index=temp.index(min(temp))
     temp=[abs(x-w2b) for x in bands]
     w2b_index=temp.index(min(temp))
    
     temp=[abs(x-w3a) for x in bands]
     w3a_index=temp.index(min(temp))
     temp=[abs(x-w3b) for x in bands]
     w3b_index=temp.index(min(temp))
        
    # calculate number of pixels to process
     rows=unfold_spec.shape[0]
     triband=np.zeros(rows,dtype=float)
     triband[:]=-1
    
    # perform index computation formula for each row (pixel)
     for r in range(rows):
        w1 = unfold_spec[r, w1a_index:w1b_index].mean()
        w2 = unfold_spec[r, w2a_index:w2b_index].mean()
        w3 = unfold_spec[r, w3a_index:w3b_index].mean()
        if w1 != 0 and w2 != 0 and w3 != 0 :
            triband[r]=(1/w1-1/w2)*w3
            
     if spectral_array.ndim == 3: 
       triband = np.reshape(triband, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return triband
     else: 
       return triband
   
#%% ##########################################################################
    
    # MCARI2 and MTVI2, are mathematically identical. Thus, studies examining  VIs in estimating biophysical 
    # characteristics only need to examine either MCARI2 or MTVI2 (Anthony L. Nguy-Robertson, 2013). 

def f_MTVI2(spectral_array,bands,w1,w2,w3):
    
      if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
      else:
       unfold_spec = spectral_array
        # processes one line of HS image data
        # bands = vector of wavelengths [nm] entering of the input spectra
        # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
        # w1 = wavelength to use for 550nm variable of formula
        # w2 = wavelength to use for 670nm (RED) variable of formula    
        # w3 = wavelength to use for 800nm (NIR) variable of formula    
    
        # find the index of each of the target wavelengths
       temp=[abs(x-w1) for x in bands]
       w1_index=temp.index(min(temp))
       temp=[abs(x-w2) for x in bands]
       w2_index=temp.index(min(temp))
       temp=[abs(x-w3) for x in bands]
       w3_index=temp.index(min(temp))
    
       #calculate number of pixels to process
       rows=unfold_spec.shape[0]
       mtvi2=np.zeros(rows,dtype=float)
       mtvi2[:]=-1
    
        # calculate index across the row
      for r in range(rows):
       R550=unfold_spec[w1_index,r]
       R670=unfold_spec[w2_index,r]
       R800=unfold_spec[w3_index,r]
        
       nominator = 1.5*(1.2*(R800-R550)-2.5*(R670-R550))
       denominator = np.sqrt(((2*R800+1)**2)-(6*R800-5*np.sqrt(R670))-0.5)
       mtvi2[r] = nominator/denominator
            
      if spectral_array.ndim == 3: 
           mtvi2 = np.reshape(mtvi2, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return mtvi2
      else: 
           return mtvi2      
       
#%% ##########################################################################

def f_MSAVI2(spectral_array,bands,w1,w2):
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
       
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector    
    # w1 = wavelength to use for 670nm (RED) variable of formula
    # w2 = wavelength to use for 800nm (NIR) variable of formula    

    # find the index of each of the target wavelengths
    temp=[abs(x-w1) for x in bands]
    w1_index=temp.index(min(temp))
    temp=[abs(x-w2) for x in bands]
    w2_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    msavi2=np.zeros(rows,dtype=float)
    msavi2[:]=-1

    # calculate index across the row
    for r in range(rows):
        RED=unfold_spec[w1_index,r]
        NIR=unfold_spec[w2_index,r]
        msavi2[r]=0.5*(2*NIR+1-np.sqrt((2*NIR+1)**2-8*(NIR-RED)))
        
    if spectral_array.ndim == 3: 
           msavi2 = np.reshape(msavi2, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return msavi2
    else: 
           return msavi2     
       
#%% ##########################################################################

def f_TO(spectral_array,bands,w1,w2,w3,w4):
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
       
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector 
    # w1 = wavelength to use for 550nm variable of formula
    # w2 = wavelength to use for 670nm (RED) variable of formula    
    # w3 = wavelength to use for 700nm (NIR1) variable of formula    
    # w4 = wavelength to use for 800nm (NIR2) variable of formula    

    # find the index of each of the target wavelengths
    temp=[abs(x-w1) for x in bands]
    w1_index=temp.index(min(temp))
    temp=[abs(x-w2) for x in bands]
    w2_index=temp.index(min(temp))
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))
    temp=[abs(x-w4) for x in bands]
    w4_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec[0]
    TO=np.zeros(rows,dtype=float)
    TO[:]=-1

    # calculate index across the row
    for r in range(rows):
        R550=unfold_spec[w1_index,r]
        R670=unfold_spec[w2_index,r]
        R700=unfold_spec[w3_index,r]
        R800=unfold_spec[w4_index,r]
        
        TCARI = 3*((R700-R670)- 0.2*(R700-R550)*(R700/R670))
        OSAVI = (1.16*(R800-R670)/(R800+R670+0.16))
        TO[r]=TCARI/OSAVI
        if math.isnan(TO[r]) or TO[r] <= -1.0 :
            print(TCARI,OSAVI,TO[r],math.isnan(TO[r]),R550,R670,R700,R800)
            TO[r] = -1.0
            
        if TO[r] >= 1.0 :
            TO[r] = 1.0
     
    if spectral_array.ndim == 3: 
           TO = np.reshape(TO, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return TO
    else: 
           return TO
       
#%% ##########################################################################    

def f_ANMB(spectral_array,bands,wrange1,wrange2):

    #% This is script computing the ANMB optical index from reflectance
    #% removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    #% waveMBD = wavelength of the Maximal Bend Depth [nm]
    
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
    
    # crop spectral region where ANMB will be applied
    crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec,bands,wrange1,wrange2)  
    # apply continuum removal
    cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec,bands) 
    
    
    # find maximun band depth for every spectrum (column) 
    mbd = np.amax(cr_unfold_spec,axis=1)
    
    # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
    auc = np.trapz(cr_unfold_spec,bands,axis=1)
    
    # computation of the ANMB    
    anmb = auc/mbd
    
    if spectral_array.ndim == 3: 
           anmb = np.reshape(anmb, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return anmb
    else: 
           return anmb
       
#%% ##########################################################################

def f_AUC(spectral_array,bands,wrange1,wrange2):

    #% This is script computing the ANMB optical index from reflectance
    #% removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    #% waveMBD = wavelength of the Maximal Bend Depth [nm]
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
    
    # crop spectral region where ANMB will be applied
    crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec,bands,wrange1,wrange2)  
    # apply continuum removal
    cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands) 
    
    #% computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
    auc = np.trapz(cr_unfold_spec, axis=1)
    
    if spectral_array.ndim == 3: 
           auc = np.reshape(auc, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return auc
    else: 
           return auc
       
#%% ##########################################################################
        
def f_LAUC(spectral_array,bands,wrange1,wrange2):

    #% This is script computing the ANMB optical index from reflectance
    #% removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    #% waveMBD = wavelength of the Maximal Bend Depth [nm]
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
    
    # crop spectral region where ANMB will be applied
    crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec,bands,wrange1,wrange2)  
    # apply continuum removal
    cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec,bands) 
    
    #% computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
    auc = np.trapz(cr_unfold_spec, axis=1)
    lauc = np.log(auc)
    
    if spectral_array.ndim == 3: 
           lauc = np.reshape(lauc, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return lauc
    else: 
           return lauc
       
#%% ##########################################################################
      
def f_ANCB(spectral_array,bands,wrange1,wrange2,CBD):
        
#% This is script computing the ANCB optical index from reflectance
#% removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
#% CBD = wavelength of the constant Band Depth [nm]

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
       
    # crop spectral region where ANCB will be applied
    crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec,bands,wrange1,wrange2)  
    # apply continuum removal
    cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec,bands) 
    
    # find constant band depth for every spectrum (column) 
    temp=[abs(x-CBD) for x in bands]
    CBD_index=temp.index(min(temp))
    
    cbd = cr_unfold_spec[:, CBD_index,]
    
    # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
    auc = np.trapz(cr_unfold_spec,bands,axis=1)
    
    # computation of the ANMB    
    anmb = auc/cbd
    
    if spectral_array.ndim == 3: 
           ancb = np.reshape(anmb, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return ancb
    else: 
           return ancb
        
#%% ##########################################################################       
        
def f_triPRI(spectral_array,bands,w1,w2):
             
# The Photochemical Reflectance Index (PRI; Gamon et al. (1992)),
# calculated using green wavebands between 500 nm and 600 nm, has
# been empirically linked across species, spatial and temporal scales to a
# number of ecophysiological variables such as NPQ and light use efficiency
# From gamon 1992
#           To minimize the effects on the "xanthophyll
# signal" of overlapping spectral features due to
# sun angle variation, we derived a physiological
# reflectance index (PRI) from R531 and reflectance
# at a reference wavelength. where R531 is reflectance at 531 nm

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    # wl = wavelength at 531 nm
    # w2 = reference wavelength

    # find array index of selected target bands
    temp=[abs(x-w1) for x in bands]
    w1_index=temp.index(min(temp))
    temp=[abs(x-w2) for x in bands]
    w2_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    triPRI=np.zeros(rows,dtype=float)
    triPRI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            triPRI[r]=(w2-w1)/(w2+w1)
            
    if spectral_array.ndim == 3: 
       triPRI = np.reshape(triPRI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return triPRI
    else: 
       return triPRI     
   
#%% ##########################################################################
    
def f_PRI(spectral_array,bands,w1,w2):
# The Photochemical Reflectance Index (PRI; Gamon et al. (1992)),
# calculated using green wavebands between 500 nm and 600 nm, has
# been empirically linked across species, spatial and temporal scales to a
# number of ecophysiological variables such as NPQ and light use efficiency
# From gamon 1992
#           To minimize the effects on the "xanthophyll
# signal" of overlapping spectral features due to
# sun angle variation, we derived a physiological
# reflectance index (PRI) from R531 and reflectance
# at a reference wavelength. where R531 is reflectance at 531 nm

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    # wl = wavelength at 531 nm
    # w2 = reference wavelength

    # find array index of selected target bands
    temp=[abs(x-w1) for x in bands]
    w1_index=temp.index(min(temp))
    temp=[abs(x-w2) for x in bands]
    w2_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    pri=np.zeros(rows,dtype=float)
    pri[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            pri[r]=(w2-w1)/(w2+w1)
            
    if spectral_array.ndim == 3: 
       pri = np.reshape(pri, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return pri
    else: 
       return pri       
        
#%% ##########################################################################
        
    # def f_PSRI(spectral_array,bands,const_band):    
# Plant Senescence Reflectance Index PSRI (q678  r498)/r748 Merzlyak et al. (1999)

#%% ##########################################################################  

    # def f_PSSR(spectral_array,bands,const_band):
# Pigment Specific Simple Ratio PSSR PSSRa = r800/r671 Blackburn (1998, 1999); PSSRb = r800/r652 Sims and Gamon (2002)

#%% ##########################################################################  

    # def f_CCI(spectral_array,bands,const_band):
# Chlorophyll Carotenoid Index CCI (r531  r645)/(r531 + r645) Gamon et al. (2016)

#%% ##########################################################################

    # def f_CRI1(spectral_array,bands,const_band):
# Carotenoid Reflectance Index 1 CRI1 (1/r508)  (1/r548) Gitelson et al. (2002)

#%% ##########################################################################

    # def f_CRI2(spectral_array,bands,const_band):
# Carotenoid Reflectance Index 2 CRI2 (1/r508)  (1/r698) Gitelson et al. (2002)

#%% ########################################################################## 

    # def f_ARI1(spectral_array,bands,const_band):
# Anthocyanin Reflectance Index 1 ARI1 (1/r550)  (1/r700) Gitelson et al. (2001)

#%% ########################################################################## 

    # def f_ARI2(spectral_array,bands,const_band):
# Anthocyanin Reflectance Index 2 ARI2 r800 9 [(1/r550)  (1/r700)] Gitelson et al. (2001)


#%% ##########################################################################
  
      # def f_TVI(spectral_array,bands,const_band):
# Triangular Vegetation Index 

#%% ##########################################################################
  
        # def f_TTVI(spectral_array,bands,const_band):
# Triangular Vegetation Index 

#%% ##########################################################################



