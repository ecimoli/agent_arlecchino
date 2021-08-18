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
    
    # same as NDI, but created a new function that specifcy its use for the specific NIR and RED bands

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
    # This index is similar to MCARI but is considered a better predictor of green leaf area index (LAI). 
    # It incorporates a soil adjustment factor while preserving sensitivity to LAI and resistance to chlorophyll influence.
    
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
       R550=unfold_spec[r,w1_index]
       R670=unfold_spec[r,w2_index]
       R800=unfold_spec[r,w3_index]
        
       nominator = 1.5*(1.2*(R800-R550)-2.5*(R670-R550))
       denominator = np.sqrt(((2*R800+1)**2)-(6*R800-5*np.sqrt(R670))-0.5)
       MTVI2[r] = nominator/denominator
            
      if spectral_array.ndim == 3: 
           MTVI2 = np.reshape(mtvi2, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return MTVI2
      else: 
           return MTVI2      
       
#%% ##########################################################################

# The modified soil-adjusted vegetation index (MSAVI) and its later revision, MSAVI2, 
# are soil adjusted vegetation indices that seek to address some of the limitation of NDVI when applied to areas 
# with a high degree of exposed soil surface. The problem with the original soil-adjusted vegetation index (SAVI) 
# is that it required specifying the soil-brightness correction factor (L) through trial-and-error based on the amount 
# of vegetation in the study area. Not only did this lead to the majority of people just using the default L value of 0.5, 
# but it also created a circular logic problem of needing to know what the vegetation amount/cover was before you could apply 
# SAVI which was supposed to give you information on how much vegetation there was. Qi et al. (1994a) developed the MSAVI, and 
# later the MSAVI2 (Qi et al. 1994b) to more reliably and simply calculate a soil brightness correction factor.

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
    MSAVI2=np.zeros(rows,dtype=float)
    MSAVI2[:]=-1
    
    # calculate index across the row
    for r in range(rows):
        RED=unfold_spec[r,w1_index]
        NIR=unfold_spec[r,w2_index]
        MSAVI2[r]=0.5*(2*NIR+1-np.sqrt((2*NIR+1)**2-8*(NIR-RED)))
        
    if spectral_array.ndim == 3: 
           MSAVI2 = np.reshape(MSAVI2, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return MSAVI2
    else: 
           return MSAVI2     
       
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

#    Area Under the Curve (AUC): is a continuum removal technique
#    applied to a spectral region to enhance the specific absorption features
#    of biochemical constituents by normalising
    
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
        
def f_triPRI(spectral_array,bands,w1,w2,w3):
             
# The tri-PRI and AUC formulations were chosen for multiple
# reasons. First, they comprise bands that are well placed to quantify the
# xanthophyll absorption region (500 nm – 560 nm; Fig. 1), also identified
# as statistically important by the full extent of the PLSR VIP local
# maxima centred on 520 nm (Fig. 3), and thus maintain a physiological
# basis like PRI. Second, the functional forms lend themselves to enhanced
# detection of the xanthophyll absorption region over two band
# approaches whilst minimising confounding pigment effects including
# saturation of Chl and Car in the blue region (Datt, 1998; Gitelson et al.,
# 2003; Sims and Gamon, 2002). Third, the maximal value of the ratio of
# specific absorption coefficients of Car to Chl is located at 520 nm
# (Fig. 1), coinciding with minimal Chl absorption among the visible
# bands. Lastly, the ‘tri-PRI’ bands are spaced further enough apart
# to be measured by narrow-band (≈10 nm) multi-spectral devices.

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
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    triPRI=np.zeros(rows,dtype=float)
    triPRI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1_refl=unfold_spec[r, w1_index]
        w2_refl=unfold_spec[r, w2_index]
        w3_refl=unfold_spec[r, w3_index]
        if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
            triPRI[r]=0.5*((w2-w1)*(w3_refl-w1_refl) - (w3-w1)*(w2_refl-w1_refl))
            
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
        

def f_PSRI(spectral_array,bands,w1,w2,w3):    
# Plant Senescence Reflectance Index PSRI (q678  r498)/r748 Merzlyak et al. (1999) It is based on the chlorophyll/carotenoid ratio which 
# undergoes major changes as a consequence of differential breakdown rates of these pigments during early senescence, 
 # offering advantages over the NDVI (Sanger, 1971; Fischer and Feller, 1994; Merzlyak et al., 1999).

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
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    PSRI=np.zeros(rows,dtype=float)
    PSRI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        w3=unfold_spec[r, w3_index]
        if w1 != 0 and w2 != 0 and w3 != 0:
            PSRI[r]=(w2-w1)/w3
            
    if spectral_array.ndim == 3: 
       PSRI = np.reshape(PSRI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return PSRI
    else: 
       return PSRI     

#%% ##########################################################################  

def f_CCI(spectral_array,bands,w1,w2):
# Chlorophyll Carotenoid Index CCI (r531  r645)/(r531 + r645) Gamon et al. (2016)
# correspondence between seasonally changing foliar
# pigment levels, expressed as chlorophyll/carotenoid ratios, and evergreen photosynthetic activity, 
# leading to a “chlorophyll/carotenoid index” (CCI) that tracks evergreen photosynthesis at multiple spatial scales. 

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

def f_CRI(spectral_array,bands,w1,w2):
# Carotenoid Reflectance Index 1 CRI1 (1/r508)  (1/r548) Gitelson et al. (2002)
# Carotenoid Reflectance Index 2 CRI2 (1/r508)  (1/r698) Gitelson et al. (2002)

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
    CRI=np.zeros(rows,dtype=float)
    CRI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            CRI[r]= 1/w1 - 1/w2
            
    if spectral_array.ndim == 3: 
       CRI = np.reshape(CRI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return CRI
    else: 
       return CRI   

#%% ########################################################################## 

def f_ARI1(spectral_array,bands,w1,w2=None):

# optimal formulation depending on concentration of Anthocyanins
# For Anth from 0.3 to 100 nmol/cm2, we suggest using ARI in the form of either
# Anthocyanin Reflectance Index 1 ARI1 (1/r550)  (1/r700) Gitelson et al. (2001)
# Else for anth For Anth > 25 nmol/cm2, when ARI > 0.1  
# Anthocyanin Reflectance Index 1 ARI1  (R550)-1
    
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

    if w2 is None:
        # find array index of selected target bands
        temp=[abs(x-w1) for x in bands]
        w1_index=temp.index(min(temp))
 
        #calculate number of pixels to process
        rows=unfold_spec.shape[0]
        ARI1=np.zeros(rows,dtype=float)
        ARI1[:]=-1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1=unfold_spec[r, w1_index]
            if w1 != 0 and w2 != 0 :
                ARI1[r]= 1/w1
                
    else:       
    # find array index of selected target bands
        temp=[abs(x-w1) for x in bands]
        w1_index=temp.index(min(temp))
        temp=[abs(x-w2) for x in bands]
        w2_index=temp.index(min(temp))
        
        #calculate number of pixels to process
        rows=unfold_spec.shape[0]
        ARI1=np.zeros(rows,dtype=float)
        ARI1[:]=-1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1=unfold_spec[r, w1_index]
            w2=unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0 :
                ARI1[r]= 1/w1 - 1/w2     
            
    if spectral_array.ndim == 3: 
       ARI1 = np.reshape(ARI1, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return ARI1
    else: 
       return ARI1   
   
    
#%% ########################################################################## 

def f_ARI2(spectral_array,bands,w1,w2,w3):

# optimal formulation depending on concentration of Anthocyanins. Slightly different from ARI1
# For Anth from 0.3 to 100 nmol/cm2
# Anthocyanin Reflectance Index 2 ARI2 r800 * [(1/r550)  (1/r700)] Gitelson et al. (2001)
    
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
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    ARI2=np.zeros(rows,dtype=float)
    ARI2[:]=-1

    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 and w3 != 0:
            ARI2[r]= w3* (1/w1 - 1/w2)
            
    if spectral_array.ndim == 3: 
       ARI2 = np.reshape(ARI2, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return ARI2
    else: 
       return ARI2   

#%% ##########################################################################
  
def f_TVI(spectral_array,bands,w1,w2,w3):
    
# Triangular Vegetation Index 

# same as triPRI if specific bands are used

# The general idea behind this index is to describe the radiative energy absorbed by the pigments as a function of the 
# relative difference between red and NIR reflectance in conjunction with the magnitude of reflectance 
# in the green region, where the light absorption by chlorophylls is relatively insignificant (Hall & Rao, 1987). 
# The index is calculated as the area of the triangle defined by the green peak, the chlorophyll absorption minimum, and 
# the NIR shoulder in spectral space. It is based on the fact that both chlorophyll absorption causing a decrease of red reflectance 
# and leaf tissue abundance causing increased NIR reflectance will increase the total area of the triangle. The TVI index is thus defined 
# as the area spanned by the triangle ABC with the coordinates given in spectral space (Eq. (14)):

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
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    TVI=np.zeros(rows,dtype=float)
    TVI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1_refl=unfold_spec[r, w1_index]
        w2_refl=unfold_spec[r, w2_index]
        w3_refl=unfold_spec[r, w3_index]
        if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
            TVI[r]=0.5*((w2-w1)*(w3_refl-w1_refl) - (w3-w1)*(w2_refl-w1_refl))
            
    if spectral_array.ndim == 3: 
       TVI = np.reshape(TVI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return TVI
    else: 
       return TVI     
    
#%% ##########################################################################
  
def f_TTVI(spectral_array,bands,w1,w2,w3):
# Transformed Triangular Vegetation Index 
# new index for LAI retrieval-transformed triangular vegetation index (TTVI), 
# which replaces NIR and red bands of triangular vegetation index (TVI) into NIR and red-edge bands.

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
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    TTVI=np.zeros(rows,dtype=float)
    TTVI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1_refl=unfold_spec[r, w1_index]
        w2_refl=unfold_spec[r, w2_index]
        w3_refl=unfold_spec[r, w3_index]
        if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
            TTVI[r]=0.5*((w2-w1)*(w3_refl-w1_refl) - (w3-w1)*(w2_refl-w1_refl))
            
    if spectral_array.ndim == 3: 
       TTVI = np.reshape(TTVI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return TTVI
    else: 
       return TTVI  

#%% ##########################################################################
    
def f_PSSR(spectral_array,bands,w1,w2):
    
# Pigment Specific Simple Ratio
# PSSR PSSRc=R800/R500 Blackburn (1998)
# Pigment Specific Simple Ratio PSSR PSSRa = r800/r671 Blackburn (1998, 1999); PSSRb = r800/r652 Sims and Gamon (2002)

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
    pssr=np.zeros(rows,dtype=float)
    pssr[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            pssr[r]=w2/w1
            
    if spectral_array.ndim == 3: 
       pssr = np.reshape(pssr, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return pssr
    else: 
       return pssr

#%% ##########################################################################

def f_SIPI(spectral_array,bands,w1,w2,w3):
# Structure Insensitive Pigment Index (SIPI)
# This index is a reflectance measurement designed to maximize the sensitivity of the index to the ratio of
# bulk carotenoids (for example, alpha-carotene and beta-carotene) to chlorophyll while decreasing sensitivity
# to variation in canopy structure (for example, leaf area index). Increases in SIPI are thought to indicate increased 
# canopy stress (carotenoid pigment). Applications include vegetation health monitoring, plant physiological stress 
# detection, and crop production and yield analysis.  Penuelas, J., F. Baret, and I. Filella. "Semi-Empirical Indices to Assess Carotenoids/Chlorophyll-a Ratio from Leaf Spectral Reflectance. " Photosynthetica 31 (1995): 221-230.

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
    temp=[abs(x-w3) for x in bands]
    w3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=unfold_spec.shape[0]
    SIPI=np.zeros(rows,dtype=float)
    SIPI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1_refl=unfold_spec[r, w1_index]
        w2_refl=unfold_spec[r, w2_index]
        w3_refl=unfold_spec[r, w3_index]
        if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
            SIPI[r]=(w3_refl-w1_refl)/(w3_refl-w2_refl)
            
    if spectral_array.ndim == 3: 
       SIPI = np.reshape(SIPI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return SIPI
    else: 
       return SIPI  
   
    #%% ##########################################################################
    
def f_RGRI(spectral_array,bands,w1,w2):
    
# Red Green Ratio Index (RGRI)
# 699 and 599 (divide red by green basically)
# This index is a reflectance measurement that indicates the relative expression of leaf redness caused by anthocyanin to 
# that of chlorophyll. The Red Green Ratio has been used to estimate the course of foliage development in canopies. 
# It is an indicator of leaf production and stress, and it may also indicate flowering in some canopies. 
# The value of this index ranges from 0.1 to more than 8. The common range for green vegetation is 0.7 to 3. 
# Applications include plant growth cycle (phenology) studies, canopy stress detection, and crop yield prediction. 
# Results are reported as the mean of all bands in the red range divided by the mean of all bands in the green range.
# Gamon, J., and J. Surfus. "Assessing Leaf Pigment Content and Activity With a Reflectometer." New Phytologist 143 (1999): 105-117.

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
    RGRI=np.zeros(rows,dtype=float)
    RGRI[:]=-1
    
    # perform index computation formula for each row (pixel)
    for r in range(rows):
        w1=unfold_spec[r, w1_index]
        w2=unfold_spec[r, w2_index]
        if w1 != 0 and w2 != 0 :
            RGRI[r]=w2/w1
            
    if spectral_array.ndim == 3: 
       RGRI = np.reshape(RGRI, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
       return RGRI
    else: 
       return RGRI