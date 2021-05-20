# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 20:36:55 2019

@author: d_turner & e_cimoli

"""

import numpy as np
import math
import spectral_functions as specf

     ######################################################################################
def f_NDVI(spectral_array,bands,w1,w2):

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
   
    ######################################################################################
   
def f_THREE_BAND(spectral_array,bands,w1a,w1b,w2a,w2b,w3a,w3b):
    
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
   
    ######################################################################################
    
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
       
     ######################################################################################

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
       
    ######################################################################################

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
       
    ######################################################################################    

def f_ANMB(spectral_array,bands,waveMBD, wrange1, wrange2):

    #% This is script computing the ANMB optical index from reflectance
    #% removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    #% waveMBD = wavelength of the Maximal Bend Depth [nm]
    
    wrange1 = 650
    wrange2 = 700
    unfold_spec = img_array.reshape(-1,len(bands))
    waveMBD = 677

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array   
    
    # crop spectral region where ANMB will be applied
    crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec,bands,wrange1,wrange2)  
    # perform continuum removal over that spectrum area
    cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands, 0.2, 0)
       
    rows=unfold_spec.shape[0]
    pixels=unfold_spec.shape[1]
    anmb=np.zeros(rows,dtype=float)
    anmb[:]=-1
    
    vis.stats_view(cr_unfold_spec,bands)
    
    crmb=np.zeros([rows,pixels],dtype=float)
    auc=np.zeros(rows,dtype=float)
    
     # Find MBD for every column 
    MBD=cr_unfold_spec[bands.index(waveMBD)]
    temp=[abs(x-waveMBD) for x in bands]
    MBD=crmb[temp.index(min(temp)),p]
    
    #% computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
    for r in range(rows):
        
    auc[r]=(bands[ii+1]- bands[ii])*(crmb[ii,p]+ crmb[ii+1,p])
   
    
       
        
     


        #% computation of the ANMB
        AUC = np.sum(auc)
        ANMB[p]= AUC/MBD
    

        if spectral_array.ndim == 3: 
           anmb = np.reshape(anmb, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return anmb
    else: 
           return anmb


    # def f_AUC(spectral_array,bands,waveMBD):
        
    # def f_LAUC(spectral_array,bands,waveMBD):
    
    # def f_ANCB(spectral_array,bands,waveMBD):
        
    # def f_triPRI
    
    # def PRI
    
    # def f_ANCB
    
    # WORK IN PROGRESS MATLAB CONVERSION
    
# test_anmb_result = f_ANMB(img_array, bands, 670)     
        
# def f_ANMB(spectral_array,bands,w1):

# # This is script computing the ANMB optical index from
# # transmittance/reflectance
# # removed continuum at x-y nm wavelength interval from n spectral bands for
# # all spectrums in an HI image.

#     # bands = vector of wavelengths [nm] entering of the input spectra
#     # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
#     # wl = waveMBD wavelength choosen fro maximun band depth (MBD)

#     if spectral_array.ndim == 3:
#         # unfold data cube 3D to 2D
#         unfold_spec = spectral_array.reshape(-1,len(bands))
#     else:
#         unfold_spec = spectral_array
    
#         # find array index of selected target bands
#         temp=[abs(x-w1) for x in bands]
#         w1_index=temp.index(min(temp))
    
#         # calculate number of pixels to process
#         rows=unfold_spec.shape[0]
#         anmb=np.zeros(rows,dtype=float)
#         anmb[:]=-1
        
#     return anmb

# [N,bin1] = histc(r1,WVrange);
# [N,bin2] = histc(r2,WVrange);

# WVrange = WVrange(bin1:bin2,:);
# unfolded_HI = unfolded_HI(:,bin1:bin2);

# n=length(WVrange);
# m=length(unfolded_HI(:,1));

# %Create empty arrays
# interpb = nan(m,n);
# crmb = nan(m,n);
# auc = nan(m,1);
# CRBD_wave = zeros(m,1);
# MBD = zeros(m,1);
# WLMBD = zeros(m,1);
# ones_ref = ones(m,n);

# WVrange = WVrange';

# for ii=1:m
#     if nnz(isnan(unfolded_HI(ii,:))) > 0 && nnz(isnan(unfolded_HI(ii,:))) < 30;
#     unfolded_HI(ii,isnan(unfolded_HI(ii,:))) = 0.00001;
#     else
#     % do nothing
#     end
# end

# for ii=1:m
#     if isnan(unfolded_HI(ii,1))
#         % do nothing
#     else
#     interpb(ii,:) = continuum_removed(unfolded_HI(ii,:),'Sampling',WVrange,'Plots','no');
#     end
# end

# %Calculate area under curve    

# % invert area
# crmb = ones_ref-interpb;

# for ii=1:m
#     auc(ii,1) = trapz(WVrange,crmb(ii,:));
# end

# % Find position(WLBD)and value(MBD)of maximun band depth of every continuum removed curve

# WVrange = WVrange';

# for ii=1:m
#     [N,I] = max(crmb(ii,:));
#     WLMBD(ii,1) = WVrange(I,1);
#     MBD(ii,1) = crmb(ii, I);
# end
 

# %Calculate ANMB
# % MBD(MBD < 0.001) = NaN;
# AUC = auc;
# ANMB = AUC./MBD;
# CR_SPECTRA=crmb;
# result = reshape(ANMB, numel(HI(:,1,1)), numel(HI(1,:,1)));

# %Plotting
# % figure; plot(WVrange,crmb'); hold on; stem(WLBD,MBD);

# % figure; imagesc(result); title('ANMB HI');

# return result, CR_SPECTRA, MBD, WLMBD
    
    
