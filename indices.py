# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 20:36:55 2019

@author: d_turner & e_cimoli
"""

import numpy as np
import math

def f_NDVI(img_array,bands,reflec,red_wl,nir_wl):

    # processes one line of HS image data
    # bands = vector of wavelengths [nm] entering of the input spectra
    # reflec = 2D Array of reflectance values, rows x bands per each wavelength defined in bands vector
    # red_wl = wavelength to use for RED variable of formula
    # nir_wl = wavelength to use for NIR variable of formula

    # find index of RED qand NIR target wavelenths
    temp=[abs(x-red_wl) for x in bands]
    red_index=temp.index(min(temp))
    temp=[abs(x-nir_wl) for x in bands]
    nir_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=reflec.shape[0]
    ndvi=np.zeros(rows,dtype=float)
    ndvi[:]=-1
    
    # extract RED and NIR reflectances and calc NDVI for each pixel
    for r in range(rows):
        RED=reflec[r, red_index]
        NIR=reflec[r, nir_index]
        if NIR != 0 and RED != 0 :
            ndvi[r]=(NIR-RED)/(NIR+RED)

    return ndvi


def f_MCARI2(bands,reflec,wl1,wl2,wl3):
    # bands = vector of wavelengths [nm] entering of the input spectra
    # reflec = 2D Array of reflectance values, rows x bands per each wavelength defined in bands vector
    # wl1 = wavelength to use for 550nm variable of formula
    # wl2 = wavelength to use for 670nm (RED) variable of formula    
    # wl3 = wavelength to use for 800nm (NIR) variable of formula    

    # find the index of each of the target wavelengths
    temp=[abs(x-wl1) for x in bands]
    wl1_index=temp.index(min(temp))
    temp=[abs(x-wl2) for x in bands]
    wl2_index=temp.index(min(temp))
    temp=[abs(x-wl3) for x in bands]
    wl3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=reflec.shape[1]
    mcari2=np.zeros(rows,dtype=float)
    mcari2[:]=-1

    # calculate index across the row
    for r in range(rows):
        R550=reflec[wl1_index,r]
        R670=reflec[wl2_index,r]
        R800=reflec[wl3_index,r]
        
        up = 1.5*(2.5*(R800-R670)-1.3*(R800-R550))
        down = np.sqrt(((2*R800+1)**2)-(6*R800-5*np.sqrt(R670))-0.5)
        mcari2[r]=up/down
    return mcari2


def f_MTVI2(bands,reflec,wl1,wl2,wl3):
    # bands = vector of wavelengths [nm] entering of the input spectra
    # reflec = 2D Array of reflectance values, rows x bands per each wavelength defined in bands vector
    # wl1 = wavelength to use for 550nm variable of formula
    # wl2 = wavelength to use for 670nm (RED) variable of formula    
    # wl3 = wavelength to use for 800nm (NIR) variable of formula    

    # find the index of each of the target wavelengths
    temp=[abs(x-wl1) for x in bands]
    wl1_index=temp.index(min(temp))
    temp=[abs(x-wl2) for x in bands]
    wl2_index=temp.index(min(temp))
    temp=[abs(x-wl3) for x in bands]
    wl3_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=reflec.shape[1]
    mtvi2=np.zeros(rows,dtype=float)
    mtvi2[:]=-1

    # calculate index across the row
    for r in range(rows):
        R550=reflec[wl1_index,r]
        R670=reflec[wl2_index,r]
        R800=reflec[wl3_index,r]
        
        up = 1.5*(1.2*(R800-R550)-2.5*(R670-R550))
        down = np.sqrt(((2*R800+1)**2)-(6*R800-5*np.sqrt(R670))-0.5)
        mtvi2[r]=up/down
        
    return mtvi2


def f_MSAVI2(bands,reflec,wl1,wl2):
    # bands = vector of wavelengths [nm] entering of teh input spectra
    # reflec = vector of reflectance values per each wavelength defined in bands vector
    # wl1 = wavelength to use for 670nm (RED) variable of formula
    # wl2 = wavelength to use for 800nm (NIR) variable of formula    

    # find the index of each of the target wavelengths
    temp=[abs(x-wl1) for x in bands]
    wl1_index=temp.index(min(temp))
    temp=[abs(x-wl2) for x in bands]
    wl2_index=temp.index(min(temp))

    #calculate number of pixels to process
    rows=reflec.shape[1]
    msavi2=np.zeros(rows,dtype=float)
    msavi2[:]=-1

    # calculate index across the row
    for r in range(rows):
        RED=reflec[wl1_index,r]
        NIR=reflec[wl2_index,r]
        msavi2[r]=0.5*(2*NIR+1-np.sqrt((2*NIR+1)**2-8*(NIR-RED)))
    return msavi2



def f_TO(bands,reflec,wl1,wl2,wl3,wl4):
    # bands = vector of wavelengths [nm] entering of the input spectra
    # reflec = 2D Array of reflectance values, rows x bands per each wavelength defined in bands vector
    # wl1 = wavelength to use for 550nm variable of formula
    # wl2 = wavelength to use for 670nm (RED) variable of formula    
    # wl3 = wavelength to use for 700nm (NIR1) variable of formula    
    # wl4 = wavelength to use for 800nm (NIR2) variable of formula    

    # find the index of each of the target wavelengths
    temp=[abs(x-wl1) for x in bands]
    wl1_index=temp.index(min(temp))
    temp=[abs(x-wl2) for x in bands]
    wl2_index=temp.index(min(temp))
    temp=[abs(x-wl3) for x in bands]
    wl3_index=temp.index(min(temp))
    temp=[abs(x-wl4) for x in bands]
    wl4_index=temp.index(min(temp))


    #calculate number of pixels to process
    rows=reflec.shape[1]
    TO=np.zeros(rows,dtype=float)
    TO[:]=-1

    # calculate index across the row
    for r in range(rows):
        R550=reflec[wl1_index,r]
        R670=reflec[wl2_index,r]
        R700=reflec[wl3_index,r]
        R800=reflec[wl4_index,r]
        
        TCARI = 3*((R700-R670)- 0.2*(R700-R550)*(R700/R670))
        OSAVI = (1.16*(R800-R670)/(R800+R670+0.16))
        TO[r]=TCARI/OSAVI
        if math.isnan(TO[r]) or TO[r] <= -1.0 :
#            print(TCARI,OSAVI,TO[r],math.isnan(TO[r]),R550,R670,R700,R800)
            TO[r] = -1.0
            
        if TO[r] >= 1.0 :
            TO[r] = 1.0
    return TO

#def f_cont_remove(bands,reflec):
#    # bands = vector of wavelengths [nm] entering of teh input spectra
#    # reflec = vector of reflectance values per each wavelength defined in bands vector
#
#    # this function computes the continuum removal of the input 'reflec'
#    # reflec is a matrix. each col is a wavelength; each row is a sample; 
#
#
#    # number of wavelengths
#    n=reflec.shape[0]
#
#    interpb=np.zeros(n, dtype=float)
#    output=np.zeros(n, dtype=float)
#
#    
#    for ii in range(n) :
#        #interpolation of the continuum removal base line
#        interpb[ii] = reflec[n-1]+(reflec[0] - reflec[n-1])*(bands[ii]- bands[n-1])/(bands[0]-bands[n-1])
#
#        # continuum removal of the reflectance between wl1 and wl(n) 
#        output[ii]= 1-(reflec[ii]/interpb[ii])
#
#    return output

def f_ANMB(bands,reflec,waveMBD):

    #% This is script computing the ANMB optical index from reflectance
    #% removed continuum at x-y nm wavelength interval from n spectral bands
    #% malenovSKY, April 2012
    # ported to Python June 2019 - Turner
    
    #% wave = vector of wavelengths [nm] entering the continuum removal
    #% reflec = vector of reflectance values per each wavelength defined in wave vector
    #% waveMBD = wavelength of the Maximal Bend Depth [nm]

    n=reflec.shape[0]

    pixels=reflec.shape[1]

    interpb=np.zeros([n,pixels],dtype=float)
    crmb=np.zeros([n,pixels],dtype=float)
    auc=np.zeros(n,dtype=float)
    ANMB=np.zeros(pixels,dtype=float)
    
    for p in range(pixels):
        for ii in range(n):
            #%interpolation of the continuum removal base line
            interpb[ii,p] = reflec[n-1,p]+(reflec[0,p] - reflec[n-1,p])*((bands[ii]- bands[n-1])/(bands[0]-bands[n-1]))
            #% continuum removal of the reflectance between wl1 and wl(n) 
            crmb[ii,p]= 1-(reflec[ii,p]/interpb[ii,p]);
            if crmb[ii,p] < 0 :
                crmb[ii,p]= 0

    #    MBD=crmb[wave.index(waveMBD)]
        temp=[abs(x-waveMBD) for x in bands]
        MBD=crmb[temp.index(min(temp)),p]
        
        #% computation of the Area Under Curve (AUC) of the continuum removed (CR) refectance
        for ii in range(n-1):
            auc[ii]=(bands[ii+1]- bands[ii])*(crmb[ii,p]+ crmb[ii+1,p])


        #% computation of the ANMB
        AUC = np.sum(auc)
        ANMB[p]= AUC/MBD
    

    return ANMB


    # def f_AUC(bands,reflec,waveMBD):
        
    # def f_LAUC(bands,reflec,waveMBD):
    
    # def f_ANCB(bands,reflec,waveMBD):
        
    # def f_TRIBAND(schneider)
    
    
