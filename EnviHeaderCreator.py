# -*- coding: utf-8 -*-
"""
@author:         Richard Ballard
@organization:   TerraLuma (University of Tasmania)
@detail:         This script takes an XML as created by CoreView (used with the
                 Headwall Hyperspec) and creates a .hdr ENVI header.
                 
                 This file includes both a single file and a batch version
@created:     Thurs 19th April 2018
@modified:    Wed 2nd May 2018
@version:     Beta

@change:      2nd May 2018 (R. Ballard)
                Added batch processing
                Pulled out XML extraction and Header chooser to seperate functions

"""
# Allow abort
import sys
# Allow to check for files
import os
# File Regex library
try:
    import re
except ImportError:
    print("You must install 're' as a module to python")
    sys.exit()
# Glob is used to find all csv files
try:
    import glob
except ImportError:
    print("You must install 'glob' as a module to python")
    sys.exit()
# XML Element tree Module
try:
    import xml.etree.cElementTree as ET
except ImportError:
    import xml.etree.ElementTree as ET



#################################
#################################

RECURSIVE_DEPTH=5 # Depth to look in directies

#################################
#################################

'''
  Storage Classes for Envi Templates
'''
class enviTemplateClass:
    description = ''
    filename    = ''
    
template_201804b1 = enviTemplateClass()
template_201804b1.description = "Hyperspec 19th April 2018_bin1"
template_201804b1.filename = "./templates/Hyperspec_April2018_bin1.hdr" # Note ./ Means same directory as script

template_201804b2 = enviTemplateClass()
template_201804b2.description = "Hyperspec 19th April 2018_bin2"
template_201804b2.filename = "./templates/Hyperspec_April2018_bin2.hdr" # Note ./ Means same directory as script

templates=[template_201804b1,template_201804b2]

"""
@brief:        Exports ENVI header based on a CoreView XML
@author:       Richard Ballard
@created:      19th April 2018
@param:        xmlFile:        Full file path containing the XML created by CoreView
@param:        hdrTemplate:    Template to create the new ENVI header from
@return:       None
"""
def enviExport (xmlFile = None, hdrTemplate=None):
    if xmlFile == None:
        return
    if hdrTemplate == None:
        return
    
    imageCount=checkCoreViewXML(xmlFile)
    if imageCount is -1:
        print("[ERROR] Did not find valid parameter in XML. Exiting")
        return
    if imageCount is -2:
        print("[ERROR] XML path given, does not have a directory. Exiting")
        return
    
    # Get File name for new HDR file
    #print("XML file: \t"+str(xmlFile))
    fileNameSuffixLoc = xmlFile.rfind(".")#standard linux/html directory change
    if fileNameSuffixLoc is not None:
        hdrFileOut=xmlFile[:fileNameSuffixLoc]+".hdr"
    else:
        hdrFileOut=xmlFile+".hdr"
    print("[INFO] Writing header to: \t"+hdrFileOut)
    
    # Open create (and open) new HDR file
    with open(hdrFileOut, 'w',encoding='utf8',newline='') as enviOutput:
        with open(hdrTemplate,'r',encoding='utf8',newline='') as enviTemplate:
            while True:
                copyLine=enviTemplate.readline()
                if not copyLine: # Ran out of lines
                    #print("[INFO] Can't read any more lines, finishing")
                    break
                if copyLine.startswith("lines"):
                    enviOutput.write("lines   = "+str(imageCount)+"\n")
                else:
                    enviOutput.write(copyLine)

"""
@brief:        Check image count from CoreView XML
@author:       Richard Ballard
@created:      2nd May 2018
@return:       imageCount or -1 if imageCount not found, -2 can't find file
"""
def checkCoreViewXML(xmlFile):
    # Get XML file
    xmlFile=xmlFile.replace('\\','/')
    # Find the directory location of XML
    fileDirectoryloc = xmlFile.rfind("/")#standard linux/html directory change
    if fileDirectoryloc == -1: 
        #print("[ERROR] XML path given, does not have a directory. Exiting")
        return -2
    # Get Image Count from XML
    _tree = ET.parse(xmlFile)
    TotalImageCountNode=  _tree.find('.//TotalImageCount')
    if TotalImageCountNode is None:
        #print("[ERROR] Did not find valid parameter in XML. Exiting")
        return -1
    imageCount=TotalImageCountNode.text
    #print("Images captured in file: "+imageCount)
    return imageCount


"""
@brief:        User Interface to let user choose header file
@author:       Richard Ballard
@created:      2nd May 2018
@return:       header file or None
"""
def getHDRTemplateUI():
    # Get HDR Template
    if len(templates) == 0:
        print("[ERROR] No template to use. Exiting")
        return
    if len(templates) == 1:
        hdrTemplate = templates[0].filename
    else:
        print("Templates Avaliable are (default last):")
        for i in range (0, len(templates)):
            print("\t"+str(i+1)+") "+templates[i].description)
        while True:
            USR_INPUT = input("Which option would you like?")
            try:
                if int(USR_INPUT) <= len(templates) and int(USR_INPUT) > 0:
                    hdrTemplate = templates[int(USR_INPUT)-1].filename
                    break
            except:
                print("\tUsing "+str(templates[len(templates)-1].description))
                hdrTemplate = templates[len(templates)-1].filename
                break
        
    return hdrTemplate

"""
@brief:        User Interface for asking what files to process
@author:       Richard Ballard
@created:      19th April 2018
@modified:     2nd May 2018
@return:       None
"""
def singleFileUI():
    # Get XML file
    USR_INPUT=input("What file would you like to convert: ")
    xmlFile=USR_INPUT.replace('\\','/')
    print("")
    hdrTemplate=getHDRTemplateUI()
    print("")
     
    
    #print("Using Template: "+str(hdrTemplate))
    enviExport(xmlFile,hdrTemplate)

"""
@brief:        User Interface for batch Processing
@author:       Richard Ballard
@created:      2nd May 2018
@return:       None
"""
def batchFileUI():
    # You can set the files here so don't need to always type them in. If commented out, they will be asked for
    # IMPORTANT: make sure there is an 'r' at the start of the string (eg: r"C:/" )
    #PREDEFINED_DIR=r"C:\Users\rballard\workspace\HyperspecEnviHeaderCreator\samples"
    
    #################################
    # Ask the user for the directory
    try:
        PREDEFINED_DIR
        print("Using: "+PREDEFINED_DIR+" as data dir")
        USR_INPUT=PREDEFINED_DIR
    except NameError:
        USR_INPUT=input("What directory would you like to process data from? ")
    #################################
    # Scan the directory structure (recursivly)
    USR_INPUT=USR_INPUT.replace('\\','/')
    if USR_INPUT[len(USR_INPUT)-1] is not "/":
        USR_INPUT=USR_INPUT+"/"
    directoriesWalk = os.walk(USR_INPUT)
    directories=next(directoriesWalk)[1]
    iteration = 1
    while iteration < RECURSIVE_DEPTH:
        for i in range (0,len(directories)):
            if directories[i].count("/") == iteration-1:
                directoriesWalkTemp=os.walk(USR_INPUT+directories[i])
                directoriesTemp=next(directoriesWalkTemp)[1]
                for j in range (0,len(directoriesTemp)):
                    directories.append(directories[i]+"/"+directoriesTemp[j])
        iteration +=1
    directories.append("") # This allows the script to actually search the input directory itself
    #print("Directries inside are: \n\t"+str(directories)+"\n\n")
    #################################
    # Scan for .csv files
    files=[]
    for i in range (0,len(directories)):
        if os.path.isdir(USR_INPUT+directories[i]) is False:
            #print("Did not find a directory at: "+USR_INPUT+directories[i]+"\n")
            continue
        csvFound=glob.glob(USR_INPUT+directories[i]+'/*.xml')
        #print("Found the following CSV files: \n\t"+str(csvFound)+"\n\n")
        for j in range(0,len(csvFound)):
            try:
                csvCheck=csvFound[j].replace('\\','/')
                imageCount= checkCoreViewXML(csvCheck)
                if imageCount is not -1 or imageCount is not -2:
                    files.append(csvFound[j].replace('\\','/'))
            except:
                continue
    #print("Found the following Raw CSV files: \n\t"+str(files)+"\n\n")
    
    
    if len(files) < 1:
        print("No files to process - exiting..")
        sys.exit()
    
    hdrTemplate=getHDRTemplateUI()
    for i in range (0,len(files)):
        enviExport(files[i],hdrTemplate)

processType=input("Would you like to (b)atch or (s)ingle file process [default] ? ")
try:
    if processType[0] is 'b':
        batchFileUI()
    else:
        singleFileUI()
except:
    singleFileUI()
    
#sampleXML="C:\Users\rballard\workspace\HyperspecEnviHeaderCreator\samples\180418_sample1.xml"
#sampleHDR="C:/Users/rballard/eclipse-workspace/HyperspecEnviHeaderCreator/templates/Hyperspec_April2018_bin1.hdr"
#enviExport(sampleXML,sampleHDR)

    