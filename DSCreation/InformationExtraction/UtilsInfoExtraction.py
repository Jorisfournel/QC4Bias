import configparser
import glob
import numpy as np
import os

def GetGroupFromCFG(file_path):
    
    # Read the file content
    with open(file_path, 'r') as file:
        file_content = file.read()
    
    # Add a default section header
    file_content = '[DEFAULT]\n' + file_content

    # Create a ConfigParser object
    config = configparser.ConfigParser()

    # Read the modified content
    config.read_string(file_content)
    
    return config['DEFAULT']['Group']

def GetCFG(file_path):
    
    # Read the file content
    with open(file_path, 'r') as file:
        file_content = file.read()
    
    # Add a default section header
    file_content = '[DEFAULT]\n' + file_content

    # Create a ConfigParser object
    config = configparser.ConfigParser()

    # Read the modified content
    config.read_string(file_content)
    
    return config['DEFAULT']
    
    

def GetNSlices(img):
    
    z = np.any(img, axis=(0, 1))

    zmin, zmax = np.where(z)[0][[0, -1]]

    return zmax - zmin + 1


def find_patient_path(root_dir, patient_id):
    # Utilisation de glob pour trouver directement le chemin du patient
    pattern = os.path.join(root_dir, '**', str(patient_id))
    result = glob.glob(pattern, recursive=True)
    
    if result:
        return result[0]
    return None