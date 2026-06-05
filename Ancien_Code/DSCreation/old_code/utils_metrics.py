import numpy as np
import pandas as pd
from glob import glob
import cv2
import natsort
import scipy.ndimage as snd
from medpy.metric.binary import hd, dc, ravd

def names_from_folder(PATH_TO_DATA):
    """ Récupère sous forme de dictionnaire et de liste le nom des patients d'un dossier
        avec le nombre d'images par patient.
    
    Args:
        PATH_TO_DATA: chemin vers le dossier contenant les images des patients
    
    Returns:
        n_file: dictionnaire avec les noms de patients en clé et le nombre d'images associé
        names: liste des patients par ordre alphabétique
    """
    
    n_file = {}
    paths = sorted(glob(PATH_TO_DATA + '*.png'))
    df = pd.DataFrame({"names" : paths})
    
    if 'Healthy' in PATH_TO_DATA:
        l = 33
    elif 'NCVG' in PATH_TO_DATA:
        l = 6
    else: 
        l = 12
    df["count"] = np.ones(len(paths))
    df["names"] = df["names"].apply(lambda el: el[len(PATH_TO_DATA):])
    df["names"] = df["names"].apply(lambda el: '_'.join(el.split('_')[:-1]))
   
    
    names = df["names"].unique()
    
    
    for name in names:
        k = np.random.randint(len(paths))
        while name not in paths[k]:
              k = np.random.randint(len(paths))
        img = cv2.imread(paths[k])
        width, height = img.shape[0], img.shape[1]
        n_file[name] = df[df['names'] == name]["count"].value_counts()[1]#, width, height]
        
    return n_file, sorted(names)

def metrics_from_pred(pred_dict, PATH_GT, n_classes = 5):
    
    preds = pred_dict
    gts = sorted(glob(PATH_GT + '*.png'))
    
    n_file, names = names_from_folder(PATH_GT)
    names = [name for name in names if 'Mai_Gi' not in name]
    dices = {}
    vols = {}
    pos=0
    
    for name in names:
        preds_name = natsort.natsorted([path for path in preds.keys() if name in path])
        gts_name = natsort.natsorted([path for path in gts if name in path])
        X = []
        Y = []
        dice = {}
        vol = {}
        for pred, gt in zip(preds_name, gts_name):
            x = cv2.imread(gt, 0)
            y = preds[pred]
            X.append(x)
            Y.append(y)
        X = np.array(X)
        Y = np.array(Y)
        for c in range(0, n_classes):
            if np.any(np.array([Y == c])):
                vol[c] = np.abs(ravd(np.array([X == c]), np.array([Y == c])))
                
            else:
                vol[c] = 0
            dice[c] = dc(np.array([X == c]), np.array([Y == c]))
            
        dices[name] = dice
        vols[name] = vol
     
    df = pd.DataFrame({'names': names})
    for n in range(0, n_classes):    
        df['dc_class'+ str(n)] = [d[n] for d in dices.values()]
        df['mvsf_class'+ str(n)] = [d[n] for d in vols.values()]
       
    return df

def metrics_from_pred_3d(pred_dict, PATH_GT, n_classes = 5):
    
    preds = pred_dict
    gts = sorted(glob(PATH_GT + '*.png'))
    gts = natsort.natsorted(gts,reverse=False)
    
    n_file, names = names_from_folder(PATH_GT)
    names = [name for name in names if 'Mai_Gi' not in name]
    dices = {}
    vols = {}
    pos=0
    
    for name in names:
        preds_name = [path for path in preds.keys() if name in path]
        gts_name = [path for path in gts if name in path]
        X = []
        Y = []
        dice = {}
        vol = {}
        for pred, gt in zip(preds_name, gts_name):
            x = cv2.imread(gt, 0)
            y = preds[pred]
            X.append(x)
            Y.append(y)
        X = np.array(X)
        Y = np.array(Y)
        for c in range(0, n_classes):
            if np.any(np.array([Y == c])):
                vol[c] = np.abs(ravd(np.array([X == c]), np.array([Y == c])))
                
            else:
                vol[c] = 0
            dice[c] = dc(np.array([X == c]), np.array([Y == c]))
            
        dices[name] = dice
        vols[name] = vol
     
    df = pd.DataFrame({'names': names})
    for n in range(0, n_classes):    
        df['dc_class'+ str(n)] = [d[n] for d in dices.values()]
        df['mvsf_class'+ str(n)] = [d[n] for d in vols.values()]
       
    return df

def getLargestConnectedComponent_2D(img):
    c,n = snd.label(img)
    sizes = snd.sum(img, c, range(n+1))
    mask_size = sizes < (max(sizes))
    remove_voxels = mask_size[c]
    c[remove_voxels] = 0
    c[np.where(c!=0)]=1
    img[np.where(c==0)] = 0
    return img
    
### Fonctions pour DN ###
from scipy.spatial.distance import euclidean, cdist
import scipy.ndimage as ndimage

def closest_node(node, nodes):
    """Function to get the distances between the different points of a list"""
    return cdist([node], nodes)

def get_mean_center(a):
    """Function to get the mean LV center given a list of centers"""
    dists = []
    for i in range(len(a)):
        dists.append(np.array(sorted(closest_node(a[i], a)[0])[:4]).mean())
    
    argmin = np.array(dists).argmin()
    close_points = np.argsort(closest_node(a[argmin], a)[0])[:4]
    mean_center = np.array(a[close_points]).mean(axis=0)
    return mean_center
    
def apply_post(centers, names, coef):
    new = {}
    dis = {}
    for name in names:
        
        keys = [key for key in centers.keys() if name in key]
        array_centers = [centers[key] for key in keys]

        array_centers = np.array(array_centers)
        mean_center = get_mean_center(array_centers)
        dists = []
        dists_neigh = []
    
        for n, center in enumerate(array_centers):
            
            dist = euclidean(center, mean_center)
            dists.append(dist)
                
        for n, dist in enumerate(dists):
            if dist > coef * np.mean(sorted(dists, reverse=False)[:4]):
                if (n > 0) and (n < len(array_centers) - 1):
                    array_centers[n] = array_centers[n-1]
                else:
                    array_centers[n] = mean_center
                
        for n, key in enumerate(keys):
            new[key] = tuple(array_centers[n])
    return new

def compute_dists(centers_pred, centers_lab):
    
    dists = {}
    for key in centers_pred.keys():
        dists[key] = euclidean(centers_pred[key], centers_lab[key])
        
    return dists
    
def get_center(label):
    center = ndimage.measurements.center_of_mass(label)
    center = int(center[0]), int(center[1])
    return center
