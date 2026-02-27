from glob import glob
from natsort import natsorted
import shutil
import nibabel as nib
import os 


from DSCreation.TransformToPng.Preprocessing import *


def PNGtoPNG(row, root_ds_final):

    # Condition ? Has mask
    name = row['Patient_Name']
    path_im_origin = row['Path_Image_Origin']
    paths_img_ada = natsorted(glob(os.path.join(path_im_origin, 'templates_adapthist', name + '*')))
    paths_img_3ch = natsorted(glob(os.path.join(path_im_origin, 'templates_all', name + '*')))

    if row['Has_Mask'] == 'GT':
        path_mask_origin = row['Path_Mask_Origin']
        paths_mask = natsorted(glob(os.path.join(path_mask_origin, 'On5', name + '*')))

    future_patient_folder = os.path.join(root_ds_final, row['DS_Origin'], name)
    row['Path_Patient_DS'] = future_patient_folder

    if not os.path.exists(future_patient_folder):
        os.makedirs(os.path.join(future_patient_folder, 'images_3ch'))
        os.makedirs(os.path.join(future_patient_folder, 'images_ada'))
        os.makedirs(os.path.join(future_patient_folder, 'segmentations'))
    
    for n, path_img_ada in enumerate(paths_img_ada):

        suffix = path_img_ada.split('/')[-1]

        shutil.copy(path_img_ada, os.path.join(future_patient_folder, 'images_ada', suffix))
        shutil.copy(paths_img_3ch[n], os.path.join(future_patient_folder, 'images_3ch', suffix))

        if row['Has_Mask'] == 'GT':
            shutil.copy(paths_mask[n], os.path.join(future_patient_folder, 'segmentations', suffix))
    
    row['Number_Slices'] = len(paths_img_ada)

    return row


def NiftitoPNG(row, root_ds_final):
    
    # Recover information to load and save patient
    name = row['Patient_Name']
    path_im_origin = row['Path_Image_Origin']
    path_mask_origin = row['Path_Mask_Origin']
    ds = row['DS_Origin']
    format = row['Data_Format_Origin']
    
    # Load original data
    vol, seg = nib.load(path_im_origin).get_fdata(), nib.load(path_mask_origin).get_fdata().astype('int')
    
    # If the imaging format is 4D then we select the time frame of interest
    if format == '4DNifti':
        frame_of_interest = int(row['Time_4DNifti'])
        vol, seg = vol[:,:,:,frame_of_interest], seg[:,:,:,frame_of_interest]

    # Rearrange the voxel values in the mask to have 1 for LVM and 2 for LVC and no RV
    seg = OrderMaskValues(seg, ds)
    
    # Crop 128x128 square around the heart and preprocess each slice
    rois_ada, rois_ch3, rois_seg = CropPreprocess(vol, seg)
    
    # Prepare the patient folder in the final dataset before saving
    future_patient_folder = os.path.join(root_ds_final, row['DS_Origin'], name)
    row['Path_Patient_DS'] = future_patient_folder
    
    if not os.path.exists(future_patient_folder):
        os.makedirs(os.path.join(future_patient_folder, 'images_3ch'))
        os.makedirs(os.path.join(future_patient_folder, 'images_ada'))
        os.makedirs(os.path.join(future_patient_folder, 'segmentations'))
    
    # Save the images and the mask if it is GT
    for n, data in enumerate(zip(rois_ada, rois_ch3, rois_seg)):
        
        ada, ch3, seg = data
        cv2.imwrite(os.path.join(future_patient_folder, 'images_3ch', name + '_00' + str(n+1) + '.png'), ch3)
        cv2.imwrite(os.path.join(future_patient_folder, 'images_ada', name + '_00' + str(n+1) + '.png'), ada)

        if row['Has_Mask']  == 'GT':
            
            cv2.imwrite(os.path.join(future_patient_folder, 'segmentations', name + '_00' + str(n+1) + '.png'), seg)
    
    row['Number_Slices'] = len(rois_ada)

    # Return the row with addition of the new patient folder path, along with the number of slices
    return row
