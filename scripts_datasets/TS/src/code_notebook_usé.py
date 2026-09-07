import matplotlib.pyplot as plt

## Visualisation d'un patient aléatoire

df = df_liver[df_liver['axis'] == 1].copy()

if True:
    patient = df.sample(1).squeeze()
    nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
    vol       = nii_img.get_fdata()
    
    axis = np.argmax(np.diag(nii_img.affine.round(2)))
    
    
    print(vol.shape, axis)
    seg = combine_organ_masks(os.path.join(ROOT_TS, patient['image_id'],'segmentations'),ALL_ORGANS)
    plt.subplot(121)
    plt.imshow(vol[:,:,10])
    plt.subplot(122)
    plt.imshow(seg[:,:,10])

    # Récupérer l'axe principal pour ne garder que les IRM axiaux
df_organs = pd.DataFrame(columns = ['axis', 'image_id'] + ALL_ORGANS)

rows_axis = []
row_organs_basis = {}

for organ in ALL_ORGANS:
    row_organs_basis[organ] = False

#### Récupérer axes et organes présents pour chaque patient

for _, patient in df_meta.iterrows():
   
    nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
    #vol        = nii_img.get_fdata()
    patient['axis'] = np.argmax(np.diag(nii_img.affine.round(2)))

    seg = combine_organ_masks(os.path.join(ROOT_TS, patient['image_id'],'segmentations'),ALL_ORGANS)
    uniques = np.unique(seg)
    organs_present = [ALL_ORGANS[val-1] for val in uniques[1:]]
    
    row_organs = row_organs_basis.copy()
    for organ in organs_present:
        row_organs[organ] = True
    
    row_organs['image_id'] = patient['image_id'] 
    row_organs['axis'] = patient['axis'] 
    
    df_organs.loc[len(df_organs)] = row_organs

    rows.append(patient)

df_new = pd.DataFrame(rows)

df_organs.to_csv('/home/fournel/Documents/Données/QC4Bias/Test_Dataset_Final/TotalSegmentator/df_organ_volumes.csv', index=False)


# Extraire résolutions et dimensions des cas avec foie.
# But: ré-échantillonner

rows = []

for n, patient in df_liver.iterrows():

    nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
    #vol        = nii_img.get_fdata()
    patient['axis'] = np.argmax(np.diag(nii_img.affine.round(2)))
    sx,sy,sz,_ = np.abs(np.diag(nii_img.affine.round(2)))
    patient['sx'] = sx
    patient['sy'] = sy
    patient['sz'] = sz
    patient['dimx'], patient['dimy'], patient['dimz'] = nii_img.shape
    patient['dx'], patient['dy'], patient['dz'] = patient['dimx']*patient['sx'], patient['dimy']*patient['sy'], patient['dimz']*patient['sz']
    rows.append(patient)

df_liver = pd.DataFrame(rows)

import SimpleITK as sitk

# Sauver masque global 
for n, patient in df_liver.iterrows():

    seg, affine = combine_organ_masks(os.path.join(ROOT_TS, patient['image_id'],'segmentations'),ALL_ORGANS)
    save_nifti(seg, affine, os.path.join(ROOT_TS, patient['image_id'],'segmentations', 'all_organs.nii.gz'))






### test resampling

for j, patient in df_liver.iterrows():

    if j == 2:
        break
     # 1. Isoler foie
    nif_vol = sitk.ReadImage(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
    #vol = sitk.GetArrayFromImage(nif_vol)   

    nif_seg = sitk.ReadImage(os.path.join(ROOT_TS, patient['image_id'],'segmentations', 'all_organs.nii.gz'))
    #seg = sitk.GetArrayFromImage(nif_seg)   

    new_nif = []
    
    for n, nif in enumerate([nif_vol, nif_seg]):

        # 2. Ré-échantillonnement
        image = nif#[arg]
        resample = sitk.ResampleImageFilter()
        if n == 0:
            resample.SetInterpolator(sitk.sitkLinear) 
        else:
            resample.SetInterpolator(sitk.sitkNearestNeighbor) 
            
        resample.SetOutputDirection(image.GetDirection())
        resample.SetOutputOrigin(image.GetOrigin())
        
        new_spacing = [sx_new, sy_new, sz_new]
        resample.SetOutputSpacing(new_spacing)
    
        orig_size = np.array(image.GetSize(), dtype=int)
        orig_spacing = image.GetSpacing()
        new_size = orig_size*(orig_spacing/np.asarray(new_spacing))
        new_size = np.ceil(new_size).astype(int) #  Image dimensions are in integers
        new_size = [int(s) for s in new_size]
        resample.SetSize(new_size)
    
        newimage = resample.Execute(image)
        
        if n== 0:
            resamp_vol = sitk.GetArrayFromImage(newimage)
        else: 
            resamp_seg = sitk.GetArrayFromImage(newimage)
        
        
    liver_val = ALL_ORGANS.index('liver') + 1
    
    seg_liver = resamp_seg.copy()
    seg_liver[seg_liver != liver_val] = 0

    a,b,c,d,e,f = bbox2_3D(seg_liver)

    seg = resamp_seg[a:b,:,:]
    vol = resamp_vol[a:b,:,:]

    if j == 2:
        break


# Extract dimension and spacing information
rows = []

for n, patient in df_liver.iterrows():

    nii_img = nib.load(os.path.join(ROOT_TS, patient['image_id'], 'mri.nii.gz'))
    #vol        = nii_img.get_fdata()
    patient['axis'] = np.argmax(np.diag(nii_img.affine.round(2)))
    sx,sy,sz,_ = np.abs(np.diag(nii_img.affine.round(2)))
    patient['sx'] = sx
    patient['sy'] = sy
    patient['sz'] = sz
    patient['dimx'], patient['dimy'], patient['dimz'] = nii_img.shape
    patient['dx'], patient['dy'], patient['dz'] = patient['dimx']*patient['sx'], patient['dimy']*patient['sy'], patient['dimz']*patient['sz']
    rows.append(patient)

df_liver = pd.DataFrame(rows)