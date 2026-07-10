# 9 Juin 2026

## Done

Objectif éliminer confusion:
1. Clarification du dossier package/hors package + archivage autres versions
2. QC passé dans src/
3. Données dans Données

## En cours

1. Test du code pour le rendre public:
    (!) confusion: branche à moi mêlée. Test dans ma branche --> Rien de privé hors données. 

    a. Installation du package: a priori ok mais tester à la fin.
    b. Préparation des données: ok pour ACDC. TS?
    c. Entraînement modèle QC.
    d. Chargement poids QC.
    e. Expérimentation. 

2. Tentative de généralisation à la base total segmentator.
    Pourquoi? Papier et projets suivants en besoin de QC.
    Papier: généralisation autre tâche et 3D + exp reproductible. 
    Projets suivants: base segmentée -> modèle QC sans trop d'effort. 
    
    a. Prétraitement des données: axes + classes similaires --> go notebook
    b. Problèmes: (i) multi-classes : équilibrer par rapport à quoi ? moyenne/classe globale
                  (ii) classes absentes : 
                  (iii) décalages de domaine (couverture, espacement, machine): ré-échantillonner (get param nnunet), mask_only, 


3. Tentative d'amélioration du modèle QC avec régularisation multi-tâche.
    a. Nouvel entraînement fini
    b. Installation tensorflow
    c. Ajouter modèle et adapter inférence. 
    d. Résultats moyens.
Questions: 1) Créer un dossier par axe de travail
           2) Partir de zéro dans un notebook sur TS et répondre aux questions. 
           3) Finir de réfléchir aux problèmes. 


# 06-12-26 + 06-15-23

Objectif: Sélectionner et prétraiter les données TS: 
- [X] Sélectionner: Même axe, même classes: foie
- [X] Sauver masques globaux all_organs.nii.gz.

import SimpleITK as sitk

# Sauver masque global + Isoler foie + Ré-échantillonner + dimension cible. 
for n, patient in df_liver.iterrows():

    seg, affine = combine_organ_masks(os.path.join(ROOT_TS, patient['image_id'],'segmentations'),ALL_ORGANS)
    save_nifti(seg, affine, os.path.join(ROOT_TS, patient['image_id'],'segmentations', 'all_organs.nii.gz'))



Médiane des espacements:  1.19  1.19  3.00


Juste coupes avec foie?

# 17 Juin 2026

Objectifs:
1. [X] Pré-traiter: calculer espacement cible [X], ré-échantillonner (code aorte), normaliser par z-score en excluant le fond noir.
2. [X] Sauver: png + nifti 

- Classe poumon retirée car DSC haut trop facilement obtenu
- Organes fusionnés
- Coupes axiales avec du foie présent.

# 23 Juin 2026

1. [X] Lancer en local génération base QC.
2. [X] Transférer base TS chez Badih: transfert commencé
3. [X] Lancer la génération de la base QC chez Badih.

# 24 Juin 2026

1. [X] Relancer avec 10 000 prédiction par sous-intervalle de DSC au lieu de 2500. Modif pour prendre nouveau min_count en compte dans run_all et dans generate_per_arch : fonctionne a priori. 


# 26 Juin 2026  

1. [X] Génération des erreurs finie mais beaucoup de DSC 0 pour segformer.

2. [X] Lancer l'entraînement d'un modèle QC à moitié aveugle.

# 29 Juin 2026

1. [X] Entraînement terminé (160 époques de 6000 itérations).

2. [ ] Performances test? Patients test?

- Rien de sauvé dans results/ pourquoi?  from QC.TrainQC.qc_generator_2D import _load_new, _build_target
ModuleNotFoundError: No module named 'QC'

- [train_qc] Architecture: LEGACY, img_size=128, n_classes=3, pos_enc=False : ???

3. [ ] 
    - Séparer patients test avec modalité différence en vue de l'expérience. 
    - Corriger les incohérences du code (cfg, modèle, générateur)

# 30 Juin 2026


1. [X] 
    - [X] Séparer patients test avec champ 3 Tesla (magnetic_field_strength == 3.00)
    - Corriger les incohérences du code (cfg [ ], modèle [ ], générateur [ ])

# 2 Juillet 2026

[X] Faire fonctionner le testing QC en 2D et 3D.
[X] Test a priori: MAE 2D 4.5% 3D 3.5%.

Problèmes: [ ] recalculer les DSC 2D et 3D pour segformer. 

# 3 Juillet 2026

Point actuel: - [X] Base de total segmentator pré-traitée
              - [X] Base de contrôle qualité générée pour trois architectures (erreur ici sur segformer)
              - [X] Modèle de QC entraîné sur TS. 

But du jour: - [X] Recalculer les métriques pour segformer et remplacer df_global_pos.csv
             - [X] Mettre à jour le fichier train_qc.py avec toutes les mises à jour test. [X] Tester la fonction evaluate. [X] Tester le pipeline train avec époque 1.
             -[X] Relancé l'entrainement. 

# 6 Juillet au 9 Juillet 2026

[X] Vérifier le résultat de l'entraînement:
    - training réussi: MAE 2D 4.5% 3D 3.5%.

[X] Si ok, lancer une expérience QC4Bias sur les données TS en local. 
    - [X] téléchargement des poids keras.
    - [X] Notebook d'expérience avec modifs du code jusqu'à l'inférence exclu.
    - [X] Inférence
    - [X] Calcul métriques
    - [X] QC
    - [X] Visualisation: ajouter radars plots comme dans papier + Boxplots
    - [X] Pseudo et chargement
    - [X] Lancer expérience: évaluation du biais bonne, mitigation difficile avec juste 50 patients. 
    - [ ] Ajouter au papier : 
            - radars TS: refaire radars précédents avec nouvelle fonction.
            - métriques TS: DSC Group?
            - méthode TS
            - training TS. 
    - [ ] Préparer reproduction dans package. 

# 10 Juillet 2026

Passage sur le nouvel ordi: installation package via setup_env.sh. Récupération figures?

- Study design: dessiner [X]

- Figures: Diminuer taille de police si plus de 7 groupes [X]