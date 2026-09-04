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

# 17 Juillet 2026

- [ ] Mise à jour manuscrit: figures XP1 dans nouveau style:
    - [X] Récupérer notebooks précédents

# 20 Juillet 2026

- Nouvelles figures:
    - XP1
    - UKBB
    - EMIDEC: radar 2D car peu nombreux. 

- Reste 

# 21 Juillet 2026

[X] Figure 3 : rajouter images et pointillés

# 28 Juillet 2026

[X] Figure 1

# 29 Juillet 2026

Objectifs: 



1. Produire/Récupérer les résultats manquants pour figures:

    - [ ] Améliorations significatives de sous-groupes coeur et TS.
    ? En faire quoi ? |worst - best| dans figure débiaisement, reste dans tableau

        - [X] TS:  

            - 2D: De Mean |worst - best| (all factors) : 0.375
                    à Mean |worst - best| = 0.240 (2D) 

                    QC : Mean |worst - best| = 0.337  (38.6%) à 
                    Mean |worst - best| = 0.232  (26.9%)
                ───────────────────────────────────────────────────────
                Subgroup summary  Model 2 → Model 1  (segmentation)
                ───────────────────────────────────────────────────────
                Improved   :  13/32 avg: 0.028 (significantly: 13/32)
                Worse      :  19/32 avg: 0.084 (significantly: 16/32)

            - 3D: de Mean |worst - best| (all factors) : 0.354
                à Mean |worst - best| = 0.221  (26.3%)

                QC : Mean |worst - best| (all factors) : 0.309  (35.6%)
                Mean |worst - best| = 0.195  (22.6%)

                ───────────────────────────────────────────────────────
                Subgroup summary  Model 2 → Model 1  (segmentation)
                ───────────────────────────────────────────────────────
                Improved   :   7/19 avg: 0.019 (significantly: 6/19)
                Worse  :  12/19 avg: 0.080 (significantly: 4/19)

        - Coeur:

            - 2D: De Mean |worst - best| (all factors) : 0.089  (11.3%)
            à Mean |worst - best| (all factors) : 0.057  (6.7%)
            
            ───────────────────────────────────────────────────────
            Subgroup summary  Model 2 → Model 1  (segmentation)
            ───────────────────────────────────────────────────────
            Improved   :   0/34 avg: nan (significantly: 0/34)
            Worse      :  34/34 avg: 0.069 (significantly: 34/34)
            
        
            - 3D: ───────────────────────────────────────────────────────
                Subgroup summary  Model 2 → Model 1  (segmentation)
                ───────────────────────────────────────────────────────
                Improved   :   0/25 avg: nan (significantly: 0/25)
                Worse      :  25/25 avg: 0.055 (significantly: 25/25)


    - [ ] métriques pour tableau complet:

        - MAE DSC Group [ ]. Tests? 2D et 3D? MAE DSC Slice/Subject/Group levels?

            - [X] TS:

                - [X] métriques et qc: aligner, biais, mae, vs masque-seul (test? mannwhitney) fonction tableau_perf:
                    
                    - 2D [X]
                    - 3D [X]
                    - groupes [X]

                    Start analysis for 2DImg+Mask
                    Biais global de 0.024±0.087 avec p=0.0, MAE de 0.055±0.071
                    Biais groupe de 0.029±0.06 avec p=0.0, MAE de 0.041±0.053
                    Start analysis for 2DMask
                    Biais global de 0.022±0.085 avec p=0.0, MAE de 0.055±0.068
                    Biais groupe de 0.026±0.056 avec p=1e-05, MAE de 0.04±0.047
                    VS global et groupe: 0.3440744740824452 0.9213752230072414
                    

                    Start analysis for 3DImg+Mask
                    Biais global de 0.028±0.078 avec p=0.00044, MAE de 0.047±0.069
                    Biais groupe de 0.025±0.069 avec p=0.0004, MAE de 0.042±0.06
                    Start analysis for 3DMask
                    Biais global de 0.024±0.074 avec p=0.00153, MAE de 0.045±0.063
                    Biais groupe de 0.021±0.064 avec p=0.00126, MAE de 0.04±0.054
                    VS global et groupe: 0.9555474593501326 0.9558443546133414

        - [X] ACDC:

            Start analysis for 2DMask
            Biais global de 0.011±0.085 avec p=0.0, MAE de 0.053±0.067
            Biais groupe de 0.011±0.005 avec p=0.0, MAE de 0.011±0.005
            Start analysis for 2DImg+Mask
            Biais global de 0.026±0.072 avec p=0.0, MAE de 0.045±0.062
            Biais groupe de 0.027±0.006 avec p=0.0, MAE de 0.027±0.006
            VS global et groupe: 3.0757649202478345e-43 1.3078583319970845e-08

            Start analysis for 3DMask
            Biais global de 0.007±0.053 avec p=0.0, MAE de 0.036±0.039
            Biais groupe de 0.007±0.007 avec p=2e-05, MAE de 0.009±0.005
            Start analysis for 3DImg+Mask
            Biais global de 0.02±0.043 avec p=0.0, MAE de 0.032±0.035
            Biais groupe de 0.02±0.007 avec p=0.0, MAE de 0.02±0.007
            VS global et groupe: 0.01716621434429779 4.67042080908701e-06

    - UKBB [X]

        Start analysis for 2DImg+Mask
        Biais global de -0.015±0.067 avec p=0.0, MAE de 0.044±0.052
        Biais groupe de -0.016±0.011 avec p=0.0, MAE de 0.018±0.008
        VS global et groupe: 4.340482619784253e-34 0.0031777392947297334

        Start analysis for 3DImg+Mask
        Biais global de -0.018±0.026 avec p=0.0, MAE de 0.025±0.02
        Biais groupe de -0.02±0.005 avec p=0.0, MAE de 0.02±0.005
        VS global et groupe: 0.0 1.153786777162586e-05

    - EMIDEC [X]

        Start analysis for 2DMask
        Biais global de 0.027±0.093 avec p=0.0, MAE de 0.063±0.073
        Biais groupe de 0.027±0.012 avec p=0.0, MAE de 0.027±0.012
        Start analysis for 2DImg+Mask
        Biais global de -0.034±0.112 avec p=0.0, MAE de 0.08±0.085
        Biais groupe de -0.034±0.016 avec p=0.0, MAE de 0.034±0.016
        VS global et groupe: 0.00034932867792647135 0.11310220386717557

        Start analysis for 3DMask
        Biais global de 0.023±0.043 avec p=1e-05, MAE de 0.035±0.034
        Biais groupe de 0.023±0.01 avec p=0.0, MAE de 0.023±0.01
        Start analysis for 3DImg+Mask
        Biais global de -0.038±0.062 avec p=0.0, MAE de 0.055±0.048
        Biais groupe de -0.038±0.015 avec p=0.0, MAE de 0.038±0.015
        VS global et groupe: 0.00459435340019833 0.00031450724890270173


# 30 Juillet 

Qu'est ce que je viens de faire ?

1. Bonne question. J'ai codé une fonction appelée tableau_perf pour connaître 
les biais et mae d'un modèle qc, et pour comparer sa perf à un autre modèle (eg masque only) --> TODO appliquer tableau_perf à:

- TS Mask+Img, Mask, 2D et 3D [X] déjà fait.
- Coeur: 
    - ACDC Mask+Img, Mask, 2D et 3D [X]
    - UKBB Img [X]
    - EMIDEC Mask+Img, Mask, 2D et 3D [X]

2. Régénéré radars pour TS pour step_1 et step_7. Pourquoi ? Doute MAE élevées. En fait ça marche quand même à peu près. Juste 100 cas QC. TODO: MAJ Figure 4.


# 13 Aout

[X] Générer des exemples de segmentations avant et après mitigation pour TS:
    [X] Retrouver l'ancien script du coeur. 
    [X] Adapter
    [X] Inclure dans figure 5

[X] Tableaux:
    - [ ] Clinique: réduire, inclure TS. 
    - [X] Critère: ajouter TS.


# 17 Aout

[X] Ré-écrire résultat

[X] Nouvelles références pour intro. 

[X] Réécrire méthodes:
    - [ ] Tableau clinique réduit
    - [ ] Description base, et configuration expérience 4.

Biblio:
Hann, E., Gonzales, R.A., Popescu, I.A., Zhang, Q., Ferreira, V.M., Piechnik, S.K. (2021). Ensemble of Deep Convolutional Neural Networks with Monte Carlo Dropout Sampling for Automated Image Segmentation Quality Control and Robust Deep Learning Using Small Datasets. In: Papież, B.W., Yaqub, M., Jiao, J., Namburete, A.I.L., Noble, J.A. (eds) Medical Image Understanding and Analysis. MIUA 2021. Lecture Notes in Computer Science(), vol 12722. Springer, Cham. https://doi.org/10.1007/978-3-030-80432-9_22

Hann, E. et al. (2019). Quality Control-Driven Image Segmentation Towards Reliable Automatic Image Analysis in Large-Scale Cardiovascular Magnetic Resonance Aortic Cine Imaging. In: Shen, D., et al. Medical Image Computing and Computer Assisted Intervention – MICCAI 2019. MICCAI 2019. Lecture Notes in Computer Science(), vol 11765. Springer, Cham. https://doi.org/10.1007/978-3-030-32245-8_83


https://link.springer.com/chapter/10.1007/978-3-030-80432-9_22

Galati 2021 https://link.springer.com/chapter/10.1007/978-3-030-78710-3_11

Galati, F., Zuluaga, M.A. (2021). Efficient Model Monitoring for Quality Control in Cardiac Image Segmentation. In: Ennis, D.B., Perotti, L.E., Wang, V.Y. (eds) Functional Imaging and Modeling of the Heart. FIMH 2021. Lecture Notes in Computer Science(), vol 12738. Springer, Cham. https://doi.org/10.1007/978-3-030-78710-3_11


[X] Collecter tous les papiers

# 25 Aout 2026

[X] Intro et discussion ré-écrites.
 
Prochaine étape: [X] repasser un coup sur les figures. 
                 [X] légendes
                 [X] placement
                 [ ] code
                 [X] cover letter
                 [X] envoyer pour feedback

# 28 Aout 2026

- [ ] Mise à jour dépôt Github:
    - Total segmentator:
        - Code pré-traitement
        
    Code sur l'autre ordi!