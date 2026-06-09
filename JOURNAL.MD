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

Questions: 1) Créer un dossier par axe de travail
           2) Partir de zéro dans un notebook sur TS et répondre aux questions. 
           3) Finir de réfléchir aux problèmes. 
