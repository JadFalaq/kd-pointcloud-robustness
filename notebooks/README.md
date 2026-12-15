# Notebooks

Tous en français, exécutés, à lancer depuis ce dossier avec le kernel du `.venv` du projet.

| notebook | contenu | durée |
|---|---|---|
| [00_donnees_et_nuages](00_donnees_et_nuages.ipynb) | NoduleMNIST3D, construction des nuages, boule unité ou normalisation fixe, sous-échantillonnage | < 1 min |
| [01_pointclouds_robustness](01_pointclouds_robustness.ipynb) | **le récit complet** : baselines, distillation, teacher cross-modal, vérifications, recette améliorée, conclusion | ~2 min (ré-entraîne la 1ʳᵉ moitié) |
| [02_distillation_expliquee](02_distillation_expliquee.ipynb) | température, loss de KD, ce que sait le teacher CNN 3D, rôle du témoin `aug` | < 1 min |
| [03_statistiques](03_statistiques.ipynb) | seeds et patients, tests appariés, chute d'AUC (H1), correction de Holm, seuil par densité | < 1 min |
| [04_meilleur_modele](04_meilleur_modele.ipynb) | évaluation détaillée du meilleur student : reproduction, seuil calibré, erreurs, ensemble | ~1 min |

Les notebooks 00, 02, 03 et 04 ne ré-entraînent rien. Ils lisent les `results_*.json` et les
checkpoints `models/teacher_cnn3d_s*.pt` et `models/*_improve_s*.pt`, produits par
`run_improve.py`, qui ne sont pas versionnés (taille). Pour les régénérer :
`python run_improve.py`, environ 1 h sur une GTX 1650.

Ordre de lecture conseillé : 00 → 01 → 02 → 03 → 04.
