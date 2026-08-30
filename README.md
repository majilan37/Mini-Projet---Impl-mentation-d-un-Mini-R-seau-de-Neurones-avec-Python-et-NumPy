# Mini projet - Réseau de neurones multicouche avec NumPy et Matplotlib

## Objectif
Concevoir, implémenter et analyser un réseau de neurones multicouche à partir de zéro, en utilisant uniquement **NumPy** et **Matplotlib**, afin de comprendre les bases de l'apprentissage profond.

## Contenu du projet

```text
mini_projet_reseau_neurones_numpy/
├── src/
│   └── mini_reseau_neurones_numpy.py
├── figures/
│   ├── 01_activations_comparatif.png
│   ├── 02_activations_2x2.png
│   ├── 03_dataset_xor_bruite.png
│   ├── 04_convergence_loss.png
│   ├── 05_matrice_confusion.png
│   ├── 06_courbe_roc.png
│   └── 07_experiences_hyperparametres.png
├── results/
│   ├── resume_resultats.txt
│   └── experiments.csv
├── rapport/
│   ├── Rapport_Mini_Projet_Reseau_Neurones_NumPy.docx
│   └── Rapport_Mini_Projet_Reseau_Neurones_NumPy.pdf
├── presentation/
│   └── Presentation_Mini_Projet_Reseau_Neurones_NumPy.pptx
├── requirements.txt
└── README.md
```

## Travail réalisé

- Implémentation de quatre fonctions d'activation : Sigmoid, Tanh, ReLU, Leaky ReLU.
- Visualisation comparative des fonctions d'activation sur une même figure.
- Visualisation en grille 2x2.
- Implémentation d'un réseau de neurones : entrée -> couche cachée -> sortie.
- Propagation avant et rétropropagation codées manuellement.
- Entraînement sur un dataset XOR bruité.
- Étude de l'influence du taux d'apprentissage, du nombre de neurones cachés et de l'activation.
- Évaluation avec accuracy, matrice de confusion, courbe ROC et AUC.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## Exécution

```bash
python src/mini_reseau_neurones_numpy.py
```

## Résultats obtenus avec la configuration principale

Configuration : `hidden_dim=6`, activation cachée `tanh`, learning rate `0.5`, `5000` epochs.

Résultats typiques sur le test set :

- Accuracy : environ 0.96
- Precision : environ 0.97
- Recall : environ 0.95
- F1-score : environ 0.96
- AUC : environ 0.95

## Conclusion

Ce mini projet montre qu'un réseau simple avec une couche cachée non linéaire peut résoudre un problème non linéaire comme XOR. L'activation Tanh donne de bons résultats sur ce dataset, tandis que ReLU et Leaky ReLU peuvent aussi fonctionner selon l'initialisation et le taux d'apprentissage. L'étude montre aussi que le learning rate et le nombre de neurones cachés influencent fortement la convergence et les performances.
# Mini-Projet---Impl-mentation-d-un-Mini-R-seau-de-Neurones-avec-Python-et-NumPy
