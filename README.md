# Un petit VLM peut-il juger une image comme un humain ?

**Projet 7 : VLMs légers pour légender ou juger des images.** Option B : comparer le jugement de deux petits modèles vision-langage avec celui d'experts humains, en précision normale, 8 bits et 4 bits.

Équipe : Ikrame Boularhrasse, Kenza El Baz, Adnane Halimi

Encadrant : Mohammed El Hassouni

![Démo](demo/capture.png)

## Résultats principaux

5 664 paires image-légende de Flickr8k, notées de 1 à 4 par trois experts.

| Juge | Poids | Mémoire | Corrélation avec les experts (Spearman) |
|---|---|---:|---:|
| CIDEr (avec 5 références) | | | 0,606 |
| CLIP ViT-B/32 | FP32 | 605 Mo | 0,716 |
| | 8 bits | 162 Mo | 0,716 |
| | 4 bits | 96 Mo | 0,707 |
| BEiT-3 Base | FP32 | 890 Mo | **0,749** |
| | 8 bits | 230 Mo | **0,749** |
| | 4 bits | 133 Mo | 0,742 |
| *Un expert face aux deux autres* | | | *0,803* |

- **Les VLMs jugent mieux que les métriques classiques**, sans légende de référence.
- **8 bits : aucune perte. 4 bits : perte inférieure à 0,01**, mais 69 % des légendes générées changent.
- **BEiT-3 en 4 bits bat CLIP en FP32** avec 4,5 fois moins de mémoire.
- **La quantification ne fait pas gagner de temps ici** : une légende prend 1,5 s en FP32 et 3,3 s en 4 bits sur 2 cœurs CPU.
- **La probabilité d'une légende est un mauvais score brut** (0,511), sauf si l'on retire ce que le modèle pense de la phrase seule (0,691).

Détails : [rapport](report/rapport.pdf) · [diapositives](report/soutenance.pdf) · [tableaux](results/tables) · [figures](results/figures)

## Installation

```bash
git clone https://github.com/boularhrasseikrame/projet7-vlm-legers
cd projet7-vlm-legers
pip install -r requirements.txt
python data/download.py        # Flickr8k et poids, environ 3,2 Go, empreintes vérifiées
```

Python 3.11 ou plus récent. Sur Colab ou Kaggle, la première cellule de chaque notebook fait tout cela.

## Lancer

```bash
python demo/app.py                     # démo sur http://127.0.0.1:7860
python -m pytest -q tests              # 10 tests, sans téléchargement

python scripts/01_contrastif.py        # vecteurs CLIP et BEiT-3, trois précisions
python scripts/01_contrastif.py --models clip --precisions fp32 --compute fp32   # contrôle du calcul
python scripts/02_generatif.py         # légendes et probabilités, 500 images
python scripts/03_balayage_bits.py     # de 8 à 2 bits
python scripts/04_evaluation.py        # tableaux et resume.json
python scripts/05_latence.py           # mémoire et temps
python scripts/09_a_priori_langue.py   # ablation « image grise »
python scripts/08_figures.py           # figures
```

Environ deux heures sur 2 cœurs CPU. Les scripts 01 et 02 reprennent après une coupure. Pour un essai rapide : `python scripts/02_generatif.py --limit 5`, puis supprimer `results/raw/generatif_*.jsonl`.

## Organisation

| Dossier | Contenu |
|---|---|
| `notebooks/` | 01 données, 02 baseline, 03 modèles, 04 évaluation, 05 démo (exécutés) ; 06 extension GPU (**non exécuté**) |
| `src/vlmlegers/` | Quantification, BEiT-3, CLIP, métriques, données |
| `configs/` | Paramètres des expériences |
| `data/` | Script de téléchargement et fiche des données |
| `results/` | Tableaux, figures, exemples |
| `demo/` | Application Gradio et vidéo sous-titrée de 77 s |
| `report/` | Rapport (PDF et LaTeX) : 8 pages, plus page de garde, résumé et sommaire ; 19 diapositives et texte de la soutenance |
| `docs/` | Licences, fiche du modèle, éthique, plan de travail, analyse de 20 erreurs, notes de lecture |

## Matériel

Les résultats ont été mesurés sur un **CPU à 2 cœurs**. Le même code utilise le GPU s'il existe. Les poids d'un modèle occupent au plus 1,1 Go, loin des 12 Go autorisés ; la VRAM réelle reste à mesurer avec `scripts/05_latence.py`. La vidéo de démo est un montage de vrais écrans de l’application : les attentes y sont raccourcies.

## Ce qui reste à faire

- Lancer SmolVLM 256M et 500M avec bitsandbytes sur GPU (notebook 06). La logique du code a été testée avec un modèle factice, pas avec les vrais poids.
- Faire noter à nos juges les 800 images générées de TIFA (script 07).

## Utilisation de l'IA

Le code, les expériences et la première version des documents ont été réalisés avec l'aide de Claude (Anthropic). L'équipe a choisi le sujet et testé l'application.

Code sous licence MIT. Données et poids : voir [docs/licences.md](docs/licences.md).
