# Plan de travail et issues

L'énoncé demande un dépôt mis à jour chaque semaine, des issues et une contribution visible de chaque membre. **Cette partie ne peut être faite que par vous** : l'historique Git doit refléter votre vrai travail, avec vos comptes.

## Mise en ligne

```bash
cd projet7-vlm-legers
git init -b main
git add README.md requirements.txt LICENSE .gitignore && git commit -m "Structure du dépôt et installation"
# puis un commit par partie que chaque membre a relue, exécutée et comprise
git remote add origin https://github.com/boularhrasseikrame/projet7-vlm-legers.git
git push -u origin main
```

## Issues proposées

| Semaine | Issue | Dossiers | Responsable (proposé) |
|---|---|---|---|
| 1 | Télécharger Flickr8k et vérifier les notes d'experts | `data/`, notebook 01 | Ikrame |
| 1 | Lire les articles CLIPScore et BEiT-3, noter les points à expliquer | `docs/` | Kenza |
| 2 | Rejouer les baselines BLEU, ROUGE-L, CIDEr et plus proche voisin | notebook 02 | Adnane |
| 2 | Relire et tester la quantification, changer la taille des groupes | `src/vlmlegers/quantize.py`, `tests/` | Ikrame |
| 3 | Lancer les deux VLMs en FP32, 8 et 4 bits sur Colab | `scripts/01` à `03`, notebook 03 | Kenza |
| 3 | Lancer l'extension SmolVLM et ajouter ses chiffres | notebook 06 | Adnane |
| 4 | Recalculer les tableaux et analyser 20 erreurs à la main | notebook 04 | Ikrame |
| 4 | Faire noter 30 légendes générées par l'équipe et calculer l'accord | `results/` | Kenza |
| 5 | Essayer la démo sur vos propres photos, refaire la vidéo | `demo/` | Adnane |
| 5 | Personnaliser le rapport, répéter la soutenance | `report/` | Les trois |

## Avant de rendre

- [ ] Ajuster la répartition ci-dessus à ce que chacun a vraiment fait
- [ ] Relancer au moins les notebooks 01 à 05 sur Colab
- [ ] Chaque membre sait expliquer `quantize.py` et le calcul de Spearman
- [ ] Vérifier les règles de votre cours sur l'aide de l'IA et la déclarer si nécessaire
