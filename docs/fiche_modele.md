# Fiche du modèle

| | CLIP ViT-B/32 | BEiT-3 Base |
|---|---|---|
| Origine | OpenCLIP, mlfoundations | Microsoft |
| Entraînement | 400 millions de paires du web (LAION-400M) | Images, textes et paires, puis affinage sur COCO |
| Rôle ici | Juge par cosinus | Juge par cosinus (384 px) ; légendes et probabilité (480 px) |
| Mémoire FP32 / 8 bits / 4 bits | 605 / 162 / 96 Mo | Juge : 890 / 230 / 133 Mo. Légende : 1 083 / 280 / 161 Mo |
| Modification | Quantification seulement, aucun entraînement | Quantification seulement, aucun entraînement |

## Usage prévu
Trier ou comparer des légendes anglaises de photos courantes, à des fins de recherche ou d'enseignement, avec relecture humaine.

## Performances (Flickr8k, 5 664 paires, FP32)

| | Spearman [IC 95 %] | Kappa avec un expert | Erreur moyenne sur 4 |
|---|---|---|---|
| CLIP | 0,716 [0,697 ; 0,735] | 0,64 | 0,34 |
| BEiT-3 | 0,749 [0,732 ; 0,767] | 0,69 | 0,30 |
| Humains | 0,803 | 0,75 | |

## Limites connues
- Notes prudentes : une légende notée 4 par les experts reçoit souvent 3.
- Trop généreux quand le décor correspond mais pas l'action.
- Trop sévère quand la légende est vraie mais ne parle pas du sujet principal.
- 69 % des légendes changent entre FP32 et 4 bits, même si le score moyen bouge peu.
- Le score de type CLIP est nettement moins fiable sur des images générées : 0,32 sur TIFA, d'après les scores publiés.
- Non évalué en français, en arabe, ni sur des scènes marocaines.

## Quantification
Symétrique, poids seulement. 8 bits : une échelle par ligne. 4 bits : une échelle par groupe de 64 poids. Calcul en BF16. Elle réduit la mémoire mais **ralentit** le calcul sur CPU.
