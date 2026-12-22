# Fiche des données

Aucune image ni aucun poids n'est versionné. `python data/download.py` télécharge tout (environ 3,2 Go) et vérifie chaque empreinte SHA-256.

## Flickr8k (jeu principal)

| | |
|---|---|
| Source | Hodosh, Young et Hockenmaier, *Framing Image Description as a Ranking Task*, JAIR 47, 2013 |
| Contenu | 8 091 photos, cinq légendes humaines en anglais par photo |
| Découpage officiel | 6 000 entraînement, 1 000 validation, 1 000 test |
| Utilisé ici | Les 1 000 images de test pour l'évaluation ; les 6 000 images d'entraînement seulement pour la baseline « plus proche voisin » |
| Miroir de téléchargement | github.com/jbrownlee/Datasets (release Flickr8k) |
| Droits | Images issues de Flickr, réservées à la recherche et à l'enseignement non commerciaux |

### Jugements humains fournis avec Flickr8k

| Fichier | Contenu | Après nettoyage |
|---|---|---|
| `ExpertAnnotations.txt` | 5 822 paires image-légende, trois experts, notes de 1 à 4 | 5 664 paires |
| `CrowdFlowerAnnotations.txt` | 47 830 paires, au moins trois votes oui/non | 47 109 paires |

Les paires où la légende avait été écrite pour l'image elle-même sont retirées, sinon elles figureraient aussi dans les références de BLEU et CIDEr.

Échelle des experts : 1 = ne décrit pas du tout l'image ; 2 = décrit des aspects mineurs ; 3 = presque juste, petites erreurs ; 4 = décrit l'image.

## Légendes piégées (créées par `vlmlegers.data.contrast_pairs`)

1 863 paires construites automatiquement à partir des légendes de test : 859 changements de sujet, 700 de couleur, 304 de nombre. Limite connue : quelques légendes « fausses » restent défendables (un pull beige et rose, par exemple).

## TIFA v1.0 : images générées

`tifa_human_annotations_with_scores.json` (0,5 Mo) vient de github.com/Yushi-Hu/tifa, licence Apache 2.0. Il contient les notes humaines de 800 images produites par cinq générateurs, et les scores de plusieurs métriques publiés par les auteurs. Les images elles-mêmes sont sur Google Drive : https://drive.google.com/file/d/16y87Wg1mYwPhfZnLeBHi0HH4RiwD3a5K

## Biais à garder en tête

- Des scènes de rue, de sport et de chiens, vues par des utilisateurs de Flickr vers 2010 : peu d'images d'Afrique ou du Maroc.
- Des légendes en anglais uniquement.
- Des notes d'experts très déséquilibrées : la majorité vaut 1.
