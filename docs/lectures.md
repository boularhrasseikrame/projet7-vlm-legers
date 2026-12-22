# Notes de lecture

> **Notes rédigées par Claude (IA).** Pour CLIPScore, à partir d'un résumé automatique de l'article ; pour BEiT-3, à partir de la page de présentation seulement. À vérifier dans les articles avant de les citer à l'oral.

## CLIPScore (Hessel et al., 2021)

Article : https://arxiv.org/abs/2104.08718

- **Problème.** BLEU et CIDEr comparent une légende à des légendes humaines. Elles pénalisent une bonne phrase formulée autrement, et les références coûtent cher.
- **Idée.** Mesurer directement la proximité entre l'image et la légende avec CLIP, sans aucune référence.
- **Résultat à retenir.** Sur les notes d'experts de Flickr8k, le tau-c de Kendall atteint 0,512 sans référence.
- **Limites.** La méthode convient mal aux légendes de presse, qui demandent du contexte et des noms propres, et aux légendes amusantes ou personnelles.
- **Lien avec le projet.** Notre juge CLIP suit ce principe, avec d'autres poids (LAION-400M). Nous obtenons 0,522 avec la même mesure.

## BEiT-3 (Wang et al., 2022)

Article : https://arxiv.org/abs/2208.10442

- **Problème.** Construire un seul modèle de base pour les images, les textes et les deux ensemble.
- **Idée.** Traiter l'image comme une langue : le modèle apprend à deviner des morceaux cachés, dans des images, des textes et des paires image-texte.
- **Architecture.** Un transformeur « multiway ». Dans notre réimplémentation (`src/vlmlegers/beit3.py`), chaque couche a un jeu de poids pour l'image et un autre pour le texte.
- **Lien avec le projet.** Nous utilisons la version Base avec deux têtes : l'une compare image et texte, l'autre écrit des légendes.

## Questions pour se préparer à l'oral

1. Pourquoi un score sans référence peut-il mieux suivre l'avis humain que CIDEr ?
2. Quelle est la différence entre un cosinus et la probabilité d'une phrase ?
3. Pourquoi nos résultats sur des photos ne suffisent-ils pas pour des images générées ?
