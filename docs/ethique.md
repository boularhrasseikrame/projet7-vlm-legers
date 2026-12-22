# Réflexion éthique

## Un juge automatique n'est pas neutre
Un score donné par un VLM a l'air objectif, mais il reflète ses données d'entraînement : des images du web anglophone pour CLIP, des scènes quotidiennes annotées en anglais pour BEiT-3. Une image marocaine correctement décrite peut recevoir une note basse parce que le modèle a peu vu ce contexte. **Nous n'avons pas mesuré ce biais** : Flickr8k ne permet pas de le faire. C'est la première vérification à mener avant tout usage local.

## Ce que le modèle dit des personnes
BEiT-3 écrit « a man », « a woman » ou « a boy » à partir de l'apparence. Il devine donc le genre et l'âge, parfois à tort. Notre test « sujet » mesure la capacité à distinguer ces mots, pas la légitimité à les attribuer. Pour une légende publiée, « une personne » est souvent préférable.

## Accessibilité : utile, mais avec relecture
Des légendes automatiques peuvent aider des personnes malvoyantes. Une légende fluide mais fausse est alors plus dangereuse que l'absence de légende, car le lecteur ne peut pas la contrôler. L'interface devrait signaler que le texte est automatique.

## Quantification et confiance
Un modèle 4 bits garde presque le même score moyen, mais change une partie de ses réponses individuelles. Une moyenne stable ne garantit pas une décision stable pour une image donnée.

## Vie privée et droit d'auteur
Les photos de Flickr8k montrent des inconnus qui n'ont pas consenti à cet usage. Nous ne redistribuons pas le jeu, ne cherchons à identifier personne et n'utilisons que des vignettes dans un cadre pédagogique.

## Coût
Le projet n'entraîne aucun modèle. Toute l'évaluation tourne sur deux cœurs de CPU, ce qui la rend reproductible sans matériel coûteux.

## Usages déconseillés
Noter des copies, filtrer des contenus ou choisir des candidats sans contrôle humain ; interpréter le score comme une mesure de beauté, de vérité ou de sécurité d'une image.
