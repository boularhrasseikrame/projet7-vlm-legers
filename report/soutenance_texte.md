# Texte de la soutenance

Environ 10 minutes pour 19 diapositives. Les durées sont indicatives.

## 1. Un petit modèle peut-il juger une image comme un humain ?

Bonjour. Notre projet porte sur les petits modèles vision-langage, qui comprennent à la fois une image et un texte. Nous nous demandons s’ils peuvent juger une légende comme un humain, même compressés. (20 secondes)

## 2. Sommaire

Voici notre plan : le contexte, les données, les technologies et la méthode. Puis les résultats, l’analyse des erreurs, une démonstration, et enfin les limites et la conclusion. (20 secondes)

## 3. Pourquoi un juge automatique ?

Un modèle vision-langage lit une image et un texte ensemble. Il pourrait remplacer des annotateurs humains, qui coûtent cher. Nous avons choisi l’option B du sujet, avec trois questions : est-il d’accord avec des experts, résiste-t-il à la compression, et où se trompe-t-il ? (30 secondes)

## 4. Données : 5 664 paires notées par trois experts

Nous utilisons Flickr8k, le jeu conseillé. Trois experts y ont noté de 1 à 4 des légendes associées à mille photos : c’est notre vérité terrain. Nous avons retiré 158 paires qui auraient avantagé les métriques classiques. Des légendes piégées, où un seul mot change, testent les erreurs fines. (30 secondes)

## 5. Technologies utilisées

Tout le projet est écrit en Python. PyTorch exécute les modèles, OpenCLIP fournit CLIP, et SentencePiece découpe les phrases. SciPy et scikit-learn servent à l’évaluation, Gradio à l’interface. Les mesures ont été faites sur un simple processeur à deux cœurs. (30 secondes)

## 6. Architecture : de la photo à la note

Voici la chaîne complète. Les photos et les textes passent dans les modèles, dont les poids sont stockés en 32, 8 ou 4 bits. Les scores bruts sont enregistrés une seule fois : on peut refaire toute l’évaluation en quelques secondes. La même brique de modèles alimente l’application. (30 secondes)

## 7. Deux modèles, trois façons de juger

Nous comparons CLIP et BEiT-3. Les deux premiers juges transforment l’image et le texte en vecteurs, et mesurent l’angle entre eux. Le troisième calcule la probabilité que le modèle donnerait à cette phrase en voyant l’image. (30 secondes)

## 8. La quantification : des poids plus petits

La quantification stocke chaque poids comme un petit entier, multiplié par une échelle. Exemple en 4 bits : si le plus grand poids du groupe vaut 0,70, l’échelle vaut 0,10. Un poids de 0,33 est alors stocké 3, et relu 0,30. On perd un peu de précision, mais beaucoup de mémoire est libérée. (35 secondes)

## 9. Comment mesurer l’accord avec les humains ?

Notre mesure principale est la corrélation de Spearman : elle compare deux classements, et 1 veut dire même ordre. Pour savoir ce qui est atteignable, nous mesurons aussi l’accord entre experts. Enfin, nous comparons aux métriques classiques, qui regardent seulement les mots, jamais l’image. (35 secondes)

## 10. BEiT-3 et CLIP dépassent les métriques classiques

Voici le résultat central. BEiT-3 atteint 0,749 et CLIP 0,716. La meilleure métrique classique, CIDEr, atteint 0,606 alors qu’elle dispose de cinq légendes de référence. Un expert face à ses collègues obtient 0,803 : BEiT-3 s’en approche. (30 secondes)

## 11. Le 8 bits ne coûte rien, le 4 bits presque rien

En 8 bits, la corrélation ne bouge pas. En 4 bits, elle baisse de moins de 0,01 : c’est petit, mais statistiquement réel. BEiT-3 en 4 bits pèse 133 mégaoctets et juge mieux que CLIP en pleine précision. En revanche, on ne gagne pas de temps, car les poids sont reconstruits à chaque calcul. (35 secondes)

## 12. La finesse des échelles compte autant que les bits

Tout dépend de la façon de quantifier. En 4 bits, si toute la matrice partage une seule échelle, quelques grands poids écrasent les autres et CLIP s’effondre à 0,03. Avec une échelle pour 64 poids, il garde 0,71. À 2 bits, rien ne survit. (30 secondes)

## 13. Même score moyen, mais d’autres phrases

BEiT-3 sait aussi écrire des légendes. Nous en avons généré 500 par précision. Le score moyen bouge peu, mais 69 % des phrases changent en 4 bits. Une moyenne stable ne garantit donc pas une réponse stable pour une image donnée. (30 secondes)

## 14. Le meilleur détecteur d’erreurs est le pire juge

Résultat surprenant : le juge génératif repère le mieux les pièges, mais il est le moins d’accord avec les experts. Hypothèse : la probabilité dépend aussi de la fréquence de la phrase en anglais. Nous retirons donc une partie du score obtenu devant une image grise, et l’accord remonte à 0,691. Attention : même devant cette image grise, 81 % des pièges sont réussis. Ils se devinent donc en partie par la langue. (40 secondes)

## 15. Le juge regarde le décor et le sujet principal

Deux exemples parmi les plus grands désaccords. À gauche, le décor correspond mais pas l’action, et le modèle est trop généreux. À droite, la phrase est vraie, mais elle oublie le skateur, et le modèle est trop sévère. Ce sont des cas extrêmes, pas une mesure de fréquence. (30 secondes)

## 16. Sur des images générées, le cosinus ne suffit plus

Et pour des images générées par une IA ? Nous avons réanalysé les scores publiés par le projet TIFA ; nos propres modèles n’ont pas été testés dessus. Le cosinus de CLIP tombe à 0,32. Poser des questions précises, comme « y a-t-il un sapin ? », fait mieux : jusqu’à 0,59. (30 secondes)

## 17. Démonstration

Passons à la démonstration. Je choisis une photo, le modèle propose une légende, puis le juge la note dans les trois précisions. Avec une légende fausse, la note tombe à environ 1 sur 4. (55 secondes. Vidéo de secours : demo/demo.mp4. Lancer l’application avant la soutenance.)

## 18. Limites et questions éthiques

Nos limites : tout a été mesuré sur processeur, avec des photos décrites en anglais. La comparaison avec SmolVLM est prête mais n’a pas été exécutée. Côté éthique, un score paraît objectif alors qu’il reflète des données du web anglophone. Il ne doit jamais décider seul. (30 secondes)

## 19. Un juge utile pour trier, avec relecture humaine

Pour conclure : sur des photos, un petit modèle juge presque comme un expert, et la compression en 8 bits est gratuite. Nous l’utiliserions pour trier ou repérer des cas douteux, jamais pour décider seul. La suite : SmolVLM, les images générées, et des scènes marocaines. Merci de votre attention. (30 secondes)
