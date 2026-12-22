# Texte de la soutenance

Environ 10 minutes. Les durées sont indicatives.

## 1. Un petit modèle peut-il juger une image comme un humain ?

Bonjour. Notre projet porte sur les petits modèles vision-langage, les VLMs. Ils comprennent à la fois une image et un texte. Nous nous sommes demandé si l’un d’eux peut remplacer un humain pour juger une légende, et ce qu’il reste de son jugement quand on le compresse. (30 secondes)

## 2. Trois questions pour un juge automatique

Faire noter des images par des humains coûte cher. Un juge automatique serait utile, à condition de lui faire confiance. Nous avons posé trois questions : est-il d’accord avec des experts, résiste-t-il à la compression, et où se trompe-t-il ? Nous avons choisi l’option B du sujet. (35 secondes)

## 3. 5 664 paires notées par trois experts

Nous utilisons Flickr8k, le jeu conseillé. Son intérêt principal ici : trois experts ont noté de 1 à 4 des légendes associées à mille photos. C’est notre vérité terrain. Nous avons retiré 158 paires où la légende avait été écrite pour l’image, car elles avantageraient les métriques classiques. Nous avons aussi créé des pièges : une légende juste, et la même avec un seul mot changé, par exemple chien remplacé par chat. (45 secondes)

## 4. Deux VLMs, trois façons de juger

Nous comparons CLIP et BEiT-3. Les deux premiers juges transforment l’image et le texte en vecteurs, et mesurent l’angle entre eux. Le troisième demande au modèle de légende quelle probabilité il donnerait à ce texte. Pour la compression, nous avons écrit la quantification nous-mêmes : on stocke un petit entier q et une échelle s, puis on reconstruit le poids au moment du calcul. (50 secondes)

## 5. BEiT-3 et CLIP dépassent les métriques classiques

Voici le résultat central. La corrélation de Spearman compare deux classements : 1 veut dire même ordre. BEiT-3 atteint 0,749 et CLIP 0,716. La meilleure métrique classique, CIDEr, atteint 0,606 alors qu’elle dispose de cinq légendes de référence. Un expert face à ses deux collègues obtient 0,803 : BEiT-3 s’en approche. Nos chiffres pour CLIP et CIDEr concordent avec ceux de l’article CLIPScore. (50 secondes)

## 6. Le 8 bits ne coûte rien, le 4 bits presque rien

En 8 bits, la corrélation ne bouge pas à la troisième décimale. En 4 bits, elle baisse de moins de 0,01. Cette baisse est petite mais réelle : son intervalle de confiance exclut zéro. Regardez la dernière ligne : BEiT-3 en 4 bits pèse 133 mégaoctets et juge mieux que CLIP en pleine précision, qui en pèse 605. Attention, la mémoire baisse mais pas le temps : sur notre processeur, une légende passe de 1,5 à 3,3 secondes, car il faut reconstruire les poids. (50 secondes)

## 7. La finesse des échelles compte autant que les bits

Nous avons cherché le point de rupture. À 4 bits, tout dépend de la façon de quantifier. Si toute la matrice partage une seule échelle, quelques grands poids écrasent les autres et CLIP ne vaut plus rien : 0,03. Avec une échelle pour 64 poids, il garde 0,71, pour seulement 9 mégaoctets de plus. À 2 bits, aucune variante ne survit. (45 secondes)

## 8. Même score moyen, mais d’autres phrases

BEiT-3 sait aussi écrire des légendes. Nous en avons généré 500 dans chaque précision. Le score moyen bouge peu : CIDEr passe de 0,845 à 0,821. Pourtant 69 % des phrases sont différentes en 4 bits, contre 21 % en 8 bits. Une moyenne stable ne garantit donc pas une réponse stable pour une image donnée. (45 secondes)

## 9. Le meilleur détecteur d’erreurs est le pire juge

Voici le résultat qui nous a surpris. Le juge génératif repère le mieux les légendes piégées, 97 %, mais c’est le moins d’accord avec les experts. Notre hypothèse : la probabilité d’une phrase dépend aussi de sa fréquence en anglais. Pour le tester, nous notons la même phrase devant une image grise et nous retirons 75 % de ce score. L’accord remonte de 0,511 à 0,691. Nuance importante : devant l’image grise, le modèle réussit déjà 81 % des pièges. Ils se devinent donc en partie par la langue. Et le coefficient de 75 % a été choisi sur ces mêmes données : c’est une tendance, pas un réglage validé. (1 minute)

## 10. Le juge regarde le décor et le sujet principal

Deux exemples parmi les plus grands désaccords. À gauche, la légende parle d’un homme qui escalade un rocher. Le décor correspond, mais pas l’action : le modèle donne 3,4, les experts 1,7. À droite, la phrase est vraie, il y a bien une foule, mais elle oublie le sujet principal, et le modèle la pénalise trop. Ce sont des cas extrêmes, qui suggèrent une tendance sans la mesurer. (45 secondes)

## 11. Sur des images générées, le cosinus ne suffit plus

Nos résultats portent sur des photos. Pour les images générées, nous avons réanalysé les notes humaines publiées par le projet TIFA : 800 images de cinq générateurs. Nous n’avons pas fait passer nos propres modèles dessus, ce sont leurs scores. Le cosinus de CLIP tombe à 0,32. Poser au VLM des questions précises, comme « y a-t-il un sapin ? », fait mieux : jusqu’à 0,59. (45 secondes)

## 12. Démonstration

Passons à la démonstration. Je charge une photo, le modèle propose une légende, puis le juge la note dans les trois précisions. Si j’écris une légende fausse, la note tombe à environ 1 sur 4. (1 minute 15. Prévoir la vidéo demo/demo.mp4 en secours. Lancer l’application et faire un premier essai avant la soutenance, pour que les modèles soient déjà chargés.)

## 13. Un juge utile pour trier, avec relecture humaine

Pour conclure : sur des photos, un petit VLM juge presque comme un expert, et la compression en 8 bits est gratuite. Nous l’utiliserions pour trier ou repérer des cas douteux, jamais pour décider seul. Trois limites : nous avons mesuré sur processeur et non sur GPU, nos données sont des photos décrites en anglais, et les images générées demandent un autre type de juge. Merci pour votre attention. (45 secondes)
