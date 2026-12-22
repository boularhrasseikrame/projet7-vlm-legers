# Analyse de 20 désaccords entre BEiT-3 et les experts

> **Analyse réalisée par Claude (IA)** en regardant les 20 photos. Elle n'a pas encore été relue par un membre de l'équipe.

**Méthode.** Nous prenons les 10 paires où le juge est le plus généreux et les 10 où il est le plus sévère, avec une seule paire par image. Les notes vont de 1 à 4 et viennent de `results/examples/notes_calibrees.csv`. Chaque cas reçoit une seule catégorie, la plus importante.

## Le juge est trop généreux

| N° | Image | Légende | BEiT-3 | Experts | Catégorie | Observation |
|---|---|---|---|---|---|---|
| 1 | `2587818583_4aa8e7b174.jpg` | A little girl in a white shirt sliding down a green slide splashing into a blue baby pool . | 2,7 | 1,0 | Objet | Piscine à balles, sans toboggan ni bassin d’eau. La couleur bleue et l’enfant suffisent à tromper le juge. |
| 2 | `3506468593_7e41a6d9f1.jpg` | A man scales a rock in the forest . | 3,4 | 1,7 | Action | Une personne se tient à un tronc au-dessus d’un ruisseau. Elle n’escalade pas de rocher. |
| 3 | `3042380610_c5ea61eef8.jpg` | A group of performers dancing in front of two DJs . | 3,2 | 1,7 | Action | Un groupe regarde du matériel de sonorisation. Personne ne danse. |
| 4 | `415793623_6c1225ae27.jpg` | a man wearing a yellow shirt and white hardhat stands inside a crevice between two rock faces . | 3,2 | 1,7 | Action | Un grimpeur en tee-shirt bleu, sans casque. La légende décrit un homme debout en jaune avec un casque blanc. |
| 5 | `2878190821_6e4e03dc5f.jpg` | Child sitting at a backyard picnic table . | 3,2 | 1,7 | Action | L’enfant est debout dans un jardin. Aucune table n’est visible. |
| 6 | `1417031097_ab656bc4bd.jpg` | A little boy slides down a bright red corkscrew slide . | 2,5 | 1,0 | Objet | Un manège vertical à sièges, pas un toboggan. |
| 7 | `2496370758_a3fbc49837.jpg` | A dog chasing a deer in a field of yellow flowers . | 3,5 | 2,0 | Objet | Deux chiens courent. Il n’y a ni cerf ni fleurs jaunes. |
| 8 | `3139876823_859c7d7c23.jpg` | A person is hiking to the top of a hill . | 3,1 | 1,7 | Action | Un skieur sur une piste, pas un randonneur. |
| 9 | `3251648670_9339943ba2.jpg` | A young girl is sliding down a slide at a playground . | 3,1 | 1,7 | Objet | Des enfants dans un grand cylindre de jeu, pas sur un toboggan. |
| 10 | `3745451546_fc8ec70cbd.jpg` | a snowboarder | 2,4 | 1,0 | Objet | Une personne avec un sac à dos sur une pente claire. Aucune planche n’est visible. |

**Bilan :** 5 erreurs d'action et 5 erreurs d'objet. Dans la plupart des cas, le décor ou l'ambiance correspond (forêt, rocher, jardin, aire de jeux), mais l'élément principal de la phrase est faux.

## Le juge est trop sévère

| N° | Image | Légende | BEiT-3 | Experts | Catégorie | Observation |
|---|---|---|---|---|---|---|
| 11 | `3044746136_8b89da5f40.jpg` | Children sit in front of a computer while their teacher instructs them . | 1,7 | 3,3 | Note humaine discutable | Une salle de conférence avec un public qui semble adulte, pas une classe d’enfants. |
| 12 | `3692892751_f6574e2700.jpg` | A crowd of people at an outdoor event | 2,4 | 4,0 | Légende juste | La foule est bien là, mais la phrase ignore le skateur au premier plan. |
| 13 | `2374652725_32f90fa15c.jpg` | A dog runs through the deep snow . | 2,1 | 3,7 | En partie juste | Deux chiens dans la neige, dont un assis. La légende parle d’un seul chien qui court. |
| 14 | `3085667767_66041b202e.jpg` | A surfer in all black is riding a wave . | 2,4 | 4,0 | Légende juste | Surfeur en noir, en plein saut au-dessus de la vague : une position inhabituelle. |
| 15 | `2396025708_e4a72e2558.jpg` | A surfer is riding a wave . | 2,4 | 4,0 | En partie juste | C’est de la planche à voile, pas du surf classique. |
| 16 | `3545652636_0746537307.jpg` | A young boy is getting ready to hit a baseball . | 1,4 | 3,0 | Note humaine discutable | L’enfant joue au football. Le sport cité est faux. |
| 17 | `1982852140_56425fa7a2.jpg` | A person walks along the beach and leaves footprints in the sand . | 1,9 | 3,3 | En partie juste | Deux personnes courent sur la plage, au lieu d’une qui marche. |
| 18 | `2901880865_3fd7b66a45.jpg` | A man in a wetsuit surfs . | 2,6 | 4,0 | Légende juste | Surfeur en l’air au-dessus de l’écume. |
| 19 | `3085667865_fa001816be.jpg` | A surfer in water and foam . | 2,6 | 4,0 | Légende juste | Surfeur et écume bien visibles. Même série de photos que le cas 14, probablement. |
| 20 | `1962729184_6996e128e7.jpg` | People are standing on the Hollywood walk of fame . | 1,6 | 3,0 | Note humaine discutable | Un groupe près de la mer, avec un étal. Rien n’évoque Hollywood. |

**Bilan :** 4 légendes justes, 3 en partie justes et 3 notes humaines discutables. Quatre cas sur dix sont des photos de surf ou de planche à voile prises en pleine action.

## Ce qu'on peut en retenir

1. Un bon décor peut masquer une action ou un objet faux.
2. Une partie des désaccords ne vient pas du juge : dans 3 cas sur 10, la note des experts paraît elle-même trop haute.
3. Il s'agit de cas **extrêmes, choisis exprès**. Ils illustrent des erreurs possibles, mais ne disent rien de leur fréquence dans tout le jeu de données.

## À vérifier par l'équipe

- [ ] Regarder les 20 photos et corriger les catégories si besoin
- [ ] Ajouter quelques cas moins extrêmes, tirés au hasard
