# SyLC 3D Player 5.6.0 sur RTX 4090

## MatAnyone 2 sur RTX 4090

En lecture normale, la cadence moyenne des deux passages a été multipliée par **4,52**. Le compteur mesure les nouveaux masques acceptés par le lecteur. Un masque transporté par le suivi de mouvement ne compte pas comme une nouvelle inférence.

| Mode | Avant, masques/s | Après, masques/s | Nouvelles sorties mesurées | Masque exact sur 430 | Masque disponible sur 430 |
|---|---:|---:|---:|---:|---:|
| Lecture 1 | 5,29 | 23,79 | 378 en 15,89 s | 0 → 419 | 162 → 420 |
| Live diagnostics | 2,72 | 18,57 | 320 en 17,24 s | 0 → 194 | 104 → 378 |
| Lecture 2 | 5,24 | 23,79 | 378 en 15,89 s | 0 → 419 | 145 → 423 |

Le même extrait HEVC HDR 10 bits de 3 840 × 1 600 à 23,976 images/s est relu trois fois, sur une sortie FramePack de 960 × 1 102 et un aperçu de 1 376 × 860, hors écran. Les 430 horodatages et les quatre coupes sont identiques à chaque passage. Le banc utilise le module natif compilé et la coordination Python du lecteur. Il conserve DA3 Base TensorRT en 756 × 322, MatAnyone 2 en 1 228 × 512, le relief à 1,4 %, la convergence automatique, le remplissage temporel et les options de relief et de confort.

Après 180 images de chauffe, la cadence est le nombre de sorties supplémentaires divisé par le temps réel écoulé entre la 49ᵉ et la dernière présentation de chaque passage. Les deux colonnes de droite couvrent toutes les images, y compris la reprise. Un masque exact porte l’horodatage de l’image présentée, sans transport temporel. La disponibilité inclut aussi les masques suivis. Ces trois mesures peuvent donc évoluer différemment. L’interface suit les sorties récentes sur environ deux secondes. La seconde valeur indique la demande.

Les graphes CUDA rejouent les blocs stables du réseau. La mémoire partagée évite la sérialisation des grandes images YUV dans le tube de communication. Le décodeur HEVC peut préparer le masque trois images en avance quand le détecteur a confirmé que le plan continue. Un changement de plan réinitialise le suivi. Les deux sorties peuvent partager le rendu de diagnostic si leurs paramètres et leur historique concordent.

### Contrôles de la profondeur et des contours

Sur le parcours de validation, les 13 coupes sur 13 démarrent en plein relief avec la profondeur exacte. Sur les 767 images, 752 ont la carte de profondeur exacte et 8 n’ont pas encore de carte au démarrage des deux séquences. Le masque humain est disponible sur 737/767 images. Aucune carte future n’a été présentée et les sorties ont toujours choisi le même horodatage, la même protection et la même reprise. La première validation, avant cette accélération, donnait 761 cartes exactes et 572 présentations avec masque.

Sur l’extrait HDR de 430 images, la profondeur exacte passe de 267 et 298 images à 422 et 426 lors des deux passages en lecture normale.

La relecture séparée des yeux contrôle les trois premières images de chaque plan. Les 39 paires donnent les mêmes luminances sur les deux sorties. L’écart absolu du point milieu au 90ᵉ centile ne dépasse pas 0,07 pixel et la corrélation entre profondeur et disparité atteint au moins 0,9967. Ces lectures GPU bloquantes servent à vérifier les pixels. Elles sont exclues des chiffres de cadence.

Une comparaison des deux calculs dans le même contexte CUDA, avec les mêmes poids et les mêmes entrées, donne 140 masques identiques sur 88 023 040 valeurs alpha. Ce résultat ne garantit pas l’identité bit à bit entre deux lancements indépendants du pilote. Le test de partage du rendu compare les six plans YUV des deux yeux sur 19 images, avec une troisième sortie qui calcule sa propre paire. Aucun pixel ne diffère sur cet échantillon.

Le banc conserve chaque présentation, y compris si le calcul prend du retard. Sur les deux séquences des treize coupes, il a présenté respectivement 21,22 et 23,87 images/s. Les 7 cartes en retard hors démarrage reprennent une image précédente du même plan, avec un écart maximal de 83 ms.

Pour la lecture HEVC à pleine demande avec mémoire partagée, la profondeur dispose d’au moins quatre images d’avance quand la cadence et les réglages le permettent. Après chaque saut de lecture, quatre images ont précédé le retour du relief, contre trois auparavant. Cela représente environ 42 ms de plus à 23,976 images/s. L’horloge de lecture reste inchangée. Pour comparer avec une avance fixe de trois images, la variable d’environnement `SYLC_SYNTH3D_ADAPT_LEAD=0` désactive l’ajustement automatique.

Les 328 tests ciblés ont réussi, dont 19 sur la livraison des images et le rendu. Le mode `--hdr-matte-aba` de `tools_dev/probe_synth3d_cuts.py` prend deux plages. Le fichier de cette mesure contient `[[2986000,180],[3006200,430]]`. Le banc répète la seconde plage trois fois. Le parcours des treize coupes utilise les trois plages indiquées dans la validation initiale.

Ces contrôles s’arrêtent avant le projecteur et les lunettes. Le démarrage à froid, la charge concurrente, la scène et le diagnostic peuvent réduire la cadence. Une inférence neuve sur chaque image du film entier reste un objectif.

## Vérification du portable mis à jour

L’exécutable, le module natif et le script MatAnyone 2 ont changé depuis le précédent portable 5.6.0. Les 144 autres fichiers ont été vérifiés octet pour octet. Les tableaux et fichiers CSV ci-dessous correspondent à la campagne initiale et conservent les valeurs mesurées à cette date.

## Validation initiale de la 5.6.0

Le 13 décembre 2026, le lecteur a gardé son plein relief dès la première image sur les treize coupes du parcours TensorRT, deux fois de suite. À chaque coupe, la carte de profondeur portait le même horodatage que la nouvelle image sur les deux sorties.

### Vérification de l’installation

La copie de projection dispose de ses propres modèles DA3, de MatAnyone 2 et du moteur TensorRT. Le ZIP portable contient DirectML et les deux modèles du visage. Il conserve le même périmètre de 147 fichiers que la première archive 5.6.0.

Les vingt fichiers DA3 correspondent aux empreintes SHA-256 de leur manifeste. Pour chacun, l’exécutable compilé a ouvert une session dans un processus séparé. Le test exige une carte dont le premier plan se trouve devant le fond et identifie le fournisseur de cette même session. Les vingt modèles ont réussi avec TensorRT. Le contrôle négatif a produit une carte de profondeur valide avec DirectML et a bien refusé de la compter comme une validation TensorRT.

La vérification des vingt graphes a pris 38 min 21 s. Cinq essais ont réutilisé le cache en moins de six secondes et quinze ont demandé une compilation de 126 à 204 secondes. La présence de l’ancien fichier de validation ne suffisait donc pas à prédire le coût du prochain démarrage. La copie de projection a maintenant son propre cache et son propre fichier de validation pour les vingt modèles. Les temps de préparation sont exclus de la cadence en lecture.

Une installation portable située directement dans le dossier des sources pouvait sélectionner les bibliothèques du dossier parent. Après correction de ce chemin et recompilation, l’exécutable a chargé sa propre bibliothèque de décodage et les vingt contrôles TensorRT ont été rejoués avec le cache préparé. Le contrôle de DA3 Base 518 est par exemple passé de 204,08 s à 2,85 s. Le module natif utilisé pour les mesures de lecture est identique dans les deux compilations. Le nom du moteur correspond au fournisseur déclaré par la session. Il ne détaille pas le placement de chaque opération du réseau sur le GPU.

### Lecture sur deux sorties

Deux fenêtres Direct3D 11 hors écran simulent le format de projection frame packing 1 920 × 2 205 et un aperçu 960 × 540. Le banc utilise le décodeur HEVC du lecteur et le module natif de la version portable. Le pilote de test en Python reprend la coordination de la 5.6.0. Le média HDR PQ 10 bits mesure 3 840 × 1 600 à 23,976 images/s. La grille DA3 Base mesure 756 × 322. Le relief est réglé à 1,4 %, avec convergence automatique, remplissage temporel et masques humains asynchrones.

Chaque passage démarre dans un processus distinct. Le banc attend un premier résultat de MatAnyone 2 avant de lancer les 382 images de chauffe. Les deux sauts suivants ouvrent les mêmes séquences de 313 et 454 images, sans sauter de présentation. L’avance démarre à trois images et suit les règles adaptatives du lecteur. La comparaison porte sur les mêmes 767 horodatages, dans le même ordre.

| Mesure | DirectML | TensorRT |
|---|---:|---:|
| Temps médian d’inférence indiqué par le moteur | 70,1 ms | 11,4 ms |
| Cadence médiane des cartes de profondeur | 14,2/s | 24,0/s |
| Carte correspondant exactement à l’image présentée | 171/767 | 761/767 |
| Aucune carte disponible au démarrage des deux extraits | 8 | 6 |
| Coupes à plein relief dès la première image | 3/13 | 13/13 |
| Images de protection à plat pendant les six premières images des plans | 16 | 0 |
| Présentations avec masque humain disponible | 555 | 572 |
| Cartes futures présentées | 0 | 0 |
| Désaccords entre sorties sur l’horodatage, la protection ou la reprise | 0 | 0 |

Les six images sans carte sous TensorRT sont les trois premières après chacun des deux sauts de lecture. Ce délai est distinct d’un changement de plan pendant la lecture continue. Au point de contrôle à 53 min 13,690 s, les deux moteurs avaient la carte exacte et le plein relief. Les temps et cadences ci-dessus proviennent des valeurs de suivi du moteur, relevées à chaque présentation. Le débit de calcul des cartes et la cadence du film sont deux mesures distinctes.

Les résultats DirectML varient avec la charge et l’avance. La campagne antérieure RC4 indiquait 9 coupes sur 13 à plein relief avec masques dans son propre protocole. La comparaison ci-dessus utilise deux passages contemporains sur le même banc et ne mesure pas une régression entre builds.

#### Est-ce que le gain se répète ?

Le second tour inverse l’ordre des moteurs et reprend les 767 mêmes images. Le tableau suit l’ordre réel des essais. Les treize coupes sont les mêmes à chaque passage.

| Passage | Moteur | Inférence médiane | Cartes/s, médiane | Carte exacte | Plein relief à la coupe | Images à plat dans les six premières |
|---|---|---:|---:|---:|---:|---:|
| 1 | DirectML | 70,1 ms | 14,2 | 171/767 | 3/13 | 16 |
| 2 | TensorRT | 11,4 ms | 24,0 | 761/767 | 13/13 | 0 |
| 3 | TensorRT | 11,1 ms | 24,0 | 759/767 | 13/13 | 0 |
| 4 | DirectML | 72,3 ms | 13,6 | 168/767 | 5/13 | 19 |

TensorRT conserve la carte exacte sur chaque première image de plan aux deux passages. Sur le deuxième, après les trois images de démarrage de chaque extrait, deux cartes arrivent avec une image de retard en cours de plan (41 et 42 ms). À 53 min 13,690 s, DirectML a dû protéger la première image au second tour. Les quatre passages totalisent 3 068 présentations par sortie. Aucune carte ne vient du futur et les sorties s’accordent à chaque présentation. Le banc termine chaque soumission dans la durée d’une image.

### Que voit chaque œil ?

Un passage TensorRT distinct relit les textures des trois premières images de chacun des treize plans. La récupération des données sur le GPU est bloquante. Ce passage est donc exclu des mesures de cadence. Sur les 39 images, les luminances gauche et droite sont respectivement identiques entre les deux sorties à la définition source, avant redimensionnement. Les 39 cartes de profondeur correspondent à l’horodatage de l’image.

Pour chercher une inversion commune aux deux sorties, le banc compare aussi chaque œil à la source 2D. Il repère des blocs de 25 × 7 pixels sur des lignes réparties dans l’image. Il exige une corrélation d’au moins 0,95, un pic isolé et un retour vers la position source à un pixel près. Les positions sont affinées par interpolation autour du pic.

Lors du premier essai, des motifs répétés aux environs de 53 min 08,394 s produisaient des correspondances ambiguës. Le test réciproque et le contrôle d’unicité les écartent. Un étalonnage sur des images synthétiques retrouve un déplacement commun d’un pixel et change le signe de la corrélation quand les yeux sont échangés. Il rejette le motif périodique utilisé comme contre-exemple.

| Contrôle sur les 39 images | Résultat |
|---|---:|
| Correspondances retenues entre la source et les deux yeux | 11 442 |
| Plus grande valeur absolue du décalage médian du milieu des deux vues | 0,006 pixel |
| Plus grand 90ᵉ centile par image de ce décalage absolu | 0,063 pixel |
| Corrélation minimale entre la disparité gauche moins droite et la profondeur inverse | +0,9958 |

Les décalages sont des estimations locales sur les détails identifiables. Le calcul de corrélation exclut les correspondances dont le point milieu s’écarte de plus de deux pixels. Aucun signe d’inversion ni de translation commune d’une image entière n’apparaît dans cet échantillon. La mesure s’arrête avant la chaîne d’affichage physique. Elle ne permet pas de conclure sur l’ordre des yeux à travers les lunettes ou sur le confort ressenti en projection.

### Dix extraits sur une sortie

Chaque moteur traite les mêmes dix extraits HEVC, à raison de six secondes mesurées par extrait après deux secondes de chauffe. Les sources vont de 1 920 à 3 840 pixels de large, en SDR et HDR, 8 ou 10 bits, à 23,976, 24 ou 25 images/s. Le banc utilise une sortie 1 920 × 1 080, DA3 Base en 756 × 322 ou 756 × 406, la convergence automatique et le remplissage temporel, sans masque humain.

| Mesure | DirectML | TensorRT |
|---|---:|---:|
| Cartes à l’horodatage exact | 294/1 446 (20,3 %) | 1 431/1 446 (99,0 %) |
| Images protégées à plat | 15 | 0 |
| Coupes détectées | 9 | 9 |
| Médiane des dix dernières valeurs d’inférence, une par extrait | 65,65 ms | 10,85 ms |

Le nombre de cartes exactes progresse sur les dix extraits. Une carte décalée peut provenir de l’image précédente du même plan. Ce compteur mesure la synchronisation de la profondeur et ne constitue ni un taux d’images vidéo perdues ni une note de qualité visuelle.

### Reproduction et limites

Les essais automatisés sous Windows couvrent 2 497 tests réussis et un test ignoré. Ce dernier dépend du modèle temporel facultatif `da3_base_756_t3.onnx`, absent des vingt modèles proposés. Les suites ont été exécutées par groupes, puis les contrôles du chemin du portable et de la mesure stéréo ont été ajoutés et exécutés séparément.

Les essais ont tourné sans son et hors écran sur une seule RTX 4090. Les résultats dépendent du modèle, du moteur, de la charge et des scènes. Ces mesures ne couvrent ni la synchronisation audio en salle ni une séance complète sur un projecteur.

Le banc `tools_dev/probe_synth3d_cuts.py` prend en entrée une installation portable, un média local HEVC 10 bits, les couples [départ en ms, nombre d’images] et un fichier JSONL à créer. Les plages utilisées sont `[[3163035,382],[3182429,313],[3070025,454]]`. L’option `--provider` impose le moteur attendu. Utiliser `--check-eyes` séparément. Le banc `tools_dev/probe_synth3d_films.py` couvre les extraits sur une seule sortie. Les relevés publiables contiennent uniquement des mesures.

[Contrôle des moteurs](SyLC_5.6.0_engines.csv) · [Quatre passages sur les coupes](SyLC_5.6.0_cuts.csv) · [Les 39 paires stéréo](SyLC_5.6.0_eyes.csv) · [Dix extraits](SyLC_5.6.0_depth.csv)
