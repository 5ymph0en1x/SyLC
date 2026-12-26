# SyLC 5.6.0 — Synthèse 2D → 3D

La 5.6.0 finale du 13 décembre 2026 conserve 144 des 147 fichiers de la RC4.
L’exécutable, le module natif et le script MatAnyone 2 ont changé. La
[note de version](releases/v5.6.0.md) réunit les instructions de mise à jour
et l’empreinte SHA-256 de l’archive portable.

Sur l’extrait HDR à 23,976 images/s, MatAnyone 2 a fourni 23,79 nouveaux
masques par seconde lors des deux passages en lecture normale. Sur chacun
d’eux, 419 images sur 430 ont reçu à temps leur propre masque. Sur le
parcours distinct des treize coupes, les deux sorties ont eu la bonne
profondeur dès la première image de chaque plan sous TensorRT.
Le [rapport RTX 4090](validation/SyLC_5.6.0_RTX4090.md) détaille les mesures,
le coût du diagnostic et la comparaison initiale entre DirectML et TensorRT.

## Premiers essais de la RC4 sous DirectML

Le [relevé des coupes](validation/Synth3D_cuts_5.6.0.csv) compare quatre
passages sur les mêmes treize changements de plan. Les horodatages sont
exprimés en millisecondes dans le film. Le tableau compte les images à plat
dans les six premières images de chaque plan.

| Essai sur deux sorties | Coupes à plein relief dès la première image | Images à plat | Écart de reprise entre sorties |
|---|---:|---:|---:|
| Sans masque, démarrage à froid | 10/13 | 8 | 0 |
| Sans masque, moteur chaud | 11/13 | 2 | 0 |
| MatAnyone 2, préparation asynchrone par défaut | 9/13 | 9 | 0 |
| MatAnyone 2, préparation synchrone forcée | 8/13 | 11 | 0 |

Les quatre essais ont été réalisés hors écran sur une RTX 4090 sous DirectML.
Le banc ne mesure ni la latence du projecteur ni la synchronisation avec la
chaîne audio. Le confort perçu reste à apprécier sur l’installation utilisée.

## Ce qui change pendant la lecture

Le décodeur démarre en général avec trois images d’avance. En HEVC, lorsque
MatAnyone 2 travaille à pleine cadence en mémoire partagée, le lecteur peut
réserver au moins quatre images d’avance à la profondeur. Le détecteur dispose
alors de l’image suivante pour confirmer la continuité du plan avant de proposer
au calcul du masque une image située trois rangs plus loin. Cette marge coûte
environ 42 ms de plus après un saut sur le parcours à 23,976 images/s.

Toutes les deux secondes, le lecteur mesure le retard de la carte choisie et la
marge de la dernière carte prête. Deux mesures tardives augmentent l’avance
d’une image. Trois mesures confortables la réduisent d’une image. La demande
reste entre deux et cinq images et le moteur refuse une avance supérieure
à 250 ms. L’avance effective dépend des images déjà disponibles.
La présentation et l’audio conservent leurs horloges. Le lecteur vérifie l’identité
de la trame, son PTS en millisecondes, la taille et la précision des trois plans.
Seul le moteur chargé d’alimenter l’inférence envoie les plans anticipés à la
préparation GPU. Le recadrage et la conversion HDR restent ceux du lecteur.

Quand l’image anticipée arrive à l’écran, le lecteur peut récupérer ses trois
textures sans les renvoyer au GPU. Il vérifie l’identité des trois tableaux,
le PTS et un identifiant à usage unique. La file contient au plus cinq jeux
de textures. Elle est vidée lors d’un saut et à la désactivation du mode 3D.
Le décodage 10 bits logiciel et le P010 matériel gardent chacun leur échelle.

Le service conserve six publications. Pour une présentation horodatée, la carte
la plus proche dont le PTS ne dépasse pas celui de l’image fournit aussi la
convergence automatique et l’instant de la dernière remise à zéro. Tant qu'aucune
carte admissible n’existe, la source reste en 2D. Un saut dans le film invalide
la file, les copies GPU en transit et les résultats de l’ancienne génération.
L’inférence sans PTS conserve le fonctionnement par dernière publication.

Quand il reste du retard, le shader peut extrapoler au maximum un pas de mouvement
sur la grille réduite. Il vérifie la fiabilité des deux vecteurs, leur cohérence et
la sécurité locale. Il écarte les vecteurs hors image et les cartes de plus de
150 ms. La protection des changements de plan reste prioritaire.

Les sorties d’une même livraison reçoivent un identifiant commun. Elles choisissent
la même publication. Pour des paramètres compatibles, le premier rendu à deux couches
publie les six plans YUV sur le GPU. Les autres moteurs les copient dans leurs
textures locales. Chaque périphérique dispose d’une barrière D3D11. Les lecteurs peuvent
copier les six plans en parallèle dès la fin de l’écriture. Le prochain
producteur attend la fin de toutes les lectures avant de réécrire ces plans.
Les historiques locaux, le traitement de l’écran, les sous-titres et l’affichage
restent indépendants. Si le partage échoue ou si les paramètres diffèrent, chaque
moteur peut calculer sa paire. Les sorties qui affichent **Live diagnostics**
peuvent aussi partager le rendu si leurs paramètres et leurs historiques
concordent. La vue de profondeur garde son chemin dédié.

## Réglages visuels

Deux options du menu 2D → 3D sont désactivées à l’installation. Elles sont
mémorisées par le lecteur et transmises à l’export 2D → 3D.

- **Enhance surface depth** renforce modérément les variations de profondeur à
  l’intérieur des surfaces fiables. L’écart ajouté est plafonné à 0,008 sur
  l’échelle normalisée et au quart de la distance au plan de convergence.
  La protection locale et l’enveloppe de confort continuent de s’appliquer.
- **Floating stereo window** masque le bord gauche de l’œil gauche et le bord
  droit de l’œil droit. La largeur dépend du budget de disparité positive.
  Le masque intervient dans les plans vidéo avant les incrustations.

**Temporal fill** autorise le rendu à deux couches à retrouver du décor déjà
observé derrière un premier plan. Il vérifie le côté du contour, la profondeur
et les couleurs du décor encore visible. Si la mémoire est insuffisante ou
incompatible, le prolongement spatial reste disponible. L’éventuelle image future
utilise aussi une vérification de couleur et de confiance du mouvement. Un plan
fixe qui ne révèle jamais le fond ne fournit aucune texture cachée à récupérer.

En l’absence de séparation entre couches, la recherche inverse est mutualisée
tant que les quatre itérations suivent la même trajectoire. Si le budget est nul,
le rendu vidéo recopie directement la source dans les deux yeux. Le traitement
des changements de plan et de la mémoire se poursuit.

Le masque humain suit la cadence du média lorsque les deux signes de disparité
peuvent bénéficier de la correction. Si un seul signe le permet, huit observations
calmes autorisent une cadence d’inférence divisée par deux. Le transport des masques
reste actif à chaque image. Un mouvement, un saut ou une coupe rétablit la cadence.
Si aucun signe ne peut atteindre le seuil, les nouvelles demandes sont suspendues.
La convergence automatique, le remplissage temporel, les diagnostics et une cadence
imposée explicitement conservent leur priorité.

## Export MV-HEVC

L’export dispose d’un moteur de profondeur indépendant. Il attend la publication
qui correspond à l’horodatage de chaque image de sortie, prélecture comprise.
L’horloge est celle de la cadence constante de l’encodeur. Un contenu à cadence
variable peut donc donner plusieurs images de sortie pour une image source.
Un délai dépassé ou une carte discordante interrompt l’export avant l’encodage
de cette image. Une annulation est vérifiée toutes les 100 ms pendant l’attente.

La session reprend le modèle actif, sa grille et son recadrage. Le calcul
de profondeur utilise uniquement les images déjà reçues. En lecture, l’image
suivante participe aussi à la stabilisation. La synthèse exportée peut donc
différer du direct, en particulier autour d’une coupe. Les masques humains
produits pendant la lecture ne sont pas enregistrés dans le fichier.

## Comparaisons reproductibles

Dans PowerShell, définir une variable avant de démarrer le lecteur. La supprimer
pour rétablir le comportement usuel.

| Variable | Effet de la valeur `0` |
| --- | --- |
| `SYLC_SYNTH3D_CACHE` | Renvoyer les plans vidéo au moment de la présentation |
| `SYLC_SYNTH3D_ADAPT_LEAD` | Conserver la demande initiale de trois images |
| `SYLC_SYNTH3D_DEPTH_LEAD` | Alimenter la profondeur avec l’image en cours |
| `SYLC_SYNTH3D_PREDICT` | Désactiver l’extrapolation du mouvement résiduel |
| `SYLC_SYNTH3D_SHARE` | Calculer une paire indépendante par sortie |
| `SYLC_SYNTH3D_FAST_LAYERS` | Forcer les deux recherches complètes |
| `SYLC_SYNTH3D_ADAPT_MATTE` | Rétablir la cadence habituelle du masque |
| `SYLC_SYNTH3D_CONTOUR_LAYERS` | Utiliser le rendu historique à une couche |

`SYLC_SYNTH3D_LOOKAHEAD=1` reste expérimental. Cette option conserve une image
pour le remplissage des occultations avec NVOFA. Elle est distincte de l’avance
donnée à l’inférence et du détecteur de changements de plan.

| Champ de diagnostic | Interprétation |
| --- | --- |
| `age_ms` | Temps écoulé depuis la publication la plus récente |
| `depth_pts_ms` | PTS de la carte retenue pour cette sortie |
| `pts_gap_ms` | PTS de l’image moins celui de la carte, ou −1 si indisponible |
| `lead_ms` | Avance de l’image proposée au calcul de profondeur |
| `ready_pts_ms` | PTS de la publication la plus récente, même si elle est en avance |
| `depth_seq` | Numéro de publication sélectionné |
| `pair_gpu` | `local`, `publish`, `reuse` ou `fallback` |
| `pair_reused` | Nombre de paires importées par ce moteur |
| `flat_copy` | Copie directe lorsque le budget de disparité est nul |

Le banc MVC utilise les rangs moyens pour les ex æquo et renvoie `null` pour une
corrélation indéfinie. Le rapport dénombre ces valeurs. Le calcul de référence de
la sécurité locale reproduit les blocs de 16 et le lissage binomial de la grille.
La comparaison demeure une approximation de la géométrie finale après filtrage,
projection et occultations. Pour comparer les variantes, utiliser les options
`--single-picture`, `--volume` et `--window-mask` de `tools_dev/eval_mvc_reference.py`.

```powershell
cmake --build build_py314 --config Release --target mvc_demuxer_cpp -- /m:1 /nr:false
.\.venv\Scripts\python.exe -m pytest -q tests/test_eval_mvc_reference.py tests/test_synth3d_delivery.py
.\.venv\Scripts\python.exe -m pytest -q tests/synth3d/test_layered_delivery.py tests/synth3d/test_contour_layers.py
.\.venv\Scripts\python.exe tools_dev/probe_synth3d_delivery.py --frames 72
```

Le dernier outil charge le module de `runtime/` et le modèle DA3 Base 756 × 322.
Il peut recevoir une capture locale via `--npz` avec une matrice RGB 8 bits
nommée `source`. Il écarte les douze premières images de chaque passage et
publie séparément l’écart de PTS et le temps de soumission côté processeur.

## RC4 du 12 décembre 2026 — Stabilité du relief aux coupes

### Origine du décalage

Avec deux fenêtres, l’aperçu peut apparaître en tête de liste alors que la
sortie de projection fournit les images anticipées. Dans ce cas l’aperçu
indique une avance nulle. En RC3, la régulation ignorait alors les mesures.
En cas de retard, la protection contre les silhouettes de l’ancien plan
recopiait la nouvelle image à l’identique dans les deux yeux, puis le relief
revenait en une seule image. Le déplacement horizontal était mesurable dans
les deux vues. Les captures analysées conservent le même ordre des yeux.

### Comportement de la RC4

- Le champ `lead_owner=1` identifie le moteur qui fournit les images au
  service de profondeur. Le réglage suit ce moteur en cas de transfert.
  Une erreur de rendu sur une autre sortie reste prioritaire. Les anciens
  modules sans ce champ restent utilisables grâce à `lead_ms`.
- En HEVC avec anticipation, le détecteur examine une image décodée de
  plus pour distinguer une coupe d’un flash. La cible de profondeur reste
  à deux à cinq images d’avance. Cette lecture ajoute au plus une image au
  tampon du décodeur, soit environ 18 Mo en UHD 3 840 × 1 600 P010.
- La première image du nouveau plan a priorité lors de la lecture GPU et
  dans la file de calcul. Une fois la coupe confirmée, le moteur publie
  cette carte dès la fin du calcul. La présentation continue sans attendre.
- Si la profondeur est prête et son historique réinitialisé, la première
  image garde tout son relief. Sinon, la protection conserve la source
  dans les deux yeux tant que la profondeur date de l’ancien plan.
  Le retour du relief suit alors le temps vidéo sur environ 125 ms,
  par pas d’au plus un tiers du budget de disparité, avec une tolérance
  d’arrondi. Le champ `cut_gain` vaut 0 à plat et 1 à plein relief.
  La même image présentée à nouveau ou sur une autre sortie ne fait
  jamais progresser ce retour. Une nouvelle coupe réévalue sa propre carte.
  Une recherche réinitialise la progression.
- Le mode de diagnostic, la vue de profondeur, l’export hors ligne et
  la rampe de comparaison `SYLC_SYNTH3D_LEGACY_CUT=1` gardent leur logique.
  Les horloges audio et vidéo et le choix de l’œil restent inchangés.

### Vérification hors écran

Deux fenêtres Direct3D 11 sur RTX 4090, DirectML, DA3 Base 756 × 322,
HEVC HDR PQ 3 840 × 1 600 à 23,976 i/s, convergence automatique, force 1,4 %,
remplissage temporel actif. Chaque parcours utilise le décodeur HEVC du
lecteur et le suivi d’avance de l’interface. Les mesures de temps de
présentation incluent la lecture des deux vues sur la coupe étudiée.

Les deux extraits sans détourage comportent treize coupes repérées. Sur les sept ciblées
après adaptation à cinq images d’avance, dont celle à 53 min 13,690 s et
les six coupes rapprochées du second extrait, la carte est prête dès la
première image à chaque passage. Sur les autres coupes pendant la montée
en charge, huit images au total restent à plat lors du premier parcours,
dont quatre consécutives, et deux après préchauffage. Chaque parcours
compte 767 présentations. Aucune divergence de `cut_gain` ou de `flat_copy`
entre sorties.

À 53 min 13,690 s, la RC3 affichait deux images à plat. Le 10e percentile
de la variation de disparité horizontale entre deux images successives
atteignait −12,27 pixels UHD au retour du relief. Sur le parcours préchauffé
en RC4, il vaut −0,12 pixel entre les deux premières images. En limitant
l’avance à trois images sur le même extrait pour provoquer un retard, on
mesure −4,25 puis −3,99 et −3,97 pixels. Ce sont des mesures locales par
corrélation sur des zones texturées. Le résultat varie avec le contenu,
la cadence d’inférence et le temps de préparation du GPU.

Avec MatAnyone 2 préchauffé et la préparation asynchrone du lecteur,
549 des 767 présentations disposent d’un masque. Les sept coupes ciblées
gardent le relief dès la première image. Sur les quatre coupes protégées
pendant l’ajustement à trois ou quatre images d’avance, neuf images restent
à plat au total, avec un maximum de trois consécutives. En forçant la
préparation synchrone pour comparaison, onze images restent à plat,
dont une sur chacune de deux coupes du montage rapide. Les quatre parcours
ne montrent aucun désaccord entre sorties sur la copie plane et la reprise.
Les essais ne couvrent ni la synchronisation avec la sortie audio ni la
projection physique.

Dans le relevé CSV de la RC4, `cold` et `warm` désignent les deux passages
sans détourage. Les passages avec MatAnyone 2 sont `matte_async` pour la
préparation habituelle et `matte_sync` pour le calcul synchrone. Les colonnes
`gain_0` à `gain_5` suivent les six premières images du plan. Le compteur
des masques indique leur disponibilité sur cette fenêtre, qui peut rester
nulle après la réinitialisation de la segmentation à la coupe.

## RC3 du 12 décembre 2026 — Coupes et relief du visage

### Quand le plan change

La première image du nouveau plan peut conserver sa profondeur si le PTS de la
carte correspond à celui de la présentation à 4 ms près et si cette carte
a déjà réinitialisé son historique à la coupe. Le cache d’arrière-plan est
toujours invalidé. La copie de la source dans les deux yeux reste obligatoire
à la coupe quand ces garanties manquent et tant que la profondeur date de
l’ancien plan. Le mode de diagnostic conserve une image neutre à la coupe.

Le flot optique de la dernière image ne prend plus le plan suivant comme
référence lorsque la frontière est connue ou que l’histogramme a fortement
changé. Le calcul à une vue évite de confirmer deux fois le même changement
d’histogramme. Pour les seules alertes issues de la profondeur, une forte
corrélation des luminances, une faible variation moyenne et un histogramme
stable permettent de rester dans le plan courant. En cas d’inversion du signe
de l’ajustement, le stabilisateur réutilise la profondeur reprojetée pour une
observation. Si l’inversion se confirme, il se réinitialise. Une coupe datée
par le décodeur garde la priorité dans tous les cas.

### Visage principal et convergence automatique

Le service de profondeur analyse localement l’image RGB déjà préparée pour
DA3. Une tâche CPU ONNX Runtime peut ainsi s’exécuter pendant l’inférence GPU.
BlazeFace propose une région selon la taille, la position et la confiance.
Face Mesh reconstruit 468 points en tenant compte du roulis et du cadrage.
Les 898 triangles proviennent de la [géométrie de référence de MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj).
Les deux [modèles ONNX](https://github.com/yakhyo/mediapipe-face-mesh-onnx)
sont livrés avec leur [licence et leurs empreintes](../models/face/NOTICE.txt).
Aucun service distant ni installation Python supplémentaire ne sont nécessaires.

Le maillage suit le visage principal. Les yeux et les joues fournissent
une profondeur de référence robuste. Le moteur stabilise la profondeur relative
de chaque sommet en temps vidéo tout en conservant les coordonnées courantes.
Les variations importantes de pose et d’expression sont acceptées plus vite.
La correction s’atténue vers le pourtour et si la profondeur locale contredit
le visage. Elle intervient après le filtrage temporel de DA3, avant la
construction des contours. Le réseau de profondeur ne réapprend donc jamais
sa propre correction. Un cadrage récent peut guider un nouvel essai de
détection. Le moteur abandonne un maillage non confirmé au lieu de le figer.

La convergence automatique se rapproche du sujet par une correction bornée.
Le réglage manuel reste prioritaire. En cours de plan, l’entrée d’un nouveau
visage demande confirmation. Un saut, une coupe ou une interruption de plus
de 150 ms interrompent le suivi. En l’absence des deux modèles, le moteur
conserve la carte DA3 et sa convergence générale.

### Mesures sur RTX 4090

Les comparaisons utilisent le rendu D3D11 hors écran, le décodage HEVC,
TensorRT, la convergence automatique et une fenêtre 1920 × 1080. Les deux
extraits de coupe sont en UHD HDR PQ à 23,976 images par seconde, avec une
grille 756 × 322, une avance fixe de trois images et deux secondes d’amorçage.
Le masque MatAnyone 2 est désactivé.

| Images rendues à plat après amorçage | RC2 | RC3 |
|---|---:|---:|
| Coupe isolée, 55 images | 3 | 0 |
| Montage rapide, 167 images | 20 | 0 |

Les 222 cartes correspondaient aux PTS de présentation dans les deux versions.
Sur le montage rapide, les huit réinitialisations internes de la RC2 passent
à six, aux six points signalés par le décodeur. À titre de contrôle, en
supprimant l’avance dans deux passages de 168 images, la profondeur retardait
d’environ 125 ms. Les 27 présentations avec une carte antérieure à une coupe
ont toutes reproduit la source à plat.

Sur le gros plan de la section RC2, dix paires de vues couvrant 1,877 seconde
ont été comparées à la source. La corrélation de fenêtres de luminance de
49 × 49 pixels suit la pointe et l’arête du nez dans les deux yeux. Une
interpolation parabolique affine le maximum de corrélation. Avec la convention
x gauche moins x droit, un écart relatif positif place la pointe devant l’arête.

| Mesure locale sur ce gros plan | RC2 | RC3 |
|---|---:|---:|
| Écart médian entre la pointe et l’arête du nez | −2,774 px | +0,961 px |
| Écart type sur les dix observations | 0,70 px | 0,20 px |
| Pointe en avant de l’arête | 0/10 | 10/10 |
| Profils avec contour secondaire, œil gauche | 3/6 905 | 0/6 905 |

Sur les 58 présentations du gros plan après la coupe, le travail facial
mesuré prend 6,47 ms en médiane et 12,72 ms au 95e centile. Ces durées CPU
peuvent se superposer au travail GPU. Pendant les lectures synchrones de
textures servant à la mesure, cinq cartes ont eu une image de retard.
Le premier essai du maillage à 478 points prenait 11,40 ms en médiane contre
6,03 ms pour celui à 468 points dans les mêmes conditions. Seul celui à
468 points est inclus dans la distribution.

### Comparaison sur dix sources

Pour chaque version, le banc `tools_dev/probe_synth3d_films.py` a rejoué les
mêmes dix passages, dont huit UHD et sept HDR PQ, en mode adaptatif, avec deux secondes d’amorçage puis
six secondes de mesure par source. Les A/B utilisent le binaire RC2 sauvegardé
et le binaire RC3. Une première série a partagé la machine avec les tests
du moteur. La seconde a été lancée après leur arrêt. Le tableau distingue le
retard de la carte choisie du retard de présentation hors écran. Ce dernier
compteur compare le retour de la soumission au délai d’une image.

| Conditions et version | Cartes exactes sur 1 446 | Copies à plat | Dépassements d’une période |
|---|---:|---:|---:|
| Tests en parallèle, RC2 | 1 441 | 28 | 0 |
| Tests en parallèle, RC3 | 1 420 | 0 | 0 |
| Banc seul, RC2 | 1 425 | 28 | 3 |
| Banc seul, RC3 | 1 434 | 0 | 0 |

Sur le banc seul, les 28 copies à plat de la RC2 disposaient toutes d’une
carte au bon instant. La correction faciale de la RC3 était active sur
279 présentations. Les écarts de cadence fluctuent entre essais.
Ces compteurs ne mesurent ni la synchronisation audio ni le balayage réel de
l’écran. Les deux CSV du dossier de livraison conservent les observations
par passage et les disparités du gros plan sans inclure les films.

Ces mesures locales ne garantissent pas la justesse anatomique de tous les
visages. Les petits visages, profils extrêmes, occultations et changements de
personnage restent difficiles. Sur le montage rapide, l’ajustement facial
s’interrompt sur deux images consécutives avant de reprendre. La convergence
reste stable à cet endroit. La projection physique et une séance complète
avec son et masque humain restent à vérifier.

### Reproduire et isoler les réglages

La commande `tools_dev/probe_synth3d_films.py` accepte `--auto-convergence`.
Le rapport indique les images planes à PTS exact, les remises à zéro, les
images avec correction faciale, le nombre d’images suivies et les centiles
du coût CPU. Les compteurs de coupe du décodeur peuvent inclure l’amorçage.
L’état natif associe `face_model`, `face`, `face_lock`, `face_score`, `face_z`,
`face_ms`, `conv` et `snap_pts` à la carte sélectionnée.

Pour isoler les effets, définir une variable avant de démarrer le lecteur.

- `SYLC_SYNTH3D_FACE=0` coupe toute l’analyse faciale, convergence comprise.
- `SYLC_SYNTH3D_LEGACY_CUT=1` réactive les rampes de 300 ms et la copie
  plane à la coupe. Les améliorations du flot et de la détection restent
  actives. Pour retrouver intégralement la RC2, lancer son dossier séparé.

Le module natif de la RC3 a pour empreinte SHA-256
`bef0c28eda80c394a8dab81ebb6f617b6f67a1a24c0f44fd4122a5217fe6cf89`. Les 256 tests ciblés passent. Le contrôle
DirectML du dossier portable passe aussi. Le module du dossier portable
a conservé une convergence manuelle de 0,52 sur 79 images mesurées,
dont 54 avec correction du visage. La suite intégrale n’a pas été relancée.

## RC2 du 12 décembre 2026 — Contours obliques

La recherche inverse de chaque œil peut osciller entre deux surfaces.
Au bord d’une silhouette, le premier indice de rupture rencontré peut
être faible alors que la séparation voisine est nette. L’ancien calcul
donnait parfois trop peu de poids à cette séparation. Des fragments du
sujet réapparaissaient sur le fond et l’autre œil voyait un bord dentelé.

La passe horizontale évalue désormais la variation du déplacement entre
deux échantillons successifs. Le principe d’utiliser la déformation
horizontale pour repérer les zones délicates est inspiré de la section 3.1
de [DreamStereo](https://arxiv.org/html/2604.12270v1). Dans SyLC, le calcul
porte sur la grille de profondeur alignée. Il utilise le décalage d’un œil
après compression des valeurs extrêmes et avant protection locale.
Entre 0,55 et 1 texel de variation par texel, la contribution d’une rupture
déjà détectée augmente progressivement. Son influence décroît entre 40 %
et 80 % du rayon de recherche. Le niveau, la position et la hauteur de
la rupture la plus proche restent inchangés. Cette adaptation ne demande
aucun modèle ni passe GPU supplémentaire.

Sur une zone découverte, la chrominance 4:2:0 peut avoir conservé un peu
de la couleur du sujet. Le shader privilégie la référence de fond quand
elle est bien étayée et que le fond visible est de couleur voisine. Les
valeurs de luminance et le masque de premier plan restent indépendants
de ce mélange de chrominance.

### Mesures et limites

Sur dix images d’un même plan UHD PQ, 3 840 × 1 600, DA3 Base 756 × 322,
le contrôle suit le contour sombre du sujet sur fond clair. Il recherche
sur le côté dégagé les creux de luminance supérieurs à six niveaux sur
l’échelle 8 bits, avec remontée des deux côtés. Le dénominateur est un
nombre de lignes d’image exploitables, pas un nombre d’images.

| Comparaison de l’œil gauche | Avant | RC2 |
| --- | ---: | ---: |
| Rendu répété à profondeur identique, convergence 0,11 | 1 183 / 6 905 | 0 / 6 905 |
| Deux lectures avec inférence et convergence automatique | 1 174 / 6 905 | 3 / 6 905 |

Sur l’image signalée, les deux lectures automatiques donnent respectivement
100 et 3 lignes détectées sur 690. La séparation médiane entre les bords
des deux yeux passe de 29,1 à 29,2 pixels. Ces relectures sont indépendantes,
avec un retard de carte de 41 ms avant correction et de 0 ms après.
Le rendu à carte figée isole le changement de shader. Le contrôle
colorimétrique local sur 380 lignes d’une zone de cheveux mesure le surplus
de vert par rapport au bleu, relativement au fond voisin. Le 90e centile du
maximum par ligne passe de 27 à 6 niveaux sur la sortie SDR du moteur.

Sur quatre autres images de contrôle, le compteur de traits fins ajoutés
par `tools_dev/contour_still_check.py` donne, en cumulant les deux yeux,
1 389 → 604, 95 → 95, 797 → 797 et 1 043 → 55. Ce compteur peut aussi
réagir à des détails réels déplacés. Des contours résiduels restent possibles
quand la géométrie est très décalée de l’image, notamment dans le cas
synthétique UHD décalé de 2,25 texels de profondeur.

Sur la RTX 4090, la médiane des six séries de 150 présentations de la
même paire UHD passe de 0,615 à 0,642 ms par image. Deux essais par
version en ordre ABBA, avec trois séries chacun, utilisent une fenêtre
1920 × 1080 cachée et une relecture bloquante aux bornes. Ces durées
excluent décodage, inférence et attente du balayage de l’écran.

Le module natif de la RC2 a pour empreinte SHA-256
`bf7dade813abbfac15f672194c7d71d4ce77dbb19c4e0a7793c6414e0b1a4a79`.
Les 61 tests ciblés passent sur ce binaire, dont les régressions sur
silhouette oblique inversée en 8 et 10 bits, la chrominance, les empreintes
des shaders et la synchronisation de l’export. Le contrôle de profondeur
DirectML du dossier portable passe aussi. La suite intégrale et la campagne
sur dix films n’ont pas été répétées pour cette révision.

Les mesures de la campagne initiale ci-dessous concernent la première
candidate. La RC2 conserve les réglages et la version de fichier 5.6.0.

## Campagne de validation 5.6.0

Sur Windows x64, le module de développement et la version portable emploient
le même binaire. L’empreinte SHA-256 du module est
`a24eff558284952e8382adfa04052b19a435dde7d6639ab941cff4370bea1b66`.
L’avertissement de liaison LNK4098 venait de la directive LIBCMT de
`cuda.lib`. Le moteur de flux optique charge désormais les fonctions du
pilote sur demande. Le module ne lie plus cette bibliothèque.

La suite complète initiale a donné 2 451 succès et une omission, le modèle
à trois vues étant installé ailleurs. Après ajout des deux tests de
régression et localisation du modèle, la collecte contient 2 454 tests.
Les 55 tests ciblés sur le binaire final sont passés, y compris le modèle
à trois vues, les promotions des textures et le changement de modèle.
La suite entière n’a pas été rejouée sur ce dernier binaire.

Les premières mesures, y compris les trois minutes en UHD HDR, précèdent
la correction de la transition entre modèles. La comparaison finale
sur les dix films, sa répétition sur R3 et l’essai temporel ont été
réalisés avec le module de la distribution. R1 à R6 et V7 à V10 identifient
les sources sans publier leur nom. Les essais Comfort et d’endurance
emploient un autre passage de R2 et de R6 respectivement.

### Lecture sur dix films

La campagne utilise une RTX 4090, D3D11VA, DA3 Base 756 × 322 ou 756 × 406
sous TensorRT et une fenêtre cachée avec une surface de 1920 × 1080.
Les dix extraits durent chacun huit secondes après deux secondes de mise
en régime. Ils couvrent deux sources HD et huit UHD, dont sept HDR PQ.
Les quatre derniers films ont été réservés à la validation. Le remplissage
temporel est actif et le masque humain est évalué séparément.

| Mesure | Six premiers films | Quatre films réservés | Total |
| --- | ---: | ---: | ---: |
| Images | 1 160 | 768 | 1 928 |
| PTS image et profondeur identiques | 1 148 | 764 | 1 912 |
| Cartes absentes ou futures | 0 | 0 | 0 |
| Textures anticipées réutilisées | 1 160 | 768 | 1 928 |
| Fins de soumission au-delà de la période vidéo | 2 | 0 | 2 |
| Coupes signalées, mise en régime comprise | 12 | 4 | 16 |

Les compteurs de PTS incluent les copies 2D décidées par les mécanismes
de protection. Les 55 copies à disparité nulle ont bien un PTS. La durée
médiane de soumission, calculée comme la médiane des dix médianes par film,
est de 3,62 ms. Cette durée inclut le transfert, les commandes de rendu et
le retour de Present(0). La mesure ne donne ni le temps de calcul complet du
GPU ni l’écart audio-vidéo. Le test utilise le décodeur et le moteur du
lecteur avec une horloge pilotée par les PTS. Il n’ouvre ni la piste audio
ni une sortie physique. Les tests de non-régression tournaient aussi sur le PC.

Lors du premier passage comparatif sur les six films, la synthèse restait
à pleine résolution et la dernière passe d’affichage utilisait une fenêtre
de 32 × 32. Avec trois images d’avance, la médiane des médianes de soumission
passait de 4,56 à 2,80 ms avec réemploi des textures. La compilation et les
autres tests ont fortement perturbé les mesures de temps de la série suivante.
La série en 1920 × 1080 ci-dessus a été réalisée après la compilation.
Les temps de soumission des deux séries ne sont pas directement comparables.

### Comparaison finale sur les mêmes dix films

Les deux variantes du binaire final lisent le même passage. L’ordre
est inversé d’un film à l’autre. La variante fixe anticipe de trois
images et téléverse une seconde fois les plans avant présentation.
La variante adaptative peut modifier cette avance et réutiliser les plans.
La surface finale reste en 1920 × 1080. Les deux variantes incluent
les autres changements du moteur. Cette comparaison ne mesure donc pas
l’écart entre deux versions du lecteur.

| Mesure sur les dix films | Avance fixe, double envoi | Avance adaptative et réemploi |
| --- | ---: | ---: |
| Images | 1 928 | 1 928 |
| Médiane des médianes de soumission par film | 4,980 ms | 3,358 ms |
| Images avec PTS exact | 1 918 | 1 863 |
| Cartes absentes ou futures | 0 | 0 |
| Coupes sans protection observées | 0 | 0 |
| Copies à plat | 55 | 55 |
| Fins de soumission au-delà de la période | 8 | 66 |

La médiane de soumission baisse sur les dix films, de 32,6 % pour la
médiane des médianes. L’avance est restée à trois images sur les deux
séries TensorRT. La différence de travail vient ici du réemploi des
textures, effectif sur les 1 928 images. Sur les quatre films réservés,
les médianes de soumission passent de 5,455 à 3,358 ms. Les PTS exacts
passent de 766 à 764 sur 768, sans dépassement de période dans les deux cas.

Les 66 dépassements de la variante adaptative sont concentrés sur
l’extrait R3, pendant la fin de la compilation séparée sans CUDA. Le
95e centile du temps de décodage et soumission atteint 42,29 ms pour une
période de 41,71 ms. L’origine exacte de ce ralentissement reste incertaine.
Les huit dépassements en mode fixe se situent sur R5.

Sur la répétition de R3 dans l’ordre inverse, une fois la compilation
terminée, la variante adaptative a retrouvé 192 PTS exacts sur 192
avec une médiane de soumission de 2,642 ms. La variante fixe en a obtenu
191 avec 4,020 ms. Aucun dépassement de période n’a été observé sur cette
répétition. Elle est enregistrée séparément dans le CSV. Le gain de
soumission est reproductible sur cet extrait. La cadence de présentation
sur un écran réel reste à vérifier.

### Lecture continue en UHD HDR

Sur un autre passage du sixième film, le banc a lu trois minutes en
3840 × 2160, PQ, P010 et 24 images par seconde, avec le même affichage
hors écran 1920 × 1080. Les 4 320 images mesurées disposaient d’une carte
et 4 311 avaient le PTS exact. Sur les 38 coupes signalées, aucune image
ne conservait de carte antérieure à la coupe. Le moteur a utilisé une copie
à plat pour 135 images. Une soumission a terminé plus d’une période après
son échéance. Le 95e centile du temps cumulé de décodage et de soumission
était de 36,22 ms pour un budget de 41,67 ms.

Les 63 relevés de mémoire toutes les trois secondes sont des valeurs NVML
globales, entre 5 781 et 10 125 Mio. Les tests tournaient aussi sur le GPU.
Il serait trompeur d’attribuer cette plage au seul lecteur. Les trois minutes
ne suffisent pas à exclure une fuite sur la durée d’un long métrage.

### DirectML et masques humains

Le module compilé séparément avec la détection du SDK CUDA désactivée
indique `NVOF_CUDA_AVAILABLE=False`. Il passe le contrôle de profondeur
DirectML sur le modèle DA3 Small 518 × 210. L’exécutable portable passe
aussi ce contrôle avec ONNX Runtime 1.24.4 et les mêmes valeurs de
référence, 1,2115 sur le sujet et 1,0046 sur le ciel. Le modèle a été
fourni au test depuis une installation locale.

Sur l’extrait HD de 384 images sous DirectML, le réglage automatique a porté
l’avance de trois à cinq images. Il y a eu 224 correspondances exactes contre
60 avec avance fixe. Le retard médian passe de 42 à 0 ms. Le 95e centile
reste à 84 ms et le 99e passe de 84 à 125 ms. Les deux images dont la carte
était antérieure à une coupe ont été présentées à plat. Ce test utilise
DirectML sur la carte NVIDIA. La compatibilité matérielle avec d’autres
constructeurs reste à vérifier.

En mode Comfort manuel, quatre lectures de 168 images du même passage,
dans l’ordre fixe, adaptatif, adaptatif, fixe, ont sollicité le vrai
service MatAnyone2 après échauffement. Les deux passages adaptatifs
totalisent 204 demandes et 189 sorties, contre 299 demandes et 216 sorties
à cadence fixe. La génération des masques est asynchrone. Les quatre
lectures disposent d’un masque sur 165 images, avec un âge médian de 125 ms
et un 95e centile de 167 ms. Cela mesure la disponibilité du masque,
sans établir une égalité visuelle des contours.

Avec le rendu 1920 × 1080 actif, un passage de sept secondes après
18 secondes de mise en régime a sollicité le pont Comfort et ses masques
réels. Sur les 168 images mesurées, 94 ont reçu le mode contour, 56 le
mode protection et 18 aucun masque. La profondeur était exacte sur 165
images. Douze soumissions ont dépassé la période vidéo. Le 95e centile du
temps de décodage et soumission atteint 40,86 ms. En parallèle d’autres
calculs GPU, seuls sept masques de protection ont été employés sur 168 images.
La cadence adaptative réduit la demande du service. Le coût du traitement
complet avec masque reste un point de vigilance.

### Partage sur plusieurs périphériques

Sur le banc de partage hors écran, les moyennes des deux séries de
120 images par mode valent 1,212 ms en local et 1,066 ms en partage
pour deux sorties. Pour trois sorties elles valent 1,959 et 1,761 ms.
La première série à trois sorties partagées atteint 4,112 ms au 95e
centile, contre 1,817 ms à la seconde. La dispersion invite à la prudence.
Le banc utilise un contenu fixe, vérifie les six plans et ne mesure
ni le décodage ni la phase de présentation des écrans.

### DA3 temporel et changement de modèle

Une première transition entre deux modèles de même grille, suivie d’un
retour en arrière, avait produit 288 images sans carte admissible. Deux
services différents pouvaient avoir le même numéro de génération et le
lecteur reprenait une copie GPU lancée par le précédent service. Le
détachement invalide maintenant la génération locale avant toute nouvelle
soumission. Le banc échoue explicitement si aucune carte n’est utilisable.

Après correction, sur le même extrait HD en 756 × 756 sous TensorRT,
chaque modèle a livré une carte admissible sur les 288 images après
quatre secondes de mise en régime. Le PTS était exact sur 139 images à
une vue et 183 à trois vues. Le 95e centile de l’écart vaut respectivement
83 et 83,65 ms, le 99e vaut 89,33 et 125 ms. Les trois coupes de chaque
passage ont été protégées. Le résultat ne mesure pas la cohérence visuelle
du relief dans le temps. Le modèle à trois vues reste expérimental,
sans activation par défaut ni inclusion dans la distribution.

### Sorties, relief et export

- Sur une livraison commune à une surface Frame Packing 1920 × 2205 et
  deux surfaces 1920 × 1080, les trois moteurs D3D11 ont retenu les mêmes
  horodatages sur 120 images consécutives. Les 120 comparaisons de plans
  effectuées sur dix images sont identiques. La source a été décodée en
  1920 × 800. L’électronique des projecteurs et le verrouillage de phase
  entre écrans ne sont pas couverts.
- La comparaison avec une source MVC native couvre six passages. Trois
  donnent 63 images communes avec un budget natif d’au moins 0,3 % de la
  largeur et une corrélation définie dans les deux configurations. La force
  vaut 3 %, la convergence 0,62 et la protection est locale. La médiane
  de la corrélation de rang passe de −0,0103 à −0,0382 avec modelé et
  fenêtre activés ensemble. La médiane des différences appariées est de
  +0,0004. Ce sont deux statistiques différentes. Sur le passage de
  15 images, la corrélation progresse de 0,436 à 0,444. Sur les deux
  passages de 24 images, elle reste proche de zéro. Les budgets médians
  de disparité valent 1,413 % en MVC, 2,148 % sans les options et 2,083 %
  avec les deux options. Les percentiles 2 et 98 sont calculés sur la
  zone où les deux appariements sont valides. Cette zone peut changer
  entre configurations, d’où deux colonnes de référence dans le CSV.
  Augmenter simplement la force ne corrigerait pas
  le classement des plans en profondeur. Les deux options restent
  désactivées par défaut. Une deuxième source et une évaluation visuelle
  sont nécessaires avant de généraliser ces résultats.
- Deux exports MV-HEVC réouverts avec le décodeur du lecteur ont livré
  25 paires SDR 1920 × 800 et 11 paires HDR PQ 3840 × 1596 en 10 bits.
  Le PSNR moyen de la luminance de chaque œil par rapport aux plans avant
  compression vaut respectivement 45,15 et 45,41 dB en SDR, 53,12 et
  53,11 dB en HDR. Les écarts de PTS successifs sont de 41 ou 42 ms.
  Le contrôle compare les deux côtés de l’encodage. Il ne prouve pas une
  identité pixel à pixel avec la lecture en direct.

### Reproduire le banc de lecture

Créer un fichier JSON privé avec une entrée par extrait HEVC. Remplacer
le chemin de démonstration par un fichier local et choisir la grille du
modèle installé. Le banc n’écrit que des mesures dans un nouveau fichier.

```json
[{"path":"D:/media/example.mkv","start_s":120,"fps":23.976023976,"grid_h":322}]
```

```powershell
.\.venv\Scripts\python.exe -B tools_dev/probe_synth3d_films.py films.json --seconds 8 --modes fixed,cached,adaptive --output mesures.jsonl
```

Le mode `fixed` donne trois images d’avance sans cache. `cached` ajoute
la réutilisation et `adaptive` active aussi la régulation. `zero` désactive
l’avance. L’option `--ort-dir runtime` sélectionne le runtime DirectML fourni.
Le banc conserve les mesures dans l’ordre médiane, 95e et 99e centiles.
L’option `--matte --warmup 18` utilise le service MatAnyone2 local en
mode Comfort manuel sans remplissage temporel. Pour comparer une et trois
vues, dupliquer l’entrée de l’extrait avec `grid_h` à 756 et renseigner le
champ `model` de la seconde entrée avec le chemin du graphe temporel.
Utiliser `--modes adaptive --warmup 4 --seconds 12`. La variable
`SYLC_TEST_DA3_T3` indique l’emplacement du même graphe au test d’intégration.

## Bancs initiaux avant la campagne sur films

Les chiffres ci-dessous datent de la première itération du 12 décembre.
Ces bancs synthétiques utilisaient une surface finale de 32 × 32. Les plans
de synthèse étaient calculés en pleine résolution. Le banc actuel demande
des surfaces de 1280 × 720 pour le défilement et de 640 × 360 pour le partage.

### Partage des six plans avant la révision des barrières D3D11

La seconde commande conserve une source 3840 × 1600 et une carte 756 × 322
fixes sur des moteurs D3D11 distincts. Chaque série comprend 10 images de
chauffe et 120 images mesurées. Le banc exécute deux séries par mode dans
l’ordre local, partagé, partagé, local. Il attend les copies GPU aux limites
des séries et vérifie l’égalité des six plans entre sorties.

| Sorties | Rendu local par image | Rendu partagé par image | Réduction du temps moyen |
| --- | ---: | ---: | ---: |
| 2 | 1,144 ms | 0,844 ms | 26 % |
| 3 | 1,833 ms | 1,177 ms | 36 % |

Ces chiffres décrivent le débit du rendu en continu, sans décodage, nouvelle
inférence, téléversement de chaque image, masque humain ni attente de la
synchronisation verticale. Un essai distinct avec relecture bloquante d’un
plan par sortie à chaque image n’a montré aucun gain stable à trois sorties.
L’export et les outils de capture peuvent donc présenter un profil différent.

### Exactitude des pixels

Sur quatre images de travail à 3840 × 1600, le calcul accéléré et la double
recherche complète produisent les mêmes six plans. Le budget nul reproduit
les deux yeux à l’identique de la source. Une scène synthétique à rayures
et obstacle mobile vérifie la récupération de texture. Une seconde vérifie
le refus d’un historique et d’une image future de couleur incompatible.

### Contrôle en projection

Pour une validation perceptuelle, conserver le même écran, le même préréglage
et la même source pendant chaque comparaison. Essayer un panoramique latéral,
des cheveux sur un fond texturé, une coupe franche et une entrée de personnage
par le bord. Vérifier la stabilité des contours, la continuité du volume et le
confort aux bords en activant chaque option séparément. Les mesures hors écran
ne permettent pas de conclure sur ces préférences ni sur la cadence d’une
séance complète en UHD HDR avec masque humain.
