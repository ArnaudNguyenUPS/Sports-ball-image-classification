---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "56952047c4310bf0c313ca44bb5af720", "grade": false, "grade_id": "cell-883bbb5e1919ca1e", "locked": true, "schema_version": 3, "solution": false, "task": false}, "slideshow": {"slide_type": ""}, "tags": []}

# Analyse de données

:::{admonition} Consignes
:class: dropdown

Vous documenterez votre analyse de données dans cette feuille. Nous
vous fournissons seulement l'ossature. À vous de piocher dans les
feuilles et TPs précédents les éléments que vous souhaiterez
réutiliser et adapter pour composer votre propre analyse!

:::

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "07b6f7ec89dbe99e092902adb7ff9cc8", "grade": false, "grade_id": "cell-e15fdd0116a9b9e2", "locked": true, "schema_version": 3, "solution": false, "task": false}}

## Import des bibliothèques

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "96489bd4f670f5daa152f95fa18ce301", "grade": false, "grade_id": "cell-406ad2a159064cfa", "locked": true, "schema_version": 3, "solution": false, "task": false}}

On commence par importer les bibliothèques dont nous aurons besoin.

:::{admonition} Consignes
:class: dropdown

Inspirez vous des précédentes feuilles. N'oubliez pas d'importer
`utilities` et `intro_science_donnees`.

:::

```{code-cell} ipython3
---
deletable: false
nbgrader:
  cell_type: code
  checksum: 8e6a7da13b6e1d41caa1c33a8c0104e5
  grade: false
  grade_id: cell-76e64ee7bcb96bb5
  locked: false
  schema_version: 3
  solution: true
  task: false
---
# Automatically reload code when changes are made
%load_ext autoreload
%autoreload 2
import os
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
%matplotlib inline
import scipy
from scipy import signal
import pandas as pd
import seaborn as sns
from glob import glob as ls
import sys
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score as sklearn_metric
from matplotlib.offsetbox import OffsetImage, AnnotationBbox 
from sklearn.linear_model import Perceptron
from sklearn.neighbors import RadiusNeighborsClassifier
from utilities import *
from intro_science_donnees import data
from intro_science_donnees import *
```

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "e319f7fbbc65f7368fd94b546edb9e34", "grade": false, "grade_id": "cell-6ec03d05a4e1c693", "locked": true, "schema_version": 3, "solution": false, "task": false}}

## Chargement des images

:::{admonition} Consignes
:class: dropdown

- Chargez vos images recentrées et réduites.
- Affichez les.

:::

```{code-cell} ipython3
---
deletable: false
nbgrader:
  cell_type: code
  checksum: a842cb19c2f315d9a183cf8a17bd295f
  grade: false
  grade_id: cell-211e275ccc954714
  locked: false
  schema_version: 3
  solution: true
  task: false
---
dataset_dir = os.path.join("~/IntroScienceDonnees/Semaine7", 'data')
images = load_images("data", "*.jpg")
image_grid(images, titles = images.index)
```

```{code-cell} ipython3
#Conversion des images noirs et blanches en RGB
images[4]=images[4].convert("RGB")
print(images[4])
```

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "0e4e77fedcf1d467c6139e4c44ff1e5e", "grade": false, "grade_id": "cell-e723e3fb5001bd97", "locked": true, "schema_version": 3, "solution": false, "task": false}}

## Prétraitement : extraction des attributs

:::{admonition} Consignes
:class: dropdown

- Choisissez entre des attributs ad-hoc ou obtenus via une ACP depuis
  les données brutes (représentation en pixel).
- N'oubliez pas de normaliser votre table une fois les traitements
  effectués.
  
:::

```{code-cell} ipython3
def perso_foreground_filter(img: Image.Image, crop_size: int = 40):
    new_img = img.copy()
    M = np.array(new_img)
    cropped_img = [new_img.crop((0,0,32,32)),new_img.crop((0,new_img.size[0]-crop_size,crop_size,new_img.size[0])),new_img.crop((new_img.size[1]-crop_size,new_img.size[0]-crop_size,new_img.size[1],new_img.size[0])),new_img.crop((new_img.size[1]-crop_size,0,new_img.size[1],crop_size))]
    for crop in cropped_img :
        M_cropped = np.array(crop)
        l_cropped_1 = np.array([ M_cropped[i,j,0] for j in range(crop.size[1]) for i in range(crop.size[0]) ]) 
        l_cropped_2 = np.array([ M_cropped[i,j,1] for j in range(crop.size[1]) for i in range(crop.size[0]) ]) 
        l_cropped_3 = np.array([ M_cropped[i,j,2] for j in range(crop.size[1]) for i in range(crop.size[0]) ]) 
        #assert type(l_cropped_1)==type(M), "type array"
        avg_color = np.array([l_cropped_1.mean(),l_cropped_2.mean(),l_cropped_3.mean()])
        for i in range(img.size[0]):
            for j in range(img.size[1]):
                if abs(M[i,j,0]-avg_color[0])< 40 and (abs(M[i,j,1]-avg_color[1])< 40 and abs(M[i,j,2]-avg_color[2])< 40) :
                    M[i,j,:3] = np.array([255,255,255])
    return Image.fromarray(M).convert("L")

def noir_blanc(img : Image.Image):
    M=np.array(img)
    for i in range(img.size[0]):
        for j in range(img.size[1]):
            if abs(M[i,j]-285)<M[i,j]:
                M[i,j]=True
            else :
                M[i,j]=False
    return Image.fromarray(M)

def my_foreground_filter(img : Image.Image):
    return scipy.ndimage.gaussian_filter(noir_blanc(perso_foreground_filter(img)),sigma=.2)
```

```{code-cell} ipython3
l_image=[ my_foreground_filter(img) for img in images ]
#l_image=[ noir_blanc(perso_foreground_filter(img)) for img in images ]
image_grid(l_image)
```

```{code-cell} ipython3
def centre_liste(img :Image.Image):
    foreground = my_foreground_filter(img)
    coordinates = np.argwhere(foreground)
    M = np.array(my_foreground_filter(img))
    y_coords, x_coords = np.where(M)  

    center_x = np.mean(x_coords)
    center_y = np.mean(y_coords)
    center=[int(center_x),int(center_y)]
    return center

def centre(img :Image.Image):
    foreground = my_foreground_filter(img)
    coordinates = np.argwhere(foreground)
    M = np.array(my_foreground_filter(img))
    y_coords, x_coords = np.where(M)  

    center_x = np.mean(x_coords)
    center_y = np.mean(y_coords)
    center=[int(center_x),int(center_y)]
    return center
```

```{code-cell} ipython3
l_centre = [ centre_liste(img) for img in images ]
l_centre[2][1]=190 # centre pas correcte, pour pas se pénaliser d'une image en moins on corrige la hauteur du centre
for i in range(len(l_centre)):
    l_centre[i]=tuple(l_centre[i])
l_centre
```

```{code-cell} ipython3
l_img_centre=[]
for i in range(len(images)) :
    img=images[i]
    M=np.array(my_foreground_filter(img))
    for j in range(img.size[0]):
        assert(img.size[0]==img.size[1]), "pas meme taille"
        M[l_centre[i][1],j]=False
        M[j,l_centre[i][0]]=False
    l_img_centre.append(Image.fromarray(M))
image_grid(l_img_centre)
```

```{code-cell} ipython3
def rayon( arr : np.array , centre : tuple):
    """ centre (x,y) """
    M=arr
    for i in range(img.size[1]):
        if M[img.size[0]-1-i,centre[0]]==False:
            return img.size[0]-1-i - centre[1]


def ballon_couleur(img : Image.Image, centre : tuple):
    """ img une image RGB """
    M = np.array(img)
    r = rayon(np.array(my_foreground_filter(img)),centre)
    for i in range(img.size[1]):
        for j in range(img.size[0]):
            if (j - centre[0])**2 + (i - centre[1])**2 > (r - 20 )**2 :
                M[i,j,:3] = [255,255,255]
    return Image.fromarray(M)


def ballon_noir_blanc(img : Image.Image, centre : tuple):
    """ img une image RGB """
    new_img=my_foreground_filter(img)
    M = np.array(new_img)
    r = rayon(M,centre)
    for i in range(img.size[1]):
        for j in range(img.size[0]):
            if (j - centre[0])**2 + (i - centre[1])**2 > (r - 20)**2 :
                M[i,j] = True
    return Image.fromarray(M)
```

```{code-cell} ipython3
l_final_couleur = [ ballon_couleur(images[i], l_centre[i]) for i in range(len(images)) ]
image_grid(l_final_couleur)
```

```{code-cell} ipython3
l_final_noir_blanc = [ ballon_noir_blanc(images[i], l_centre[i]) for i in range(len(images)) ]
image_grid(l_final_noir_blanc)
```

```{code-cell} ipython3
def liste_points_rayon( img : Image.Image, centre : tuple ):
    M=np.array(img)
    l_result=[]
    r = rayon(np.array(my_foreground_filter(img)),centre)
    for i in range(img.size[1]):
        for j in range(img.size[0]):
            if (j - centre[0])**2 + (i - centre[1])**2 <= (r - 10 )**2 :
                l_result.append((i,j))
    return l_result

def clair_sombre_affichage(img : Image.Image, liste_points ):
    M=np.array(img)
    assert M[0,0]==True, "Image en couleur fournie, Image en noir et blanc attendu"
    compteur=[0,0]
    for point in liste_points :
        if M[point[0],point[1]]==True :
            compteur[0]+=1
        else :
            compteur[1]+=1
    if compteur[0] > compteur[1] :
        return img
    else :
        return Image.fromarray(~M)

def clair_sombre(img : Image.Image, liste_points ):
    M=np.array(img)
    assert M[0,0]==True, "Image en couleur fournie, Image en noir et blanc attendu"
    compteur=[0,0]
    for point in liste_points :
        if M[point[0],point[1]]==True :
            compteur[0]+=1
        else :
            compteur[1]+=1
    if compteur[0] > compteur[1] :
        return 0
    else :
        return 1    
```

```{code-cell} ipython3
l_clair_sombre = [clair_sombre_affichage(l_final_noir_blanc[i],liste_points_rayon(images[i],l_centre[i])) for i in range(len(images))]
image_grid(l_clair_sombre)
```

```{code-cell} ipython3
l_gris = [img.convert("L") for img in l_final_couleur]
image_grid(l_gris)
```

```{code-cell} ipython3
def plus_fonce(img : Image.Image, liste_points):
    M=np.array(img)
    const=256
    for point in liste_points:
        if M[point[0],point[1]] < const :
            const =  M[point[0],point[1]]
    return const


def plus_clair(img : Image.Image, liste_points):
    M=np.array(img)
    const=-1
    for point in liste_points:
        if M[point[0],point[1]] > const :
            const =  M[point[0],point[1]]
    return const


def clair_sombre_gris(img : Image.Image, liste_points ):
    M=np.array(img)
    compteur=[0,0]
    noir = plus_fonce(img, liste_points)
    blanc = plus_clair(img, liste_points)
    for point in liste_points :
        if abs(int(M[point[0],point[1]]) - blanc) < abs(int(M[point[0],point[1]]) - noir):
            compteur[0]+=1
        else :
            compteur[1]+=1
    if compteur[0] > compteur[1] :
        return 0
    else :
        return 1


def distinct( img : Image.Image , liste_points : list ):
    new_img = img.convert("L")
    clair_sombre = clair_sombre_gris(new_img, liste_points )
    M=np.array(new_img)
    nb_pixels=0
    if clair_sombre==0 :
        noir = plus_fonce(new_img, liste_points)
        for point in liste_points :
            if abs(int(M[point[0],point[1]]) - noir) < 1 :
                nb_pixels+=1
        return (nb_pixels/len(liste_points))*100000
    else :
        blanc = plus_clair(new_img, liste_points)
        for point in liste_points :
            if abs(int(M[point[0],point[1]]) - blanc) < 1 :
                nb_pixels+=1
        return (nb_pixels/len(liste_points))*100000
```

```{code-cell} ipython3
image_grid(l_final_couleur,titles=["{0:.2f}".format(distinct(images[i],liste_points_rayon(images[i],l_centre[i]))) for i in range(len(images))])
```

```{code-cell} ipython3
image_grid(l_final_couleur,titles=["{0:.2f}".format(clair_sombre_gris(images[i].convert("L"), liste_points_rayon(images[i],l_centre[i]) ) ) for i in range(len(images))])
```

```{code-cell} ipython3
def nb_color(img : Image.Image, liste_points, ecart=20):
    M=np.array(img)
    l_color=[]
    compteur=0
    for point in liste_points :
        xy= list(M[point[0], point[1], :3].astype(int))
        if len(l_color)==0:
            l_color.append(xy)
        compteur+=1
        if compteur%4==0 :
                compteur_2=0
                for i in range(len(l_color)):
                    r = abs(int(xy[0]) - int(l_color[i][0]))
                    g = abs(int(xy[1]) - int(l_color[i][1]))
                    b = abs(int(xy[2]) - int(l_color[i][2]))
                    if r > ecart and ( g > ecart and b > ecart): 
                        compteur_2+=1
                if compteur_2==len(l_color):
                    l_color.append(xy)
    return len(l_color)
```

```{code-cell} ipython3
image_grid(l_final_couleur,titles=["{0:.2f}".format(nb_color_2(images[i], liste_points_rayon(images[i],l_centre[i]) ) ) for i in range(len(images))])
```

```{code-cell} ipython3
images_a=["a." + str(i) +".jpg" for i in range(10)]
images_b=["b." + str(i) +".jpg" for i in range(10)]
images_names=images_a + images_b 
df_attributs = pd.DataFrame(index=images_names)
df_attributs['distinct'] = [distinct(images[i],liste_points_rayon(images[i],l_centre[i])) for i in range(len(images))]
df_attributs['nb_color'] = [nb_color(images[i],liste_points_rayon(images[i],l_centre[i])) for i in range(len(images))]
df_attributs['class'] = df_attributs.index.map(lambda name: 1 if name[0] == 'a' else -1)
df_attributs
```

```{code-cell} ipython3

```

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "0b04fc60580d53165e039ab88751a746", "grade": false, "grade_id": "cell-a69bb602ef2221a4", "locked": true, "schema_version": 3, "solution": false, "task": false}}

## Sauvegarde intermédiaire

```{code-cell} ipython3

```

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "35a89b8dc927e0dd763e9cdf592c4bdf", "grade": false, "grade_id": "cell-8cb1846130b9cfe2", "locked": true, "schema_version": 3, "solution": false, "task": false}}

:::{admonition} Consignes
:class: dropdown

Une fois que vous êtes satisfaits des attributs obtenus, faites en une
sauvegarde intermédiaire.

:::

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "b11c92757f734a72bf65f47b9513ca5f", "grade": false, "grade_id": "cell-4576e2c2723b724d", "locked": true, "schema_version": 3, "solution": false, "task": false}}

## Visualisation des données

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "ba2beca9ed69fdecbf145787bb70f7af", "grade": false, "grade_id": "cell-2a67648ea9c07906", "locked": true, "schema_version": 3, "solution": false, "task": false}}

:::{admonition} Consignes
:class: dropdown

Visualisez les attributs et leur corrélation. Mettez en œuvre les
formes que vous jugerez les plus pertinentes (carte thermique, ...).

:::

```{code-cell} ipython3
#On standadise
dfstd = (df_attributs-df_attributs.mean())/ df_attributs.std()
dfstd['class'] = df_attributs['class']
dfstd
```

```{code-cell} ipython3
dfstd.style.background_gradient(cmap='coolwarm')
```

```{code-cell} ipython3
dfstd_corr= dfstd.corr(numeric_only=True)
dfstd_corr.style.background_gradient(cmap='coolwarm', axis=None)
```

```{code-cell} ipython3
sns.pairplot(dfstd[['distinct','nb_color']])
```

+++ {"deletable": false, "editable": false, "nbgrader": {"cell_type": "markdown", "checksum": "fed3b57a555c863751f511011266a6de", "grade": false, "grade_id": "cell-c103279002f68467", "locked": true, "schema_version": 3, "solution": false, "task": false}}

## Performance 

:::{admonition} Consignes
:class: dropdown

- Choisissez un ou plusieurs classificateurs et calculez leur
  performances.
- Comparez les performances selon les attributs utilisés (ad-hoc,
  ...).
- Si vous le souhaitez, vous pouvez aussi:
    - comparer un ou plusieurs classificateurs
	- comparer les performances selon le nombre de colonnes (pixels ou
      attributs) considérées.

:::

```{code-cell} ipython3
X = dfstd[['distinct','nb_color']]
Y = dfstd['class']
```

```{code-cell} ipython3
#Fonction du projet 1

def split_data(X, Y, verbose=True, seed=0):
    """Make a 50/50 training/test data split (stratified).
    Return the indices of the split train_idx and test_idx."""
    SSS = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    ((train_index, test_index),) = SSS.split(X, Y)
    if verbose:
        print("TRAIN:", train_index, "TEST:", test_index)
    return (train_index, test_index)
```

```{code-cell} ipython3
train_index, test_index = split_data(X, Y, seed=0)
Xtrain = X.iloc[train_index]
Xtest = X.iloc[test_index]
Ytrain = Y.iloc[train_index]
Ytest = Y.iloc[test_index]
```

```{code-cell} ipython3
#Image qui serviront à entrainer le modèle
image_grid(images.iloc[train_index], titles=train_index)
```

```{code-cell} ipython3
#image qui serviront à tester et évaluer la performance
image_grid(images.iloc[test_index], titles=test_index)
```

```{code-cell} ipython3
#Fonction du projet 1

def make_scatter_plot(
    df,
    images,
    train_index=[],
    test_index=[],
    filter=None,
    predicted_labels=[],
    show_diag=False,
    axis="normal",
    feat=None,
    theta=None,
) -> Figure:
    """This scatter plot function allows us to show the images.

    predicted_labels can either be:
                    - None (queries shown as question marks)
                    - a vector of +-1 predicted values
                    - the string "GroundTruth" (to display the test images).
    Other optional arguments:
            show_diag: add diagonal dashed line if True.
            feat and theta: add horizontal or vertical line at position theta
            axis: make axes identical if 'square'."""
    fruit = np.array(["B", "A"])

    fig = Figure(figsize=(75, 75))
    ax = fig.add_subplot()

    nsample, nfeat = df.shape
    if len(train_index) == 0:
        train_index = range(nsample)
    # Plot training examples
    x = df.iloc[train_index, 0]
    y = df.iloc[train_index, 1]
    f = images.iloc[train_index]
    ax.scatter(x, y, s=750, marker="o", c="w")

    for x0, y0, img in zip(x, y, f):
        ab = AnnotationBbox(OffsetImage(img), (x0, y0), frameon=False)
        ax.add_artist(ab)

    # Plot test examples
    x = df.iloc[test_index, 0]
    y = df.iloc[test_index, 1]

    if isinstance(predicted_labels, str) and predicted_labels == "GroundTruth":
        f = images.iloc[test_index]
        ax.scatter(x, y, s=500, marker="s", color="c")
        for x0, y0, img in zip(x, y, f):
            ab = AnnotationBbox(OffsetImage(img), (x0, y0), frameon=False)
            ax.add_artist(ab)

    elif (len(predicted_labels) > 0 and not
            (predicted_labels == "GroundTruth").all()):
        label = (predicted_labels + 1) / 2
        ax.scatter(x, y, s=250, marker="s", color="c")
        for x0, y0, lbl in zip(x, y, label):
            ax.text(
                x0 - 0.03,
                y0 - 0.03,
                fruit[int(lbl)],
                color="w",
                fontsize=12,
                weight="bold",
            )

    else:  # Plot UNLABELED test examples
        f = images[test_index]
        ax.scatter(x, y, s=250, marker="s", c="c")
        ax.scatter(x, y, s=100, marker="$?$", c="w")

    if axis == "square":
        ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_xlabel(f"$x_1$ = {df.columns[0]}")
    ax.set_ylabel(f"$x_2$ = {df.columns[1]}")

    # Add line on the diagonal
    if show_diag:
        ax.plot([-3, 3], [-3, 3], "k--")

    # Add separating line along one of the axes
    if theta is not None:
        if feat == 0:  # vertical line
            ax.plot([theta, theta], [-3, 3], "k--")
        else:  # horizontal line
            ax.plot([-3, 3], [theta, theta], "k--")

    return fig


def transparent_background_filter(
    img: Union[Image.Image, np.ndarray], theta: int = 10
) -> Image.Image:
    """Create a cropped image with transparent background."""
    F = foreground_filter(img, theta=theta)
    M = np.array(img)
    N = np.zeros([M.shape[0], M.shape[1], 4], dtype=M.dtype)
    N[:, :, :3] = M[:, :, :3]
    N[:, :, 3] = F * 255
    return Image.fromarray(N)
```

```{code-cell} ipython3
make_scatter_plot(dfstd[['distinct','nb_color']], images, train_index, test_index, axis='square')
```

Au vu de nos valeurs et de la répartition de nos images ci-dessus, ce qui nous vient à l'idée pour une bonne classification est soit un classificateur KNN avec 1,2,3 voisins ou alors une fenêtre de Parzen.

On va néanmoins aussi essayer avec le classificateur Perceptron.

```{code-cell} ipython3
#Fonction projet 1

def error_rate(solutions: pd.Series, predictions: pd.Series) -> Any:
    """
    Return the error rate between two vectors.
    """
    return len([ predictions[i] for i in range(len(predictions)) if solutions[i]!=predictions[i]])/len(solutions)
```

```{code-cell} ipython3
#classifier = Perceptron(tol=1e-3, random_state=2, shuffle=True, max_iter=100)
#classifier = RadiusNeighborsClassifier(radius=10)
#classifier = KNeighborsClassifier(n_neighbors=1)
#classifier = KNeighborsClassifier(n_neighbors=2)
classifier = KNeighborsClassifier(n_neighbors=3)
```

```{code-cell} ipython3
# on l'ajuste aux données d'entrainement

classifier.fit(Xtrain, Ytrain)

# on calcule ensuite le taux d'erreur lors de l'entrainement et pour le test

Ytrain_predicted = classifier.predict(Xtrain)
Ytest_predicted = classifier.predict(Xtest)

# on calcule les taux d'erreurs

e_tr = error_rate(Ytrain, Ytrain_predicted)
e_te = error_rate(Ytest, Ytest_predicted)
#print("Classificateur: Perceptron")
#print("Classificateur : Fenetre de Parzen")
#print("Classificateur : KNN 1 voisin")
#print("Classificateur : KNN 2 voisins")
#print("Classificateur : KNN 3 voisins")
print("Training error:", e_tr)
print("Test error:", e_te)
```

```{code-cell} ipython3
from math import *
n_te=10
sigma = sqrt((e_te * (1-e_te))/n_te)

print("TEST SET ERROR RATE: {0:.2f}".format(e_te))
print("TEST SET STANDARD ERROR: {0:.2f}".format(sigma))
```

```{code-cell} ipython3
#Soit n_te le nombre de validations croisées qu'on fait
n_te = 10
# on définit un ensemble de 10 splits de notre jeux de données
SSS = StratifiedShuffleSplit(n_splits=n_te, test_size=0.5, random_state=5)

# Initialisation de l'ensemble des erreurs pour les n_te itérations de validation croisée
# np.zeros crée un tableau rempli de zéros de taille [n_te, 1] 
# (une colonne pour chaque itération)
E = np.zeros([n_te, 1])
k=0
# Boucle sur les splits générés par la validation croisée
# enumerate renvoie à la fois l'indice (i) 
#et les indices des échantillons pour le split actuel
for i, (train_index, test_index) in enumerate(SSS.split(X, Y)):
    # Affichage des indices des données utilisées pour l'entraînement et le test
    print("TRAIN:", train_index, "TEST:", test_index)
    
    # Séparation des données d'entraînement et de test selon les indices générés
    Xtrain, Xtest = X.iloc[train_index], X.iloc[test_index]
    Ytrain, Ytest = Y.iloc[train_index], Y.iloc[test_index]
    
    # Entraînement du modèle sur les données d'entraînement
    # La méthode fit permet d'ajuster le modèle aux données
    classifier.fit(Xtrain, Ytrain.ravel()) 

    Ytrain_predicted = classifier.predict(Xtrain)
    Ytest_predicted = classifier.predict(Xtest)
    e_te = error_rate(Ytest, Ytest_predicted)
    E[k] = e_te
    k = k + 1
    
# Calcul de la moyenne des erreurs sur tous les splits
# np.mean calcule la moyenne des valeurs dans un tableau
e_te_ave = np.mean(E)

# Affichage de la moyenne des taux d'erreur (arrondie à 2 chiffres après la virgule)
print("\n\nCV ERROR RATE: {0:.2f}".format(e_te_ave))

# Calcul de l'écart-type des taux d'erreur
# np.std calcule la dispersion des valeurs autour de la moyenne
print("CV STANDARD DEVIATION: {0:.2f}".format(np.std(E)))

# Calcul de l'erreur standard sur l'ensemble de test
# np.sqrt calcule la racine carrée
sigma = np.sqrt(e_te_ave * (1 - e_te_ave) / n_te)

# Affichage de l'erreur standard sur l'ensemble de test
print("TEST SET STANDARD ERROR (for comparison): {0:.2f}".format(sigma))
```

```{code-cell} ipython3
#Table résumant tout les tests avec les classificateurs pour savoir lequel est le meilleur

df_result = pd.DataFrame(index = ['Training error','Test error', 'TEST SET STANDARD ERROR', 'CV ERROR RATE', 'CV STANDARD DEVIATION'])
df_result["Perceptron"] = [0.5,0.6,0.15,0.52,0.12]
df_result["Fenêtre de Parzen"] = [0.5,0.5,0.16,0.5,0.0]
df_result["KNN 1 voisin"] = [0.1,0.4,0.15,0.46,0.08]
df_result["KNN 2 voisins"] = [0.2,0.5,0.16,0.42,0.07]
df_result["KNN 3 voisins"] = [0.3,0.5,0.16,0.41,0.12]
df_result
```

+++ {"deletable": false, "nbgrader": {"cell_type": "markdown", "checksum": "ae7f04d9aea4689c8f25f33fd8cddf30", "grade": true, "grade_id": "cell-c5a8e3d90bb35375", "locked": false, "points": 0, "schema_version": 3, "solution": true, "task": false}}

Pour conclure, nous avons construit nos attributs dans l'objectif que le classificateur KNN soit le meilleur classificateur.
Ici, après tests on s'aperçoit que les meilleurs classificateurs sont biens KNN à 1 et 2 voisins voisin cependant, l'ensemble des classificateurs sont inneficaces quand on vérifie avec la validation croisée.

+++

Le problème tout au long de ce projet a été le dataset choisi, les ballons de foot et de basket choisis ayant tous une couleur différente etc... Cela a été trop compliqué pour nous au final. Cependant, la réflexion et le travail fourni tout au long du projet est bénéfique pour plus tard.

```{code-cell} ipython3

```

```{code-cell} ipython3

```
