import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from predict import gradcam


def plots(info, out, model, images, truth, scores):
    h = info["history"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = np.arange(1, len(h["loss"])+1)
    a.plot(epochs, h["loss"], color="#00695c", label="Entraînement")
    a.plot(epochs, h["val_loss"], color="#b54419", label="Validation")
    a.axvline(info["best_epoch"], color="gray", ls=":", label="Modèle retenu")
    a.set(title="Apprentissage du CNN", xlabel="Époque", ylabel="Entropie croisée")
    a.legend(frameon=False)
    a.grid(alpha=.15)
    cm = np.array(info["cnn"]["confusion"])
    b.imshow(cm, cmap="Blues", vmin=0)
    labels = ["Sans masque", "Avec masque"]
    b.set(xticks=[0,1], yticks=[0,1], xticklabels=labels, yticklabels=labels,
          xlabel="Prédiction", ylabel="Classe réelle", title="Jeu de test")
    for (i,j), n in np.ndenumerate(cm):
        b.text(j,i,str(n),ha="center",va="center",fontsize=19,color="white" if n>cm.max()/2 else "black")
    fig.savefig(out/"evaluation.png", dpi=160)
    plt.close(fig)
    # First example of each outcome. No original photographs are published.
    fig, axes = plt.subplots(1,4,figsize=(10,3),layout="constrained")
    for ax,(i,j) in zip(axes, [(0,0),(0,1),(1,0),(1,1)]):
        idx = np.flatnonzero((truth==i) & (scores.argmax(1)==j))
        ax.axis("off")
        if len(idx):
            k = idx[0]
            ax.imshow(gradcam(model, images[k], j), cmap="inferno",vmin=0,vmax=1,interpolation="bilinear")
            ax.set_title(f"Réel : {labels[i]}\nPrédit : {labels[j]}",fontsize=10)
        else:
            ax.set_title("Aucun exemple")
    fig.savefig(out/"gradcam.png",dpi=150)
    plt.close(fig)
