"""
Mini projet : Réseau de neurones multicouche from scratch
Bibliothèques autorisées : NumPy et Matplotlib uniquement.

Objectifs couverts :
- Fonctions d'activation : Sigmoid, Tanh, ReLU, Leaky ReLU
- Visualisations comparatives
- Réseau Entrée -> Couche cachée -> Sortie
- Forward propagation, backpropagation, entraînement
- Dataset synthétique XOR bruité
- Études : learning rate, neurones cachés, activation
- Évaluation : accuracy, matrice de confusion, ROC et AUC
"""

import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# 1) Fonctions d'activation et dérivées
# ============================================================

def sigmoid(z):
    """Sigmoid stable numériquement."""
    z = np.asarray(z)
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


def d_sigmoid_from_a(a):
    """Dérivée de sigmoid à partir de la sortie a = sigmoid(z)."""
    return a * (1 - a)


def tanh(z):
    return np.tanh(z)


def d_tanh_from_a(a):
    return 1 - a ** 2


def relu(z):
    return np.maximum(0, z)


def d_relu_from_z(z):
    return (z > 0).astype(float)


def leaky_relu(z, alpha=0.1):
    return np.where(z > 0, z, alpha * z)


def d_leaky_relu_from_z(z, alpha=0.1):
    return np.where(z > 0, 1.0, alpha)


def activation_forward(z, name):
    if name == "sigmoid":
        return sigmoid(z)
    if name == "tanh":
        return tanh(z)
    if name == "relu":
        return relu(z)
    if name == "leaky_relu":
        return leaky_relu(z)
    raise ValueError(f"Activation inconnue : {name}")


def activation_backward(z, a, name):
    if name == "sigmoid":
        return d_sigmoid_from_a(a)
    if name == "tanh":
        return d_tanh_from_a(a)
    if name == "relu":
        return d_relu_from_z(z)
    if name == "leaky_relu":
        return d_leaky_relu_from_z(z)
    raise ValueError(f"Activation inconnue : {name}")

# ============================================================
# 2) Visualisation des activations
# ============================================================

def plot_activations():
    x = np.linspace(-3, 3, 600)
    curves = {
        "Sigmoid": sigmoid(x),
        "Tanh": tanh(x),
        "ReLU": relu(x),
        "Leaky ReLU": leaky_relu(x),
    }

    # Figure comparative
    plt.figure(figsize=(8, 5))
    for label, y in curves.items():
        plt.plot(x, y, label=label, linewidth=2)
    plt.title("Comparaison des fonctions d'activation")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_activations_comparatif.png"), dpi=180)
    plt.close()

    # Grille 2x2
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, (label, y) in zip(axes.ravel(), curves.items()):
        ax.plot(x, y, linewidth=2)
        ax.set_title(label)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Fonctions d'activation - sous-figures 2x2")
    fig.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_activations_2x2.png"), dpi=180)
    plt.close()

# ============================================================
# 3) Dataset synthétique XOR bruité
# ============================================================

def make_noisy_xor(n_per_corner=120, noise=0.10, flip=0.04, seed=42):
    """Génère un dataset XOR bruité.

    Les quatre coins de XOR sont dupliqués puis perturbés par un bruit gaussien.
    Une petite proportion de labels peut être inversée pour simuler des erreurs.
    """
    rng = np.random.default_rng(seed)
    corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([[0], [1], [1], [0]], dtype=float)

    X = np.repeat(corners, n_per_corner, axis=0)
    y = np.repeat(labels, n_per_corner, axis=0)
    X = X + rng.normal(0, noise, X.shape)

    mask = rng.random(len(y)) < flip
    y[mask] = 1 - y[mask]
    return X, y


def split_dataset(X, y, test_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    cut = int((1 - test_ratio) * len(X))
    train_idx, test_idx = idx[:cut], idx[cut:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def plot_dataset(X, y):
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), s=25, alpha=0.8)
    plt.title("Dataset synthétique XOR bruité")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_dataset_xor_bruite.png"), dpi=180)
    plt.close()

# ============================================================
# 4) Réseau de neurones multicouche : 2 -> H -> 1
# ============================================================

def init_parameters(input_dim, hidden_dim, output_dim=1, seed=1):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / input_dim), size=(input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0, np.sqrt(2 / hidden_dim), size=(hidden_dim, output_dim))
    b2 = np.zeros((1, output_dim))
    return W1, b1, W2, b2


def forward(X, W1, b1, W2, b2, hidden_activation="tanh"):
    Z1 = X @ W1 + b1
    A1 = activation_forward(Z1, hidden_activation)
    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)  # sortie binaire probabiliste
    cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache


def binary_cross_entropy(y_true, y_score, eps=1e-12):
    y_score = np.clip(y_score, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_score) + (1 - y_true) * np.log(1 - y_score))


def backward(y, W2, cache, hidden_activation="tanh"):
    """Backpropagation pour BCE + sigmoid en sortie."""
    X, Z1, A1, A2 = cache["X"], cache["Z1"], cache["A1"], cache["A2"]
    m = X.shape[0]

    dZ2 = A2 - y
    dW2 = (A1.T @ dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * activation_backward(Z1, A1, hidden_activation)
    dW1 = (X.T @ dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m
    return dW1, db1, dW2, db2


def train(X, y, hidden_dim=6, hidden_activation="tanh", lr=0.5, epochs=5000, seed=1, verbose=False):
    W1, b1, W2, b2 = init_parameters(X.shape[1], hidden_dim, 1, seed)
    losses = []
    for epoch in range(epochs):
        y_score, cache = forward(X, W1, b1, W2, b2, hidden_activation)
        loss = binary_cross_entropy(y, y_score)
        losses.append(loss)

        dW1, db1, dW2, db2 = backward(y, W2, cache, hidden_activation)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        if verbose and epoch % 1000 == 0:
            print(f"epoch={epoch:5d} loss={loss:.5f}")
    return W1, b1, W2, b2, losses

# ============================================================
# 5) Évaluation : Accuracy, confusion matrix, ROC, AUC
# ============================================================

def predict_proba(X, W1, b1, W2, b2, hidden_activation="tanh"):
    y_score, _ = forward(X, W1, b1, W2, b2, hidden_activation)
    return y_score


def predict_class(y_score, threshold=0.5):
    return (y_score >= threshold).astype(int)


def confusion_matrix_binary(y_true, y_pred):
    y_true = y_true.astype(int).ravel()
    y_pred = y_pred.astype(int).ravel()
    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
    return TP, TN, FP, FN


def classification_metrics(TP, TN, FP, FN):
    accuracy = (TP + TN) / max(TP + TN + FP + FN, 1)
    precision = TP / max(TP + FP, 1)
    recall = TP / max(TP + FN, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return accuracy, precision, recall, f1


def roc_curve_manual(y_true, y_score, n_thresholds=200):
    thresholds = np.linspace(1, 0, n_thresholds)
    TPR, FPR = [], []
    for t in thresholds:
        y_pred = predict_class(y_score, t)
        TP, TN, FP, FN = confusion_matrix_binary(y_true, y_pred)
        tpr = TP / max(TP + FN, 1)
        fpr = FP / max(FP + TN, 1)
        TPR.append(tpr)
        FPR.append(fpr)
    return np.array(FPR), np.array(TPR)


def auc_trapezoid(FPR, TPR):
    order = np.argsort(FPR)
    return float(np.trapz(TPR[order], FPR[order]))


def plot_loss(losses, filename="04_convergence_loss.png"):
    plt.figure(figsize=(7, 4.5))
    plt.plot(losses, linewidth=2)
    plt.title("Convergence de la loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=180)
    plt.close()


def plot_confusion(TP, TN, FP, FN):
    cm = np.array([[TP, FN], [FP, TN]])
    labels = np.array([["TP", "FN"], ["FP", "TN"]])
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(cm, alpha=0.85)
    plt.title("Matrice de confusion")
    plt.xticks([0, 1], ["Prédit 1", "Prédit 0"])
    plt.yticks([0, 1], ["Réel 1", "Réel 0"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{labels[i, j]}\n{cm[i, j]}", ha="center", va="center", fontsize=12)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_matrice_confusion.png"), dpi=180)
    plt.close()


def plot_roc(FPR, TPR, auc):
    plt.figure(figsize=(6, 5))
    plt.plot(FPR, TPR, linewidth=2, label=f"ROC (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Aléatoire")
    plt.title("Courbe ROC")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_courbe_roc.png"), dpi=180)
    plt.close()

# ============================================================
# 6) Études d'influence
# ============================================================

def run_experiments(X_train, y_train, X_test, y_test):
    rows = []
    learning_rates = [0.01, 0.05, 0.1, 0.5, 1.0]
    hidden_sizes = [2, 3, 6, 10]
    activations = ["sigmoid", "tanh", "relu", "leaky_relu"]

    for lr in learning_rates:
        W1, b1, W2, b2, _ = train(X_train, y_train, hidden_dim=6, hidden_activation="tanh", lr=lr, epochs=3500, seed=1)
        score = predict_proba(X_test, W1, b1, W2, b2, "tanh")
        pred = predict_class(score)
        TP, TN, FP, FN = confusion_matrix_binary(y_test, pred)
        acc, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
        rows.append(["learning_rate", str(lr), acc, precision, recall, f1])

    for h in hidden_sizes:
        W1, b1, W2, b2, _ = train(X_train, y_train, hidden_dim=h, hidden_activation="tanh", lr=0.5, epochs=3500, seed=1)
        score = predict_proba(X_test, W1, b1, W2, b2, "tanh")
        pred = predict_class(score)
        TP, TN, FP, FN = confusion_matrix_binary(y_test, pred)
        acc, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
        rows.append(["hidden_neurons", str(h), acc, precision, recall, f1])

    for act in activations:
        W1, b1, W2, b2, _ = train(X_train, y_train, hidden_dim=6, hidden_activation=act, lr=0.5, epochs=3500, seed=1)
        score = predict_proba(X_test, W1, b1, W2, b2, act)
        pred = predict_class(score)
        TP, TN, FP, FN = confusion_matrix_binary(y_test, pred)
        acc, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
        rows.append(["activation", act, acc, precision, recall, f1])

    # Sauvegarde CSV simple
    path = os.path.join(RESULTS_DIR, "experiments.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("type,valeur,accuracy,precision,recall,f1\n")
        for row in rows:
            f.write(",".join([row[0], row[1]] + [f"{v:.4f}" for v in row[2:]]) + "\n")

    # Graphique des accuracies par expérience
    labels = [f"{r[0]}={r[1]}" for r in rows]
    accs = [r[2] for r in rows]
    plt.figure(figsize=(11, 5))
    plt.bar(range(len(accs)), accs)
    plt.xticks(range(len(accs)), labels, rotation=45, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title("Influence des hyperparamètres sur l'accuracy")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "07_experiences_hyperparametres.png"), dpi=180)
    plt.close()
    return rows


def main():
    np.set_printoptions(precision=4, suppress=True)

    # Visualisations des activations
    plot_activations()

    # Dataset
    X, y = make_noisy_xor(n_per_corner=120, noise=0.10, flip=0.04, seed=42)
    plot_dataset(X, y)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_ratio=0.2, seed=10)

    # Modèle principal
    W1, b1, W2, b2, losses = train(
        X_train, y_train,
        hidden_dim=6,
        hidden_activation="tanh",
        lr=0.5,
        epochs=5000,
        seed=1,
        verbose=True,
    )
    plot_loss(losses)

    y_score = predict_proba(X_test, W1, b1, W2, b2, "tanh")
    y_pred = predict_class(y_score, threshold=0.5)
    TP, TN, FP, FN = confusion_matrix_binary(y_test, y_pred)
    accuracy, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
    FPR, TPR = roc_curve_manual(y_test, y_score)
    auc = auc_trapezoid(FPR, TPR)

    plot_confusion(TP, TN, FP, FN)
    plot_roc(FPR, TPR, auc)
    rows = run_experiments(X_train, y_train, X_test, y_test)

    summary_path = os.path.join(RESULTS_DIR, "resume_resultats.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Mini réseau de neurones NumPy - Résultats\n")
        f.write("========================================\n")
        f.write(f"Train shape : {X_train.shape}, Test shape : {X_test.shape}\n")
        f.write(f"TP={TP}, TN={TN}, FP={FP}, FN={FN}\n")
        f.write(f"Accuracy={accuracy:.4f}\nPrecision={precision:.4f}\nRecall={recall:.4f}\nF1={f1:.4f}\nAUC={auc:.4f}\n")
        f.write("\nExpériences sauvegardées dans results/experiments.csv\n")

    print("\nRésultats du modèle principal")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"AUC      : {auc:.4f}")
    print(f"Figures sauvegardées dans : {OUT_DIR}")
    print(f"Résultats sauvegardés dans : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
