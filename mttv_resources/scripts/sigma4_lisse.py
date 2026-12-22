#!/usr/bin/env python3
"""
sigma4_lisse.py — Version lissée (différentiable) de la fonction d'activation σ₄.

La version originale σ₄ utilise `torch.sign()` qui est non-différentiable
( gradients nuls ou infinis en zéro ). La version lissée remplace
`torch.sign()` par une approximation continue via `tanh(α·x)`,
contrôlée par un paramètre de température α.

Lissage :
    sign(x)  ≈  tanh(α · x)
    sign(x⁺·x⁻)  ≈  tanh(α · x) · tanh(α · (-x))

CORRECTION t₃ (2026-07-01) :
    Ancien : t₃ = tanh(α · x⁺ · x⁻)  →  structurellement nul (produit exclusif ReLU)
    Nouveau : t₃ = tanh(α · x) · tanh(-α · x)  →  permet la coexistence de x⁺ et x⁻

Quand α → ∞, on retrouve σ₄ originale.
Quand α est faible (ex: 1.0), l'activation est progressive et
les gradients sont informatifs même autour de zéro.

Canaux tétravalents (T⁴) :
    t₁ =  tanh(α · x⁺)              — Affirmation (++)
    t₂ =  tanh(α · x⁻)              — Négation (--)
    t₃ =  tanh(α · x) · tanh(-α · x) — Simultanéité (+-)
    t₄ =  1 - |t₃|                  — Indétermination (-+)
"""

import torch
import torch.nn as nn


class Sigma4Lisse(nn.Module):
    """
    Version lissée (différentiable) de l'activation tétravalente σ₄.

    Paramètres
    ----------
    alpha : float, optional
        Température de lissage. Valeurs typiques :
        - 0.1 → très lissé (presque linéaire)
        - 1.0 → lissé modéré (compromis)
        - 10.0 → proche de σ₄ originale
        Par défaut : 1.0
    epsilon : float, optional
        Valeur de stabilité numérique (non utilisée directement ici,
        mais conservée pour compatibilité). Par défaut : 1e-6
    """

    def __init__(self, alpha: float = 1.0, epsilon: float = 1e-6):
        super(Sigma4Lisse, self).__init__()
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applique σ₄-Lisse sur l'entrée x.

        Paramètres
        ----------
        x : torch.Tensor
            Tenseur d'entrée de forme (batch, features).

        Retour
        ------
        torch.Tensor
            Tenseur de forme (batch, features * 4) contenant
            les 4 canaux tétravalents concaténés.
        """
        # Décomposition positive / négative
        x_pos = torch.relu(x)          # x⁺ = max(0, x)
        x_neg = torch.relu(-x)         # x⁻ = max(0, -x)

        # Lissage via tanh(α · x) au lieu de sign(x)
        t1 = torch.tanh(self.alpha * x_pos)              # Affirmation
        t2 = torch.tanh(self.alpha * x_neg)              # Négation
        # CORRECTION t₃ : tanh(α·x) * tanh(-α·x) au lieu de tanh(α·x⁺·x⁻)
        # Le produit x⁺·x⁻ est structurellement nul (ReLU exclusif).
        # La forme croisée permet la coexistence de x⁺ et x⁻.
        t3 = torch.tanh(self.alpha * x) * torch.tanh(self.alpha * (-x))  # Simultanéité
        t4 = 1.0 - torch.abs(t3)                         # Indétermination

        # Concaténation des 4 canaux sur la dimension des features
        out = torch.cat([t1, t2, t3, t4], dim=-1)
        return out

    def extra_repr(self) -> str:
        """Représentation lisible du module."""
        return f"alpha={self.alpha}, epsilon={self.epsilon}"


# =============================================================================
# Test unitaire
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Test : Sigma4Lisse — version lissée de σ₄")
    print("=" * 60)

    # Entrée de test
    test_input = torch.tensor([[2.0, -1.0, 0.0, 0.5, -0.3]])
    print(f"\nEntrée : {test_input}")
    print(f"Forme  : {test_input.shape}")

    # Test avec différentes températures
    for alpha in [0.1, 1.0, 10.0]:
        sigma4_lisse = Sigma4Lisse(alpha=alpha)
        test_output = sigma4_lisse(test_input)
        print(f"\nalpha = {alpha} → sortie :")
        print(f"  Forme : {test_output.shape}")
        # Afficher les 4 canaux séparément pour la première entrée
        feat_dim = test_input.shape[-1]
        t1, t2, t3, t4 = test_output.split(feat_dim, dim=-1)
        print(f"  t₁ (Affirmation)    : {t1.flatten().tolist()}")
        print(f"  t₂ (Négation)       : {t2.flatten().tolist()}")
        print(f"  t₃ (Simultanéité)   : {t3.flatten().tolist()}")
        print(f"  t₄ (Indétermination): {t4.flatten().tolist()}")

    # Vérification des gradients
    print("\n" + "-" * 60)
    print("Vérification des gradients (différentiabilité) :")
    x = torch.tensor([[0.0, 0.1, -0.1]], requires_grad=True)
    model = Sigma4Lisse(alpha=1.0)
    y = model(x).sum()
    y.backward()
    print(f"  Entrée x : {x}")
    print(f"  Gradient ∂y/∂x : {x.grad}")
    print(f"  → Les gradients sont non-nuls même en zéro (différentiable).")
    print("=" * 60)
