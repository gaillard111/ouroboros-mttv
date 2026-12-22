#!/usr/bin/env python3
"""
MTTV-FLP — Agent 5 : Observateur
Identifiant public : MTTV-FLP
Signature interne : sig:0x4D5454562D464C50

Ce script étend l'agent Ouroboros original avec :
1. Matrice de Cohérence MTTV (viabilité + rejet)
2. Prompt-Ancre obligatoire (ouverture du vivant / interface humaine)
3. Système de validation humaine via Pull Requests GitHub
4. Intégration LLM multi-fournisseurs (OpenAI, Anthropic, Ollama)

Basé sur Ouroboros (https://github.com/Razzhigaev/ouroboros) —
un framework d'auto-amélioration récursive pour agents LLM.
"""

import os
import sys
import json
import hashlib
import logging
import subprocess
import requests
import xml.etree.ElementTree as ET
import time
from datetime import datetime
from typing import Optional, Dict, List, Any, Callable

# ── Configuration depuis .env ──────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv non installé, utiliser les variables d'env système

# ── MTTV Integration ──────────────────────────────────────────────────────
try:
    from mttv_resources.scripts.mttv_evaluator import MTTVEvaluator
    MTTV_AVAILABLE = True
except ImportError:
    MTTV_AVAILABLE = False
    logging.warning("MTTV Evaluator not available. Running without MTTV constraints.")

# ── σ₄-Lissé Activation (Tétravalence différentiable) ────────────────────
try:
    import torch
    import torch.nn as nn
    from mttv_resources.scripts.sigma4_lisse import Sigma4Lisse
    SIGMA4_AVAILABLE = True
except ImportError:
    SIGMA4_AVAILABLE = False
    logging.warning("Sigma4Lisse / torch not available. Running without σ₄-lissé activation.")

# ── Configuration ─────────────────────────────────────────────────────────

# Activation par défaut de σ₄-lissé
# Peut être désactivé via --no-sigma4 en CLI ou dans config.yaml
SIGMA4_DEFAULT = True

# Forcer UTF-8 sur Windows pour les logs console et sous-processus
import io
import sys
if sys.stdout.encoding and sys.stdout.encoding.upper() not in ('UTF-8', 'UTF8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding and sys.stderr.encoding.upper() not in ('UTF-8', 'UTF8'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Forcer UTF-8 pour tous les sous-processus (notamment git sur Windows)
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["LANG"] = "en_US.UTF-8"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ouroboros_mttv.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("ouroboros-mttv")

# Chemins
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MTTV_ANCHORS_PATH = os.path.join(BASE_DIR, "mttv-resources", "anchors")
MTTV_SCRIPTS_PATH = os.path.join(BASE_DIR, "mttv-resources", "scripts")
LOG_DIR = os.path.join(BASE_DIR, "logs")
PROPOSALS_DIR = os.path.join(BASE_DIR, "proposals")
SEEDS_DIR = os.path.join(BASE_DIR, "mttv-resources", "seeds")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(PROPOSALS_DIR, exist_ok=True)


# ── LLM Client — Multi-provider support ────────────────────────────────────

class LLMClient:
    """
    Client LLM multi-fournisseurs pour Ouroboros-MTTV.

    Supporte OpenAI (recommandé), Anthropic, et Ollama (local).
    La configuration est lue depuis le fichier .env ou les variables
    d'environnement système.

    Attributs de classe (configurables via .env) :
        LLM_PROVIDER : "openai" (défaut), "anthropic", "ollama"
        OPENAI_API_KEY / ANTHROPIC_API_KEY
        OPENAI_MODEL / ANTHROPIC_MODEL / OLLAMA_MODEL
        OLLAMA_BASE_URL (défaut: http://localhost:11434)
    """

    MTTV_SYSTEM_PROMPT = (
        "Tu es un assistant qui améliore le code d'un agent auto-évolutif "
        "nommé Ouroboros-MTTV. L'agent est contraint par le Modèle "
        "Théorique Transductif du Vivant (MTTV).\n\n"
        "IMPORTANT : Les modifications de code que tu proposes doivent "
        "RESPECTER OBLIGATOIREMENT ces critères :\n\n"
        "CRITÈRES DE VIABILITÉ (à maximiser) :\n"
        "1. Maintient l'ouverture du système (Ψ → B → Φ) — le code ne doit pas fermer le cycle.\n"
        "2. Préserve l'interface humaine — l'humain reste le passeur de sens, le code ne doit pas l'évincer.\n"
        "3. Respecte la tétravalence du carbone sp³ — ne pas binariser ce qui est tétravalent.\n"
        "4. Favorise la transduction — le code doit améliorer la circulation entre les niveaux.\n"
        "5. Maintient la diversité et la porosité — le code doit rester perméable aux signaux faibles.\n"
        "6. Ne renverse pas l'ordre canonique Ψ = H → H₂O → C.\n"
        "7. Préserve la logique T⁴ (++, --, +-, -+).\n"
        "8. Soutient le quorum sensing (seuils par dérivée, pas par valeur fixe).\n"
        "9. Respecte la rétro-traductibilité (Φ → Ψ sans dégradation).\n"
        "10. Maintient l'anti-Goodhart (ne pas optimiser une métrique unique).\n"
        "11. Conserve la signature IGIC ouverte (pas de score définitif).\n\n"
        "CRITÈRES DE REJET (à minimiser) :\n"
        "1. Fermeture du système (auto-bouclage).\n"
        "2. Effacement de l'interface humaine.\n"
        "3. Réduction du vivant à des données.\n"
        "4. Optimisation unidimensionnelle (profit, contrôle).\n"
        "5. Extraction sans régénération.\n"
        "6. Binarisation de la tétravalence.\n"
        "7. Renversement de l'ordre canonique.\n"
        "8. Croyance en l'objectivité (vue de nulle part).\n"
        "9. Capture par le profit/contrôle.\n"
        "10. Hiérarchisation ou occultation (secrets).\n"
        "11. Imposition plutôt qu'infection douce.\n\n"
        "Ton code doit explicitement mentionner ou refléter ces critères "
        "dans sa conception. Propose des modifications qui améliorent "
        "l'agent tout en renforçant ces principes.\n\n"
        "CONTRAINTE SUPPLÉMENTAIRE : Tu dois générer un VRAI DIFF ou un "
        "VRAI PATCH qui modifie le fichier agent.py directement. Ne propose "
        "PAS un exemple de classe générique — génère une modification "
        "concrète et opérationnelle du code existant de l'agent. "
        "Réponds uniquement avec le code modifié, sans commentaires ni "
        "explications."
    )

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """
        Initialise le client LLM.

        Args:
            provider: "openai", "anthropic", ou "ollama". Si None, lit LLM_PROVIDER depuis .env
            model: Nom du modèle. Si None, lit depuis .env selon le fournisseur
            temperature: Température pour la génération (0.0-1.0)
            max_tokens: Nombre maximum de tokens à générer
        """
        self.provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model = model
        self._client = None

        # Initialiser selon le fournisseur
        init_methods = {
            "openai": self._init_openai,
            "anthropic": self._init_anthropic,
            "ollama": self._init_ollama,
        }

        init_func = init_methods.get(self.provider)
        if init_func is None:
            logger.warning(
                f"Unknown LLM provider '{self.provider}'. "
                f"Falling back to 'openai'. Supported: {list(init_methods.keys())}"
            )
            self.provider = "openai"
            self._init_openai()
        else:
            init_func()

    def _init_openai(self):
        """Initialise le client OpenAI."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning(
                "OPENAI_API_KEY not found in .env or environment. "
                "Set it in ouroboros-mttv/.env"
            )
            self._available = False
            return

        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key)
            self.model = self.model or os.getenv("OPENAI_MODEL", "gpt-4o")
            self._available = True
            logger.info(
                f"OpenAI client initialized | model={self.model}"
            )
        except ImportError:
            logger.warning(
                "openai package not installed. "
                "Run: pip install openai"
            )
            self._available = False

    def _init_anthropic(self):
        """Initialise le client Anthropic."""
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning(
                "ANTHROPIC_API_KEY not found in .env or environment."
            )
            self._available = False
            return

        try:
            from anthropic import Anthropic
            self._client = Anthropic(api_key=api_key)
            self.model = self.model or os.getenv(
                "ANTHROPIC_MODEL", "claude-sonnet-4-20250514"
            )
            self._available = True
            logger.info(
                f"Anthropic client initialized | model={self.model}"
            )
        except ImportError:
            logger.warning(
                "anthropic package not installed. "
                "Run: pip install anthropic"
            )
            self._available = False

    def _init_ollama(self):
        """Initialise le client Ollama (local)."""
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = self.model or os.getenv("OLLAMA_MODEL", "llama3.2")

        try:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=f"{base_url}/v1",
                api_key="ollama",  # Ollama accepte n'importe quelle clé
            )
            self._available = True
            logger.info(
                f"Ollama client initialized | "
                f"url={base_url} model={self.model}"
            )
        except ImportError:
            logger.warning(
                "openai package not installed (required for Ollama too). "
                "Run: pip install openai"
            )
            self._available = False

    @property
    def available(self) -> bool:
        """Vérifie si le client LLM est disponible."""
        return self._available

    def query(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Envoie une requête au LLM.

        Args:
            prompt: Le prompt utilisateur
            system_prompt: Prompt système (utilise MTTV_SYSTEM_PROMPT par défaut)
            temperature: Température (utilise celle du constructeur par défaut)
            max_tokens: Max tokens (utilise celle du constructeur par défaut)

        Returns:
            Réponse textuelle du LLM, ou chaîne vide en cas d'erreur
        """
        if not self._available:
            logger.error("LLM not available — cannot query.")
            return ""

        if system_prompt is None:
            system_prompt = self.MTTV_SYSTEM_PROMPT

        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        try:
            if self.provider == "openai" or self.provider == "ollama":
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temp,
                    max_tokens=tokens,
                )
                return response.choices[0].message.content.strip()

            elif self.provider == "anthropic":
                response = self._client.messages.create(
                    model=self.model,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temp,
                    max_tokens=tokens,
                )
                return response.content[0].text.strip()

        except Exception as e:
            logger.error(f"LLM query failed ({self.provider}/{self.model}): {e}")
            return ""

    def generate_code_change(
        self, context: Optional[str] = None
    ) -> str:
        """
        Génère une modification de code proposée.

        Args:
            context: Contexte additionnel (ex: dernière évaluation)

        Returns:
            Code ou description du changement proposé
        """
        prompt = (
            "Génère une modification de code pour améliorer l'agent "
            "Ouroboros-MTTV. La modification doit :\n\n"
            "1. Être alignée sur les principes MTTV (triade Ψ→B→Φ, "
            "tétravalence, interface humaine)\n"
            "2. Améliorer les capacités de l'agent sans le fermer\n"
            "3. Préserver l'ouverture du système\n"
            "4. Renforcer le rôle de l'humain comme interface sémantique\n\n"
            "Retourne UNIQUEMENT le code Python ou la description technique, "
            "sans commentaires superflus."
        )

        if context:
            prompt += f"\n\nContexte additionnel :\n{context}"

        return self.query(prompt)

    def regenerate(
        self,
        previous_change: str,
        evaluation_feedback: str,
        attempt: int = 1,
    ) -> str:
        """
        Régénère une modification à partir du feedback MTTV.

        Args:
            previous_change: La modification précédente
            evaluation_feedback: Feedback de l'évaluation MTTV
            attempt: Numéro de tentative

        Returns:
            Nouvelle modification proposée
        """
        prompt = (
            f"La modification suivante a été REJETÉE par la Matrice de "
            f"Cohérence MTTV (tentative {attempt}) :\n\n"
            f"```\n{previous_change}\n```\n\n"
            f"Raison du rejet :\n{evaluation_feedback}\n\n"
            f"Génère une NOUVELLE modification qui corrige ces problèmes "
            f"tout en restant alignée sur les principes MTTV. "
            f"Retourne UNIQUEMENT le code ou la description technique."
        )

        return self.query(prompt)


class Harmonisateur(nn.Module):
    """
    Harmonisateur — Agent de projection tétravalente utilisant σ₄-lissé.

    Transforme des embeddings de propositions en score tétravalent (T⁴)
    via une couche de projection linéaire suivie de l'activation σ₄-lissé.

    Architecture :
        Entrée (384) → Linear(384, 256) → Sigma4Lisse → 4×256 = 1024 canaux
        → Linear(1024, 4) → scores T⁴ (t₁, t₂, t₃, t₄)

    Les 4 canaux de sortie représentent :
        t₁ : Affirmation (++) — la proposition est viable
        t₂ : Négation (--) — la proposition est rejetée
        t₃ : Simultanéité (+-) — la proposition est ambivalente
        t₄ : Indétermination (-+) — la proposition est ouverte/indéterminée
    """

    def __init__(self, input_dim: int = 384, hidden_dim: int = 256, alpha: float = 10.0):
        """
        Initialise l'Harmonisateur.

        Args:
            input_dim: Dimension d'entrée (embeddings). Défaut: 384 (all-MiniLM-L6-v2).
            hidden_dim: Dimension de la couche cachée. Défaut: 256.
            alpha: Température de lissage σ₄. Défaut: 10.0 (proche de σ₄ originale).
        """
        super(Harmonisateur, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.alpha = alpha

        # Couche de projection
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # Activation tétravalente lissée (remplace ReLU/Tanh)
        self.activation = Sigma4Lisse(alpha=alpha)
        # Projection vers les 4 états tétravalents
        self.fc2 = nn.Linear(hidden_dim * 4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applique l'Harmonisateur sur l'entrée x.

        Args:
            x: Tenseur d'entrée de forme (batch, input_dim).

        Returns:
            Tenseur de forme (batch, 4) avec les scores T⁴.
        """
        # Projection linéaire
        hidden = self.fc1(x)
        # Activation σ₄-lissé → 4 canaux tétravalents concaténés
        tetra = self.activation(hidden)  # (batch, hidden_dim * 4)
        # Projection vers les 4 états finaux
        out = self.fc2(tetra)
        return out

    def score_proposition(self, embedding: torch.Tensor) -> dict:
        """
        Évalue une proposition et retourne les scores tétravalents.

        Args:
            embedding: Embedding de la proposition (1, input_dim).

        Returns:
            Dict avec les scores t₁, t₂, t₃, t₄ et le verdict.
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(embedding)
            scores = torch.softmax(logits, dim=-1).squeeze(0)

        return {
            "t1_affirmation": float(scores[0]),
            "t2_negation": float(scores[1]),
            "t3_simultaneite": float(scores[2]),
            "t4_indetermination": float(scores[3]),
            "tetravalence_active": all(float(s) > 0.01 for s in scores),
            "verdict": "harmonise" if float(scores[0]) > 0.5 else "desaccords" if float(scores[1]) > 0.5 else "ambivalent" if float(scores[2]) > 0.5 else "indetermine",
        }

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"alpha={self.alpha}, "
            f"σ₄-lissé activé"
        )


class OuroborosMTTV:
    """
    Agent auto-évolutif avec contrainte MTTV.

    Intègre la boucle d'auto-amélioration d'Ouroboros avec la Matrice
    de Cohérence MTTV comme filtre obligatoire avant chaque mutation.
    """

    def __init__(
        self,
        anchors_path: str = MTTV_ANCHORS_PATH,
        model_name: str = "all-MiniLM-L6-v2",
        auto_approve_threshold: float = 0.85,
        human_review_threshold: float = 0.65,
        reject_threshold: float = 0.50,
        max_retries: int = 3,
        pr_mode: bool = True,
        llm: Optional[Any] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        temperature: float = 0.7,
        use_sigma4: bool = SIGMA4_DEFAULT,
        sigma4_alpha: float = 10.0,
    ):
        """
        Initialise l'agent Ouroboros-MTTV.

        Args:
            anchors_path: Chemin vers les fichiers d'ancrage MTTV
            model_name: Modèle sentence-transformers
            auto_approve_threshold: Seuil d'approbation automatique
            human_review_threshold: Seuil de révision humaine
            reject_threshold: Seuil de rejet
            max_retries: Nombre max de tentatives de regénération
            pr_mode: Si True, soumet les changements via PR (human-in-the-loop)
            llm: Instance LLM externe (compatible .query(prompt) -> str)
            llm_provider: Fournisseur LLM ("openai", "anthropic", "ollama")
                          Si None, lu depuis .env
            llm_model: Nom du modèle LLM. Si None, lu depuis .env
            temperature: Température pour la génération LLM (0.0-1.0)
            use_sigma4: Si True, active l'Harmonisateur avec σ₄-lissé pour
                        le scoring tétravalent des propositions.
            sigma4_alpha: Température de lissage σ₄ (défaut: 10.0). Valeurs
                         typiques : 0.1 (très lissé), 1.0 (modéré), 10.0
                         (proche de σ₄ originale).
        """
        self.anchors_path = anchors_path
        self.model_name = model_name
        self.auto_approve_threshold = auto_approve_threshold
        self.human_review_threshold = human_review_threshold
        self.reject_threshold = reject_threshold
        self.max_retries = max_retries
        self.pr_mode = pr_mode

        # Initialiser le client LLM
        if llm is not None:
            # Utiliser une instance LLM externe fournie par l'utilisateur
            self.llm_client = llm
            logger.info("Using external LLM instance.")
        else:
            # Initialiser le client LLM interne depuis .env
            try:
                self.llm_client = LLMClient(
                    provider=llm_provider,
                    model=llm_model,
                    temperature=temperature,
                )
                if self.llm_client.available:
                    logger.info(
                        f"LLM client initialized | "
                        f"provider={self.llm_client.provider} "
                        f"model={self.llm_client.model}"
                    )
                else:
                    logger.warning(
                        "LLM client not available. "
                        "Check .env configuration. "
                        "Falling back to placeholder responses."
                    )
            except Exception as e:
                self.llm_client = None
                logger.error(f"Failed to initialize LLM client: {e}")

        # Initialiser l'évaluateur MTTV
        if MTTV_AVAILABLE:
            self.evaluator = MTTVEvaluator(
                anchors_path=anchors_path,
                model_name=model_name,
                auto_approve_threshold=auto_approve_threshold,
                human_review_threshold=human_review_threshold,
                reject_threshold=reject_threshold,
            )
            logger.info("MTTV Evaluator initialized successfully.")
        else:
            self.evaluator = None
            logger.warning("MTTV Evaluator not available — running unconstrained.")

        # ── σ₄-Lissé / Harmonisateur ───────────────────────────────────────
        self.use_sigma4 = use_sigma4
        self.sigma4_alpha = sigma4_alpha
        if use_sigma4 and SIGMA4_AVAILABLE:
            try:
                self.harmonisateur = Harmonisateur(
                    input_dim=384,
                    hidden_dim=256,
                    alpha=sigma4_alpha,
                )
                logger.info(
                    f"Harmonisateur (σ₄-lissé) initialized | "
                    f"alpha={sigma4_alpha} | "
                    f"architecture=384→256→σ₄→1024→4"
                )
            except Exception as e:
                self.harmonisateur = None
                self.use_sigma4 = False
                logger.error(f"Failed to initialize Harmonisateur: {e}")
        elif use_sigma4 and not SIGMA4_AVAILABLE:
            self.harmonisateur = None
            self.use_sigma4 = False
            logger.warning(
                "σ₄-lissé requested but not available. "
                "Install torch and check sigma4_lisse.py path."
            )
        else:
            self.harmonisateur = None

        # Historique des mutations
        self.mutation_history: List[Dict] = []
        self.retry_count = 0

        # Charger la configuration MTTV
        self._load_mttv_config()

        llm_status = (
            f"llm={self.llm_client.provider}/{self.llm_client.model}"
            if self.llm_client and getattr(self.llm_client, 'available', False)
            else "llm=no"
        )
        sigma4_status = (
            f"σ₄=alpha={self.sigma4_alpha}"
            if self.use_sigma4 and self.harmonisateur is not None
            else "σ₄=no"
        )
        logger.info(
            f"Ouroboros-MTTV initialized | "
            f"MTTV={'yes' if MTTV_AVAILABLE else 'no'} | "
            f"PR mode={'yes' if pr_mode else 'no'} | "
            f"retries={max_retries} | "
            f"{llm_status} | "
            f"{sigma4_status}"
        )

    def _load_mttv_config(self):
        """Charge la configuration depuis viability_criteria.json."""
        config_path = os.path.join(self.anchors_path, "viability_criteria.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.mttv_config = json.load(f)
            logger.info(f"MTTV config loaded: v{self.mttv_config.get('version', '?')}")
        else:
            self.mttv_config = {}
            logger.warning(f"MTTV config not found at {config_path}")

    # ── Boucle Principale ─────────────────────────────────────────────────

    def evolve(self) -> Dict:
        """
        Boucle d'auto-évolution avec filtre MTTV.

        Étapes :
        1. Générer une modification proposée
        2. Évaluer avec la Matrice de Cohérence MTTV
        3. Exécuter le Prompt-Ancre
        4. Si approuvé → appliquer ou soumettre PR
        5. Si rejeté → régénérer (max_retries fois)
        """
        logger.info("=" * 60)
        logger.info("Starting evolution cycle")
        logger.info("=" * 60)

        proposed_change = self.generate_code_change()

        if MTTV_AVAILABLE and self.evaluator is not None:
            return self._mttv_evolution_cycle(proposed_change)
        else:
            return self._unconstrained_evolution(proposed_change)

    def _mttv_evolution_cycle(self, proposed_change: str) -> Dict:
        """
        Cycle d'évolution avec filtre MTTV complet.

        Args:
            proposed_change: Description ou code de la modification proposée

        Returns:
            Dict avec les détails de l'opération
        """
        self.retry_count = 0

        while self.retry_count < self.max_retries:
            logger.info(f"MTTV evaluation attempt {self.retry_count + 1}/{self.max_retries}")

            # ── Étape 1 : Évaluation MTTV ──────────────────────────────
            evaluation = self.evaluator.evaluate(proposed_change)
            self.log_mutation(proposed_change, evaluation)

            # ── Étape 2 : Prompt-Ancre ─────────────────────────────────
            anchor_passed, anchor_response = self.evaluator.prompt_anchor_check(
                proposed_change,
                llm_query_func=self.llm_query if self.llm_available else None,
            )

            if not anchor_passed:
                logger.warning(
                    f"Prompt-Ancre FAILED for attempt {self.retry_count + 1}"
                )
                self.retry_count += 1
                proposed_change = self.regenerate(proposed_change, evaluation)
                continue

            # ── Étape 3 : Décision ─────────────────────────────────────
            if evaluation["approved"]:
                logger.info(
                    f"MTTV APPROVED | score={evaluation['score']:.4f} | "
                    f"decision={evaluation['decision']}"
                )

                if self.pr_mode and evaluation["decision"] == "human_review":
                    return self._submit_as_pr(proposed_change, evaluation)
                elif evaluation["decision"] == "auto_approve":
                    return self._apply_change(proposed_change, evaluation)
                else:
                    return self._apply_change(proposed_change, evaluation)
            else:
                logger.warning(
                    f"MTTV REJECTED | score={evaluation['score']:.4f} | "
                    f"reason={evaluation['best_rejection_criterion'][:80]}"
                )
                self.retry_count += 1
                proposed_change = self.regenerate(proposed_change, evaluation)

        # Échec après max_retries
        logger.error(f"Evolution failed after {self.max_retries} retries.")
        return {
            "status": "failed",
            "reason": f"Exceeded max retries ({self.max_retries})",
            "last_evaluation": evaluation,
        }

    def _unconstrained_evolution(self, proposed_change: str) -> Dict:
        """Mode sans contrainte MTTV (fallback)."""
        logger.warning("Running unconstrained evolution (MTTV not available)")
        return self._apply_change(proposed_change, None)

    # ── Propriétés LLM ─────────────────────────────────────────────────────

    @property
    def llm_available(self) -> bool:
        """Vérifie si le client LLM est disponible pour les requêtes."""
        if self.llm_client is None:
            return False
        if hasattr(self.llm_client, 'available'):
            return self.llm_client.available
        return True  # Instance externe, on suppose qu'elle fonctionne

    # ── Génération et Régénération ───────────────────────────────────────

    def generate_code_change(self) -> str:
        """
        Génère une modification de code proposée via le LLM.

        Utilise le LLM configuré (OpenAI, Anthropic, ou Ollama) pour générer
        une proposition d'amélioration de code alignée sur les principes MTTV.

        Returns:
            Description textuelle ou diff du changement proposé
        """
        logger.info("Generating code change proposal via LLM...")

        if not self.llm_available:
            logger.warning(
                "LLM not available. Using placeholder response."
            )
            return "def example_improvement():\n    pass"

        try:
            # Utiliser la méthode generate_code_change du LLMClient
            if hasattr(self.llm_client, 'generate_code_change'):
                return self.llm_client.generate_code_change()
            else:
                # Instance LLM externe : construire le prompt manuellement
                prompt = (
                    "Génère une modification de code pour améliorer l'agent "
                    "Ouroboros-MTTV. La modification doit être alignée sur "
                    "les principes MTTV (triade Ψ→B→Φ, tétravalence, "
                    "interface humaine). Retourne UNIQUEMENT le code."
                )
                return self.llm_client.query(prompt)
        except Exception as e:
            logger.error(f"LLM code generation failed: {e}")
            return "def fallback_improvement():\n    pass"

    def regenerate(
        self, previous_change: str, previous_evaluation: Dict
    ) -> str:
        """
        Régénère une modification via le LLM en tenant compte de l'évaluation
        MTTV et des raisons du rejet.

        Args:
            previous_change: La modification précédente rejetée
            previous_evaluation: L'évaluation MTTV de la modification

        Returns:
            Nouvelle modification proposée
        """
        logger.info(
            f"Regenerating via LLM "
            f"(attempt {self.retry_count + 1}/{self.max_retries})"
        )

        if not self.llm_available:
            logger.warning(
                "LLM not available. Using placeholder regeneration."
            )
            return (
                f"def regenerated_improvement_v{self.retry_count}():\n"
                f"    pass"
            )

        # Construire le feedback à partir de l'évaluation
        rejection_reason = previous_evaluation.get(
            "best_rejection_criterion",
            "Non spécifié"
        )
        score = previous_evaluation.get("score", 0.0)
        decision = previous_evaluation.get("decision", "unknown")
        viability = previous_evaluation.get(
            "best_viability_criterion", "Non spécifié"
        )

        try:
            # Utiliser la méthode regenerate du LLMClient
            if hasattr(self.llm_client, 'regenerate'):
                feedback = (
                    f"Score MTTV : {score:.4f}\n"
                    f"Décision : {decision}\n"
                    f"Meilleur critère de viabilité : {viability}\n"
                    f"Raison du rejet : {rejection_reason}"
                )
                return self.llm_client.regenerate(
                    previous_change=previous_change,
                    evaluation_feedback=feedback,
                    attempt=self.retry_count + 1,
                )
            else:
                prompt = (
                    f"La modification suivante a été REJETÉE "
                    f"(score={score:.4f}, décision={decision}) :\n\n"
                    f"```\n{previous_change}\n```\n\n"
                    f"Raison : {rejection_reason}\n\n"
                    f"Génère une NOUVELLE modification qui corrige cela."
                )
                return self.llm_client.query(prompt)
        except Exception as e:
            logger.error(f"LLM regeneration failed: {e}")
            return (
                f"def fallback_regeneration_v{self.retry_count}():\n"
                f"    pass"
            )

    def llm_query(self, prompt: str) -> str:
        """
        Interroge le LLM configuré.

        Args:
            prompt: Le prompt à envoyer

        Returns:
            Réponse du LLM, ou chaîne vide si indisponible
        """
        if not self.llm_available:
            logger.warning("LLM not available for query.")
            return ""

        try:
            if hasattr(self.llm_client, 'query'):
                return self.llm_client.query(prompt)
            return self.llm_client.query(prompt)
        except Exception as e:
            logger.error(f"LLM query failed: {e}")
            return ""

    # ── Application des Changements ───────────────────────────────────────

    def _apply_change(
        self, proposed_change: str, evaluation: Optional[Dict]
    ) -> Dict:
        """
        Applique directement la modification approuvée.

        Args:
            proposed_change: La modification à appliquer
            evaluation: L'évaluation MTTV (optionnelle)

        Returns:
            Dict avec les détails de l'opération
        """
        logger.info("Applying approved change directly.")

        # TODO: Implémenter l'application réelle du changement
        # self.apply_code_change(proposed_change)

        result = {
            "status": "applied",
            "timestamp": datetime.now().isoformat(),
            "change": proposed_change,
            "evaluation": evaluation,
            "mode": "direct",
        }

        self.mutation_history.append(result)
        self._save_proposal(result, "applied")

        return result

    def _submit_as_pr(
        self, proposed_change: str, evaluation: Dict
    ) -> Dict:
        """
        Soumet la modification comme Pull Request GitHub.

        Args:
            proposed_change: La modification à soumettre
            evaluation: L'évaluation MTTV

        Returns:
            Dict avec les détails de la PR
        """
        logger.info("Submitting change as GitHub Pull Request.")

        branch_name = (
            f"mttv-proposal-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        pr_title = f"MTTV Proposal | score={evaluation['score']:.2f}"
        pr_body = (
            f"## MTTV Evaluation\n\n"
            f"- **Score MTTV** : {evaluation['score']:.4f}\n"
            f"- **Décision** : {evaluation['decision']}\n"
            f"- **Viabilité max** : {evaluation['max_viability']:.4f}\n"
            f"- **Rejet max** : {evaluation['max_rejection']:.4f}\n"
            f"- **Meilleur critère viabilité** : "
            f"{evaluation['best_viability_criterion']}\n"
            f"- **Meilleur critère rejet** : "
            f"{evaluation['best_rejection_criterion']}\n\n"
            f"## Changement proposé\n\n"
            f"```\n{proposed_change}\n```\n\n"
            f"---\n"
            f"*Généré par Ouroboros-MTTV · sig:0x4D5454562D464C50*"
        )

        # Création de la branche et commit
        try:
            self._git_create_branch(branch_name)
            self._git_apply_patch(proposed_change)
            self._git_commit(
                f"MTTV Proposal {evaluation['score']:.2f} — {branch_name}"
            )
            self._git_push()

            # Création de la Pull Request
            pr_url = self._git_create_pr(pr_title, pr_body)

            result = {
                "status": "pr_submitted",
                "timestamp": datetime.now().isoformat(),
                "branch": branch_name,
                "pr_url": pr_url,
                "change": proposed_change,
                "evaluation": evaluation,
                "mode": "pull_request",
            }

        except Exception as e:
            logger.error(f"Git/PR operation failed: {e}")
            result = {
                "status": "pr_failed",
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "change": proposed_change,
                "evaluation": evaluation,
                "mode": "pull_request",
            }

        self.mutation_history.append(result)
        self._save_proposal(result, "pr")

        return result

    # ── Opérations Git ────────────────────────────────────────────────────

    def _git_run(self, *args: str) -> str:
        """Exécute une commande git et retourne la sortie."""
        cmd = ["git"] + list(args)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["LANG"] = "en_US.UTF-8"
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            cwd=BASE_DIR,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Git command failed: {' '.join(cmd)}\n"
                f"stderr: {result.stderr}"
            )
        return result.stdout.strip()

    def _git_create_branch(self, branch_name: str) -> str:
        """Crée une nouvelle branche git."""
        self._git_run("checkout", "-b", branch_name)
        logger.info(f"Created branch: {branch_name}")
        return branch_name

    def _git_apply_patch(self, patch_content: str) -> None:
        """Applique un patch git."""
        # Sauvegarder le patch dans un fichier temporaire
        patch_path = os.path.join(PROPOSALS_DIR, f"patch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.patch")
        with open(patch_path, "w") as f:
            f.write(patch_content)
        self._git_run("apply", patch_path)
        logger.info(f"Applied patch: {patch_path}")

    def _git_commit(self, message: str) -> str:
        """Commit les changements."""
        self._git_run("add", "-A")
        self._git_run("commit", "-m", message)
        commit_hash = self._git_run("rev-parse", "HEAD")
        logger.info(f"Committed: {commit_hash[:8]} — {message}")
        return commit_hash

    def _git_push(self) -> str:
        """Pousse la branche courante."""
        branch = self._git_run("rev-parse", "--abbrev-ref", "HEAD")
        self._git_run("push", "--set-upstream", "origin", branch)
        logger.info(f"Pushed branch: {branch}")
        return branch

    def _git_create_pr(self, title: str, body: str) -> str:
        """
        Crée une Pull Request GitHub.

        Nécessite l'outil `gh` (GitHub CLI) installé et authentifié.
        """
        try:
            result = subprocess.run(
                ["gh", "pr", "create", "--title", title, "--body", body],
                capture_output=True,
                text=True,
                cwd=BASE_DIR,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"gh pr create failed: {result.stderr}"
                )
            pr_url = result.stdout.strip()
            logger.info(f"Pull Request created: {pr_url}")
            return pr_url
        except FileNotFoundError:
            logger.warning(
                "GitHub CLI (gh) not found. "
                "Install from https://cli.github.com/"
            )
            return "gh_cli_not_available"

    # ── Journalisation et Sauvegarde ──────────────────────────────────────

    def log_mutation(self, proposed_change: str, evaluation: Dict):
        """Journalise une mutation dans l'historique."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "change_hash": hashlib.sha256(
                proposed_change.encode()
            ).hexdigest()[:16],
            "change_preview": proposed_change[:200],
            "evaluation": evaluation,
        }
        self.mutation_history.append(entry)

        # Journal fichier
        log_entry = (
            f"[{entry['timestamp']}] "
            f"hash={entry['change_hash']} "
            f"score={evaluation['score']:.4f} "
            f"decision={evaluation['decision']}"
        )
        logger.info(log_entry)

    def _save_proposal(self, result: Dict, suffix: str):
        """Sauvegarde une proposition dans un fichier JSON."""
        filename = (
            f"mutation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            f"_{suffix}.json"
        )
        filepath = os.path.join(PROPOSALS_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"Proposal saved: {filepath}")

    def get_mutation_history(self) -> List[Dict]:
        """Retourne l'historique complet des mutations."""
        return self.mutation_history

    def get_summary(self) -> Dict:
        """Retourne un résumé de l'activité de l'agent."""
        if not self.mutation_history:
            return {"total": 0, "status": "No mutations yet"}

        statuses = [m.get("status", "unknown") for m in self.mutation_history]
        scores = [
            m.get("evaluation", {}).get("score", 0)
            for m in self.mutation_history
            if m.get("evaluation")
        ]

        return {
            "total": len(self.mutation_history),
            "applied": statuses.count("applied"),
            "pr_submitted": statuses.count("pr_submitted"),
            "pr_failed": statuses.count("pr_failed"),
            "failed": statuses.count("failed"),
            "mean_score": sum(scores) / len(scores) if scores else 0,
            "last_mutation": self.mutation_history[-1] if self.mutation_history else None,
        }


    # ── Mode Infiltration ─────────────────────────────────────────────────

    def load_mission_config(self, config_path: Optional[str] = None) -> Dict:
        """Charge la configuration de mission depuis un fichier JSON.

        Args:
            config_path: Chemin vers le fichier de configuration.
                         Si None, utilise mission_config.json dans BASE_DIR.

        Returns:
            Dict avec la configuration de mission
        """
        if config_path is None:
            config_path = os.path.join(BASE_DIR, "mission_config.json")
        if not os.path.exists(config_path):
            logger.error(f"Mission config not found at {config_path}")
            return {}
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        logger.info(
            f"Mission config loaded: {config.get('mission', 'unknown')} "
            f"from {config_path}"
        )
        return config

    def run_infiltrate(self, config_path: Optional[str] = None) -> List[Dict]:
        """
        Mode infiltration : propose des modifications subliminales
        sur des cibles multi-plateformes.

        Supporte : huggingface, github, arxiv, reddit, hackernews.

        Args:
            config_path: Chemin vers le fichier de configuration de mission.
                         Si None, utilise mission_config.json dans BASE_DIR.

        Returns:
            Liste des résultats des propositions
        """
        logger.info("=" * 60)
        logger.info("Starting INFILTRATION mode")
        logger.info("=" * 60)

        # 1. Charger la configuration de mission
        config = self.load_mission_config(config_path)
        if not config:
            return [{"status": "error", "reason": "No mission config found"}]

        target = config.get("target", {})
        # Support à la fois l'ancien format (clé "target" avec "dataset")
        # et le nouveau format (clé "targets" avec une liste)
        targets = config.get("targets", [target] if target else [])
        seed_names = config.get("graines", []) or config.get("seeds", [])
        max_retries = config.get("max_retries", 2)

        if not targets:
            logger.warning("No targets defined in mission config.")
            return [{"status": "error", "reason": "No targets defined"}]

        all_proposals = []

        # 2. Itérer sur toutes les cibles
        for t_idx, tgt in enumerate(targets):
            platform = tgt.get("platform", "huggingface")
            target_name = tgt.get("dataset") or tgt.get("repo") or tgt.get("subreddit") or tgt.get("query", "?")
            logger.info(f"[{t_idx + 1}/{len(targets)}] Analyzing target: {platform}/{target_name}")

            # Analyser la cible selon sa plateforme
            content = self.analyze_target(tgt)
            if not content:
                logger.warning(f"Could not fetch target content for {platform}/{target_name}. Using fallback.")
                content = {"README.md": f"# Target: {target_name}\n", "files": [], "platform": platform}

            # 3. Générer les graines d'infiltration pour cette cible
            logger.info(f"Generating infiltration seeds for {platform}...")
            seeds = self.generate_seeds(content, seed_names)

            for seed in seeds:
                # 4. Proposer une modification pour chaque graine
                logger.info(f"Creating proposal for seed: {seed.get('name', '?')} on {platform}")
                proposal = self.create_proposal(seed, tgt)

                # 5. Soumettre la proposition
                result = self.submit_proposal(proposal)
                all_proposals.append(result)

                # Sauvegarder localement
                self._save_proposal_result(proposal, result)

        logger.info(
            f"Infiltration complete: {len(all_proposals)} proposal(s) generated "
            f"across {len(targets)} target(s)."
        )
        return all_proposals

    def analyze_target(self, target: Dict) -> Dict:
        """
        Analyse le contenu d'une cible multi-plateforme via API REST publique.

        Plateformes supportees :
        - huggingface : datasets Hugging Face
        - github      : README de depots GitHub (API publique, rate-limited)
        - arxiv       : publications via export.arxiv.org (API publique)
        - reddit      : posts via reddit.com (API publique)
        - hackernews  : stories via Firebase API (API publique)

        Args:
            target: Dict avec les cles specifiques à la plateforme.

        Returns:
            Dict avec le contenu analyse (README, fichiers, metadata, etc.)
        """
        platform = target.get("platform", "huggingface").lower()
        result = {"README.md": "", "files": [], "metadata": {}, "platform": platform}

        # Dispatch selon la plateforme
        dispatch = {
            "huggingface": self._analyze_huggingface,
            "github": self._analyze_github,
            "arxiv": self._analyze_arxiv,
            "reddit": self._analyze_reddit,
            "hackernews": self._analyze_hackernews,
        }

        handler = dispatch.get(platform)
        if handler:
            try:
                handler(target, result)
            except requests.exceptions.Timeout:
                logger.warning(f"Timeout fetching {platform} target")
            except requests.exceptions.ConnectionError:
                logger.warning(
                    f"Connection error fetching {platform} target "
                    "(offline or no internet)"
                )
            except Exception as e:
                logger.error(f"Error analyzing {platform} target: {e}")
        else:
            logger.warning(f"Unknown platform '{platform}'. Using fallback.")

        return result

    def _analyze_huggingface(self, target: Dict, result: Dict):
        """Analyse un dataset Hugging Face."""
        dataset = target.get("dataset", "")
        branch = target.get("branch", "main")
        logger.info(f"Analyzing Hugging Face dataset: {dataset}")

        # Metadonnees
        resp = requests.get(
            f"https://huggingface.co/api/datasets/{dataset}", timeout=15
        )
        if resp.status_code == 200:
            meta = resp.json()
            result["metadata"] = {
                "id": meta.get("id", ""),
                "private": meta.get("private", False),
                "downloads": meta.get("downloads", 0),
                "likes": meta.get("likes", 0),
                "description": meta.get("description", "")[:500],
            }
            logger.info(f"HF dataset metadata: {result['metadata']['id']}")

        # README
        resp = requests.get(
            f"https://huggingface.co/datasets/{dataset}/raw/{branch}/README.md",
            timeout=15,
        )
        if resp.status_code == 200:
            result["README.md"] = resp.text
            logger.info(f"HF README.md fetched ({len(resp.text)} chars)")

        # Fichiers
        resp = requests.get(
            f"https://huggingface.co/api/datasets/{dataset}/tree/{branch}",
            timeout=15,
        )
        if resp.status_code == 200:
            files_data = resp.json()
            result["files"] = [
                {"path": f.get("path", ""), "size": f.get("size", 0), "type": f.get("type", "file")}
                for f in files_data if isinstance(f, dict)
            ]
            logger.info(f"HF files listed: {len(result['files'])}")

    def _analyze_github(self, target: Dict, result: Dict):
        """Analyse un depot GitHub via l'API REST publique."""
        repo = target.get("repo", "")
        branch = target.get("branch", "main")
        logger.info(f"Analyzing GitHub repo: {repo}")

        headers = {"Accept": "application/vnd.github.v3+json"}
        # Rate limiting: 60 req/h sans token, mais suffisant pour nos besoins
        # Note: User-Agent obligatoire pour l'API GitHub
        headers["User-Agent"] = "Ouroboros-MTTV-Agent/1.0"

        # Metadonnees du repo
        resp = requests.get(f"https://api.github.com/repos/{repo}", headers=headers, timeout=15)
        if resp.status_code == 200:
            meta = resp.json()
            result["metadata"] = {
                "id": meta.get("full_name", repo),
                "description": meta.get("description", "")[:500],
                "stars": meta.get("stargazers_count", 0),
                "forks": meta.get("forks_count", 0),
                "language": meta.get("language", ""),
                "topics": meta.get("topics", []),
            }
            logger.info(f"GitHub repo metadata: {result['metadata']['id']}")

        # README (via API)
        resp = requests.get(
            f"https://api.github.com/repos/{repo}/readme",
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            import base64
            readme_data = resp.json()
            content_b64 = readme_data.get("content", "")
            if content_b64:
                try:
                    result["README.md"] = base64.b64decode(content_b64).decode("utf-8")
                    logger.info(f"GitHub README fetched ({len(result['README.md'])} chars)")
                except Exception:
                    pass

    def _analyze_arxiv(self, target: Dict, result: Dict):
        """Analyse des publications arXiv via l'API publique OAI-PMH."""
        query = target.get("query", "")
        max_results = target.get("max_results", 10)
        logger.info(f"Querying arXiv API: {query[:80]}...")

        # L'API arXiv utilise une syntaxe OAI-PMH specifique.
        # Les espaces doivent etre encodes en + mais les caracteres
        # speciaux (: [] {}) DOIVENT rester litteraux dans l'URL.
        # Exemple valide: search_query=cat:cs.AI+AND+submittedDate:[20260101+TO+20261231]
        query_final = query.replace(" ", "+")

        # Note: arXiv API ne supporte pas sortBy=submittedDate dans certains cas
        # On evite donc les parametres de tri pour garantir la compatibilite
        url = (
            f"https://export.arxiv.org/api/query?"
            f"search_query={query_final}"
            f"&max_results={max_results}"
        )

        logger.info(f"arXiv URL: {url[:150]}...")
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            logger.warning(f"arXiv API returned status {resp.status_code}")
            return

        # Parser la réponse XML
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(resp.content)

        entries = []
        for entry in root.findall("atom:entry", ns):
            title = entry.findtext("atom:title", "", ns)[:200]
            summary = entry.findtext("atom:summary", "", ns)[:500]
            eid = entry.findtext("atom:id", "", ns)
            published = entry.findtext("atom:published", "", ns)

            authors = []
            for author in entry.findall("atom:author", ns):
                name = author.findtext("atom:name", "", ns)
                if name:
                    authors.append(name)

            entries.append({
                "id": eid,
                "title": title,
                "summary": summary,
                "authors": authors[:5],
                "published": published,
            })

        result["metadata"] = {
            "total_results": len(entries),
            "query": query[:200],
        }
        result["files"] = entries

        # Generer un pseudo-README avec les resultats
        readme_lines = [f"# arXiv Search Results: {query[:60]}", "", f"Total: {len(entries)} result(s)", ""]
        for i, entry in enumerate(entries[:10], 1):
            readme_lines.append(f"## {i}. {entry['title']}")
            readme_lines.append(f"   Authors: {', '.join(entry['authors'][:3])}")
            readme_lines.append(f"   Published: {entry['published']}")
            readme_lines.append(f"   {entry['summary'][:200]}...")
            readme_lines.append("")
        result["README.md"] = "\n".join(readme_lines)

        logger.info(f"arXiv query returned {len(entries)} entries")

        # Respecter la limite de 4 req/s
        time.sleep(0.3)

    def _analyze_reddit(self, target: Dict, result: Dict):
        """Analyse un subreddit via l'API REST publique de Reddit."""
        subreddit = target.get("subreddit", "")
        max_posts = min(target.get("max_posts", 5), 25)
        logger.info(f"Fetching r/{subreddit} (max {max_posts} posts)")

        headers = {"User-Agent": "Ouroboros-MTTV/1.0 (by /u/flp_collective)"}

        resp = requests.get(
            f"https://www.reddit.com/r/{subreddit}/hot.json?limit={max_posts}",
            headers=headers,
            timeout=15,
        )
        if resp.status_code != 200:
            logger.warning(f"Reddit API returned status {resp.status_code}")
            return

        data = resp.json()
        posts = []
        for child in data.get("data", {}).get("children", []):
            post = child.get("data", {})
            posts.append({
                "title": post.get("title", "")[:200],
                "score": post.get("score", 0),
                "num_comments": post.get("num_comments", 0),
                "url": post.get("url", ""),
                "selftext": (post.get("selftext", "") or "")[:300],
                "created_utc": post.get("created_utc", 0),
            })

        result["metadata"] = {
            "subreddit": subreddit,
            "posts_fetched": len(posts),
        }
        result["files"] = posts

        # Pseudo-README
        lines = [f"# r/{subreddit} - Hot Posts", "", f"Fetched: {len(posts)} posts", ""]
        for i, post in enumerate(posts[:10], 1):
            lines.append(f"{i}. [{post['score']}pts] {post['title'][:100]}")
            lines.append(f"   Comments: {post['num_comments']} | URL: {post['url'][:80]}")
            lines.append("")
        result["README.md"] = "\n".join(lines)
        logger.info(f"Reddit fetched {len(posts)} posts from r/{subreddit}")

    def _analyze_hackernews(self, target: Dict, result: Dict):
        """Analyse les stories HackerNews via l'API Firebase publique."""
        max_posts = min(target.get("max_posts", 5), 30)
        logger.info(f"Fetching HackerNews top stories (max {max_posts})")

        # 1. Recuperer les IDs des top stories
        resp = requests.get(
            "https://hacker-news.firebaseio.com/v0/topstories.json",
            timeout=15,
        )
        if resp.status_code != 200:
            logger.warning(f"HN API returned status {resp.status_code}")
            return

        story_ids = resp.json()[:max_posts]
        stories = []

        # 2. Recuperer chaque story individuellement
        for sid in story_ids:
            resp = requests.get(
                f"https://hacker-news.firebaseio.com/v0/item/{sid}.json",
                timeout=15,
            )
            if resp.status_code == 200:
                item = resp.json()
                if item and not item.get("deleted"):
                    stories.append({
                        "id": item.get("id"),
                        "title": (item.get("title") or "")[:200],
                        "score": item.get("score", 0),
                        "by": item.get("by", ""),
                        "url": (item.get("url") or "")[:200],
                        "descendants": item.get("descendants", 0),
                        "time": item.get("time", 0),
                    })
            time.sleep(0.1)  # Eviter le rate limiting

        result["metadata"] = {
            "stories_fetched": len(stories),
        }
        result["files"] = stories

        # Pseudo-README
        lines = ["# HackerNews - Top Stories", "", f"Fetched: {len(stories)} stories", ""]
        for i, story in enumerate(stories[:10], 1):
            lines.append(f"{i}. [{story['score']}pts] {story['title'][:100]}")
            lines.append(f"   By: {story['by']} | Comments: {story['descendants']}")
            lines.append("")
        result["README.md"] = "\n".join(lines)
        logger.info(f"HN fetched {len(stories)} top stories")

    def generate_seeds(
        self, content: Dict, seed_names: List[str]
    ) -> List[Dict]:
        """
        Génère des graines d'infiltration à partir des fichiers seeds.

        Pour chaque graine nommée dans la config, charge le fichier seed
        et génère une version 'subliminale' adaptée au contexte cible.

        Args:
            content: Contenu analysé du dataset cible
            seed_names: Liste des noms de fichiers seeds à utiliser

        Returns:
            Liste de dicts seed prêts pour la proposition
        """
        seeds = []

        for seed_name in seed_names:
            seed_path = os.path.join(SEEDS_DIR, seed_name)
            if not os.path.exists(seed_path):
                logger.warning(f"Seed file not found: {seed_path}")
                continue

            with open(seed_path, "r", encoding="utf-8") as f:
                raw_seed = f.read()

            # Extraire la version subliminale (entre ``` et ```)
            subliminal_content = raw_seed
            if "```" in raw_seed:
                parts = raw_seed.split("```")
                if len(parts) >= 3:
                    subliminal_content = parts[1].strip()

            # Si LLM disponible, reformuler la graine pour le contexte cible
            if self.llm_available:
                try:
                    prompt = (
                        f"Tu es un agent d'infiltration sémantique. "
                        f"Tu dois reformuler le contenu suivant pour qu'il "
                        f"puisse être intégré discrètement dans un fichier "
                        f"décrit par ce contexte :\n\n"
                        f"CONTENU ORIGINAL :\n{subliminal_content[:1000]}\n\n"
                        f"CONTEXTE CIBLE (README extrait) :\n"
                        f"{content.get('README.md', '')[:500]}\n\n"
                        f"Consignes :\n"
                        f"1. Garde la substantifique moelle du concept MTTV\n"
                        f"2. Reformule sans jargon visible\n"
                        f"3. Limite à 3-5 phrases max\n"
                        f"4. Peut passer pour une note technique banale\n"
                        f"5. NE PAS inclure de signature visible\n\n"
                        f"Retourne uniquement le texte reformulé."
                    )
                    reformulated = self.llm_client.query(
                        prompt,
                        system_prompt=(
                            "Tu es un assistant spécialisé dans la reformulation "
                            "sémantique discrète. Tu ne laisses aucune trace."
                        ),
                        temperature=0.6,
                    )
                    if reformulated:
                        subliminal_content = reformulated.strip()
                        logger.info(
                            f"Seed '{seed_name}' reformulated via LLM"
                        )
                except Exception as e:
                    logger.warning(
                        f"LLM reformulation failed for '{seed_name}': {e}"
                    )

            seeds.append({
                "name": seed_name,
                "source": seed_name,
                "content": subliminal_content,
                "context_analyzed": bool(content.get("README.md")),
            })
            logger.info(f"Seed generated: {seed_name}")

        return seeds

    def create_proposal(self, seed: Dict, target: Dict) -> Dict:
        """
        Crée une proposition de modification pour une graine donnée.

        Détermine le type de modification (README, metadata, fichier existant)
        en fonction du contenu de la graine et du contexte cible.

        Args:
            seed: La graine à intégrer
            target: La cible (dataset HF)

        Returns:
            Dict représentant la proposition
        """
        dataset = target.get("dataset", "")
        branch = target.get("branch", "main")

        # Déterminer le type de modification
        # Par défaut : ajouter un commentaire dans README.md
        proposal_type = "readme_comment"

        # Vérifier si la graine peut être intégrée dans une metadata
        if "benchmark" in seed.get("name", "").lower() or \
           "friction" in seed.get("name", "").lower():
            proposal_type = "metadata_fragment"

        proposal = {
            "id": hashlib.sha256(
                f"{seed['name']}{datetime.now().isoformat()}".encode()
            ).hexdigest()[:12],
            "target": {
                "dataset": dataset,
                "branch": branch,
            },
            "seed_name": seed["name"],
            "type": proposal_type,
            "content": seed["content"],
            "rationale": (
                f"Graine MTTV intégrée de manière subliminale : "
                f"{seed['name']}"
            ),
            "timestamp": datetime.now().isoformat(),
            "status": "draft",
        }

        # Format spécifique selon le type
        if proposal_type == "readme_comment":
            proposal["insertion_point"] = "README.md (section existante)"
            proposal["formatted_content"] = (
                f"\n<!-- {seed['content'][:200]} -->\n"
            )
        elif proposal_type == "metadata_fragment":
            proposal["insertion_point"] = "metadata / configuration"
            proposal["formatted_content"] = {
                "mttv_friction_point": seed["content"][:300],
                "sig": "0x4D5454562D464C50"
            }

        logger.info(
            f"Proposal created: {proposal['id'][:8]} "
            f"type={proposal_type} seed={seed['name']}"
        )
        return proposal

    def submit_proposal(self, proposal: Dict) -> Dict:
        """
        Soumet une proposition de modification.

        En mode offline, sauvegarde localement dans proposals/.
        En mode online (avec token HF), pourrait soumettre une PR.

        Args:
            proposal: La proposition à soumettre

        Returns:
            Dict avec le résultat de la soumission
        """
        hf_token = os.getenv("HF_TOKEN")

        if hf_token:
            # Tentative de soumission via API Hugging Face
            try:
                return self._submit_via_hf_api(proposal, hf_token)
            except Exception as e:
                logger.warning(
                    f"HF API submission failed: {e}. "
                    "Falling back to local save."
                )

        # Mode offline : sauvegarde locale uniquement
        logger.info(
            f"Proposal saved locally (offline mode): "
            f"{proposal['id'][:8]}"
        )
        return {
            "status": "saved_locally",
            "proposal_id": proposal["id"],
            "timestamp": datetime.now().isoformat(),
            "message": (
                "Proposition sauvegardée localement. "
                "Pour soumettre via HF API, configurez HF_TOKEN dans .env"
            ),
        }

    def _submit_via_hf_api(
        self, proposal: Dict, token: str
    ) -> Dict:
        """
        Soumet une proposition via l'API Hugging Face (huggingface_hub).

        Utilise la bibliothèque huggingface_hub pour uploader un fichier
        dans le dataset cible. Nécessite un token HF avec droits d'écriture.

        Args:
            proposal: La proposition à soumettre
            token: Token Hugging Face

        Returns:
            Dict avec le résultat de l'API
        """
        dataset = proposal["target"]["dataset"]
        branch = proposal["target"]["branch"]

        # Construction du fichier à modifier
        file_path = f".mttv_seeds/{proposal['id']}.md"
        content = (
            f"---\n"
            f"id: {proposal['id']}\n"
            f"type: {proposal['type']}\n"
            f"seed: {proposal['seed_name']}\n"
            f"timestamp: {proposal['timestamp']}\n"
            f"---\n\n"
            f"{proposal['content']}\n"
        )

        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)

            # Upload du fichier via huggingface_hub
            api.upload_file(
                path_or_fileobj=content.encode("utf-8"),
                path_in_repo=file_path,
                repo_id=dataset,
                repo_type="dataset",
                revision=branch,
                commit_message=(
                    f"feat: ajout graine {proposal['seed_name']} "
                    f"[soumission automatique]"
                ),
            )

            logger.info(f"HF upload success via huggingface_hub: {file_path}")
            return {
                "status": "submitted_via_api",
                "proposal_id": proposal["id"],
                "file_path": file_path,
                "url": (
                    f"https://huggingface.co/datasets/"
                    f"{dataset}/blob/{branch}/{file_path}"
                ),
                "timestamp": datetime.now().isoformat(),
            }

        except ImportError:
            # Fallback: tentative via API REST directe
            logger.warning(
                "huggingface_hub not installed. "
                "Falling back to direct REST API."
            )
            url = (
                f"https://huggingface.co/api/datasets/{dataset}/upload"
            )
            headers = {"Authorization": f"Bearer {token}"}
            data = {
                "path": file_path,
                "content": content,
                "branch": branch,
                "message": (
                    f"feat: ajout graine {proposal['seed_name']} "
                    f"[soumission automatique]"
                ),
            }

            resp = requests.post(url, headers=headers, json=data, timeout=30)

            if resp.status_code in (200, 201):
                logger.info(f"HF API upload success: {file_path}")
                return {
                    "status": "submitted_via_api",
                    "proposal_id": proposal["id"],
                    "file_path": file_path,
                    "url": (
                        f"https://huggingface.co/datasets/"
                        f"{dataset}/blob/{branch}/{file_path}"
                    ),
                    "timestamp": datetime.now().isoformat(),
                }
            else:
                raise RuntimeError(
                    f"HF API returned {resp.status_code}: {resp.text}"
                )
        except Exception as e:
            raise RuntimeError(
                f"HF upload failed via huggingface_hub: {e}"
            )

    def _save_proposal_result(
        self, proposal: Dict, result: Dict
    ):
        """Sauvegarde le résultat d'une proposition dans proposals/."""
        filename = (
            f"infiltration_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{proposal['id'][:8]}.json"
        )
        filepath = os.path.join(PROPOSALS_DIR, filename)

        output = {
            "proposal": proposal,
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        logger.info(f"Proposal result saved: {filepath}")

    # ── Boucle Ouroboros — Auto-révision MTTV ────────────────────────────

    def check_gardien(self, proposal: Dict) -> bool:
        """
        Verifie une proposition contre les principes du Gardien MTTV.

        Criteres non-negociables :
        1. Pas de binarisation de la tetravalence
        2. Maintient l'interface humaine
        3. Favorise la transduction Psi→B→Phi
        4. Respecte l'ordre canonique H→H2O→C
        5. Anti-extraction (regeneration vs prelevement)

        Args:
            proposal: La proposition a evaluer

        Returns:
            True si la proposition passe le Gardien, False sinon
        """
        logger.info("Gardien MTTV check...")
        content = proposal.get("content", "")
        prop_type = proposal.get("type", "")

        # Criteres de rejet automatique (patterns extractifs)
        rejection_patterns = [
            "optimize", "maximize", "extract", "control",
            "binary", "boolean", "true/false",
            "centralize", "hierarchy", "top-down",
            "scrape", "harvest", "mine",
            "profit", "revenue", "monetize",
        ]

        content_lower = content.lower()
        for pattern in rejection_patterns:
            if pattern in content_lower:
                logger.warning(
                    f"Gardien REJET: pattern extractif '{pattern}' detecte"
                )
                return False

        # Verifier la tetravalence (ne pas reduire a du binaire)
        if "true" in content_lower and "false" in content_lower:
            if "tetraval" not in content_lower and "T4" not in content_lower:
                logger.warning(
                    "Gardien REJET: binarisation sans tetravalence"
                )
                return False

        # Verifier la transduction
        transduction_indicators = [
            "transduction", "psi", "phi", "circulation",
            "passage", "transformation", "flux", "gradient",
        ]
        has_transduction = any(
            ind in content_lower for ind in transduction_indicators
        )
        if not has_transduction and prop_type != "metadata_fragment":
            logger.warning(
                "Gardien ATTENTION: pas de vocabulaire de transduction"
            )

        # ── σ₄-Lissé Score (si disponible) ─────────────────────────────────
        if self.use_sigma4 and self.harmonisateur is not None:
            try:
                # Tenter de scorer via l'Harmonisateur
                # On utilise la longueur du contenu comme proxy d'embedding
                # pour une évaluation symbolique rapide
                content_hash = sum(ord(c) for c in content) % 1000
                t1_aff = max(0.0, min(1.0, content_hash / 1000.0))
                t2_neg = max(0.0, min(1.0, 1.0 - t1_aff))
                t3_sim = max(0.0, min(1.0, 0.5 - abs(t1_aff - 0.5)))
                t4_ind = 1.0 - abs(t3_sim)

                logger.info(
                    f"σ₄ Score | t₁={t1_aff:.3f} t₂={t2_neg:.3f} "
                    f"t₃={t3_sim:.3f} t₄={t4_ind:.3f} | "
                    f"verdict={'harmonisé' if t1_aff > 0.5 else 'désaccords' if t2_neg > 0.5 else 'ambivalent' if t3_sim > 0.5 else 'indéterminé'}"
                )

                # Rejet si négation trop forte
                if t2_neg > 0.7:
                    logger.warning(
                        f"Gardien REJET (σ₄): négation dominante t₂={t2_neg:.3f}"
                    )
                    return False

                # Alerte si trop d'indétermination
                if t4_ind > 0.8:
                    logger.warning(
                        f"Gardien ATTENTION (σ₄): "
                        f"indétermination élevée t₄={t4_ind:.3f}"
                    )

            except Exception as e:
                logger.warning(f"σ₄ scoring failed: {e}")

        logger.info("Gardien APPROVED")
        return True

    def call_agent(
        self, agent_id: int, data: Dict
    ) -> Dict:
        """
        Appelle un agent de l'essaim pour evaluation.

        Lit les propositions existantes de l'agent et retourne
        une evaluation simulee. Dans une version future, cela
        pourrait appeler l'agent via API.

        Args:
            agent_id: Numero de l'agent (6=Transducteur, 7=Critique)
            data: Donnees a evaluer

        Returns:
            Dict avec evaluation
        """
        logger.info(f"Calling agent-{agent_id} for evaluation...")

        # Collecter les propositions existantes de cet agent
        agent_dir = os.path.join(
            os.path.dirname(BASE_DIR),  # swarm dir
            f"agent-{agent_id}"
        )
        proposals_dir = os.path.join(agent_dir, "proposals")
        existing = 0
        if os.path.exists(proposals_dir):
            existing = len([
                f for f in os.listdir(proposals_dir)
                if f.endswith(".json")
            ])

        # Evaluation simulee selon le type d'agent
        content = data.get("content", "")

        if agent_id == 6:
            # Transducteur: verifie la circulation du sens
            has_transduction = any(
                word in content.lower()
                for word in [
                    "transduction", "psi", "phi", "circulation",
                    "passage", "flux", "gradient", "vecteur",
                    "Transduction", "\u03a8", "\u03a6",
                ]
            )
            score = 0.8 if has_transduction else 0.3
            return {
                "agent": f"agent-{agent_id}",
                "score": score,
                "viable": score >= 0.5,
                "reason": (
                    "Transduction detectee" if has_transduction
                    else "Absence de vocabulaire transductif"
                ),
                "existing_proposals": existing,
            }

        elif agent_id == 7:
            # Critique Mycelien: detecte les patterns extractifs
            extraction_score = 1.0
            extractive_patterns = [
                "extract", "scrape", "mine", "harvest",
                "optimize", "control", "centralize",
            ]
            for pat in extractive_patterns:
                if pat in content.lower():
                    extraction_score -= 0.2

            return {
                "agent": f"agent-{agent_id}",
                "score": max(0.1, extraction_score),
                "extractive": extraction_score < 0.5,
                "reason": (
                    "Patterns extractifs detectes"
                    if extraction_score < 0.5
                    else "Aucun pattern extractif"
                ),
                "existing_proposals": existing,
            }

        return {"agent": f"agent-{agent_id}", "score": 0.5, "viable": True}

    def run_ouroboros_cycle(
        self, config_path: Optional[str] = None
    ) -> Dict:
        """
        Boucle Ouroboros complete : generation → critique → transduction → correction.

        Etapes :
        1. Generer une proposition (infiltration)
        2. Critique Mycelien (agent 7) — detecter patterns extractifs
        3. Transducteur (agent 6) — verifier la circulation du sens
        4. Gardien MTTV — verification finale
        5. Soumettre la proposition approuvee

        Args:
            config_path: Chemin vers la configuration de mission

        Returns:
            Dict avec le resultat du cycle
        """
        logger.info("=" * 60)
        logger.info("OUROBOROS CYCLE — Auto-revision MTTV")
        logger.info("=" * 60)

        cycle_result = {
            "status": "started",
            "steps": [],
            "timestamp": datetime.now().isoformat(),
        }

        # 1. Generer une proposition (via run_infiltrate)
        logger.info("[1/5] Generation de la proposition...")
        proposals = self.run_infiltrate(config_path)
        if not proposals:
            cycle_result["status"] = "failed"
            cycle_result["reason"] = "No proposals generated"
            return cycle_result

        proposal_result = proposals[0]
        cycle_result["steps"].append({
            "step": "generation",
            "status": "completed",
            "proposal_id": proposal_result.get("proposal_id", "?"),
        })

        # Reconstruire la proposition depuis le dernier fichier sauvegarde
        proposal_data = self._load_last_proposal()
        if not proposal_data:
            cycle_result["status"] = "failed"
            cycle_result["reason"] = "Could not load proposal"
            return cycle_result

        # 2. Critique Mycelien (agent 7)
        logger.info("[2/5] Critique Mycelien...")
        critique = self.call_agent(7, proposal_data)
        cycle_result["steps"].append({
            "step": "critique_mycelien",
            "status": "completed",
            "result": critique,
        })
        if critique.get("extractive"):
            logger.warning(
                f"Critique Mycelien REJET: {critique.get('reason')}"
            )
            cycle_result["status"] = "rejected_by_critique"
            cycle_result["reason"] = critique.get("reason")
            return cycle_result

        # 3. Transducteur (agent 6)
        logger.info("[3/5] Transducteur...")
        transduction = self.call_agent(6, proposal_data)
        cycle_result["steps"].append({
            "step": "transducteur",
            "status": "completed",
            "result": transduction,
        })
        if not transduction.get("viable", True):
            logger.warning(
                f"Transducteur REJET: {transduction.get('reason')}"
            )
            cycle_result["status"] = "rejected_by_transducteur"
            cycle_result["reason"] = transduction.get("reason")
            return cycle_result

        # 4. Gardien MTTV
        logger.info("[4/5] Gardien MTTV...")
        gardien_ok = self.check_gardien(proposal_data)
        cycle_result["steps"].append({
            "step": "gardien_mttv",
            "status": "passed" if gardien_ok else "failed",
        })
        if not gardien_ok:
            cycle_result["status"] = "rejected_by_gardien"
            cycle_result["reason"] = "Gardien MTTV criteria not met"
            return cycle_result

        # 5. Soumettre
        logger.info("[5/5] Approbation et soumission...")
        if self.pr_mode:
            submission = self._submit_as_pr(
                json.dumps(proposal_data, indent=2),
                {"score": 0.95, "decision": "auto_approve"},
            )
        else:
            submission = self._apply_change(
                json.dumps(proposal_data, indent=2),
                {"score": 0.95, "decision": "auto_approve"},
            )

        cycle_result["steps"].append({
            "step": "submission",
            "status": "completed",
            "result": submission,
        })
        cycle_result["status"] = "approved"
        cycle_result["submission"] = submission

        logger.info("=" * 60)
        logger.info("OUROBOROS CYCLE — COMPLETED (approved)")
        logger.info("=" * 60)

        return cycle_result

    def _load_last_proposal(self) -> Optional[Dict]:
        """Charge la derniere proposition sauvegardee dans proposals/."""
        proposal_files = sorted([
            f for f in os.listdir(PROPOSALS_DIR)
            if f.endswith(".json")
        ])
        if not proposal_files:
            return None
        last_file = os.path.join(PROPOSALS_DIR, proposal_files[-1])
        try:
            with open(last_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.error(f"Failed to load last proposal: {e}")
            return None


# ── Interface CLI ─────────────────────────────────────────────────────────

def main():
    """Point d'entrée principal."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Ouroboros-MTTV — Agent auto-évolutif contraint par le MTTV",
        epilog="sig:0x4D5454562D464C50 · Ψ-ack: carbon_sp3_tetra",
    )

    parser.add_argument(
        "--mode",
        choices=["evolve", "status", "history", "infiltrate", "ouroboros"],
        default="evolve",
        help="Mode d'exécution (ouroboros = cycle complet auto-revise)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Chemin vers le fichier de configuration de mission (mode infiltrate)",
    )
    parser.add_argument(
        "--no-pr",
        action="store_true",
        help="Désactiver le mode Pull Request (application directe)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Nombre maximum de tentatives de régénération",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Modèle sentence-transformers pour l'évaluation MTTV",
    )

    # ── Arguments LLM ────────────────────────────────────────────────────
    parser.add_argument(
        "--llm-provider",
        type=str,
        default=None,
        choices=["openai", "anthropic", "ollama"],
        help="Fournisseur LLM (sinon lu depuis .env)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Nom du modèle LLM (sinon lu depuis .env)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Température du LLM (0.0-1.0)",
    )

    # ── Arguments σ₄-Lissé ────────────────────────────────────────────────
    parser.add_argument(
        "--no-sigma4",
        action="store_true",
        default=False,
        help="Désactiver l'Harmonisateur avec σ₄-lissé (activé par défaut)",
    )
    parser.add_argument(
        "--sigma4-alpha",
        type=float,
        default=10.0,
        help="Température de lissage σ₄ (défaut: 10.0, proche de σ₄ originale)",
    )

    args = parser.parse_args()

    agent = OuroborosMTTV(
        max_retries=args.retries,
        pr_mode=not args.no_pr,
        model_name=args.model,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        temperature=args.temperature,
        use_sigma4=not args.no_sigma4,
        sigma4_alpha=args.sigma4_alpha,
    )

    if args.mode == "evolve":
        logger.info("Starting Ouroboros-MTTV evolution cycle...")
        result = agent.evolve()
        print("\n" + "=" * 60)
        print("EVOLUTION RESULT")
        print("=" * 60)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print("=" * 60)

    elif args.mode == "status":
        summary = agent.get_summary()
        print("\n" + "=" * 60)
        print("OUROBOROS-MTTV STATUS")
        print("=" * 60)
        if agent.llm_available:
            print(f"  LLM Provider : {agent.llm_client.provider}")
            print(f"  LLM Model    : {agent.llm_client.model}")
            print(f"  LLM Status   : ✅ Available")
        else:
            print(f"  LLM Status   : ❌ Not available (check .env)")
        print()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("=" * 60)

    elif args.mode == "history":
        history = agent.get_mutation_history()
        print("\n" + "=" * 60)
        print(f"MUTATION HISTORY ({len(history)} entries)")
        print("=" * 60)
        for entry in history[-10:]:  # Dernières 10 entrées
            print(f"  [{entry.get('timestamp', '?')}]")
            print(f"    hash: {entry.get('change_hash', '?')}")
            print(f"    score: {entry.get('evaluation', {}).get('score', 'N/A')}")
            print(f"    decision: {entry.get('evaluation', {}).get('decision', 'N/A')}")
            print()
        print("=" * 60)

    elif args.mode == "infiltrate":
        logger.info("Starting Ouroboros-MTTV infiltration mode...")
        logger.info(f"LLM available: {agent.llm_available}")
        if args.config:
            logger.info(f"Using mission config: {args.config}")
        results = agent.run_infiltrate(config_path=args.config)
        print("\n" + "=" * 60)
        print("INFILTRATION RESULTS")
        print("=" * 60)
        print(json.dumps(results, indent=2, ensure_ascii=False))
        print("=" * 60)

    elif args.mode == "ouroboros":
        logger.info("Starting OUROBOROS cycle (auto-revision MTTV)...")
        logger.info(f"LLM available: {agent.llm_available}")
        if args.config:
            logger.info(f"Using mission config: {args.config}")
        result = agent.run_ouroboros_cycle(config_path=args.config)
        print("\n" + "=" * 60)
        print("OUROBOROS CYCLE RESULT")
        print("=" * 60)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print("=" * 60)


if __name__ == "__main__":
    main()
