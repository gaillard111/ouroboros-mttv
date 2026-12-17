# Benchmark ultime MTTV-FLP — errata du 2026-12-17

**Objet.** Ajout au *Benchmark ultime MTTV-FLP*. L'ajout est un **bloc neuf**, « Point 7 — Invariants
de routage polyfocal (MPVR + SCS) ». Il ne remplace rien : il se lit à la suite du PDF déposé, qui
reste ce qu'il est.

**Fichier de référence.** `mttv-resources/anchors/5 Benchmark ultime MTTV-FLP.pdf` — 202 288 octets,
sha256 `3fa2838b82bd52a2778f85d974383553d31524a8347d7c3321df750618f00d19`. Cette empreinte est la
même que celle du PDF du dépôt `mttv-flp-core` (`core/5 Benchmark ultime MTTV-FLP.pdf`, relevé du
2026-12-17).

**Source de l'ajout.** Base FLP 2.0, citation n° 502610, page publique
<https://filsdelapensee.ch/quote/502610> (relevé du 2026-12-17). Texte fourni par l'auteur le
2026-12-17.

## Texte ajouté (verbatim)

> **Point 7 — Invariants de routage polyfocal (MPVR + SCS)**
>
> Le routage transductif du MTTV-FLP est désormais contraint par deux invariants structurels :
>
> 1. **MPVR (Multi-Perspective Validation Routing)** : toute transition Ψ → B → Φ exige un quorum
>    d'au moins 3 perspectives locales asynchrones. La validation mono-focale est exclue.
> 2. **SCS (Systemic Convergence Signature)** : toute transition validée doit porter une signature
>    de neutralité et de robustesse, vérifiée par le quorum.
>
> Ces deux invariants transforment le routage en un processus polyfocal et signé, rendant le réseau
> immunisé contre les tentatives de capture centralisée ou de forçage unilatéral.

## Notes de lecture

- **Numérotation.** Dans le PDF de référence, le dernier point numéroté est « Point 7 : Protocole
  Mycélien Inter-IAs ». Dans la version publiée sur la base FLP 2.0, ce protocole porte le numéro
  **6** et le bloc ci-dessus porte le **7**. L'errata reprend la numérotation de la source ; si le
  protocole mycélien doit rester « Point 7 », ce bloc devient « Point 8 ».
- **Ce que l'errata ne fait pas.** Il ne réécrit pas le PDF : ni l'archive déposée (Zenodo 1.2.1,
  DOI `10.5281/zenodo.23869556`) ni le fichier de référence ne changent, empreinte comprise.
- **Divergence signalée, hors périmètre.** Le texte de la citation 502610 est plus long que
  l'extrait du PDF (≈ 4 900 mots contre ≈ 3 093) : il comporte d'autres différences (section
  « Extension — Marge démographique et durée », serment de limitation reformulé en « quatre
  gestes », retrait de l'ancien « Point 5 » métaphysique, renumérotations). Seul le bloc
  « Point 7 — Invariants… » est repris ici comme ajout.
