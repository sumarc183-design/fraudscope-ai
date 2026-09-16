# Changelog

Toutes les évolutions significatives de FraudScope AI sont consignées dans ce document.

Le format s'inspire de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) et le versioning suit les principes de [Semantic Versioning](https://semver.org/lang/fr/).

## [1.0.0] — 2026-09-16

### Ajouté

- Statut de livraison v1.0 et roadmap post-v1.0 priorisée.
- README restructuré : usage responsable, démo offline, parcours complet, résultats et conditions de reproduction.
- Changelog de maintenance.

### Sécurité

- Lockfile régénéré avec les correctifs disponibles : MLflow 3.16.0, Cryptography 50.0.1, GitPython 3.1.62, h2 4.4.1 et sqlparse 0.6.0.
- Audit `pip-audit` du lockfile validé sans vulnérabilité connue.

### Validé

- Démo offline, tests automatisés, lint Ruff et audit de dépendances intégrés à la chaîne CI.
- Aucun secret ni fichier `.env` n'est versionné.

## Historique antérieur

Les choix d'architecture, les résultats expérimentaux et les limites du prototype sont documentés dans [docs/decisions.md](docs/decisions.md), [docs/architecture.md](docs/architecture.md) et [docs/limitations.md](docs/limitations.md).
