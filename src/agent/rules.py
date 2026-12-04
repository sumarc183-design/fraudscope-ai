"""
Link between the claim signals and the regulatory guides.

Each signal has one French question (the corpus is in French, and the
"insufficient source" thresholds were calibrated on questions) and a set of
words that show a text is talking about it. Shared by the offline report and
by the validation of the agent's summary.
"""

import re

QUESTION_FRAME = "Le prix de la monture dépasse-t-il le seuil de vérification manuelle ?"
QUESTION_LENS = "Quel seuil de prix des verres correcteurs déclenche une vérification ?"
QUESTION_DPEC = "Quel écart entre la DPEC et la RC justifie une demande de justificatif ?"
QUESTION_SUNDAY = "Une réclamation datée d'un dimanche doit-elle être vérifiée ?"
QUESTION_PROVIDER = "Combien de réclamations d'un même prestataire sur 30 jours sont suspectes ?"
QUESTION_RECENT = "Une réclamation précédente très récente est-elle un signal de fraude ?"
QUESTION_PHONE = "Que faire si le numéro de téléphone du bénéficiaire est invalide ?"

# Signal -> (model features of that signal, French question, words that mention it)
SIGNALS = {
    "frame": ({"frame_price", "frame_price_above_q90"}, QUESTION_FRAME, r"\bframes?\b|monture"),
    "lens": ({"lens_price", "lens_price_above_q90"}, QUESTION_LENS, r"\blens(es)?\b|verres"),
    "dpec": ({"delta_dpec_rc", "dpec_declared", "rc_declared"}, QUESTION_DPEC,
             r"\bDPEC\b|\bRC\b|dioptr|prescription|correction"),
    "sunday": ({"flag_dimanche", "claim_day_of_week"}, QUESTION_SUNDAY,
               r"sunday|dimanche|week-?end|public holiday"),
    "provider": ({"provider_claim_count_30d", "flag_provider_burst"}, QUESTION_PROVIDER,
                 r"provider|prestataire"),
    "recent": ({"days_since_last_claim"}, QUESTION_RECENT,
               r"(last|previous|prior|recent) claim"),
    "phone": ({"flag_phone_invalid", "phone_number_valid"}, QUESTION_PHONE, r"phone|téléphone"),
}


def signal_of_feature(feature: str) -> str | None:
    for name, (features, _, _) in SIGNALS.items():
        if feature in features:
            return name
    return None


def signals_mentioned(text: str) -> set[str]:
    return {name for name, (_, _, pattern) in SIGNALS.items()
            if re.search(pattern, text, flags=re.IGNORECASE)}
