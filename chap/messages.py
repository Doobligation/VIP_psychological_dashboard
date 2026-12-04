"""Worker-facing alert text in English and Spanish, one place for all tracks.

Sources: posture lines from the posture DBR feedback sheet (posture_dbr.py); fatigue lines and
closed-loop actions from the fatigue feedback sheet (team_models/fatigue/rules.py); frustration
cause messages and the English/Spanish coach lines from the AutoRobotics voice coach; cognitive
load from the coach's "focus" line. Spanish lines for posture, fatigue, cognitive load, the
combined rules and the supervisor notice are new drafts and need a native speaker's review.

Tiers: 1 = first alert, 2 = risk stayed high (stronger), 3 = supervisor notified.
"""
from __future__ import annotations

from team_models.fatigue import rules as FR

LANGS = ("en", "es")

POSTURE = {
    "en": {"forward_bending": "Unsafe posture detected. Stand upright and reposition.",
           "twisting": "Stop and reposition before continuing.",
           "overhead_work": "Take a short arm recovery break if safe.",
           "asymmetric_lifting": "Realign your body before lifting.",
           "static_posture": "Move and stretch before continuing.",
           None: "Unsafe posture detected. Correct posture immediately if safe.",
           "tier2": "Posture is still unsafe. Stop, stand upright and reposition before continuing."},
    "es": {"forward_bending": "Postura insegura. Enderézate y reacomódate.",
           "twisting": "Detente y reacomódate antes de continuar.",
           "overhead_work": "Si es seguro, baja los brazos y descansa un momento.",
           "asymmetric_lifting": "Alinea tu cuerpo antes de levantar.",
           "static_posture": "Muévete y estírate antes de continuar.",
           None: "Postura insegura. Corrige tu postura de inmediato si es seguro.",
           "tier2": "La postura sigue siendo insegura. Detente, enderézate y reacomódate antes de continuar."},
}

FATIGUE_ES = {
    "cardiovascular": ("Fatiga alta detectada. Baja el ritmo y recupérate.",
                       "La fatiga sigue alta. Detente y recupérate ahora."),
    "prolonged_exertion": ("Toma un breve descanso si es seguro.",
                           "Necesitas recuperarte antes de seguir trabajando."),
    "heat": ("Ve a un lugar más fresco e hidrátate si puedes.", "Deja de trabajar y ve a una zona de descanso."),
    "sleep": ("Ten más cuidado y no te apresures.", "La fatiga sigue alta. Recupérate más antes de continuar."),
    "long_work": ("Toma un descanso de recuperación antes de continuar.",
                  "Se recomienda un descanso de recuperación inmediato."),
    None: ("Fatiga alta detectada. Toma un breve descanso si es seguro.",
           "La fatiga sigue alta. Detente y recupérate antes de continuar."),
}

FRUSTRATION = {
    "en": {
        None: ("You seem frustrated. Pause for a moment, take three slow breaths, and grab some water.",
               "Frustration has stayed high for {minutes} minutes. Finish your current step safely, then step back for two minutes."),
        "rework": ("Redoing work is frustrating. How are you doing? Take a breath before the next attempt.",
                   "{minutes} minutes of repeated rework. Take a two minute break, then look at the task with fresh eyes."),
        "schedule_pressure": ("The schedule is tight today. How are you holding up? Stay steady, one task at a time.",
                              "{minutes} minutes under schedule pressure. Take a short break; a clear head is faster."),
        "equipment": ("Equipment trouble can be frustrating. How are you doing? Check whether it can be swapped or fixed.",
                      "{minutes} minutes fighting with the equipment. Take a short break and ask for a replacement tool."),
        "material_shortage": ("Waiting on materials is frustrating. How are you doing? Let your supervisor know what you need.",
                              "{minutes} minutes waiting on materials. Use the time for a short break and ask for an update."),
        "poor_communication": ("Unclear instructions are frustrating. How are you doing? Ask for clarification before continuing.",
                               "{minutes} minutes of confusion. Take a short break, then ask your supervisor to confirm the instructions."),
    },
    "es": {None: ("Pareces frustrado. Haz una pausa, respira hondo tres veces y toma agua.",
                  "La frustración sigue alta desde hace {minutes} minutos. Termina este paso con cuidado y descansa dos minutos.")},
}

COGNITIVE = {
    "en": ("This task is demanding. Double-check your harness, tie-off, and signals before the next critical step.",
           "Mental load has stayed high. Pause at a safe point and take a short break before the next critical step."),
    "es": ("Esta tarea exige mucha concentración. Revisa tu arnés y tus señales antes del siguiente paso.",
           "La carga mental sigue alta. Haz una pausa en un punto seguro antes del siguiente paso crítico."),
}

RULES = {
    "fatigue_posture": {"en": "You are tired and your posture is unsafe. Stop, stand upright and take a short rest break.",
                        "es": "Estás cansado y tu postura es insegura. Detente, enderézate y toma un breve descanso."},
    "heat_fatigue": {"en": "Heat and fatigue are both high. Move to shade, drink water and rest.",
                     "es": "El calor y la fatiga están altos. Ve a la sombra, toma agua y descansa."},
    "load_stress_break": {"en": "High mental load and stress together. Take a five minute break before continuing.",
                          "es": "Carga mental y estrés altos a la vez. Toma un descanso de cinco minutos antes de continuar."},
}

SUPERVISOR = {"en": " Your supervisor has been notified.", "es": " Se ha avisado a tu supervisor."}
TITLES = {"posture": "Unsafe posture", "fatigue": "High fatigue", "frustration": "High stress / frustration",
          "cognitive_load": "High cognitive load", "fatigue_posture": "Fatigue with poor posture",
          "heat_fatigue": "Fatigue in heat", "load_stress_break": "High load and stress"}
TITLES_ES = {"posture": "Postura insegura", "fatigue": "Fatiga alta", "frustration": "Estrés / frustración alto",
             "cognitive_load": "Carga mental alta", "fatigue_posture": "Fatiga con mala postura",
             "heat_fatigue": "Fatiga con calor", "load_stress_break": "Carga mental y estrés altos"}
# action / goal are the feedback sheets' closed-loop columns, shown to supervisors (English).
ACTIONS = {"posture": ("Correct posture", "Reduce trunk flexion"),
           "frustration": ("Check in / micro-break", "Lower frustration before errors"),
           "cognitive_load": ("Double-check before critical steps", "Prevent attention errors"),
           "fatigue_posture": ("Stop and rest", "Prevent fatigue-related musculoskeletal injury"),
           "heat_fatigue": ("Remove from heat", "Prevent heat illness"),
           "load_stress_break": ("Recommend a 5-minute break", "Restore attention and composure")}


def alert_text(track: str, cause: str | None = None, tier: int = 1, lang: str = "en", minutes: float = 0) -> dict:
    """{"title", "message", "action", "goal"} for a track ("posture", ... or a fusion rule id)."""
    lang = lang if lang in LANGS else "en"
    second = tier >= 2
    if track == "posture":
        table = POSTURE[lang]
        message = table["tier2"] if second else table.get(cause, table[None])
        action, goal = ACTIONS["posture"]
    elif track == "fatigue":
        key = cause if cause in FR.FEEDBACK else None
        message, action, goal = (FR.ESCALATED if second else FR.FEEDBACK)[key]
        if lang == "es":
            message = FATIGUE_ES[key][1 if second else 0]
    elif track == "frustration":
        table = FRUSTRATION[lang]
        message = table.get(cause, table[None])[1 if second else 0]
        action, goal = ACTIONS["frustration"]
    elif track == "cognitive_load":
        message = COGNITIVE[lang][1 if second else 0]
        action, goal = ACTIONS["cognitive_load"]
    elif track in RULES:
        message = RULES[track][lang]
        action, goal = ACTIONS[track]
    else:
        raise ValueError(f"unknown alert track {track!r}")
    message = message.format(minutes=max(1, round(minutes)), name="")
    if tier >= 3:
        message += SUPERVISOR[lang]
    title = TITLES_ES[track] if lang == "es" else TITLES[track]
    return {"title": title, "message": message, "action": action, "goal": goal}


def supervisor_text(participant_id: str, title: str, minutes: float, reason: str) -> str:
    return f"{participant_id}: {title}. {reason} ({max(1, round(minutes))} min since the first alert)."
