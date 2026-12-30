"""Bilingual advice. Only verified routing changes may request a desire."""

import re
import unicodedata


def normalize(text):
    return re.sub(
        "[^a-z0-9]+",
        " ",
        unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode(),
    ).strip()


class Assistance:
    def __init__(self, maximum=130.0 / 3.6):
        self.maximum = maximum
        self.advice = []
        self.messages = []
        self.request = ""
        self.version = 0

    @property
    def waiting(self):
        return any(action == "wait" for action, _ in self.advice)

    @property
    def cap(self):
        return 0.0 if self.waiting else self._speed_cap()

    def _speed_cap(self):
        last = next((v for a, v in reversed(self.advice) if a == "limit"), float("inf"))
        return min(last, min((v for a, v in self.advice if a == "slow"), default=float("inf")))

    def respond(self, text, pose, nav, status="", reasoning=""):
        t = normalize(text)
        english = bool(
            re.search(
                r"\b(what|where|why|wait|stop|turn|take|go|road|slow|cancel|undo|"
                r"left|right|parked|pass|reroute|resume|continue|blocked|avoid|limit|speed)\b",
                t,
            )
        )

        def say(fr, en):
            return en if english else fr

        def has(expr):
            return re.search(r"\b(" + expr + r")\b", t)

        if has("why|what|pourquoi|qu est ce|bloque quoi|where|ou comptes|ou vas"):
            answer = f"{nav.direction} · {status}"
            if reasoning:
                answer += f" · Springbok — {reasoning}"
        elif has(
            "change lanes|change lane|lane change|change de voie|change de file|take the exit|prends la sortie"
        ):
            answer = say(
                "Manœuvre non autorisée sans contrôle des angles morts. Choisissez un point sur la carte.",
                "Blind spots are unverified. Choose a destination on the map instead.",
            )
        elif t in (
            "go",
            "repars",
            "repartir",
            "vas y",
            "reprends",
            "resume",
            "continue",
            "lever l attente",
        ):
            # Release only an explicit user hold, never another instruction.
            # No engagement, accelerator request or change to the model stop.
            if self.waiting:
                self.advice[:] = [item for item in self.advice if item[0] != "wait"]
                self.version += 1
                answer = say(
                    "Attente levée. Les autres consignes restent actives.",
                    "Hold released. Other instructions remain active.",
                )
            else:
                answer = say("Aucune attente demandée.", "No requested hold.")
        elif has("annule|annuler|cancel|undo"):
            if not self.advice:
                answer = say("Aucune consigne active.", "No active advice.")
            else:
                kind, previous = self.advice[-1]
                if kind == "route":
                    destination, blocked = previous
                    nav.blocked = blocked
                    if destination is None:
                        nav.route, nav.destination, nav.remaining = [], None, None
                        nav.direction, nav.next_turn = "Continue straight", None
                        nav.conflict, nav.last_pulse, nav.turn_distance = "", None, None
                    else:
                        nav.go(pose, destination)
                self.advice.pop()
                self.version += 1
                answer = say("Dernière consigne annulée.", "Last instruction cancelled.")
        elif has("attends|attendre|wait|stop|arrete toi|patiente|hold"):
            if not self.waiting:
                self.advice.append(("wait", None))
                self.version += 1
            answer = say(
                "Arrêt demandé. Utilise « Repartir » pour lever l’attente.",
                "Holding. Say “go” to release the hold.",
            )
        elif limit := re.fullmatch(
            r"(?:(?:limite|roule|vitesse|maximum|limit|speed|speed limit|set speed)(?: a| to)? )?(\d{1,3})(?: km h| kmh| kph)?",
            t,
        ):
            kmh = int(limit[1])
            if not 5 <= kmh <= round(self.maximum * 3.6):
                maximum = round(self.maximum * 3.6)
                answer = say(
                    f"Choisissez un plafond entre 5 et {maximum} km/h.",
                    f"Choose a limit between 5 and {maximum} km/h.",
                )
            else:
                self.advice.append(("limit", kmh / 3.6))
                self.version += 1
                answer = say(f"Plafond demandé de {kmh} km/h.", f"Requested limit of {kmh} km/h.")
        elif has("ralentis|ralentir|slow|moins vite"):
            cap = max(1.5, min(self._speed_cap(), max(2.0, pose.speed)) * 0.7)
            self.advice.append(("slow", cap))
            self.version += 1
            answer = say(
                f"Vitesse limitée à {cap * 3.6:.0f} km/h.", f"Speed capped at {cap * 3.6:.0f} km/h."
            )
        elif has(r"stationnee|garee|parked|contourn\w*|overtake|pass|avoid"):
            answer = say(
                "Observation reçue. Le dégagement reste à vérifier. Aucune manœuvre imposée.",
                "Noted. Clearance remains unverified. No maneuver forced.",
            )
        elif has("gauche|droite|left|right|bloquee|blocked|itineraire|reroute"):
            old = (nav.destination, nav.blocked.copy())
            try:
                if has("bloquee|blocked|itineraire|reroute"):
                    nav.go(pose, nav.destination, avoid=True)
                else:
                    if bool(has("gauche|left")) == bool(has("droite|right")):
                        raise ValueError("Direction ambiguë")
                    nav.suggest(pose, 1 if has("gauche|left") else -1)
                self.advice.append(("route", old))
                self.version += 1
                answer = say("Itinéraire modifié. ", "Route updated. ") + nav.direction
                self.request = ""
            except ValueError as exc:
                self.request = say(str(exc), "No matching route. Check the destination.")
                answer = self.request
        else:
            answer = say(
                "Consigne non reconnue. Aucun changement.", "Unrecognized advice. No change."
            )
        self.messages = (self.messages + [[text, answer]])[-6:]
        return answer
