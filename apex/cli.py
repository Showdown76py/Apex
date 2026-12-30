"""Command-line options and profile overrides for a driving session."""

import argparse
import json
import socket
from pathlib import Path

import numpy as np


def build_parser(root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Springbok · openpilot 1.0 × BeamNG.tech")
    parser.add_argument("--config", type=Path, default=root / "configs/local.json")
    parser.add_argument("--probe", action="store_true", help="Test simulateur seul, frein maintenu")
    parser.add_argument(
        "--auto", action="store_true", help="Demander l’engagement initial en simulation"
    )
    parser.add_argument(
        "--record", action="store_true", help="Enregistrer aussi les observations complètes"
    )
    parser.add_argument("--label", help="Nom de cet essai dans Replay")
    parser.add_argument("--headless", action="store_true")
    session = parser.add_mutually_exclusive_group()
    session.add_argument(
        "--reuse", action="store_true", help="Réutiliser le scénario APEX sans trafic déjà ouvert"
    )
    session.add_argument(
        "--resume-here",
        action="store_true",
        help="Rouvrir le cockpit web sur la voiture et le trafic en pause, sans déplacement",
    )
    session.add_argument(
        "--reload-scenario",
        action="store_true",
        help="Recharger la carte, le véhicule et le trafic dans BeamNG ouvert sur un scénario APEX en pause",
    )
    parser.add_argument(
        "--keep-open", action="store_true", help="Conserver ce scénario en pause après le trajet"
    )
    parser.add_argument(
        "--follow-g29",
        action="store_true",
        help="Coupler la conduite et le G29 par un appui physique sur L3",
    )
    parser.add_argument(
        "--wait-g29", action="store_true", help="Activer le suivi obligatoire du G29 par L3"
    )
    parser.add_argument(
        "--smooth-g29",
        action="store_true",
        help="Moduler l’effort par actualisation progressive de 10 ms",
    )
    parser.add_argument(
        "--ui-host", choices=("127.0.0.1", "0.0.0.0"), help="Adresse du cockpit interactif sans G29"
    )
    parser.add_argument(
        "--web-drive",
        action="store_true",
        help="Cockpit sans G29, en pause jusqu’au démarrage depuis le site",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Essai virtuel en fenêtre, arrêt sur activité G29 sauf avec --no-wheel",
    )
    parser.add_argument(
        "--no-wheel",
        action="store_true",
        help="Essai sans accès au G29 avec --headless ou --demo, F12 reste actif",
    )
    parser.add_argument("--no-ui", action="store_true")
    parser.add_argument("--seconds", type=float, help="Durée en secondes simulées")
    parser.add_argument("--unpaced", action="store_true")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--destination", type=int)
    dest.add_argument(
        "--destination-xy",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Nœud le plus proche dans la carte active",
    )
    parser.add_argument("--traffic", type=int)
    parser.add_argument("--level")
    parser.add_argument(
        "--pipeline", action="store_true", help="Pas et rendu synchronisés dans BeamNG"
    )
    parser.add_argument(
        "--series", type=Path, help="Enchaîner des essais sur la même carte sans relancer BeamNG"
    )
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument(
        "--realtime", action="store_true", help="Physique continue à vitesse normale"
    )
    speed.add_argument(
        "--stepped", action="store_true", help="Simulation déterministe en pas de 50 ms"
    )
    parser.add_argument("--limit", type=float, help="Plafond de vitesse en km/h")
    return parser


def _configure_timing(args, cfg, parser):
    beam = cfg["beam"]
    step_options = args.probe or args.pipeline or args.record or args.unpaced
    args.realtime = args.realtime or (
        cfg.get("realtime", False) and not (args.stepped or step_options)
    )
    cfg["realtime"] = args.realtime
    if args.realtime:
        if step_options or beam["hz"] != 20:
            parser.error(
                "Le mode continu utilise les images en mémoire partagée et le journal Replay. Utilisez --stepped pour les options de test par pas."
            )
        cfg["model"]["realtime"] = True
        cfg["draw_path"] = False
        cfg["max_age"] = cfg.get("realtime_max_age", 0.20)
        beam.setdefault("rt_max_age", min(0.30, cfg["max_age"] + 0.08))
        cfg["timeout"] = 0.5
    if args.pipeline:
        beam["spring_pipeline"] = True
    if args.headless:
        beam["headless"] = True


def configure_web_drive(args, cfg, parser):
    """Select an interactive, software-only session before creating any devices."""
    cfg["web_drive"] = bool(args.web_drive)
    if not args.web_drive:
        return
    if (
        args.auto
        or args.demo
        or args.series
        or args.no_ui
        or args.follow_g29
        or args.wait_g29
        or args.smooth_g29
        or args.probe
        or cfg["beam"]["headless"]
        or not args.realtime
    ):
        parser.error(
            "--web-drive exige une fenêtre, le site et un démarrage manuel, sans suivi G29"
        )
    # Replace the entire wheel profile, including any physical coupling options.
    cfg.update(
        coupled_l3=False,
        require_follow=False,
        wait_first=False,
        wheel=dict(
            enabled=False,
            required=False,
            allow_ffb=False,
            driver_override=False,
            accelerator_override=False,
        ),
    )


def _configure_cockpit(args, cfg, parser):
    beam = cfg["beam"]
    configure_web_drive(args, cfg, parser)
    if args.ui_host == "0.0.0.0" and not args.web_drive:
        parser.error("Accès réseau réservé au cockpit --web-drive")
    if args.realtime and not beam["headless"] and not (args.demo or args.web_drive):
        cfg["wheel"].setdefault("driver_override", True)
        if cfg["wheel"]["driver_override"]:
            cfg["wheel"]["accelerator_override"] = False
    elif not args.realtime:
        cfg["wheel"].update(driver_override=False, accelerator_override=True)
    if args.resume_here and not args.web_drive:
        parser.error("--resume-here nécessite --web-drive")
    if args.reload_scenario or args.resume_here:
        # A previous cockpit can still own the paused scenario.
        with socket.socket() as check:
            check.settimeout(0.5)
            if check.connect_ex(("127.0.0.1", cfg["ui_port"])) == 0:
                parser.error("Fermez le cockpit précédent avant de recharger son scénario")
    if args.reuse or args.reload_scenario or args.resume_here:
        beam.update(launch=False, reuse_scenario=args.reuse, reload_scenario=args.reload_scenario)
    beam["resume_here"] = args.resume_here
    if args.keep_open:
        beam.update(quit_on_close=False, leave_paused=True)


def _configure_g29(args, cfg, parser):
    headless = cfg["beam"]["headless"]
    if cfg.get("coupled_l3") and args.realtime and not headless and not (args.demo or args.probe):
        args.follow_g29 = args.smooth_g29 = True
    if args.wait_g29:
        args.follow_g29 = True
        cfg["wait_first"] = True
    if args.smooth_g29 and not args.follow_g29:
        parser.error("--smooth-g29 nécessite --follow-g29 ou --wait-g29")
    if not args.follow_g29:
        return
    if args.auto or args.no_wheel or args.no_ui or headless or not args.realtime:
        parser.error(
            "--follow-g29 exige un engagement manuel en fenêtre, temps réel et tableau de bord"
        )

    wheel = cfg["wheel"]
    wheel.update(
        enabled=True,
        required=True,
        allow_ffb=True,
        driver_override=True,
        position_pulses=True,
        sync_on_arm=True,
        smooth_force=args.smooth_g29,
    )
    if wheel.get("speed_map") == "g29_24":
        wheel["velocity_deg_s"] = 50
        if args.smooth_g29 and cfg.get("steering_deg_s"):
            rate = wheel.get("follow_deg_s", 50)
            wheel.update(
                independent_follow=True,
                velocity_deg_s=rate,
                velocity_servo=rate > 70,
                high_rate_drive=rate > 160,
            )
    cfg["require_follow"] = True
    wheel.update(optional_motor=False, coupled_l3=True)


def _configure_virtual_drive(args, cfg, parser):
    headless = cfg["beam"]["headless"]
    if args.demo:
        if not (
            args.auto
            and args.no_ui
            and args.realtime
            and args.seconds
            and 1 <= args.seconds <= 120
            and not (headless or cfg["wheel"].get("allow_ffb"))
        ):
            parser.error(
                "--demo exige --auto --no-ui --seconds 1..120 en fenêtre, sans force et à vitesse normale"
            )
        cfg["virtual_demo"] = True
        cfg["wheel"].update(enabled=True, required=True, allow_ffb=False, driver_override=False)
    if args.no_wheel and not args.web_drive:
        if not (headless or args.demo) or not args.seconds or args.seconds <= 0:
            parser.error("--no-wheel demande --headless ou --demo et une durée limitée --seconds")
        cfg["wheel"].update(enabled=False, required=False, allow_ffb=False)


def _configure_map(args, cfg):
    beam = cfg["beam"]
    if args.destination is None and args.destination_xy is None and not args.resume_here:
        args.destination_xy = cfg.get("destination_xy")
    if args.level:
        if args.level != beam["level"]:
            beam.pop("pos", None)
            beam.pop("rot_quat", None)
        beam["level"] = args.level
    if args.traffic is not None:
        beam["traffic"] = args.traffic


def _trial(args, options, parser):
    if not isinstance(options, dict) or set(options) - {
        "label",
        "destination_xy",
        "seconds",
        "interpolate",
    }:
        parser.error("Paramètres d’essai invalides")
    trial = argparse.Namespace(**(vars(args) | options))
    if type(trial.interpolate) is not bool:
        parser.error("Valeur booléenne attendue pour interpolate")
    if not (0 < trial.seconds and np.isfinite(trial.seconds)):
        parser.error("Durée non valide")
    if trial.destination_xy is not None and (
        len(trial.destination_xy) != 2 or not np.isfinite(trial.destination_xy).all()
    ):
        parser.error("Destination non valide")
    if args.realtime and trial.interpolate:
        parser.error("En mode continu, interpolation par pas indisponible")
    return trial


def _trials(args, beam, parser):
    args.interpolate = beam.get("spring_interpolate", False)
    if not args.series:
        return [args]
    if not (
        args.auto
        and args.no_wheel
        and args.headless
        and args.no_ui
        and not args.probe
        and not beam.get("traffic")
    ):
        parser.error("--series requiert --auto --no-ui --no-wheel --headless sans trafic")
    tests = json.loads(args.series.read_text(encoding="utf-8-sig"))
    if not isinstance(tests, list) or not tests:
        parser.error("Série vide")
    trials = [_trial(args, options, parser) for options in tests]
    beam["spring_interpolate"] = trials[0].interpolate
    return trials


def load_session(parser, argv=None):
    """Apply profile defaults and CLI overrides before creating the first trial."""
    args = parser.parse_args(argv)
    if args.seconds is not None and not (0 < args.seconds and np.isfinite(args.seconds)):
        parser.error("--seconds doit être fini et strictement positif")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if cfg.get("backend") != "Springbok" or cfg["beam"].get("camera_profile") != "springbok":
        parser.error("Configuration Springbok requise")
    if args.limit is not None:
        if not 5 <= args.limit <= 130:
            parser.error("--limit attend une vitesse comprise entre 5 et 130 km/h")
        cfg["tracker"]["speed_limit"] = args.limit / 3.6

    _configure_timing(args, cfg, parser)
    _configure_cockpit(args, cfg, parser)
    _configure_g29(args, cfg, parser)
    _configure_virtual_drive(args, cfg, parser)
    _configure_map(args, cfg)

    if cfg["beam"]["hz"] not in (20, 100):
        parser.error("Fréquence de simulation requise 20 ou 100 Hz")
    if args.no_ui and not (args.auto or args.probe or args.seconds):
        parser.error("Précisez --auto ou une durée pour fonctionner sans interface")
    return cfg, _trials(args, cfg["beam"], parser)
