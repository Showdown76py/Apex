"""Local readout. The browser has no ability to arm a physical wheel."""

import io
import json
import queue
import secrets
import socket
import threading
from dataclasses import asdict
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter, time

from PIL import Image

from . import exports, replays


def _road_frame(plan, pose):
    """Express the capture-time camera axes in the current vehicle frame."""
    if not plan or not plan.details or "edges" not in plan.details and "lanes" not in plan.details:
        return None
    origin = plan.origin
    offset = plan.details.get("camera_lever", 0.0)
    camera = origin.pos + offset * origin.rotation[:, 0]
    axes = origin.rotation[:, :2].T @ pose.rotation[:, :2]
    return [pose.local(camera)[:2].tolist(), *axes.tolist()]


def engagement_hint(wheel):
    """Explain a rejected physical L3 chord without changing the interlocks."""
    if not wheel.connected or wheel.armed or wheel.fault or wheel.interlock:
        return ""
    # The G29 H-pattern shifter holds one DirectInput button for the
    # entire time a gear is engaged. See settings/inputmaps/c24f046d.json.
    other = wheel.buttons & ~(1 << 11)
    gears = (other >> 12) & 0x7F
    if gears:
        names = ("1ʳᵉ", "2ᵉ", "3ᵉ", "4ᵉ", "5ᵉ", "6ᵉ", "Marche arrière")
        gear = names[gears.bit_length() - 1] if gears.bit_count() == 1 else "Vitesse"
        return f"{gear} engagée · passe au point mort, puis appuie sur L3"
    if other:
        return "Relâche les boutons du G29, puis appuie sur L3 seul"
    if wheel.buttons:
        return "Relâche L3 pour engager"
    return ""


class LocalServer(ThreadingHTTPServer):
    request_queue_size = 48


def _dashboard_handler(ui, sup, lan):
    """Keep the request credentials and pairing state private to this server."""
    token = secrets.token_urlsafe(24)
    export_token = secrets.token_urlsafe(24)
    dashboard = Path(__file__).parent / "dashboard"
    html = (dashboard / "index.html").read_text(encoding="utf-8")
    for marker, filename in (
        ("/*__PAD_JS__*/", "pad.js"),
        ("/*__SCENE_JS__*/", "scene.js"),
        ("<!--__CAR_SVG__-->", "car.svg"),
    ):
        html = html.replace(marker, (dashboard / filename).read_text(encoding="utf-8"))
    html = html.replace("__SESSION__", token).replace("__INSTANCE__", ui.instance).encode()
    roads = sup.nav.roads if sup is not None else None
    graph = json.dumps(
        dict(points=roads.points[:, :2].round(1).tolist(), edges=roads.edges.tolist())
        if roads
        else {}
    ).encode()
    code = "".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(10))
    access = secrets.token_urlsafe(32)
    pair_page = (Path(__file__).parent / "dashboard/pair.html").read_bytes()
    last_try = {}
    attempts_lock = threading.Lock()
    try:
        addresses = (
            list(dict.fromkeys(socket.gethostbyname_ex(socket.gethostname())[2])) if lan else []
        )
    except OSError:
        addresses = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 8

        def log_message(self, *args):
            pass

        def handle(self):
            # Scrubbing and switching runs cancels requests and may also
            # close the idle keep-alive connection on the next read.
            try:
                super().handle()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                self.close_connection = True

        def is_local(self):
            return (
                self.client_address[0] == "127.0.0.1"
                and self.connection.getsockname()[0] == "127.0.0.1"
            )

        def authorized(self):
            # An exact local destination prevents DNS rebinding. A request
            # from a second device cannot claim loopback in its Host header.
            address = self.connection.getsockname()[0]
            expected = f"{address}:{self.server.server_port}"
            if self.headers.get("Host") != expected:
                self.close_connection = True
                return False
            if self.is_local():
                return True
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
                session = cookie.get("apex_drive")
                if lan and session and secrets.compare_digest(session.value, access):
                    return True
            except (CookieError, TypeError):
                pass
            self.close_connection = True
            return False

        def pair(self):
            address = self.connection.getsockname()[0]
            expected = f"{address}:{self.server.server_port}"
            self.close_connection = True
            if (
                not lan
                or self.headers.get("Host") != expected
                or self.headers.get("X-Apex-Pair") != "1"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.reply(status=403)
            peer = self.client_address[0]
            with attempts_lock:
                now = perf_counter()
                if now - last_try.get(peer, -1.0) < 0.5:
                    return self.reply(status=429)
                if len(last_try) > 512:
                    last_try.clear()
                last_try[peer] = now
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 256:
                    raise ValueError
                supplied = json.loads(self.rfile.read(size))["code"]
                if not isinstance(supplied, str) or not secrets.compare_digest(supplied, code):
                    return self.reply(status=403)
            except (KeyError, ValueError, TypeError):
                return self.reply(status=400)
            return self.reply(b"{}", paired=True)

        def reply(self, body=b"", mime="application/json", status=200, *, paired=False):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Cache-Control",
                "private,max-age=300" if self.path.startswith("/replay/frame/") else "no-store",
            )
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            if paired:
                self.send_header(
                    "Set-Cookie", f"apex_drive={access}; HttpOnly; SameSite=Strict; Path=/"
                )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def media(self, path, head=False):
            parts = path.split("/")
            if (
                len(parts) != 5
                or parts[:3] != ["", "replay", "export"]
                or parts[4] not in ("file", "preview")
            ):
                return self.reply(status=404)
            try:
                dest = ui.exports.download(parts[3])
            except (KeyError, ValueError, OSError):
                return self.reply(status=404)
            try:
                exports.stream(self, dest, inline=parts[4] == "preview", head=head)
            except OSError:
                self.close_connection = True

        def do_HEAD(self):
            if not self.authorized():
                return self.reply(status=403)
            return self.media(self.path.split("?")[0], head=True)

        def do_GET(self):
            path = self.path.split("?")[0]
            if not self.authorized():
                if (
                    lan
                    and path in ("/", "/replay", "/replay/suivi")
                    and self.headers.get("Host")
                    == f"{self.connection.getsockname()[0]}:{self.server.server_port}"
                ):
                    return self.reply(pair_page, "text/html; charset=utf-8")
                return self.reply(status=403)
            if path == "/network" and lan and self.is_local():
                return self.reply(
                    json.dumps(
                        dict(code=code, addresses=addresses, port=self.server.server_port)
                    ).encode()
                )
            if path == "/" and sup is None:
                path = "/replay"
            if path == "/replay/export" or path.startswith("/replay/export/"):
                parts = path.split("/")
                if len(parts) == 5 and parts[3] == "history":
                    try:
                        entries = ui.exports.history(parts[4])
                        return self.reply(json.dumps(entries).encode())
                    except (OSError, ValueError):
                        return self.reply(status=404)
                if len(parts) > 4:
                    return self.media(path)
                try:
                    data = ui.exports.status(parts[3] if len(parts) == 4 else None)
                    return self.reply(json.dumps(data).encode())
                except KeyError:
                    return self.reply(status=404)
            if path == "/replay" or path.startswith("/replay/"):
                try:
                    body, mime = replays.get(path, sup is not None)
                    if path == "/replay":
                        body = body.replace(b"__EXPORT_TOKEN__", export_token.encode())
                    return self.reply(body, mime)
                except (ValueError, KeyError, OSError, IndexError):
                    return self.reply(status=404)
            if sup is None:
                return self.reply(status=404)
            if path == "/":
                return self.reply(html, "text/html; charset=utf-8")
            if path == "/state":
                state = ui.latest
                if ui.web_drive and state:
                    state = dict(
                        state,
                        server_ms=int(time() * 1000),
                        local_network=lan and self.is_local(),
                        remote=not self.is_local(),
                    )
                return self.reply(json.dumps(state, allow_nan=False).encode())
            if path == "/graph":
                return self.reply(graph)
            key = path.removeprefix("/camera/")
            image = ui.images.get(key)
            if image is not None:
                stream = io.BytesIO()
                Image.fromarray(image).save(stream, "JPEG", quality=83)
                return self.reply(stream.getvalue(), "image/jpeg")
            self.reply(status=404)

        def export_clip(self):
            # Replay has its own capability, never the driving session.
            if self.headers.get("X-Replay") != export_token:
                self.close_connection = True
                return self.reply(status=403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 2048 or self.headers.get_content_type() != "application/json":
                    self.close_connection = True
                    return self.reply(status=400)
                data = json.loads(self.rfile.read(size))
                parts = self.path.split("/")
                if len(parts) == 3:
                    job = ui.exports.start(data)
                elif len(parts) == 5 and parts[4] == "cancel":
                    job = ui.exports.cancel(parts[3])
                else:
                    return self.reply(status=404)
                return self.reply(json.dumps(job).encode(), status=202)
            except exports.Busy as exc:
                return self.reply(json.dumps(dict(error=str(exc))).encode(), status=409)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                detail = str(exc) if isinstance(exc, ValueError) else "Demande d’export invalide"
                return self.reply(json.dumps(dict(error=detail)).encode(), status=400)

        def do_POST(self):
            if self.path == "/pair":
                return self.pair()
            if not self.authorized():
                return self.reply(status=403)
            if self.path == "/replay/export" or self.path.startswith("/replay/export/"):
                return self.export_clip()
            if sup is None or self.path != "/command" or self.headers.get("X-Session") != token:
                return self.reply(status=403)
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length < 2048:
                    raise ValueError
                data = json.loads(self.rfile.read(length))
                kind, value = data["kind"], data.get("value", "")
                # A dashboard attached to a scripted trial is a viewer.
                # Never accept remote engagement, routing or pedal inputs.
                if ui.bench and kind not in ("exit", "takeover"):
                    return self.reply(status=403)
                if kind in ("pad", "indicator", "web_manual"):
                    if not ui.web_drive or ui.done.is_set() or sup.coupled or sup.follow_g29:
                        return self.reply(status=403)
                    if kind == "web_manual":
                        if not ui.web_waiting or sup.owned or sup.engage_requested.is_set():
                            return self.reply(status=409)
                        ui.web_manual.set()
                    elif ui.web_waiting or not ui.latest or sup.revoked.is_set():
                        return self.reply(status=409)
                    elif kind == "pad":
                        if not sup.touchpad.receive(value):
                            return self.reply(status=409)
                    elif type(value) is int and value in (-1, 0, 1):
                        ui.commands.put_nowait((kind, value))
                    else:
                        raise ValueError
                elif kind == "takeover":
                    sup.takeover("Reprise demandée")
                elif kind == "manual_start":
                    pause = ui.manual_start
                    if pause is None or not sup.rolling_engage or sup.owned or ui.done.is_set():
                        return self.reply(status=409)
                    pause.set()
                elif kind == "engage":
                    if ui.web_drive and (
                        ui.web_manual.is_set() or ui.latest.get("speed", 0) < -0.1
                    ):
                        return self.reply(status=409)
                    if sup.coupled:
                        return self.reply(status=403)
                    sup.engage()
                elif kind == "exit":
                    sup.takeover("Fermeture", closing=True)
                    ui.done.set()
                elif kind == "destination" and type(value) is int:
                    ui.commands.put_nowait((kind, value))
                elif kind == "message" and isinstance(value, str) and 0 < len(value) <= 300:
                    ui.commands.put_nowait((kind, value))
                else:
                    raise ValueError
            except (KeyError, ValueError, TypeError, OverflowError, queue.Full):
                return self.reply(status=400)
            self.reply(b"{}")

    return Handler


class Dashboard:
    def __init__(
        self, sup, port, *, bench=False, virtual_rim=False, web_drive=False, host="127.0.0.1"
    ):
        if host not in ("127.0.0.1", "0.0.0.0") or host == "0.0.0.0" and not web_drive:
            raise ValueError("Accès réseau réservé au cockpit sans volant")
        lan = host == "0.0.0.0"
        if web_drive and (bench or sup is None or sup.coupled or sup.follow_g29):
            raise ValueError("Démarrage web réservé au cockpit sans volant")
        self.web_drive, self.web_waiting = web_drive, False
        self.web_manual = threading.Event()
        if web_drive:
            from .cockpit import TouchPad

            sup.touchpad = TouchPad()
        if virtual_rim and not bench:
            raise ValueError("Volant simulé réservé aux essais")
        self.bench, self.virtual_rim = bench, virtual_rim
        self.commands = queue.Queue(8)
        self.done = threading.Event()
        self.manual_start = None
        self.latest = {}
        self.last = 0.0
        self.images = {}
        self.frame_t = None
        self.controls = None
        self.exports = exports.ExportService()
        self.instance = secrets.token_hex(8)
        handler = _dashboard_handler(self, sup, lan)
        self.server = LocalServer((host, port), handler)
        self.server.address = "127.0.0.1:" + str(self.server.server_port)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"Supervision http://{self.server.address}/", flush=True)

    def publish(self, sensor, pose, cmd, sup, wheel, record, images):
        if perf_counter() - self.last < 0.075:
            return
        self.last = perf_counter()
        if images is not None and images is not self.images:
            self.images = images
            self.frame_t = pose.t
        if cmd is not None and sup.owned:
            self.controls = cmd
        if not sup.owned or sup.revoked.is_set():
            self.controls = None
        controls = self.controls
        fork = sup.nav.fork(pose)
        split = None
        if (
            fork
            and fork.distance > 0.0
            and (sup.nav.turn_distance is None or fork.distance < sup.nav.turn_distance)
        ):
            split = dict(
                side="left" if fork.side > 0 else "right",
                distance=round(fork.distance),
                leaves_ring=fork.leaves_ring,
            )
        reading = asdict(wheel)
        if self.bench:
            reading.update(connected=False, virtual=self.virtual_rim)
        elif sup.coupled and not sup.owned:
            reading["engagement_hint"] = engagement_hint(wheel)
        folder = getattr(record, "path", None)
        self.latest = dict(
            instance=self.instance,
            t=pose.t,
            mode=sup.mode,
            status=sup.status,
            help=sup.advice.request,
            replay_id=folder.name
            if isinstance(folder, Path) and replays.ID.fullmatch(folder.name)
            else None,
            bench=self.bench,
            virtual_rim=self.virtual_rim,
            web_drive=self.web_drive,
            web_waiting=self.web_waiting,
            hold_requested=sup.advice.waiting,
            messages=sup.advice.messages,
            speed=pose.speed,
            steering=sensor.steering_deg,
            gear=getattr(sensor, "gear", 0),
            indicators=getattr(sensor, "indicators", 0),
            lamps=getattr(sensor, "lamps", 0),
            horn=getattr(sensor, "horn", False),
            blink_auto=bool(sup.indicators and sup.indicators.auto),
            blink_note=sup.indicators.notice if sup.indicators else "",
            touch_manual=bool(self.web_drive and sup.touchpad.manual),
            joystick_limit=sup.touchpad.speed_limit if self.web_drive else None,
            awaiting_frame=bool(self.web_drive and sup.planning and sup.gap_since is not None),
            pos=pose.pos.tolist(),
            forward=pose.rotation[:, 0].tolist(),
            target=controls.target if controls else None,
            brake=sensor.brake,
            throttle=sensor.throttle,
            ceiling=sup.tracker.speed_limit,
            advice_cap=min(sup.tracker.speed_limit, sup.advice.cap),
            requested=controls.steering if controls else None,
            frame_t=self.frame_t,
            route=sup.nav.route,
            direction=sup.nav.direction,
            remaining=sup.to_destination,
            approach_lane=sup.nav.approach_lane(pose, sup.left_traffic),
            fork=split,
            reroutes=sup.nav.reroutes,
            signal=sup.signals.observed,
            follow=getattr(sup, "follow_g29", False),
            waiting_arm=sup.wait_follow,
            driver_override=sup.driver_override,
            coupled_l3=sup.coupled,
            rolling=getattr(sup, "rolling_since", None) is not None,
            rolling_engage=getattr(sup, "rolling_engage", False),
            manual_start=self.manual_start is not None,
            soft_start=getattr(sup, "soft_start", False),
            owned=sup.owned and not sup.revoked.is_set(),
            arrived=sup.arrived and sup.owned,
            pedal_request=sup.pedal_request,
            manual_steer=sup.manual_angle is not None,
            pedal_block=sup.pedal_block,
            action=sup.plan.action if sup.plan else None,
            details=sup.plan.details if sup.plan else None,
            wheel=reading,
            latency=sup.metrics,
            road_frame=_road_frame(sup.plan, pose),
            plan=pose.local(sup.plan.world).tolist() if sup.plan else [],
            objects=pose.local(sup.objects).tolist() if len(sup.objects) else [],
            cameras=list(self.images),
            rates=record.rates(),
            gpu=record.gpu[-1] if record.gpu else None,
            fps=record.fps[-1] if record.fps else None,
        )

    def close(self):
        self.exports.close()
        self.server.shutdown()
        self.server.server_close()
