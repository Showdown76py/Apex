// The server accepts one short-lived gesture. Neither a lost pointer nor an
// out-of-order HTTP response may latch a throttle, steering or horn request.
let touch = null,
  gestureId = 0,
  lastLive = 0,
  clockOffset = 0,
  fastest = Infinity
function syncClock(ms, began) {
  const elapsed = Date.now() - began
  if (elapsed < fastest || Math.abs(ms - began - clockOffset) > 1000) {
    clockOffset = Math.round(ms - began - elapsed / 2)
    fastest = elapsed
  }
}
const serverTime = () => Date.now() + clockOffset
$('network').onclick = async () => {
  endTouch()
  try {
    const { code, addresses, port } = await (await fetch('/network')).json()
    const urls = addresses.filter((ip) => !ip.startsWith('127.') && !ip.startsWith('169.254.'))
    if (!connected) return
    if (!urls.length) throw Error()
    set('urls', urls.map((ip) => 'http://' + ip + ':' + port + '/').join('\n'))
    set('pairCode', code.slice(0, 5) + ' ' + code.slice(5))
    $('access').showModal()
  } catch {
    set('alert', 'Accès réseau indisponible')
  }
}
$('closeAccess').onclick = () => $('access').close()
$('access').onclose = () => set('pairCode', '')
function sendTouch(g, action) {
  const value = { id: g.id, seq: ++g.seq, sent: serverTime(), action }
  if (action === 'joystick') {
    value.x = g.x
    value.y = g.y
  }
  fetch('/command', {
    method: 'POST',
    headers: {
      // The dashboard tests read the session header verbatim.
      // prettier-ignore
      'X-Session':'__SESSION__',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ kind: 'pad', value }),
    keepalive: action === 'release',
    signal: AbortSignal.timeout(600),
  })
    .then((resp) => {
      if (!resp.ok && resp.status !== 409) throw Error()
    })
    .catch(() => {
      if (touch === g) {
        endTouch()
        set('alert', 'Commande interrompue')
      }
    })
}
function endTouch(e) {
  const g = touch
  if (!g || (e?.pointerId != null && e.pointerId !== g.pointer)) return
  touch = null
  clearInterval(g.timer)
  g.el.classList.remove('held')
  if (g.pointer != null && g.el.hasPointerCapture(g.pointer)) g.el.releasePointerCapture(g.pointer)
  $('knob').style.left = $('knob').style.top = '50%'
  sendTouch(g, 'release')
}
function moveKnob(g, e) {
  const rect = g.el.getBoundingClientRect()
  const axis = (z) => Math.sign(z) * Math.max(0, Math.min(1, (Math.abs(z) - 0.055) / 0.945))
  g.x = axis((e.clientX - rect.left - rect.width / 2) / (rect.width / 2 - 24))
  g.y = axis((rect.top + rect.height / 2 - e.clientY) / (rect.height / 2 - 18))
  drawKnob(g, rect)
}
function drawKnob(g, rect = g.el.getBoundingClientRect()) {
  $('knob').style.left = rect.width / 2 + g.x * (rect.width / 2 - 27) + 'px'
  $('knob').style.top = rect.height / 2 - g.y * (rect.height / 2 - 27) + 'px'
}
function padReady() {
  return (
    connected &&
    state.web_drive &&
    !state.web_waiting &&
    !document.hidden &&
    performance.now() - lastLive <= 600
  )
}
function transmit() {
  if (!touch) return
  if (!padReady()) {
    endTouch()
    return
  }
  sendTouch(touch, touch.action)
}
function steerWithKeys(g) {
  const down = (key) => Number(g.keys.has(key))
  g.x = down('ArrowRight') - down('ArrowLeft')
  g.y = down('ArrowUp') - down('ArrowDown')
  drawKnob(g)
}
for (const [id, kind] of [
  ['stick', 'joystick'],
  ['touchGas', 'boost'],
  ['touchHorn', 'horn'],
  ['touchBrake', 'brake'],
]) {
  const el = $(id)
  const keys = id === 'stick' ? ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'] : ['Enter', ' ']
  function begin(e) {
    if (!padReady() || el.disabled || (touch && kind !== 'brake')) return
    e.preventDefault()
    endTouch()
    const action = kind === 'boost' && !state.owned ? 'joystick' : kind
    if (e.pointerId != null) el.setPointerCapture(e.pointerId)
    gestureId = Math.max(gestureId + 1, serverTime())
    const g = (touch = { el, action, pointer: e.pointerId, x: 0, y: 0, id: gestureId, seq: 0 })
    if (e.key) g.keys = new Set([e.key])
    if (id === 'stick') {
      if (g.keys) steerWithKeys(g)
      else moveKnob(g, e)
    } else if (action === 'joystick') g.y = 1
    el.classList.add('held')
    g.timer = setInterval(transmit, 55)
    transmit()
  }
  el.oncontextmenu = (e) => e.preventDefault()
  el.onpointerdown = (e) => {
    if (e.button === 0) begin(e)
  }
  el.onpointermove = (e) => {
    const g = touch
    if (g?.el !== el || e.pointerId !== g.pointer || id !== 'stick') return
    moveKnob(g, e)
  }
  el.onpointerup = el.onpointercancel = el.onlostpointercapture = endTouch
  el.onkeydown = (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || !keys.includes(e.key)) return
    e.preventDefault()
    if (e.repeat) return
    if (touch?.el === el && touch.keys) {
      if (id === 'stick') {
        touch.keys.add(e.key)
        steerWithKeys(touch)
      }
    } else begin(e)
  }
  el.onkeyup = (e) => {
    if (touch?.el !== el || !touch.keys?.delete(e.key)) return
    e.preventDefault()
    if (touch.keys.size) steerWithKeys(touch)
    else endTouch()
  }
  el.onblur = () => {
    if (touch?.el === el && touch.keys) endTouch()
  }
}
for (const event of ['blur', 'pagehide']) window.addEventListener(event, () => endTouch())
document.addEventListener('visibilitychange', () => {
  if (document.hidden) endTouch()
})
for (const [id, side, bit] of [
  ['leftSignal', 1, 1],
  ['rightSignal', -1, 2],
]) {
  $(id).onclick = () => {
    if (padReady()) command('indicator', state.indicators & bit ? 0 : side)
  }
}
function lockPad(locked) {
  $('handset').classList.toggle('locked', locked)
  $('stick').tabIndex = locked ? -1 : 0
  $('stick').setAttribute('aria-disabled', String(locked))
  for (const id of ['touchBrake', 'touchHorn']) $(id).disabled = locked
  if (!locked) return
  endTouch()
  for (const id of ['touchGas', 'leftSignal', 'rightSignal']) $(id).disabled = true
}
function updatePad(s, active, idle) {
  lastLive = performance.now()
  const bits = s.indicators || 0,
    lamps = s.lamps || 0
  $('blinkRead').hidden = !bits
  const side = bits === 1 ? 'gauche' : 'droit'
  set(
    'dashLabel',
    bits === 3 ? 'Feux de détresse' : s.blink_auto ? 'Clignotant auto ' + side : 'Clignotant ' + side
  )
  for (const [id, btn, bit] of [
    ['dashLeft', 'leftSignal', 1],
    ['dashRight', 'rightSignal', 2],
  ]) {
    $(id).style.visibility = bits & bit ? 'visible' : 'hidden'
    $(id).classList.toggle('lit', !!(lamps & bit))
    const pressed = String(!!(bits & bit))
    if ($(btn).getAttribute('aria-pressed') !== pressed) $(btn).setAttribute('aria-pressed', pressed)
    $(btn).classList.toggle('lit', !!(lamps & bit))
    $(btn).disabled = s.web_waiting || bits === 3
  }
  $('handset').hidden = !s.web_drive
  document.body.classList.toggle('web', !!s.web_drive)
  if (!s.web_drive) return
  $('network').hidden = !s.local_network
  $('replayLink').classList.toggle('push', !s.local_network)
  if (s.remote) $('replayLink').href = '/replay' + (s.replay_id ? '#' + s.replay_id : '')
  set('manualStart', 'Manuel')
  $('manualStart').hidden = !s.web_waiting
  $('manualStart').disabled = false
  $('go').disabled = !!(s.speed < -0.1 || s.touch_manual)
  lockPad(!!s.web_waiting)
  $('touchGas').disabled = s.web_waiting || (!idle && !active) || s.speed < -0.1
  set('gasTip', active ? 'En auto' : 'Maintenir')
  set('north', s.speed < -0.1 ? 'Freiner' : 'Avancer')
  set('south', s.speed > 0.1 ? 'Freiner' : 'Reculer')
  set(
    'blinkerNote',
    s.blink_note ||
      (bits === 3
        ? 'Feux de détresse'
        : s.blink_auto
          ? 'Clignotant auto'
          : bits
            ? 'Appuie pour couper'
            : active
              ? 'Vérifie l’angle mort avant de changer de voie'
              : 'Clignotants')
  )
  if (touch && (touch.el.disabled || (touch.action === 'boost' && !active && idle))) endTouch()
}
