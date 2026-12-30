/* Replay has a separate, export-only token. This component sends no driving commands. */
window.replayClip = (() => {
  'use strict'
  const panel = $('clipPanel'),
    toggle = $('clipToggle'),
    save = $('saveVideo'),
    open = $('openVideo')
  const saved = $('clipHistory')
  let library = [],
    reopen = false
  const ranges = [$('clipStart'), $('clipEnd')],
    fields = [$('clipIn'), $('clipOut')]
  const selections = new Map(),
    headers = {
      'X-Replay': document.querySelector('meta[name=replay-token]').content,
      'Content-Type': 'application/json',
    }
  const base = '/replay/export',
    active = (j) => j && ['pending', 'rendering', 'cancelling'].includes(j.status)
  const label = (t) => {
    const ms = Math.max(0, Math.round(t * 1000)),
      pad = (n, d = 2) => String(n).padStart(d, '0')
    return pad(Math.floor(ms / 60000)) + ':' + pad(Math.floor(ms / 1000) % 60) + ',' + pad(ms % 1000, 3)
  }
  function seconds(v) {
    const u = v.trim().replace(',', '.')
    if (!/^(?:\d+:)?\d+(?:\.\d{1,3})?$/.test(u)) return NaN
    if (!u.includes(':')) return Number(u)
    const [m, s] = u.split(':').map(Number)
    return s >= 60 ? NaN : m * 60 + s
  }
  let duration = 0,
    selection = [0, 0],
    stop = null,
    waiting = false,
    job = null,
    pollTimer = null,
    request = 0
  const t0 = () => data.ticks[0].t
  const here = () => Math.min(duration, Math.max(0, data.ticks[idx].t - t0()))
  const invalid = () => fields.some((f) => f.getAttribute('aria-invalid') === 'true')
  const error = (message) => put('clipError', message || '')
  function buttons() {
    const blocked = !data || !duration || invalid() || !$('clipView').value
    $('renderClip').disabled = blocked || waiting || !!active(job)
    $('previewClip').disabled = blocked
    $('cancelClip').disabled = waiting || !active(job) || job.status === 'cancelling'
  }
  function visible(show, scroll = false) {
    if (show && toggle.disabled) return
    panel.hidden = !show
    toggle.setAttribute('aria-expanded', String(show))
    $('clipMarks').hidden = !show
    if (!show && stop != null) pause()
    if (show && data) {
      cursor(data.ticks[idx].t)
      if (scroll)
        panel.scrollIntoView({
          block: 'nearest',
          behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
        })
    }
  }
  function update() {
    if (!data || duration <= 0) return
    const [a, b] = selection
    selections.set(current.id, [...selection])
    for (let n = 0; n < 2; n++) {
      fields[n].value = label(selection[n])
      fields[n].removeAttribute('aria-invalid')
      ranges[n].value = selection[n]
      ranges[n].setAttribute('aria-valuetext', label(selection[n]))
    }
    $('clipBand').style.left = (a / duration) * 100 + '%'
    $('clipBand').style.right = (1 - b / duration) * 100 + '%'
    const ticks = data.ticks,
      indexAt = (t) =>
        (100 *
          Math.max(
            0,
            at(ticks, t0() + t, (k) => k.t)
          )) /
        Math.max(1, ticks.length - 1)
    const marks = $('clipMarks').firstElementChild
    marks.style.left = indexAt(a) + '%'
    marks.style.right = 100 - indexAt(b) + '%'
    put('clipDuration', 'Durée  ' + fmt(b - a, 2) + ' s')
    buttons()
  }
  function setMark(n, v, move = false) {
    if (!data || !duration) return
    if (Math.abs(v - duration) < 0.00051) v = duration
    if (!Number.isFinite(v) || v < 0 || v > duration || (!n ? v >= selection[1] : v <= selection[0])) {
      fields[n].setAttribute('aria-invalid', 'true')
      error('Choisis un début avant la fin, entre 0 et ' + label(duration) + '.')
      ranges[n].value = selection[n]
      buttons()
      return
    }
    pause()
    selection[n] = v
    error()
    update()
    if (move) seek(t0() + v)
  }
  function commit(n) {
    const v = seconds(fields[n].value)
    if (fields[n].value !== label(selection[n]) || invalid()) setMark(n, v, true)
  }
  function paused() {
    stop = null
    $('previewClip').classList.remove('playing')
    put('previewLabel', 'Lire l’extrait')
  }
  function stopPreview(t) {
    if (stop == null || t < stop) return false
    const end = stop
    seek(end)
    return true
  }
  function cursor(t) {
    if (!panel.hidden && duration && data)
      $('clipCursor').style.left = Math.min(100, Math.max(0, ((t - t0()) / duration) * 100)) + '%'
  }
  function camera() {
    if (data && $('clipView').value !== chosen) $('clipView').value = chosen
  }
  function loading() {
    reopen = reopen || !panel.hidden
    ++request
    clearTimeout(pollTimer)
    duration = 0
    stop = null
    toggle.disabled = true
    library = []
    job = null
    saved.replaceChildren()
    $('clipView').replaceChildren()
    put('clipResult', '')
    visible(false)
    error()
    renderJob()
  }
  function loaded() {
    if (!data) return
    duration = Math.max(0, (data.end ?? data.ticks.at(-1).t) - t0())
    $('clipView').replaceChildren()
    for (const [key, name] of Object.entries(names))
      if (data.frames[key]?.length) $('clipView').append(new Option(name, key))
    if (data.frames[chosen]?.length) camera()
    const previous = selections.get(current.id)
    selection = previous?.[1] <= duration ? previous.slice() : [0, duration]
    toggle.disabled = !duration || !$('clipView').value
    for (const el of ranges) el.max = duration
    error()
    update()
    visible(reopen && !toggle.disabled)
    reopen = false
    if (!waiting) restore()
  }
  function renderJob() {
    const busy = active(job),
      ready = job?.status === 'ready' && job.run === current?.id
    if (ready && !library.some((item) => item.id === job.id)) library.unshift(job)
    saved.hidden = !ready || job.run !== current?.id || library.length < 2
    if (!saved.hidden) {
      saved.replaceChildren(
        ...library.map(
          (item) => new Option(label(item.start) + ' – ' + label(item.end) + ', ' + names[item.view], item.id)
        )
      )
      saved.value = job.id
    }
    $('clipJob').hidden = !job || (!busy && !ready)
    $('clipProgress').hidden = $('cancelClip').hidden = !busy
    open.hidden = save.hidden = !ready
    if (!ready) {
      open.removeAttribute('href')
      save.removeAttribute('href')
      save.removeAttribute('download')
    }
    buttons()
    if (!job) {
      put('clipLabel', 'Export MP4')
      return
    }
    const range = label(job.start) + ' – ' + label(job.end)
    const source = job.run === current?.id ? '' : job.run.slice(9, 11) + ' h ' + job.run.slice(11, 13) + ', '
    if (ready) {
      open.href = base + '/' + job.id + '/preview'
      save.href = base + '/' + job.id + '/file'
      save.download = job.filename
      put(
        'clipResult',
        (saved.hidden ? source + range + ', ' + names[job.view] + ', ' : '') + fmt(job.size / 1e6, 1) + ' Mo'
      )
      put('clipLabel', 'MP4 prêt')
    } else if (busy) {
      const ratio = job.total ? job.done / job.total : null
      if (ratio == null) $('clipProgress').removeAttribute('value')
      else $('clipProgress').value = ratio
      const state =
        job.status === 'cancelling'
          ? 'Annulation…'
          : ratio == null
            ? 'Préparation…'
            : ratio >= 1
              ? 'Finalisation…'
              : 'MP4 ' + Math.floor(ratio * 100) + ' %'
      put('clipLabel', state)
      put('clipResult', source + range + ', ' + state)
    } else {
      put('clipLabel', 'Export MP4')
      if (job.status === 'error') error(job.error || 'Échec de l’export MP4')
      if (job.status === 'cancelled') error('Export annulé.')
    }
  }
  async function api(url, body) {
    const r = await fetch(
      url,
      body ? { method: 'POST', headers, body: JSON.stringify(body) } : { cache: 'no-store' }
    ).catch(() => {
      throw Error('Connexion à Apex perdue. Actualise la liste des essais pour retrouver tes exports.')
    })
    const data = await r.json().catch(() => ({}))
    if (!r.ok)
      throw Error(
        data.error ||
          (r.status === 403 ? 'Actualise la page après le redémarrage du serveur.' : 'Export indisponible.')
      )
    return data
  }
  function schedule() {
    clearTimeout(pollTimer)
    if (active(job)) pollTimer = setTimeout(check, 750)
  }
  async function check() {
    if (!active(job) || waiting) return
    const ticket = ++request
    try {
      const fresh = await api(base + '/' + job.id)
      if (ticket !== request) return
      if (!active(fresh) && fresh.run !== current?.id) {
        job = null
        renderJob()
        return restore()
      }
      job = fresh
      renderJob()
    } catch (e) {
      if (ticket === request) {
        job = null
        renderJob()
        return restore()
      }
    }
    if (ticket === request) schedule()
  }
  async function restore() {
    const ticket = ++request
    try {
      const items = await api(base + '/history/' + current.id).catch(() => api(base))
      if (ticket !== request || waiting) return
      library = items.filter((j) => j.status === 'ready' && j.run === current?.id)
      job = items.find(active) || library[0] || null
      renderJob()
      schedule()
    } catch (e) {
      if (ticket === request) error(e.message)
    }
  }
  async function submit(cancel = false) {
    if (waiting || !data || (!cancel && ($('renderClip').disabled || active(job)))) return
    const ticket = ++request
    clearTimeout(pollTimer)
    waiting = true
    buttons()
    error()
    try {
      const result = cancel
        ? await api(base + '/' + job.id + '/cancel', {})
        : await api(base, {
            run: current.id,
            view: $('clipView').value,
            start: selection[0],
            end: selection[1],
          })
      if (ticket === request) {
        job = result
        renderJob()
      }
    } catch (e) {
      if (ticket === request) {
        if (!active(job)) {
          job = null
          renderJob()
        }
        error(e.message)
      }
    } finally {
      waiting = false
      buttons()
      if (data && (ticket !== request || !job)) restore()
      else schedule()
    }
  }
  saved.onchange = () => {
    const item = library.find((j) => j.id === saved.value)
    if (!item || active(job) || waiting || item.run !== current?.id) return
    job = item
    renderJob()
    if (item.end <= duration + 0.001 && item.start < duration && data.frames[item.view]?.length) {
      pause()
      selection = [item.start, Math.min(duration, item.end)]
      chosen = item.view
      camera()
      error()
      update()
      seek(t0() + item.start)
    }
  }
  toggle.onclick = () => visible(panel.hidden, true)
  $('clipClose').onclick = () => {
    visible(false)
    toggle.focus()
  }
  $('wholeClip').onclick = () => {
    pause()
    selection = [0, duration]
    error()
    update()
  }
  $('clipView').onchange = (e) => {
    chosen = e.target.value
    showFrame(data.ticks[idx])
  }
  $('previewClip').onclick = () => {
    if (stop != null) return pause()
    seek(t0() + selection[0])
    play()
    stop = t0() + selection[1]
    $('previewClip').classList.add('playing')
    put('previewLabel', 'Pause')
  }
  $('renderClip').onclick = () => submit()
  $('cancelClip').onclick = () => submit(true)
  for (let n = 0; n < 2; n++) {
    $(n ? 'clipHereOut' : 'clipHereIn').onclick = () => setMark(n, here())
    fields[n].onchange = () => commit(n)
    fields[n].onfocus = () => fields[n].select()
    fields[n].onkeydown = (e) => {
      if (e.key === 'Enter') {
        e.preventDefault()
        fields[n].blur()
      }
      if (e.key === 'Escape') {
        error()
        update()
        fields[n].blur()
      }
    }
    ranges[n].oninput = () => {
      const value = Number(ranges[n].value)
      const v = n
        ? Math.max(value, Math.min(duration, selection[0] + 0.001))
        : Math.min(value, Math.max(0, selection[1] - 0.001))
      setMark(n, v, true)
    }
  }
  $('clipTrack').onpointerdown = (e) => {
    if (e.target.tagName === 'INPUT') return
    const box = $('clipBand').parentElement.getBoundingClientRect()
    const t = duration * Math.min(1, Math.max(0, (e.clientX - box.left) / box.width))
    setMark(t < (selection[0] + selection[1]) / 2 ? 0 : 1, t, true)
  }
  document.addEventListener('keydown', (e) => {
    if (
      !data ||
      toggle.disabled ||
      e.repeat ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target.isContentEditable ||
      ['SELECT', 'TEXTAREA'].includes(e.target.tagName) ||
      (e.target.tagName === 'INPUT' && e.target.type !== 'range')
    )
      return
    const letter = e.key.toLowerCase()
    if (letter === 'i' || letter === 'o') {
      e.preventDefault()
      visible(true, true)
      setMark(letter === 'i' ? 0 : 1, here())
    }
    if (e.key === 'Escape' && !panel.hidden) {
      visible(false)
      toggle.focus()
    }
  })
  if (data) loaded()
  return { loading, loaded, camera, cursor, paused, stopPreview }
})()
