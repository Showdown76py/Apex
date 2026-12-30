// The model samples more densely near the bumper. Its y axis points left.
const station = Array.from({ length: 33 }, (_, i) => 192 * (i / 32) ** 2)

function positionCar(state, base, unit) {
  const car = $('apexCar')
  car.style.width = 256 * unit + 'px'
  car.style.top = base - 158 * unit + 'px'
  car.style.display = 'block'
  car.classList.toggle('braking', state.brake > 0.05)
  $('turnLeft').setAttribute('opacity', state.lamps & 1 ? 1 : 0)
  $('turnRight').setAttribute('opacity', state.lamps & 2 ? 1 : 0)
}

function scene(state) {
  const canvas = $('scene')
  const { clientWidth: width, clientHeight: height } = canvas
  const ratio = Math.min(2, devicePixelRatio || 1)
  const instruments = document.querySelector('.cluster')
  const controls = document.querySelector('.controls')
  const base = controls.offsetTop - Math.min(45, height * 0.027)
  const horizon = Math.max(
    instruments.offsetTop + instruments.offsetHeight,
    Math.min(height * 0.28, base * 0.57)
  )
  const depth = base - horizon
  const ctx = canvas.getContext('2d')
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(height * ratio)
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  ctx.clearRect(0, 0, width, height)
  if (depth < 32) {
    $('apexCar').style.display = 'none'
    return
  }
  const metres = Math.min(width / 7.6, depth * 0.4, 83)
  positionCar(state, base, metres / 104)
  // Paint from the horizon towards the car. Never infer a lane from the route.
  const project = ([x, y]) => {
    const z = 1 / (1 + x / 7)
    return [width / 2 - y * metres * z, horizon + depth * z]
  }
  const gradient = (near, far) => {
    const result = ctx.createLinearGradient(0, base, 0, horizon)
    result.addColorStop(0, near)
    result.addColorStop(1, far)
    return result
  }
  const stroke = (points, color, size) => {
    if (points.length < 2) return
    ctx.beginPath()
    for (const point of points) ctx.lineTo(...project(point))
    ctx.strokeStyle = color
    ctx.lineWidth = size
    ctx.stroke()
  }
  const fill = (left, right, color) => {
    if (left.length < 2 || right.length < 2) return
    ctx.beginPath()
    for (const point of left) ctx.lineTo(...project(point))
    for (let i = right.length - 1; i >= 0; i--) ctx.lineTo(...project(right[i]))
    ctx.closePath()
    ctx.fillStyle = color
    ctx.fill()
  }

  ctx.save()
  ctx.beginPath()
  ctx.rect(0, horizon, width, depth)
  ctx.clip()
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'
  const [[cx, cy], [fx, fy], [lx, ly]] = state.road_frame || [
    [0, 0],
    [1, 0],
    [0, 1],
  ]
  const sample = (values) => {
    const points = []
    for (const [i, x] of station.entries()) {
      if (!Number.isFinite(values?.[i]) || x > 100) break
      const y = values[i]
      const ahead = cx + fx * x + lx * y
      if (ahead >= 0) points.push([ahead, cy + fy * x + ly * y])
    }
    return points
  }
  const details = state.details
  const [left, right] = (details?.edges || []).map(sample)
  if (left?.length && right?.length) {
    fill(left, right, gradient('#ced6e08c', '#b9c5d5'))
  }
  for (const edge of [left, right]) {
    if (!edge) continue
    stroke(edge, '#8192a44a', 5)
    stroke(edge, '#7c8fa7', 1.4)
  }
  details?.lanes?.forEach((values, i) => {
    const confidence = details.probs?.[i]
    if (!(confidence > 0.4)) return
    const lane = sample(values)
    ctx.globalAlpha = Math.min(1, confidence)
    stroke(lane, '#697d9440', 2.4)
    fill(
      lane.map(([x, y]) => [x, y + 0.065]),
      lane.map(([x, y]) => [x, y - 0.065]),
      '#fff'
    )
    stroke(lane, 'white', 1.3)
    ctx.globalAlpha = 1
  })

  // Let the road fade where the camera's coverage ends.
  const near = Math.max(0, cx)
  const bottom = horizon + depth / (1 + near / 7)
  const fade = ctx.createLinearGradient(0, bottom - Math.min(80, depth * 0.23), 0, bottom)
  fade.addColorStop(0, 'transparent')
  fade.addColorStop(1, '#000')
  ctx.globalCompositeOperation = 'destination-out'
  ctx.fillStyle = fade
  ctx.fillRect(0, horizon, width, depth)
  ctx.globalCompositeOperation = 'source-over'

  const plan = (state.plan || []).filter(([x, y]) => x >= 0 && x < 90 && Number.isFinite(y))
  if (plan.length > 1) {
    const engaged =
      state.mode === 'Autonome' &&
      !state.manual_steer &&
      (!state.coupled_l3 || (state.wheel.armed && !state.waiting_arm))
    const color = engaged ? '#1665e8' : '#596d85'
    // Offset along the local normal so a tight bend doesn't pinch the ribbon.
    const side = (sign) =>
      plan.map(([x, y], i) => {
        const [x0, y0] = plan[Math.max(i - 1, 0)]
        const [x1, y1] = plan[Math.min(i + 1, plan.length - 1)]
        const dx = x1 - x0,
          dy = y1 - y0
        const length = Math.hypot(dx, dy)
        const scale = (sign * 0.88) / (length || 1)
        return [Math.max(0, x - dy * scale), y + (length ? dx : 1) * scale]
      })
    const a = side(1),
      b = side(-1)
    fill(a, b, gradient(color + '83', color + '33'))
    stroke(a, color + 'cc', 1.15)
    stroke(b, color + 'cc', 1.15)
    stroke(plan, color, Math.max(1.6, metres * 0.043))
  }
  const haze = ctx.createLinearGradient(0, horizon, 0, horizon + Math.min(depth * 0.32, 90))
  haze.addColorStop(0, '#000')
  ctx.globalCompositeOperation = 'destination-out'
  haze.addColorStop(1, 'transparent')
  ctx.fillStyle = haze
  ctx.fillRect(0, horizon, width, depth)
  ctx.restore()
}

// Cache the static road mesh in world coordinates. Only the route and markers move.
let roadGraph, roadMesh
function drawRoadMap(ctx, graph, state, project, scale, choice) {
  if (graph !== roadGraph) {
    roadGraph = graph
    roadMesh = new Path2D()
    for (const [a, b] of graph.edges) {
      roadMesh.moveTo(...graph.points[a])
      roadMesh.lineTo(...graph.points[b])
    }
  }
  ctx.save()
  ctx.lineJoin = ctx.lineCap = 'round'
  ctx.save()
  ctx.translate(...project([0, 0]))
  ctx.scale(scale, -scale)
  ctx.lineWidth = Math.min(6, 1.3 + scale * 1.6) / scale
  ctx.strokeStyle = '#516174'
  ctx.stroke(roadMesh)
  ctx.restore()
  const route = new Path2D()
  let gap = true
  for (const i of state.route || []) {
    const p = graph.points[i]
    if (!p) {
      gap = true
      continue
    }
    if (gap) route.moveTo(...project(p))
    else route.lineTo(...project(p))
    gap = false
  }
  ctx.strokeStyle = '#101d34'
  ctx.lineWidth = 8
  ctx.stroke(route)
  ctx.lineWidth = 5
  ctx.strokeStyle = '#52a2ff'
  ctx.stroke(route)

  const dot = (p, r, color) => {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.arc(...project(p), r, 0, Math.PI * 2)
    ctx.fill()
  }
  const stop = graph.points[state.route?.at(-1)]
  if (stop) {
    dot(stop, 7, 'white')
    dot(stop, 4, '#1863d8')
  }
  if (choice != null && graph.points[choice]) {
    dot(graph.points[choice], 8, '#fff')
    dot(graph.points[choice], 6, '#ef962a')
  }
  dot(state.pos, 22, '#328bff3a')
  dot(state.pos, 13, '#fff')
  dot(state.pos, 11.5, '#136aec')
  const [dx, dy] = state.forward || []
  if (Math.hypot(dx, dy) > 0.01) {
    ctx.translate(...project(state.pos))
    ctx.rotate(Math.atan2(dx, dy))
    ctx.fillStyle = 'white'
    ctx.fill(new Path2D('M0 -8L6 6 0 3-6 6Z'))
  } else dot(state.pos, 4, '#fff')
  ctx.restore()
}
