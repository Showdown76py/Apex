"""Lua sent to BeamNG.tech 0.41 for the lifetime of a session.

Vehicle Lua handles controls and telemetry. Game engine Lua owns the
scenario, camera requests and physics clock.
"""

# Derive the rear axle from the wheel nodes before taking control.
VEHICLE_SETUP = """
if apexBridge then apexBridge.close() end
local b = {reset=0, keys={"steering", "throttle", "brake"}}
local twoPedal = false
local f,u = obj:getDirectionVector(),obj:getDirectionVectorUp()
local l = u:cross(f)
local centres,mean,n = {},0,0
for _,w in pairs(wheels.wheels) do
  local p = (obj:getNodePosition(w.node1) + obj:getNodePosition(w.node2)) * 0.5
  local x = p:dot(f)
  table.insert(centres, {x=x, y=p:dot(l), z=p:dot(u) - w.radius})
  mean,n = mean+x,n+1
end
assert(n==4, "Apex requires a four-wheel car")
local x,y,z,front,nRear = 0,0,0,0,0
for _,p in ipairs(centres) do
  if p.x < mean/n then
    x,y,z,nRear = x+p.x,y+p.y,z+p.z,nRear+1
  else front = front+p.x end
end
assert(nRear==2, "Rear axle not found")
x,y,z = x/2,y/2,z/2
b.ffb = hydros.enableFFB
hydros.enableFFB = false
local function on(v) return (v == true or v == 1) and 1 or 0 end
function b.read()
  local f,u = obj:getDirectionVector(),obj:getDirectionVectorUp()
  local p = obj:getPosition() + f*x + u:cross(f)*y + u*z
  local v = obj:getVelocity()
  local e = electrics.values
  return table.concat({obj:getSimTime(),p.x,p.y,p.z,f.x,f.y,f.z,u.x,u.y,u.z,
          v.x,v.y,v.z,e.steering or 0,beamstate.damage,e.throttle_input or 0,
          e.brake_input or 0,e.gearIndex or 0,b.reset,
          on(e.signal_left_input)+2*on(e.signal_right_input),
          on(e.signal_L)+2*on(e.signal_R),on(e.horn)},",")
end
-- lastInputs.local can still hold the spawn brake after another source
-- released it. Restore only the brake we applied for a gearbox fault.
local function gearboxBrake(emergency)
  local p = input.state.parkingbrake
  if emergency then
    if p.source ~= "apex" then
      b.previousPark = {value=p.val, source=p.source or "local", filter=p.filter}
    end
    input.event("parkingbrake",1,FILTER_DIRECT,nil,nil,nil,"apex")
  elseif b.previousPark then
    local prev = b.previousPark
    b.previousPark = nil
    if p.source == "apex" then
      input.event("parkingbrake",prev.value,prev.filter or FILTER_DIRECT,nil,nil,nil,prev.source)
    end
  end
end
function b.release()
  b.reportAfter = nil
  b.reverse = nil
  b.ramp = nil
  if not b.owners then return end
  gearboxBrake(false)
  local held = input.lastInputs["local"] or {}
  for _,k in ipairs(b.keys) do
    input.event(k,0,FILTER_DIRECT,nil,nil,nil,"apex")
    input.allowedInputSources[k] = b.owners[k]
    local angle = k=="steering" and b.manualAngle or nil
    input.event(k,held[k] or 0,FILTER_DIRECT,angle,b.manualLock,nil,"local")
  end
  b.owners = nil
  -- Preserve any manual change to regeneration made while driving.
  if b.savedRegen ~= nil then
    if electrics.values.regenStrength == 0 then
      electrics.values.regenStrength = b.savedRegen
    end
    b.savedRegen = nil
  end
  if b.gearbox == "arcade" then drivetrain.setShifterMode(2) end
end
local function apply(s,t,d,emergency)
  input.event("steering",s,FILTER_DIRECT,nil,nil,nil,"apex")
  input.event("throttle",t,FILTER_DIRECT,nil,nil,nil,"apex")
  input.event("brake",d,FILTER_DIRECT,nil,nil,nil,"apex")
  gearboxBrake(emergency)
end
local function advance()
  local r = b.ramp
  r.step = r.step + 1
  r.last = obj:getSimTime()
  local u = r.step / r.n
  apply(r.s0+(r.s-r.s0)*u,r.t0+(r.t-r.t0)*u,r.d)
  if r.step >= r.n then b.ramp = nil end
end
-- Selecting D again can downshift a moving car. Keep its forward gear.
local function automaticDrive()
  local inGear = (electrics.values.gearIndex or 0) > 0
  drivetrain.setShifterMode(3)
  if not inGear then drivetrain.shiftToGear(2) end
end
function b.drive(s,t,d,n,reverse)
  b.reverse = reverse
  local s0 = b.owners and input.state.steering.val or 0
  local t0 = b.owners and input.state.throttle.val or 0
  if not b.owners then
    b.owners = {}
    b.gearbox = controller.mainController.gearboxBehavior
    -- Separate brake and throttle commands require coasting at zero throttle.
    if twoPedal and type(electrics.values.regenStrength) == "number" then
      b.savedRegen = electrics.values.regenStrength
      electrics.values.regenStrength = 0
    end
    b.manualAngle = input.state.steering.angle
    b.manualLock = input.state.steering.lockType
    for _,k in ipairs(b.keys) do
      b.owners[k] = input.allowedInputSources[k]
      input.setAllowedInputSource(k,nil)
      input.setAllowedInputSource(k,"apex",true)
    end
    if reverse then
      drivetrain.setShifterMode(3)
    else
      automaticDrive()
    end
  end
  -- settingsChanged can restore arcade mode, where braking can select reverse.
  if controller.mainController.gearboxBehavior ~= "realistic" then
    automaticDrive()
  end
  if reverse then
    if obj:getVelocity():dot(obj:getDirectionVector()) > 0.1 then
      t,d = 0,1
    elseif (electrics.values.gearIndex or 0) >= 0 then
      drivetrain.shiftToGear(-1)
      t = 0
    end
  elseif (electrics.values.gearIndex or 0) < 0 then
    drivetrain.shiftToGear(2)
    t,d = 0,1
  end
  b.validUntil = obj:getSimTime()+0.12
  b.expiryReason = "heartbeat"
  if n and n > 1 then
    -- Apply braking and throttle reductions immediately. The ramp shares
    -- the command's original expiry.
    b.ramp = {s0=s0,t0=math.min(t0,t),s=s,t=t,d=d,n=n,step=0}
    advance()
  else
    b.ramp = nil
    apply(s,t,d)
  end
  return "ok"
end
-- Pair the next camera render with telemetry from the new physics tick.
function b.reportNext()
  b.reportAfter = obj:getSimTime()
  if b.proxy.hookProxies.onDebugDraw then return end
  b.proxy.hookProxies.onDebugDraw = function()
    if b.reportAfter and obj:getSimTime() > b.reportAfter then
      b.reportAfter = nil
      local data = string.format("%q", b.read())
      obj:queueGameEngineLua("if apexSpringCapture then apexSpringCapture.state="..data.." end")
    end
  end
  b.proxy:_updateHooks()
end
function b.clearExtras()
  if b.honking then electrics.horn(false) b.honking=nil end
  if b.indicator then
    if on(electrics.values.hazard_enabled)==0 then electrics.stop_turn_signal() end
    b.indicator=nil
  end
end
function b.close()
  b.clearExtras()
  b.release()
  if b.proxy then b.proxy:destroy() end
  hydros.enableFFB = b.ffb
  apexBridge = nil
end
rawset(_G, "apexBridge", b)
b.proxy = newExtensionProxy(nil, "apex")
b.proxy.hookProxies = {
  updateGFX = function()
    if b.owners and obj:getSimTime() > b.validUntil then
      b.resetReason = b.expiryReason
      b.release()
      b.reset=b.reset+1
    elseif b.owners and (controller.mainController.gearboxBehavior ~= "realistic" or
                         (not b.reverse and (electrics.values.gearIndex or 0) < 0)) then
      b.ramp = nil
      automaticDrive()
      apply(0,0,1,true)
    elseif b.owners and b.ramp and obj:getSimTime() > b.ramp.last then
      -- input.updateGFX has already sampled this frame. Prepare the next.
      advance()
    end
  end,
  onReset = function()
    b.clearExtras()
    b.resetReason = "vehicle"
    b.release()
    hydros.enableFFB = false
    b.reset=b.reset+1
  end
}
b.proxy:_updateHooks()
local ref = vec3(v.data.nodes[v.data.refNodes[0].ref].pos)
return table.concat({ref.x+y,ref.y-x,ref.z+z,front/2-x,v.data.input.steeringWheelLock},",")
"""

# Keep the vehicle watchdog active while also checking the plan timestamp.
REALTIME_SETUP = """
local b = assert(apexBridge)
b.rtLatest = nil
function b.rtControl(sample,source,generation,s,t,d,reverse)
  local now = obj:getSimTime()
  local reason = nil
  if b.reset ~= generation then reason = "reset"
  elseif b.owners and now > b.validUntil then reason = b.expiryReason or "watchdog"
  elseif now < sample - 0.00001 or source > sample + 0.00001 then reason = "future"
  elseif now - sample > 0.12 then reason = "late"
  elseif now - source >= %.9f then reason = "stale"
  elseif b.rtLatest and sample <= b.rtLatest then reason = "duplicate" end
  if reason then
    b.release()
    b.rtLatest = nil
    if b.reset == generation then
      b.resetReason = reason
      b.reset = b.reset + 1
    end
    return reason .. "|" .. b.read()
  end
  b.drive(s,t,d,nil,reverse)
  b.rtLatest = sample
  local planUntil = source + %.9f
  if planUntil < b.validUntil then
    b.validUntil = planUntil
    b.expiryReason = "plan"
  end
  return "ok|" .. b.read()
end
return "ok"
"""

REALTIME_RELEASE = 'apexBridge.release() apexBridge.rtLatest=nil return "ok"'

# The merged input map includes vehicle-specific bindings.
CHECK_BINDINGS = """
local reserved = {%s}
local found = false
for _,dev in ipairs(core_input_bindings.bindings) do
  local info = dev.contents
  if string.upper(tostring(info.vidpid)) == "C24F046D" then
    found = true
    local x,y,z = false,false,false
    for _,binding in ipairs(info.bindings) do
      local control,action = binding.control,binding.action
      if binding.isForceEnabled or binding.useLogitechSDK then return "FFB " .. control end
      if reserved[control] then return control .. " = " .. action end
      if action == "steering" and control == "xaxis" and not binding.isInverted then x=true end
      if action == "accelerate" and control == "yaxis" and binding.isInverted then y=true end
      if action == "brake" and control == "rzaxis" and binding.isInverted then z=true end
    end
    if not (x and y and z) then return "axes" end
  end
end
return found and "ok" or "absent"
"""

CHECK_SCENARIO = """
if be:getPhysicsRunning() then return "running" end
local ego = scenetree.findObject("ego")
local player = be:getPlayerVehicle(0)
if not ego or not player or ego:getId() ~= player:getId() then return "player" end
local allowed = {[ego:getId()] = true}
for _,id in ipairs(gameplay_traffic.getTrafficList()) do allowed[id] = true end
for i=0,be:getObjectCount()-1 do
  local car = be:getObject(i)
  if not car or not allowed[car:getId()] then return "other" end
end
return "ready"
"""

NORMAL_CLOCK = """
simTimeAuthority.setInstant(1)
if simTimeAuthority.getPause() then simTimeAuthority.pause(false, false) end
be:setSimulationTimeScale(1)
assert(be:getPhysicsSpeedFactor()==0, "Physics is still deterministic")
assert(math.abs(be:getSimulationTimeScale()-1)<0.00001, "Unexpected time scale")
return "ok"
"""

# Collect a complete batch while the physics clock is paused.
COLLECT_RGB = """
local ids = {%s}
local sensors = extensions.tech_sensors
for _,id in ipairs(ids) do
  if not sensors.isRequestComplete(id) then return "wait" end
end
local frames = {}
for i,id in ipairs(ids) do
  local rgb = tostring(sensors.collectCameraRequest(id).colour)
  assert(#rgb == %d or #rgb == %d, "Incomplete camera image")
  assert(i==1 or #rgb==#frames[1], "Different camera strides")
  frames[i] = rgb
end
return table.concat(frames)
"""

# Resolve camera IDs from techCore for each blocking render.
SPRING_RGB = """
assert(not be:getPhysicsRunning(), "Expected a paused physics clock")
local registry = extensions.tech_techCore.onSerialize().sensors.camera
local frames = {}
for i,name in ipairs({%s}) do
  local id = assert(registry[name], "Unknown camera " .. name)
  local data = Research.GpuRequestManager.sendBlockingCameraGpuRequest(id)
  local rgb = tostring(data.colour)
  assert(#rgb == %d or #rgb == %d, "Incomplete camera image")
  assert(i==1 or #rgb==#frames[1], "Different camera strides")
  frames[i] = rgb
end
assert(not be:getPhysicsRunning(), "Unpaused during camera capture")
return table.concat(frames)
"""

# handleStep queues physics. Render only after its Stepped acknowledgement.
SPRING_STEP = """
if apexSpringCapture then apexSpringCapture.proxy:destroy() end
local b = {proxy=newExtensionProxy(nil, "apexSpring")}
rawset(_G, "apexSpringCapture", b)
local function capture()
%s
end
local function onSocketMessage(request)
  if request.type ~= "ApexStepRGB" then return end
  request:markHandled()
  if be:getPhysicsRunning() then
    request:sendBNGError("Cannot advance an unpaused scenario")
    return
  end
  b.state = nil
  local step = {count=1, ack=true}
  function step:sendBNGError(err) request:sendBNGError(tostring(err)) end
  function step:sendACK(status)
    if status ~= "Stepped" then
      request:sendBNGError("Unexpected step response")
      return
    end
    local ok, rgb = pcall(capture)
    if not ok then
      request:sendBNGError(tostring(rgb))
      return
    end
    request:sendResponse({type="ApexSteppedRGB", rgb=rgb, telemetry=b.state})
    b.state = nil
  end
  local ok, err = pcall(extensions.tech_techCore.handleStep, step)
  if not ok then request:sendBNGError(tostring(err)) end
end
b.proxy.hookProxies = {onSocketMessage=onSocketMessage}
b.proxy:_updateHooks()
return "ok"
"""

CLOSE_SPRING_STEP = """
if apexSpringCapture then
  apexSpringCapture.proxy:destroy()
  apexSpringCapture = nil
end
"""
