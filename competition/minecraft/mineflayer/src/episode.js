'use strict'
// One episode: its bot, its start, its stats counters and its observation.

const mineflayer = require('mineflayer')
const { pathfinder, Movements } = require('mineflayer-pathfinder')
const { plugin: pvp } = require('mineflayer-pvp')
const { plugin: tool } = require('mineflayer-tool')
const { plugin: collectBlock } = require('mineflayer-collectblock')
const { Vec3 } = require('vec3')
const { ACTIONS, ModelError } = require('./actions')

const MC_VERSION = process.env.MC_VERSION || '1.21.4'
const SCAN_RADIUS = 32
const SPAWN_TIMEOUT_MS = 60000
// Start positions sit on a grid this far apart, so terrain one seed changed is never another seed's start.
const START_SPACING = 4096
const START_GRID = 1000
const START_ATTEMPTS = 16
// The path search's budget: the library's 5 s fails on ore 30+ blocks away behind terrain.
const PATH_THINK_MS = 20000
const SEARCH_TOP = 300 // a start column is searched downward from here
// What interrupts an action, so the model can react as a player would: air below this (of 20), a hostile mob
// coming this close, lava appearing this close, and, during a fight, health falling to this.
const LOW_AIR = 10
const MOB_ALERT_RADIUS = 8
const LAVA_ALERT_RADIUS = 3
const FIGHT_LOW_HEALTH = 6
// The world runs only while an action runs, so the model's thinking time never passes in the game. A frozen
// world stops every bot in it, so freezing needs one bot per world (worlds.js refuses more).
const FREEZE_BETWEEN_ACTIONS = process.env.FREEZE_BETWEEN_ACTIONS !== 'false'
const PAUSE_EFFECTS = ['water_breathing', 'fire_resistance', 'resistance']
const PAUSE_COMMANDS = [
  'gamerule naturalRegeneration false',
  ...PAUSE_EFFECTS.map(effect => `effect give @p minecraft:${effect} infinite ${effect === 'resistance' ? 4 : 0} true`)
]
const RESUME_COMMANDS = [
  ...PAUSE_EFFECTS.map(effect => `effect clear @p minecraft:${effect}`),
  'gamerule naturalRegeneration true'
]
// Offsets around a start column, tried in order: the column, then rings 3 blocks apart out to 15.
const SPIRAL = [[0, 0]]
for (let r = 3; r <= 15; r += 3) {
  for (let d = -r; d < r; d += 3) SPIRAL.push([d, -r], [r, d], [-d, r], [-r, -d])
}

const DIMENSIONS = { overworld: 'overworld', the_nether: 'nether', the_end: 'end' }
const ARMOR_SLOTS = { head: 5, chest: 6, legs: 7, feet: 8 }
const FIRST_TRACKED_SLOT = 5 // armor, main inventory, hotbar and offhand; slots 0-4 are the 2x2 crafting grid
const ABUNDANT_BLOCKS = ['stone', 'deepslate', 'netherrack', 'end_stone', 'water', 'lava', 'sand', 'gravel']
const SCARCE_BLOCKS = ['obsidian', 'crying_obsidian', 'nether_portal', 'end_portal', 'end_portal_frame', 'chest',
  'spawner', 'crafting_table', 'furnace', 'nether_bricks', 'soul_sand', 'glowstone', 'magma_block', 'bedrock']
const FRIENDLY_MOBS = new Set(['allay', 'iron_golem', 'snow_golem'])
// Building and decoration recipes left out of `craftable`, so the line names what moves the game on.
const DECORATIVE = /_(button|pressure_plate|slab|stairs|fence|fence_gate|door|trapdoor|sign|hanging_sign|wall|carpet|banner|boat|chest_boat|stained_glass|stained_glass_pane|terracotta|concrete_powder|dye|candle|bed)$/

// A 32-bit mix of the seed (splitmix32), so nearby seeds start far apart.
function mix (value) {
  let z = (value + 0x9e3779b9) | 0
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b)
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35)
  return (z ^ (z >>> 16)) >>> 0
}

// The start column of a seed's `attempt`-th try; later tries skip columns spreadplayers refuses (open ocean).
// It depends on the seed alone, so every world (all share one world seed) starts a seed on the same terrain.
function startColumn (seed, attempt = 0) {
  const a = mix((mix(seed) + attempt) | 0)
  const b = mix(a)
  return [((a % START_GRID) - START_GRID / 2) * START_SPACING, ((b % START_GRID) - START_GRID / 2) * START_SPACING]
}

function waitFor (emitter, event, ms, what) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { cleanup(); reject(new Error(`${what} timed out after ${ms / 1000}s`)) }, ms)
    const onEvent = (...args) => { cleanup(); resolve(args) }
    const cleanup = () => { clearTimeout(timer); emitter.removeListener(event, onEvent) }
    emitter.once(event, onEvent)
  })
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

function isHostile (entity) {
  return Boolean(entity?.name) && (entity.type === 'hostile' || (entity.type === 'mob' && !FRIENDLY_MOBS.has(entity.name)))
}

class Episode {
  constructor (id, world, slot, task, seed) {
    this.id = id
    this.world = world
    this.slot = slot
    this.task = task
    this.seed = seed
    this.username = `h${id.replace(/-/g, '').slice(0, 15)}`
    this.stats = {}
    this.totals = {}
    this.deathMessage = null
    this.deaths = 0
    this.exploreTurn = 0 // explore cycles through the directions when the model names none
    this.ended = false
    this.endReason = null
    this.bot = null
    this.viewerPort = null
    this.lastAction = null // one line for the overview page
    this.reportedDeaths = 0 // deaths some action result has told the model about
    this.startAge = 0 // world age in ticks when the episode began
    this.actionToken = null // the running action's; a loop in an action stops once it is no longer current
    this.air = 20 // the player's own, of 20; see trackAir
  }

  async start () {
    const bot = mineflayer.createBot({
      host: this.world.host,
      port: this.world.port,
      username: this.username,
      version: MC_VERSION,
      auth: 'offline',
      checkTimeoutInterval: 120000
    })
    this.bot = bot
    bot.setMaxListeners(100) // each action races a death listener that lives until its timeout
    bot.on('end', reason => { this.ended = true; this.endReason = String(reason) })
    bot.on('kicked', reason => { this.endReason = `kicked: ${JSON.stringify(reason)}` })
    bot.on('error', error => { this.endReason = String(error) })
    const spawned = waitFor(bot, 'spawn', SPAWN_TIMEOUT_MS, `bot ${this.username} joining ${this.world.name}`)
    const failed = new Promise((resolve, reject) => bot.once('end', () => reject(
      new Error(`bot ${this.username} could not join ${this.world.name}: ${this.endReason}`))))
    await Promise.race([spawned, failed])
    this.trackAir()
    bot.loadPlugin(pathfinder)
    bot.loadPlugin(pvp)
    bot.loadPlugin(tool)
    bot.loadPlugin(collectBlock)
    // mineflayer-collectblock asks mineflayer-tool for a tool with getFromChest set. With no chest to take one from,
    // equipForBlock then calls itself without end once the bot holds nothing that can harvest the block (a pickaxe
    // that broke on the way, an inventory lost to a death), and the pending calls fill the heap. There are no chests
    // here, so a missing tool fails at once with mineflayer-tool's "Bot does not have a harvestable tool!".
    const equipForBlock = bot.tool.equipForBlock.bind(bot.tool)
    bot.tool.equipForBlock = (block, options = {}, cb) => equipForBlock(block, { ...options, getFromChest: false }, cb)
    const movements = new Movements(bot)
    movements.canDig = true
    movements.allow1by1towers = true
    movements.allowSprinting = true
    bot.pathfinder.setMovements(movements)
    bot.pathfinder.thinkTimeout = PATH_THINK_MS
    bot.on('death', () => { this.deaths += 1; this.stats.deaths = this.deaths })
    bot.on('spawn', () => this.markDimension())
    bot.on('messagestr', text => { if (text.includes(this.username)) this.lastChat = text })
    this.stats.deaths = 0
    await this.placeAtStart()
    await this.giveKit()
    this.syncStats()
    this.markDimension()
    this.startAge = Number(bot.time.age)
    if (FREEZE_BETWEEN_ACTIONS) await this.world.command('tick freeze')
    await this.pausePlayer()
  }

  // mineflayer 4.39 sets bot.oxygenLevel from the air of any entity whose metadata arrives, so a mob drowning in
  // sight moved the player's air, cut its actions short as running out of air and showed in its observation. The
  // player's air is read from its own entity's metadata alone, and each change emits 'playerAir' on the bot.
  trackAir () {
    const bot = this.bot
    const airKey = bot.registry.entitiesByName.player.metadataKeys.indexOf('air_supply')
    bot._client.on('entity_metadata', packet => {
      if (packet.entityId !== bot.entity?.id) return
      const entry = packet.metadata.find(item => item.key === airKey)
      if (!entry) return
      this.air = Math.round(entry.value / 15)
      bot.emit('playerAir')
    })
  }

  // Between actions the player stands still and nothing happens to it, as to the frozen world around it: `tick freeze`
  // leaves players running and the client keeps simulating its own physics, so a bot left in water or beside lava
  // drowned or burned while the model thought. The client stops simulating, and while it is paused the player
  // breathes water (so its air neither drops nor refills), takes no damage and does not regenerate; the next action
  // undoes all four. Creative mode would refill a submerged player's air on every pause.
  async pausePlayer () {
    if (!FREEZE_BETWEEN_ACTIONS) return
    this.bot.physicsEnabled = false
    for (const command of PAUSE_COMMANDS) await this.world.command(command.replace('@p', this.username))
  }

  async resumePlayer () {
    if (!FREEZE_BETWEEN_ACTIONS) return
    for (const command of RESUME_COMMANDS) await this.world.command(command.replace('@p', this.username))
    this.bot.physicsEnabled = true
  }

  // Puts the bot on the first dry spot of a fixed search around the seed's column, so a seed always starts in
  // the same place, with nothing, at whatever time it is: spectator mode while the chunks load, then a teleport.
  async placeAtStart () {
    await this.world.command(`gamemode spectator ${this.username}`)
    let spot = null
    for (let attempt = 0; !spot && attempt < START_ATTEMPTS; attempt++) {
      spot = await this.findStandingSpot(...startColumn(this.seed, attempt))
    }
    if (!spot) throw new Error(`no place to stand found for seed ${this.seed}`)
    await this.teleport(spot.x + 0.5, spot.y, spot.z + 0.5)
    await this.world.command(`gamemode survival ${this.username}`)
    await this.bot.waitForChunksToLoad()
  }

  // A drill's kit, through the server's own command. The totals then start from it, so `obtained:` counts only
  // what the player gains after the start.
  async giveKit () {
    const kit = this.task.kit || {}
    for (const [item, count] of Object.entries(kit)) {
      await this.world.command(`give ${this.username} minecraft:${item} ${count}`)
    }
    const deadline = Date.now() + 10000
    while (Object.entries(kit).some(([item, count]) => (this.currentTotals()[item] || 0) < count)) {
      if (Date.now() > deadline) throw new Error(`kit did not arrive: expected ${JSON.stringify(kit)}`)
      await sleep(100)
    }
    this.totals = this.currentTotals()
  }

  async teleport (x, y, z) {
    const moved = waitFor(this.bot, 'forcedMove', 30000, `teleport to ${x} ${y} ${z}`)
    const reply = await this.world.command(`execute in minecraft:overworld run tp ${this.username} ${x} ${y} ${z}`)
    if (!/teleported/i.test(reply)) {
      moved.catch(() => {})
      throw new Error(`teleport to ${x} ${y} ${z} failed: ${reply}`)
    }
    await moved
  }

  async findStandingSpot (x, z) {
    await this.teleport(x + 0.5, SEARCH_TOP, z + 0.5)
    await this.bot.waitForChunksToLoad()
    for (const [dx, dz] of SPIRAL) {
      const spot = this.standingSpotIn(x + dx, z + dz)
      if (spot) return spot
    }
    return null
  }

  // The column's top block if it is dry ground with two free blocks over it, or null: water, lava or leaves on top
  // reject the column, as the game's own spawn search does.
  standingSpotIn (x, z) {
    const bot = this.bot
    let free = 0
    for (let y = SEARCH_TOP; y > bot.game.minY; y--) {
      const block = bot.blockAt(new Vec3(x, y, z))
      if (!block) return null
      const wet = block.name === 'water' || block.name === 'lava'
      if (block.boundingBox === 'empty' && !wet) {
        free += 1
        continue
      }
      return !wet && !block.name.endsWith('_leaves') && free >= 2 ? new Vec3(x, y + 1, z) : null
    }
    return null
  }

  markDimension () {
    const dimension = this.dimension()
    if (dimension) this.stats[`entered:${dimension}`] = 1
  }

  dimension () {
    return DIMENSIONS[(this.bot.game.dimension || '').replace('minecraft:', '')]
  }

  currentTotals () {
    const totals = {}
    const slots = this.bot.inventory.slots
    for (let i = FIRST_TRACKED_SLOT; i < slots.length; i++) {
      const item = slots[i]
      if (item) totals[item.name] = (totals[item.name] || 0) + item.count
    }
    return totals
  }

  // `obtained:<item>` grows by every increase of an item's total between two settled inventories. Call it only
  // between steps (no window open, no transaction half done), where a total cannot dip and come back.
  syncStats () {
    const totals = this.currentTotals()
    for (const [item, count] of Object.entries(totals)) {
      const gained = count - (this.totals[item] || 0)
      if (gained > 0) this.stats[`obtained:${item}`] = (this.stats[`obtained:${item}`] || 0) + gained
    }
    this.totals = totals
    // Server-verified single-plane 4x5 Nether portal frame progress for portal drills
    // (anti-farming & geometry-checked: flat floors, scattered blocks, or solid piles cannot score 10).
    const obsBlock = this.bot?.registry?.blocksByName?.obsidian
    if (obsBlock) {
      const obsPositions = this.bot.findBlocks({ matching: obsBlock.id, maxDistance: 16, count: 64 })
      const frameCount = bestPortalFrameMatch(obsPositions)
      if (frameCount > (this.stats['world:obsidian_blocks'] || 0)) {
        this.stats['world:obsidian_blocks'] = frameCount
      }
    }
    const portalBlock = this.bot?.registry?.blocksByName?.nether_portal
    if (portalBlock && this.bot.findBlock({ matching: portalBlock.id, maxDistance: 16 })) {
      this.stats['world:nether_portal'] = 1
    }
  }

  async refreshKills (entities) {
    for (const entity of entities) {
      const objective = await this.world.killObjective(entity)
      const kills = await this.world.score(this.username, objective)
      if (kills > (this.stats[`killed:${entity}`] || 0)) this.stats[`killed:${entity}`] = kills
    }
  }

  // Runs one action within `timeoutS` seconds. A model mistake, a game failure or a timeout is a failed result;
  // only a lost bot throws, which the HTTP layer reports as the sidecar's own fault.
  async act (name, args, timeoutS) {
    if (this.ended) throw new Error(`bot ${this.username} is gone: ${this.endReason}`)
    const action = ACTIONS[name]
    if (!action) return this.observe(false, `this backend has no action ${name}`)
    // A death while the model was thinking: no action was running to report it, so this one does.
    const diedBetween = this.deaths > this.reportedDeaths
      ? `you died since your last action (${this.lastChat || 'no death message'}); respawned with an empty inventory. `
      : ''
    this.reportedDeaths = this.deaths
    const deathsBefore = this.deaths
    await this.resumePlayer()
    if (FREEZE_BETWEEN_ACTIONS) await this.world.command('tick unfreeze')
    let timer
    const timeout = new Promise(resolve => {
      timer = setTimeout(() => resolve({ ok: false, message: `${name} timed out after ${timeoutS}s` }), timeoutS * 1000)
    })
    const died = waitFor(this.bot, 'death', timeoutS * 1000 + 1000, 'death').then(
      () => ({ ok: false, message: 'died' }), () => new Promise(() => {}))
    // The race below returns on a timeout, a death or an interrupt while the action's promise may still be running;
    // its loops check the token, so none keeps driving the bot into the next action.
    const token = Symbol(name)
    this.actionToken = token
    const run = action(this, args).then(
      message => ({ ok: true, message }),
      error => ({ ok: false, message: error instanceof ModelError ? error.message : `failed: ${error.message}` }))
    const alarm = this.watchForDanger(name)
    const result = await Promise.race([run, timeout, died, alarm.interrupted])
    this.actionToken = null
    alarm.stop()
    clearTimeout(timer)
    this.stopEverything()
    if (FREEZE_BETWEEN_ACTIONS) await this.world.command('tick freeze')
    if (this.ended) throw new Error(`bot ${this.username} is gone: ${this.endReason}`)
    if (this.deaths > deathsBefore) {
      await sleep(1000) // let the respawn and the death message arrive
      result.ok = false
      result.message = `died (${this.lastChat || 'no death message'}); respawned with an empty inventory`
    }
    if (name === 'attack') await this.refreshKills([args.target])
    this.reportedDeaths = this.deaths
    result.message = diedBetween + result.message
    this.lastAction = `${name} ${JSON.stringify(args)} -> ${result.ok ? 'ok' : 'failed'}: ${result.message}`
    await this.pausePlayer()
    return this.observe(result.ok, result.message)
  }

  // Resolves `interrupted` with a failed result as soon as something a player would react to happens during an
  // action: damage (in a fight, only health falling low), air running out, lava appearing close, or a hostile mob
  // coming close that was not close when the action began. The model decides what to do about it.
  watchForDanger (action) {
    const bot = this.bot
    const fighting = action === 'attack'
    const hostileNear = () => new Set(Object.values(bot.entities)
      .filter(e => isHostile(e) && e.position.distanceTo(bot.entity.position) <= MOB_ALERT_RADIUS).map(e => e.id))
    const alreadyNear = hostileNear()
    // Air interrupts when it falls below LOW_AIR during this action, as a mob does when it comes newly close. The
    // world is frozen between actions, so an action that starts low (swimming up, walking ashore) runs: interrupting
    // it at its first breath update would hold air where it is and every later action with it.
    const airAtStart = this.air
    let finish
    const interrupted = new Promise(resolve => { finish = reason => resolve({ ok: false, message: `interrupted: ${reason}` }) })
    const health = () => `health ${Math.round(bot.health * 10) / 10}/20`
    let lastHealth = bot.health
    const listeners = {
      // 'health' carries the new value, which the hurt event itself arrives before.
      health: () => {
        const hurt = bot.health < lastHealth
        lastHealth = bot.health
        if (!hurt) return
        if (!fighting) finish(`took damage (${this.dangerAround()}), ${health()}`)
        else if (bot.health <= FIGHT_LOW_HEALTH) finish(`health is low in the fight, ${health()}`)
      },
      playerAir: () => {
        if (airAtStart >= LOW_AIR && this.air < LOW_AIR) finish(`running out of air, air ${this.air}/20`)
      },
      blockUpdate: (_, block) => {
        if (block?.name === 'lava' && block.position.distanceTo(bot.entity.position) <= LAVA_ALERT_RADIUS) {
          finish(`lava ${Math.round(block.position.distanceTo(bot.entity.position))} blocks away`)
        }
      },
      entityMoved: entity => {
        if (fighting || !isHostile(entity) || alreadyNear.has(entity.id)) return
        const distance = entity.position.distanceTo(bot.entity.position)
        if (distance <= MOB_ALERT_RADIUS) finish(`a ${entity.name} came within ${Math.round(distance)} blocks`)
      }
    }
    for (const [event, listener] of Object.entries(listeners)) bot.on(event, listener)
    return {
      interrupted,
      stop: () => { for (const [event, listener] of Object.entries(listeners)) bot.removeListener(event, listener) }
    }
  }

  // What is around the bot when it gets hurt: the block it stands in, and the nearest hostile mob within 6 blocks.
  dangerAround () {
    const bot = this.bot
    const inBlock = bot.blockAt(bot.entity.position)?.name
    if (inBlock === 'lava' || inBlock === 'fire') return `standing in ${inBlock}`
    const mob = bot.nearestEntity(e => isHostile(e) && e.position.distanceTo(bot.entity.position) <= 6)
    if (mob) return `${mob.name} ${Math.round(mob.position.distanceTo(bot.entity.position))} blocks away`
    return 'no attacker in sight'
  }

  stopEverything () {
    const bot = this.bot
    if (bot.pvp.target) bot.pvp.stop().catch(() => {})
    bot.collectBlock.cancelTask().catch(() => {})
    // Both of the above call pathfinder.stop(), which on an idle bot leaves a flag that stops the next path;
    // setGoal(null) ends any path and clears that flag.
    bot.pathfinder.setGoal(null)
    try { bot.stopDigging() } catch {}
    try { bot.deactivateItem() } catch {}
    bot.clearControlStates()
    if (bot.currentWindow) bot.closeWindow(bot.currentWindow)
  }

  observe (ok, message) {
    this.syncStats()
    const bot = this.bot
    const position = bot.entity.position
    const armor = {}
    for (const [slot, index] of Object.entries(ARMOR_SLOTS)) {
      const item = bot.inventory.slots[index]
      if (item) armor[slot] = item.name
    }
    const inventory = {}
    for (let i = 9; i < bot.inventory.slots.length; i++) {
      const item = bot.inventory.slots[i]
      if (item) inventory[item.name] = (inventory[item.name] || 0) + item.count
    }
    const block = bot.blockAt(position)
    const { distances: nearbyBlocks, positions: nearbyBlockPositions } = this.nearbyBlocks()
    return {
      result: { ok, message },
      position: [Math.floor(position.x), Math.floor(position.y), Math.floor(position.z)],
      dimension: this.dimension() || 'overworld',
      time_of_day: bot.time.isDay ? 'day' : 'night',
      health: Math.round(bot.health * 10) / 10,
      food: Math.round(bot.food),
      air: this.air,
      game_time: Math.max(0, (Number(bot.time.age) - this.startAge) / 20),
      held: bot.heldItem ? bot.heldItem.name : null,
      armor,
      inventory,
      nearby_blocks: nearbyBlocks,
      nearby_block_positions: nearbyBlockPositions,
      nearby_entities: this.nearbyEntities(),
      stats: { ...this.stats },
      biome: (block && bot.registry.biomes[block.biome.id]?.name) || null,
      craftable: this.craftable()
    }
  }

  // What the inventory can craft now, as the recipe book shows it; 3x3 recipes count only with a crafting table
  // held or within reach, since `craft` uses one or places it.
  craftable () {
    const bot = this.bot
    const tableId = bot.registry.blocksByName.crafting_table.id
    const table = bot.inventory.items().some(item => item.name === 'crafting_table') ||
      Boolean(bot.findBlock({ matching: tableId, maxDistance: SCAN_RADIUS }))
    const names = []
    for (const id of Object.keys(bot.registry.recipes)) {
      const name = bot.registry.items[id]?.name
      if (!name || DECORATIVE.test(name)) continue
      if (bot.recipesFor(Number(id), null, 1, table || null).length) names.push(name)
    }
    return names
  }

  nearbyBlocks () {
    const bot = this.bot
    const registry = bot.registry
    const origin = bot.entity.position
    const distances = {}
    const positions = {}
    const note = position => {
      const block = bot.blockAt(position)
      if (!block) return
      const distance = Math.round(position.offset(0.5, 0.5, 0.5).distanceTo(origin) * 10) / 10
      if (!(block.name in distances) || distance < distances[block.name]) {
        distances[block.name] = distance
        positions[block.name] = [position.x, position.y, position.z]
      }
    }
    for (const name of ABUNDANT_BLOCKS) {
      const found = bot.findBlock({ matching: registry.blocksByName[name].id, maxDistance: SCAN_RADIUS })
      if (found) note(found.position)
    }
    for (const position of bot.findBlocks({ matching: scarceBlockIds(registry), maxDistance: SCAN_RADIUS, count: 2000 })) {
      note(position)
    }
    return { distances, positions }
  }

  nearbyEntities () {
    const bot = this.bot
    const origin = bot.entity.position
    const entities = []
    for (const entity of Object.values(bot.entities)) {
      if (entity === bot.entity || !entity.name) continue
      if (!['hostile', 'mob', 'animal', 'passive', 'water_creature', 'ambient', 'player'].includes(entity.type)) continue
      const distance = entity.position.distanceTo(origin)
      if (distance > SCAN_RADIUS) continue
      entities.push({ name: entity.name, distance: Math.round(distance * 10) / 10, hostile: isHostile(entity) })
    }
    return entities
  }

  close () {
    if (this.bot && !this.ended) this.bot.quit('episode closed')
    this.ended = true
  }
}

let scarceIds = null
function scarceBlockIds (registry) {
  if (!scarceIds) {
    scarceIds = registry.blocksArray
      .filter(block => SCARCE_BLOCKS.includes(block.name) || /_log$|_ore$|^ancient_debris$/.test(block.name))
      .map(block => block.id)
  }
  return scarceIds
}

// Mandatory 10 obsidian offsets (u, dy) of a 4x5 Nether portal frame in a single vertical plane,
// plus the 6 interior 2x3 cells that must NOT be obsidian.
const PORTAL_FRAME_SLOTS = [
  [0, 0], [1, 0],
  [-1, 1], [-1, 2], [-1, 3],
  [2, 1], [2, 2], [2, 3],
  [0, 4], [1, 4]
]
const PORTAL_INTERIOR_SLOTS = [
  [0, 1], [1, 1], [0, 2], [1, 2], [0, 3], [1, 3]
]

function bestPortalFrameMatch (positions) {
  if (!positions || !positions.length) return 0
  const set = new Set(positions.map(p => `${p.x},${p.y},${p.z}`))
  let best = 0
  for (const p of positions) {
    for (const axis of ['x', 'z']) {
      for (const [au, ady] of PORTAL_FRAME_SLOTS) {
        const bx = axis === 'x' ? p.x - au : p.x
        const by = p.y - ady
        const bz = axis === 'z' ? p.z - au : p.z
        let blocked = false
        for (const [iu, idy] of PORTAL_INTERIOR_SLOTS) {
          const ix = axis === 'x' ? bx + iu : bx
          const iz = axis === 'z' ? bz + iu : bz
          if (set.has(`${ix},${by + idy},${iz}`)) { blocked = true; break }
        }
        if (blocked) continue
        let matched = 0
        for (const [su, sdy] of PORTAL_FRAME_SLOTS) {
          const sx = axis === 'x' ? bx + su : bx
          const sz = axis === 'z' ? bz + su : bz
          if (set.has(`${sx},${by + sdy},${sz}`)) matched += 1
        }
        if (matched > best) best = matched
      }
    }
  }
  return best
}

module.exports = { Episode, startColumn, bestPortalFrameMatch }
