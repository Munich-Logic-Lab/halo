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
// Swimming costs this many blocks of walking, so paths go around water; at 1 they ran through it and drowned bots.
const LIQUID_COST = 20
const LOW_OXYGEN = 8 // of 20: below it the bot swims up for air
// An overworld start needs a tree this close: a start on ice or open plains cannot be won from nothing.
const TREE_RADIUS = 32
const SEARCH_TOP = { overworld: 300, nether: 118, end: 120 } // the nether's search starts under its roof
const END_START_X = 10 // beside the exit portal, inside the ring of obsidian pillars
// Offsets around a start column, tried in order: the column, then rings 3 blocks apart out to 15.
const SPIRAL = [[0, 0]]
for (let r = 3; r <= 15; r += 3) {
  for (let d = -r; d < r; d += 3) SPIRAL.push([d, -r], [r, d], [-d, r], [-r, -d])
}

const DIMENSIONS = { overworld: 'overworld', the_nether: 'nether', the_end: 'end' }
const DIMENSION_IDS = { overworld: 'minecraft:overworld', nether: 'minecraft:the_nether', end: 'minecraft:the_end' }
const ARMOR_SLOTS = { head: 5, chest: 6, legs: 7, feet: 8 }
const ARMOR_COMMAND_SLOTS = { head: 'armor.head', chest: 'armor.chest', legs: 'armor.legs', feet: 'armor.feet' }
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
    this.surfacing = false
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
    bot.loadPlugin(pathfinder)
    bot.loadPlugin(pvp)
    bot.loadPlugin(tool)
    bot.loadPlugin(collectBlock)
    const movements = new Movements(bot)
    movements.canDig = true
    movements.allow1by1towers = true
    movements.allowSprinting = true
    movements.liquidCost = LIQUID_COST
    bot.pathfinder.setMovements(movements)
    bot.pathfinder.thinkTimeout = PATH_THINK_MS
    bot.on('breath', () => this.surfaceIfDrowning())
    bot.on('death', () => { this.deaths += 1; this.stats.deaths = this.deaths })
    bot.on('spawn', () => this.markDimension())
    bot.on('messagestr', text => { if (text.includes(this.username)) this.lastChat = text })
    this.stats.deaths = 0
    // Time is per world: an episode alone in its world starts in the morning, so a start does not hinge on the clock.
    if (this.world.used.size === 1) await this.world.command('time set 1000')
    await this.placeAtStart()
    await this.giveKit()
    this.markDimension()
  }

  // Puts the bot on the first dry spot of a fixed search around the seed's column, so a seed always starts in
  // the same place: spectator mode while the chunks load, then a teleport onto the spot.
  async placeAtStart () {
    const { dimension } = this.task
    await this.world.command(`gamemode spectator ${this.username}`)
    let spot = null
    if (dimension === 'overworld') {
      for (let attempt = 0; !spot && attempt < START_ATTEMPTS; attempt++) {
        spot = await this.findStandingSpot('overworld', ...startColumn(this.seed, attempt))
        if (spot && !this.treeNear(spot)) spot = null
      }
    } else if (dimension === 'nether') {
      // Nether tasks hunt in a fortress, so start beside the one nearest the seed's column.
      const [x, z] = startColumn(this.seed).map(v => Math.trunc(v / 8))
      const reply = await this.world.command(
        `execute in minecraft:the_nether positioned ${x} 64 ${z} run locate structure minecraft:fortress`)
      const found = /\[(-?\d+), [^,]+, (-?\d+)\]/.exec(reply)
      if (!found) throw new Error(`no nether fortress located near ${x} ${z}: ${reply}`)
      spot = await this.findStandingSpot('nether', Number(found[1]), Number(found[2]))
    } else {
      spot = await this.findStandingSpot('end', END_START_X, 0)
    }
    if (!spot) throw new Error(`no place to stand found for seed ${this.seed} in the ${dimension}`)
    await this.teleport(dimension, spot.x + 0.5, spot.y, spot.z + 0.5)
    await this.world.command(`gamemode survival ${this.username}`)
    await this.bot.waitForChunksToLoad()
  }

  treeNear (spot) {
    const registry = this.bot.registry
    const logs = registry.blocksArray.filter(b => b.name.endsWith('_log') && !b.name.startsWith('stripped_'))
    return Boolean(this.bot.findBlock({ point: spot, matching: logs.map(b => b.id), maxDistance: TREE_RADIUS }))
  }

  async teleport (dimension, x, y, z) {
    const moved = waitFor(this.bot, 'forcedMove', 30000, `teleport to ${x} ${y} ${z}`)
    const reply = await this.world.command(
      `execute in ${DIMENSION_IDS[dimension]} run tp ${this.username} ${x} ${y} ${z}`)
    if (!/teleported/i.test(reply)) {
      moved.catch(() => {})
      throw new Error(`teleport to ${x} ${y} ${z} in the ${dimension} failed: ${reply}`)
    }
    await moved
  }

  async findStandingSpot (dimension, x, z) {
    await this.teleport(dimension, x + 0.5, SEARCH_TOP[dimension], z + 0.5)
    await this.bot.waitForChunksToLoad()
    for (const [dx, dz] of SPIRAL) {
      const spot = this.standingSpotIn(dimension, x + dx, z + dz)
      if (spot) return spot
    }
    return null
  }

  // The first solid block from the top of a column with two free blocks over it, or null. In the overworld the
  // column's top must be that block: water, lava or leaves there rejects the column.
  standingSpotIn (dimension, x, z) {
    const bot = this.bot
    let free = 0
    for (let y = SEARCH_TOP[dimension]; y > bot.game.minY; y--) {
      const block = bot.blockAt(new Vec3(x, y, z))
      if (!block) return null
      const wet = block.name === 'water' || block.name === 'lava'
      if (block.boundingBox === 'empty' && !wet) {
        free += 1
        continue
      }
      if (!wet && !block.name.endsWith('_leaves') && free >= 2) return new Vec3(x, y + 1, z)
      if (dimension === 'overworld') return null
      free = 0
    }
    return null
  }

  async giveKit () {
    const name = this.username
    const expected = {}
    for (const [item, count] of Object.entries(this.task.kit || {})) {
      await this.world.command(`give ${name} minecraft:${item} ${count}`)
      expected[item] = (expected[item] || 0) + count
    }
    for (const [slot, item] of Object.entries(this.task.armor || {})) {
      await this.world.command(`item replace entity ${name} ${ARMOR_COMMAND_SLOTS[slot]} with minecraft:${item}`)
      expected[item] = (expected[item] || 0) + 1
    }
    const deadline = Date.now() + 10000
    while (Object.entries(expected).some(([item, count]) => (this.currentTotals()[item] || 0) < count)) {
      if (Date.now() > deadline) throw new Error(`kit did not arrive: expected ${JSON.stringify(expected)}`)
      await sleep(100)
    }
    this.syncStats()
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
    const deathsBefore = this.deaths
    let timer
    const timeout = new Promise(resolve => {
      timer = setTimeout(() => resolve({ ok: false, message: `${name} timed out after ${timeoutS}s` }), timeoutS * 1000)
    })
    const died = waitFor(this.bot, 'death', timeoutS * 1000 + 1000, 'death').then(
      () => ({ ok: false, message: 'died' }), () => new Promise(() => {}))
    const run = action(this, args).then(
      message => ({ ok: true, message }),
      error => ({ ok: false, message: error instanceof ModelError ? error.message : `failed: ${error.message}` }))
    const result = await Promise.race([run, timeout, died])
    clearTimeout(timer)
    this.stopEverything()
    if (this.ended) throw new Error(`bot ${this.username} is gone: ${this.endReason}`)
    if (this.deaths > deathsBefore) {
      await sleep(1000) // let the respawn and the death message arrive
      result.ok = false
      result.message = `died (${this.lastChat || 'no death message'}); respawned with an empty inventory`
    }
    if (name === 'attack') await this.refreshKills([args.target])
    this.lastAction = `${name} ${JSON.stringify(args)} -> ${result.ok ? 'ok' : 'failed'}: ${result.message}`
    return this.observe(result.ok, result.message)
  }

  // Holds jump while the bot is under water with little air, which swims it up; lets go once it breathes again.
  surfaceIfDrowning () {
    const drowning = this.bot.oxygenLevel < LOW_OXYGEN
    if (drowning !== this.surfacing) {
      this.surfacing = drowning
      this.bot.setControlState('jump', drowning)
    }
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
    return {
      result: { ok, message },
      position: [Math.floor(position.x), Math.floor(position.y), Math.floor(position.z)],
      dimension: this.dimension() || 'overworld',
      time_of_day: bot.time.isDay ? 'day' : 'night',
      health: Math.round(bot.health * 10) / 10,
      food: Math.round(bot.food),
      held: bot.heldItem ? bot.heldItem.name : null,
      armor,
      inventory,
      nearby_blocks: this.nearbyBlocks(),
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
    const nearest = {}
    const note = position => {
      const block = bot.blockAt(position)
      if (!block) return
      const distance = Math.round(position.offset(0.5, 0.5, 0.5).distanceTo(origin) * 10) / 10
      if (!(block.name in nearest) || distance < nearest[block.name]) nearest[block.name] = distance
    }
    for (const name of ABUNDANT_BLOCKS) {
      const found = bot.findBlock({ matching: registry.blocksByName[name].id, maxDistance: SCAN_RADIUS })
      if (found) note(found.position)
    }
    for (const position of bot.findBlocks({ matching: scarceBlockIds(registry), maxDistance: SCAN_RADIUS, count: 2000 })) {
      note(position)
    }
    return nearest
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
      const hostile = entity.type === 'hostile' || (entity.type === 'mob' && !FRIENDLY_MOBS.has(entity.name))
      entities.push({ name: entity.name, distance: Math.round(distance * 10) / 10, hostile })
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

module.exports = { Episode, startColumn }
