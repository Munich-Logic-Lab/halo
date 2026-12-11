'use strict'
// The eleven world actions of CONTRACT.md. Each takes the episode and the parsed arguments and resolves to the
// one-line message of a success; it throws ModelError, with a reason the model can act on, for a failure.

const { goals } = require('mineflayer-pathfinder')
const { Vec3 } = require('vec3')

const MINE_RADIUS = 48
const STATION_RADIUS = 32
const ENTITY_RADIUS = 48
const RETREAT_HEALTH = 6
const SECONDS_PER_SMELT = 10

const DIRECTIONS = { north: [0, -1], south: [0, 1], east: [1, 0], west: [-1, 0] }
const EQUIP_DESTINATIONS = { hand: 'hand', offhand: 'off-hand', head: 'head', chest: 'torso', legs: 'legs', feet: 'feet' }
// Names the model may give for a block it means to mine, besides the block itself and its deepslate form.
const MINE_ALIASES = {
  cobblestone: ['stone'],
  raw_iron: ['iron_ore'],
  raw_gold: ['gold_ore', 'nether_gold_ore'],
  raw_copper: ['copper_ore'],
  coal: ['coal_ore'],
  diamond: ['diamond_ore'],
  emerald: ['emerald_ore'],
  redstone: ['redstone_ore'],
  lapis_lazuli: ['lapis_ore'],
  flint: ['gravel'],
  log: ['oak_log', 'birch_log', 'spruce_log', 'jungle_log', 'acacia_log', 'dark_oak_log', 'mangrove_log', 'cherry_log']
}
// Smelting output -> inputs it can be made from; minecraft-data has no furnace recipes.
const SMELTING = {
  iron_ingot: ['raw_iron', 'iron_ore', 'deepslate_iron_ore'],
  gold_ingot: ['raw_gold', 'gold_ore', 'deepslate_gold_ore', 'nether_gold_ore'],
  copper_ingot: ['raw_copper', 'copper_ore', 'deepslate_copper_ore'],
  glass: ['sand', 'red_sand'],
  stone: ['cobblestone'],
  smooth_stone: ['stone'],
  charcoal: ['oak_log', 'birch_log', 'spruce_log', 'jungle_log', 'acacia_log', 'dark_oak_log', 'mangrove_log', 'cherry_log'],
  cooked_beef: ['beef'],
  cooked_porkchop: ['porkchop'],
  cooked_chicken: ['chicken'],
  cooked_mutton: ['mutton'],
  cooked_rabbit: ['rabbit'],
  cooked_cod: ['cod'],
  cooked_salmon: ['salmon'],
  baked_potato: ['potato'],
  brick: ['clay_ball'],
  netherite_scrap: ['ancient_debris']
}
// Items smelted per unit of fuel; the first one held is used when the model names none.
const FUEL_ITEMS = [['coal', 8], ['charcoal', 8], ['coal_block', 80], ['blaze_rod', 12], ['lava_bucket', 100]]
const FUEL_SUFFIXES = [['_log', 1.5], ['_planks', 1.5], ['_wood', 1.5], ['stick', 0.5]]
const WEAPONS = ['netherite_sword', 'diamond_sword', 'iron_sword', 'stone_sword', 'golden_sword', 'wooden_sword',
  'netherite_axe', 'diamond_axe', 'iron_axe', 'stone_axe', 'wooden_axe']
const BAD_FOODS = new Set(['rotten_flesh', 'spider_eye', 'poisonous_potato', 'pufferfish', 'chorus_fruit',
  'suspicious_stew'])
const BUCKETS = new Set(['bucket', 'water_bucket', 'lava_bucket'])
const LIQUIDS = new Set(['water', 'lava'])
const PORTALS = new Set(['nether_portal', 'end_portal'])

class ModelError extends Error {}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
const fmt = v => `${Math.floor(v.x)} ${Math.floor(v.y)} ${Math.floor(v.z)}`
const describe = items => Object.entries(items).map(([name, count]) => `${name} ${count}`).join(', ')

// What the recipes closest to ready lack, with every alternative named: recipes that differ only in one
// interchangeable ingredient (cobblestone, cobbled_deepslate or blackstone) read as one line, not one arbitrary pick.
function describeClosest (missingByRecipe) {
  const total = missing => Object.values(missing).reduce((sum, n) => sum + n, 0)
  const fewest = Math.min(...missingByRecipe.map(total))
  const closest = missingByRecipe.filter(missing => total(missing) === fewest)
  const shared = Object.entries(closest[0]).filter(([name, n]) => closest.every(missing => missing[name] === n))
  const rest = closest.map(missing => Object.entries(missing).filter(([name]) => !shared.some(([s]) => s === name)))
  const parts = shared.map(([name, n]) => `${name} ${n}`)
  if (rest.every(entries => entries.length === 1 && entries[0][1] === rest[0][0]?.[1])) {
    const names = [...new Set(rest.map(entries => entries[0][0]))]
    const choice = names.length > 1 ? `${names.slice(0, -1).join(', ')} or ${names.at(-1)}` : names[0]
    parts.push(`${rest[0][0][1]} of ${choice}`)
  } else if (rest.some(entries => entries.length)) {
    parts.push(rest[0].map(([name, n]) => `${name} ${n}`).join(', '))
  }
  return parts.join(', ')
}

function itemCount (bot, name) {
  return bot.inventory.items().filter(item => item.name === name).reduce((sum, item) => sum + item.count, 0)
    + (bot.inventory.slots[45] && bot.inventory.slots[45].name === name ? bot.inventory.slots[45].count : 0)
}

function heldItem (bot, name) {
  const item = bot.inventory.items().find(i => i.name === name) ||
    (bot.inventory.slots[45] && bot.inventory.slots[45].name === name ? bot.inventory.slots[45] : null)
  if (!item) throw new ModelError(`no ${name} in the inventory`)
  return item
}

function blockIds (bot, names) {
  return names.map(name => bot.registry.blocksByName[name]).filter(Boolean).map(block => block.id)
}

function blockCandidates (bot, name) {
  const names = [name, `deepslate_${name}`, ...(MINE_ALIASES[name] || [])]
  for (const alias of MINE_ALIASES[name] || []) names.push(`deepslate_${alias}`)
  return [...new Set(names)].filter(n => bot.registry.blocksByName[n])
}

function findEntity (bot, name, radius = ENTITY_RADIUS) {
  return bot.nearestEntity(e => e.name === name && e !== bot.entity &&
    e.position.distanceTo(bot.entity.position) <= radius)
}

// The nearest of the named blocks to use an item on. An empty bucket fills only from a source block, so for it a
// liquid counts only at level 0 (prismarine-block reads an int state as a string).
function findUseBlock (bot, item, names, maxDistance) {
  const ids = blockIds(bot, names)
  if (!ids.length) return null
  const fills = block => item !== 'bucket' || !LIQUIDS.has(block.name) || Number(block.getProperties().level) === 0
  return bot.findBlock({ matching: block => ids.includes(block.type) && fills(block), maxDistance })
}

async function walk (bot, goal) {
  try {
    await bot.pathfinder.goto(goal)
  } catch (error) {
    throw new ModelError(`could not get there: ${error.message}`)
  }
}

async function walkNextTo (bot, position, range = 3) {
  if (bot.entity.position.distanceTo(position.offset(0.5, 0.5, 0.5)) > range) {
    await walk(bot, new goals.GoalNear(position.x, position.y, position.z, Math.max(1, range - 1)))
  }
}

// A free spot beside the player with ground under it, for placing a block when no position is given.
function spotBesidePlayer (bot) {
  const base = bot.entity.position.floored()
  for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1], [2, 0], [0, 2]]) {
    for (const dy of [0, 1, -1]) {
      const spot = base.offset(dx, dy, dz)
      const here = bot.blockAt(spot)
      const below = bot.blockAt(spot.offset(0, -1, 0))
      if (here && below && here.boundingBox === 'empty' && below.boundingBox === 'block') return spot
    }
  }
  return null
}

async function placeAt (episode, name, spot) {
  const bot = episode.bot
  const item = heldItem(bot, name)
  const target = bot.blockAt(spot)
  if (!target) throw new ModelError(`${fmt(spot)} is not loaded; go closer first`)
  if (target.boundingBox !== 'empty') throw new ModelError(`${fmt(spot)} holds ${target.name}; pick a free spot`)
  const faces = [[0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]
  for (const [dx, dy, dz] of faces) {
    const reference = bot.blockAt(spot.offset(dx, dy, dz))
    if (reference && reference.boundingBox === 'block') {
      await walkNextTo(bot, spot, 4)
      await bot.equip(item, 'hand')
      await bot.placeBlock(reference, new Vec3(-dx, -dy, -dz))
      episode.syncStats()
      return bot.blockAt(spot)
    }
  }
  throw new ModelError(`nothing solid next to ${fmt(spot)} to place ${name} against`)
}

// The nearest crafting table or furnace, walked to; one from the inventory is placed when none is near.
async function station (episode, name) {
  const bot = episode.bot
  const found = bot.findBlock({ matching: blockIds(bot, [name]), maxDistance: STATION_RADIUS })
  if (found) {
    await walkNextTo(bot, found.position, 3)
    return bot.blockAt(found.position)
  }
  if (itemCount(bot, name) === 0) {
    throw new ModelError(`no ${name} within ${STATION_RADIUS} blocks or in the inventory; craft one first`)
  }
  const spot = spotBesidePlayer(bot)
  if (!spot) throw new ModelError(`no free spot beside you to place a ${name}`)
  return placeAt(episode, name, spot)
}

async function goto (episode, { x, y, z, target }) {
  const bot = episode.bot
  if (target === undefined) {
    await walk(bot, new goals.GoalNear(x, y, z, 1))
    return `arrived at ${fmt(bot.entity.position)}`
  }
  const ids = blockIds(bot, blockCandidates(bot, target))
  const block = ids.length ? bot.findBlock({ matching: ids, maxDistance: MINE_RADIUS }) : null
  if (block && PORTALS.has(block.name)) {
    const before = episode.dimension()
    await walk(bot, new goals.GoalBlock(block.position.x, block.position.y, block.position.z))
    const deadline = Date.now() + 20000
    while (episode.dimension() === before && Date.now() < deadline) await sleep(250)
    if (episode.dimension() === before) throw new ModelError(`stood in the ${block.name} but nothing happened`)
    await bot.waitForChunksToLoad()
    return `went through the ${block.name} into the ${episode.dimension()}`
  }
  if (block) {
    await walk(bot, new goals.GoalLookAtBlock(block.position, bot.world, { reach: 4 }))
    return `arrived next to ${block.name} at ${fmt(block.position)}`
  }
  const entity = findEntity(bot, target)
  if (entity) {
    await walk(bot, new goals.GoalNear(entity.position.x, entity.position.y, entity.position.z, 2))
    return `arrived next to ${target}`
  }
  throw new ModelError(`no ${target} within ${MINE_RADIUS} blocks; explore to find one`)
}

async function explore (episode, { direction, distance }) {
  const bot = episode.bot
  direction = direction || Object.keys(DIRECTIONS)[episode.exploreTurn++ % 4]
  const [dx, dz] = DIRECTIONS[direction]
  const start = bot.entity.position.clone()
  const goal = new goals.GoalNearXZ(start.x + dx * distance, start.z + dz * distance, 4)
  let stopped = null
  try {
    await bot.pathfinder.goto(goal)
  } catch (error) {
    stopped = error.message
  }
  const walked = Math.round(Math.hypot(bot.entity.position.x - start.x, bot.entity.position.z - start.z))
  if (stopped && walked < 8) throw new ModelError(`could not head ${direction}: ${stopped}`)
  return `walked ${walked} blocks ${direction}` + (stopped ? ` and stopped: ${stopped}` : '')
}

async function mine (episode, { block, count }) {
  const bot = episode.bot
  const names = blockCandidates(bot, block)
  if (!names.length) throw new ModelError(`${block} is not a block`)
  const ids = blockIds(bot, names)
  const before = episode.currentTotals()
  const skipped = new Set()
  let mined = 0
  let lastError = null
  const token = episode.actionToken
  while (mined < count && skipped.size < 8 && episode.actionToken === token) {
    const positions = bot.findBlocks({ matching: ids, maxDistance: MINE_RADIUS, count: 64 })
    const position = positions.find(p => !skipped.has(p.toString()))
    if (!position) break
    const target = bot.blockAt(position)
    const harvest = target.harvestTools
    if (harvest && !Object.keys(harvest).some(id => bot.inventory.items().some(i => i.type === Number(id)))) {
      const tools = Object.keys(harvest).map(id => bot.registry.items[id].name)
      throw new ModelError(`${target.name} needs one of ${tools.join(', ')}; mined ${mined} so far`)
    }
    try {
      await bot.collectBlock.collect(target, { ignoreNoPath: false })
      mined += 1
    } catch (error) {
      skipped.add(position.toString())
      lastError = error.message
    }
    episode.syncStats()
  }
  const after = episode.currentTotals()
  const gained = {}
  for (const [name, total] of Object.entries(after)) {
    if (total > (before[name] || 0)) gained[name] = total - (before[name] || 0)
  }
  const got = Object.keys(gained).length ? `, got ${describe(gained)}` : ''
  if (mined === count) return `mined ${mined} ${block}${got}`
  const why = lastError ? `last try failed: ${lastError}` : `no more ${block} within ${MINE_RADIUS} blocks`
  throw new ModelError(`mined ${mined} of ${count} ${block}${got}; ${why}`)
}

// The ingredients a recipe lacks for `times` crafts, by name.
function missingFor (bot, recipe, times) {
  const missing = {}
  for (const { id, count } of recipe.delta) {
    if (count >= 0) continue
    const name = bot.registry.items[id].name
    const lack = -count * times - itemCount(bot, name)
    if (lack > 0) missing[name] = lack
  }
  return missing
}

async function craft (episode, { item, count }) {
  const bot = episode.bot
  const spec = bot.registry.itemsByName[item]
  if (!spec) throw new ModelError(`no item named ${item}`)
  const all = bot.recipesAll(spec.id, null, true)
  if (!all.length) throw new ModelError(`${item} has no crafting recipe; it may come from smelting, mining or mobs`)
  const times = Math.ceil(count / all[0].result.count)
  const ready = all.filter(recipe => !Object.keys(missingFor(bot, recipe, times)).length)
  if (!ready.length) {
    throw new ModelError(`missing ${describeClosest(all.map(recipe => missingFor(bot, recipe, times)))} to craft ` +
      `${count} ${item}`)
  }
  const recipe = ready.find(r => !r.requiresTable) || ready[0]
  const table = recipe.requiresTable ? await station(episode, 'crafting_table') : null
  const used = {}
  for (const { id, count: change } of recipe.delta) {
    if (change < 0) used[bot.registry.items[id].name] = -change * times
  }
  const made = recipe.result.count * times
  await transfer(episode, used, { [item]: made })
  return `crafted ${made} ${item}` + (table ? ` at the crafting table at ${fmt(table.position)}` : '')
}

// Takes `used` from the inventory and gives `made`, through the server's own commands, and waits until the bot
// sees the result. Mineflayer's window clicks do not wait for the server's state ids, so on Paper 1.21.4 a
// resync mid-craft lands later clicks on the wrong stack and loses items; the commands leave the same inventory
// a real craft or furnace run would.
async function transfer (episode, used, made) {
  const totals = episode.currentTotals()
  const expected = {} // only the items this moves: an unrelated change (a block just placed) may still be landing
  for (const name of [...Object.keys(used), ...Object.keys(made)]) expected[name] = totals[name] || 0
  for (const [name, count] of Object.entries(used)) {
    await episode.world.command(`clear ${episode.username} minecraft:${name} ${count}`)
    expected[name] = (expected[name] || 0) - count
  }
  for (const [name, count] of Object.entries(made)) {
    await episode.world.command(`give ${episode.username} minecraft:${name} ${count}`)
    expected[name] = (expected[name] || 0) + count
  }
  const deadline = Date.now() + 10000
  for (;;) {
    const totals = episode.currentTotals()
    if (Object.entries(expected).every(([name, count]) => (totals[name] || 0) === count)) break
    if (Date.now() > deadline) throw new Error(`the inventory did not update after ${JSON.stringify({ used, made })}`)
    await sleep(100)
  }
  episode.syncStats()
}

function fuelValue (name) {
  const exact = FUEL_ITEMS.find(([fuel]) => fuel === name)
  if (exact) return exact[1]
  const suffix = FUEL_SUFFIXES.find(([end]) => name.endsWith(end))
  return suffix ? suffix[1] : 0
}

async function smelt (episode, { item, count, fuel }) {
  const bot = episode.bot
  const inputs = SMELTING[item]
  if (!inputs) throw new ModelError(`${item} is not a smelting output; outputs: ${Object.keys(SMELTING).join(', ')}`)
  const input = inputs.find(name => itemCount(bot, name) > 0)
  if (!input) throw new ModelError(`smelting ${item} needs one of ${inputs.join(', ')}`)
  if (itemCount(bot, input) < count) throw new ModelError(`need ${count} ${input}, have ${itemCount(bot, input)}`)
  let fuelName = fuel
  if (fuelName) {
    if (!fuelValue(fuelName)) throw new ModelError(`${fuelName} does not burn`)
    if (itemCount(bot, fuelName) === 0) throw new ModelError(`no ${fuelName} in the inventory`)
  } else {
    const held = bot.inventory.items().map(i => i.name).filter(name => fuelValue(name) > 0 && name !== input)
    fuelName = FUEL_ITEMS.map(([name]) => name).find(name => held.includes(name)) || held[0]
    if (!fuelName) throw new ModelError('no fuel: coal, charcoal, logs, planks or sticks')
  }
  const fuelCount = Math.ceil(count / fuelValue(fuelName))
  if (itemCount(bot, fuelName) < fuelCount) {
    throw new ModelError(`smelting ${count} needs ${fuelCount} ${fuelName}, have ${itemCount(bot, fuelName)}`)
  }
  const block = await station(episode, 'furnace')
  // A furnace takes 10 s an item; the run keeps that game time but moves the items as `transfer` says why.
  const used = fuelName === input ? { [input]: count + fuelCount } : { [input]: count, [fuelName]: fuelCount }
  if (itemCount(bot, input) < used[input]) throw new ModelError(`need ${used[input]} ${input} as input and fuel`)
  const made = fuelName === 'lava_bucket' ? { [item]: count, bucket: fuelCount } : { [item]: count }
  await sleep(SECONDS_PER_SMELT * 1000 * count)
  await transfer(episode, used, made)
  return `smelted ${count} ${item} from ${input} with ${fuelName} at the furnace at ${fmt(block.position)}`
}

async function place (episode, { block, x, y, z }) {
  const bot = episode.bot
  heldItem(bot, block)
  const spot = x === undefined ? spotBesidePlayer(bot) : new Vec3(x, y, z)
  if (!spot) throw new ModelError('no free spot beside you; give a position')
  const placed = await placeAt(episode, block, spot)
  return `placed ${placed ? placed.name : block} at ${fmt(spot)}`
}

async function useOnBlock (episode, item, block) {
  const bot = episode.bot
  await walkNextTo(bot, block.position, 4)
  await bot.equip(heldItem(bot, item), 'hand')
  let unchanged = ''
  if (BUCKETS.has(item)) {
    // A bucket that fills or empties changes the inventory; one aimed past its liquid or into a wall does not.
    const held = itemCount(bot, item)
    await bot.lookAt(block.position.offset(0.5, 0.5, 0.5), true)
    bot.activateItem()
    const deadline = Date.now() + 1000
    while (itemCount(bot, item) === held && Date.now() < deadline) await sleep(50)
    if (itemCount(bot, item) === held) unchanged = `; nothing happened, the ${item} is unchanged`
  } else {
    await bot.activateBlock(block)
    await sleep(500)
  }
  episode.syncStats()
  const portal = bot.findBlock({ matching: blockIds(bot, ['nether_portal', 'end_portal']), maxDistance: 8 })
  return `used ${item} on ${block.name} at ${fmt(block.position)}${unchanged}` +
    (portal ? `; a ${portal.name} is open at ${fmt(portal.position)}` : '')
}

async function throwEnderEye (episode) {
  const bot = episode.bot
  await bot.equip(heldItem(bot, 'ender_eye'), 'hand')
  const start = bot.entity.position.clone()
  bot.activateItem()
  const deadline = Date.now() + 3000
  let eye = null
  while (!eye && Date.now() < deadline) {
    await sleep(100)
    eye = bot.nearestEntity(e => e.name === 'eye_of_ender' && e.position.distanceTo(start) < 6)
  }
  if (!eye) throw new ModelError('threw the eye of ender but saw no eye fly')
  const from = eye.position.clone()
  await sleep(1500)
  const dx = eye.position.x - from.x
  const dz = eye.position.z - from.z
  if (Math.hypot(dx, dz) < 0.5) return 'the eye of ender rose and hovered: the stronghold is below or very near'
  const heading = Math.abs(dx) > Math.abs(dz) ? (dx > 0 ? 'east' : 'west') : (dz > 0 ? 'south' : 'north')
  return `the eye of ender flew ${heading} (dx ${dx.toFixed(1)}, dz ${dz.toFixed(1)}); follow it to the stronghold`
}

async function fillPortalFrames (episode) {
  const bot = episode.bot
  const frames = bot.findBlocks({ matching: blockIds(bot, ['end_portal_frame']), maxDistance: 16, count: 12 })
    .map(p => bot.blockAt(p)).filter(b => b && !b.getProperties().eye)
  if (!frames.length) return null
  let filled = 0
  for (const frame of frames) {
    if (itemCount(bot, 'ender_eye') === 0) break
    await walkNextTo(bot, frame.position, 4)
    await bot.equip(heldItem(bot, 'ender_eye'), 'hand')
    await bot.activateBlock(frame)
    filled += 1
    await sleep(250)
  }
  episode.syncStats()
  const portal = bot.findBlock({ matching: blockIds(bot, ['end_portal']), maxDistance: 16 })
  return `placed ${filled} eyes of ender in the portal frame` +
    (portal ? `; the end portal is open at ${fmt(portal.position)}` : `; ${frames.length - filled} frames still empty`)
}

async function sleepInBed (episode, item) {
  const bot = episode.bot
  let bed = bot.findBlock({ matching: b => bot.isABed(b), maxDistance: 16 })
  if (!bed) {
    const spot = spotBesidePlayer(bot)
    if (!spot) throw new ModelError('no free spot beside you to place the bed')
    bed = await placeAt(episode, item, spot)
  }
  await walkNextTo(bot, bed.position, 3)
  try {
    await bot.sleep(bot.blockAt(bed.position))
  } catch (error) {
    throw new ModelError(`could not sleep: ${error.message}`)
  }
  await new Promise(resolve => bot.once('wake', resolve))
  return 'slept until morning'
}

async function use (episode, { item, x, y, z, target }) {
  const bot = episode.bot
  heldItem(bot, item)
  if (target !== undefined) {
    // A block first, as goto resolves a target: a bucket on water or lava, flint and steel on obsidian.
    const candidates = blockCandidates(bot, target)
    const block = findUseBlock(bot, item, candidates, MINE_RADIUS)
    if (block) return useOnBlock(episode, item, block)
    const entity = findEntity(bot, target)
    if (!entity && !candidates.length && !bot.registry.entitiesByName[target]) {
      throw new ModelError(`${target} is not a block or an entity`)
    }
    if (!entity && item === 'bucket' && LIQUIDS.has(target)) {
      throw new ModelError(`no ${target} source within ${MINE_RADIUS} blocks; an empty bucket fills only from a source`)
    }
    if (!entity) throw new ModelError(`no ${target} within ${MINE_RADIUS} blocks; explore to find one`)
    await walk(bot, new goals.GoalNear(entity.position.x, entity.position.y, entity.position.z, 2))
    await bot.equip(heldItem(bot, item), 'hand')
    bot.useOn(entity)
    await sleep(500)
    episode.syncStats()
    return `used ${item} on ${target}`
  }
  if (x !== undefined) {
    const block = bot.blockAt(new Vec3(x, y, z))
    if (!block) throw new ModelError(`${x} ${y} ${z} is not loaded; go closer first`)
    return useOnBlock(episode, item, block)
  }
  if (item === 'ender_eye') return (await fillPortalFrames(episode)) || throwEnderEye(episode)
  if (item.endsWith('_bed')) return sleepInBed(episode, item)
  if (item === 'flint_and_steel') {
    const frame = bot.findBlock({
      matching: b => b.name === 'obsidian' && bot.blockAt(b.position.offset(0, 1, 0))?.name === 'air',
      maxDistance: 8,
      useExtraInfo: true
    })
    if (!frame) throw new ModelError('no obsidian with air above it within 8 blocks; give the frame\'s position')
    return useOnBlock(episode, item, frame)
  }
  if (item === 'bucket') {
    const liquid = findUseBlock(bot, item, [...LIQUIDS], 5)
    if (!liquid) throw new ModelError('no water or lava source within 5 blocks to fill the bucket')
    return useOnBlock(episode, item, liquid)
  }
  await bot.equip(heldItem(bot, item), 'hand')
  bot.activateItem()
  await sleep(1500)
  bot.deactivateItem()
  episode.syncStats()
  return `used ${item}`
}

async function equip (episode, { item, slot }) {
  const bot = episode.bot
  try {
    await bot.equip(heldItem(bot, item), EQUIP_DESTINATIONS[slot])
  } catch (error) {
    if (error instanceof ModelError) throw error
    throw new ModelError(`cannot equip ${item} in ${slot}: ${error.message}`)
  }
  return `equipped ${item} in ${slot}`
}

async function attack (episode, { target, count }) {
  const bot = episode.bot
  if (!bot.registry.entitiesByName[target]) throw new ModelError(`no entity named ${target}`)
  const objective = await episode.world.killObjective(target)
  const start = await episode.world.score(episode.username, objective)
  const weapon = WEAPONS.find(name => itemCount(bot, name) > 0)
  if (weapon) await bot.equip(heldItem(bot, weapon), 'hand')
  let kills = 0
  const token = episode.actionToken
  while (kills < count && episode.actionToken === token) {
    const entity = findEntity(bot, target)
    if (!entity) {
      throw new ModelError(`killed ${kills} of ${count} ${target}; no more ${target} within ${ENTITY_RADIUS} blocks`)
    }
    bot.pvp.attack(entity)
    while (entity.isValid && bot.entities[entity.id] && episode.actionToken === token) {
      if (bot.health <= RETREAT_HEALTH) {
        bot.pvp.stop()
        throw new ModelError(`retreated at health ${bot.health.toFixed(0)} after killing ${kills} of ${count} ${target}`)
      }
      await sleep(250)
    }
    bot.pvp.stop()
    await sleep(300)
    kills = (await episode.world.score(episode.username, objective)) - start
  }
  return `killed ${kills} ${target}`
}

async function eat (episode, { item }) {
  const bot = episode.bot
  const foods = bot.registry.foodsByName
  if (bot.food >= 20) throw new ModelError('not hungry: food is 20/20')
  let name = item
  if (name) {
    if (!foods[name]) throw new ModelError(`${name} is not food`)
  } else {
    const held = bot.inventory.items().map(i => i.name).filter(n => foods[n])
    const good = held.filter(n => !BAD_FOODS.has(n))
    name = (good.length ? good : held).sort((a, b) => foods[b].foodPoints - foods[a].foodPoints)[0]
    if (!name) throw new ModelError('no food in the inventory')
  }
  await bot.equip(heldItem(bot, name), 'hand')
  await bot.consume()
  return `ate ${name}`
}

async function wait (episode, { seconds }) {
  await sleep(seconds * 1000)
  return `waited ${seconds} seconds`
}

async function scan (episode, { radius = 3, block: filterName }) {
  const bot = episode.bot
  const cursor = bot.blockAtCursor(6)
  const looking = cursor
    ? `${cursor.name} at ${cursor.position.x} ${cursor.position.y} ${cursor.position.z}`
    : 'none'
  const pos = bot.entity.position.floored()
  const found = []
  const maxEntries = 30
  for (let dy = -1; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      for (let dz = -radius; dz <= radius; dz++) {
        const b = bot.blockAt(pos.offset(dx, dy, dz))
        if (!b || b.name === 'air' || b.name === 'cave_air' || b.name === 'void_air') continue
        if (filterName && b.name !== filterName) continue
        const dist = Math.hypot(dx, dy, dz)
        found.push({ name: b.name, x: b.position.x, y: b.position.y, z: b.position.z, dist })
      }
    }
  }
  found.sort((a, b) => a.dist - b.dist)
  const listed = found
    .slice(0, maxEntries)
    .map(b => `${b.name}(${b.x} ${b.y} ${b.z})`)
    .join(', ')
  const extra = found.length > maxEntries ? ` (+${found.length - maxEntries} more)` : ''
  return `looking at: ${looking}; blocks(r=${radius}): ${listed || 'none'}${extra}`
}

const ACTIONS = { goto, explore, mine, craft, smelt, place, use, equip, attack, eat, wait, scan }

module.exports = { ACTIONS, ModelError }
