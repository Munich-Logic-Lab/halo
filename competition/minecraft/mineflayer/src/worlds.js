'use strict'
// The Minecraft servers the sidecar plays on: one RCON connection per world and the bot slots it offers.

const { Rcon } = require('rcon-client')

const SETUP_COMMANDS = [
  'gamerule doImmediateRespawn true',
  'gamerule announceAdvancements false',
  'gamerule spawnRadius 0',
  'difficulty normal'
]

class World {
  constructor (index, host, port, rconPort, password, slots) {
    this.index = index
    this.host = host
    this.port = port
    this.rconPort = rconPort
    this.password = password
    this.slots = slots
    this.used = new Set() // slot numbers held by episodes
    this.objectives = new Set()
    this.rcon = null
    this.connecting = null
  }

  get name () {
    return `${this.host}:${this.port}`
  }

  claimSlot () {
    for (let slot = 0; slot < this.slots; slot++) {
      if (!this.used.has(slot)) {
        this.used.add(slot)
        return slot
      }
    }
    return null
  }

  releaseSlot (slot) {
    this.used.delete(slot)
  }

  async command (text) {
    const rcon = await this.connect()
    return rcon.send(text)
  }

  // The kill counter for an entity, made on first use: vanilla counts melee and projectile kills alike.
  async killObjective (entity) {
    const name = `hk.${entity}`
    if (!this.objectives.has(name)) {
      await this.command(`scoreboard objectives add ${name} minecraft.killed:minecraft.${entity}`)
      this.objectives.add(name)
    }
    return name
  }

  async score (player, objective) {
    const reply = await this.command(`scoreboard players get ${player} ${objective}`)
    const match = /has (\d+)/.exec(reply)
    return match ? Number(match[1]) : 0
  }

  async connect () {
    if (this.rcon) return this.rcon
    if (!this.connecting) {
      this.connecting = (async () => {
        const rcon = await Rcon.connect({ host: this.host, port: this.rconPort, password: this.password })
        rcon.on('end', () => { this.rcon = null })
        rcon.on('error', () => { this.rcon = null })
        for (const command of SETUP_COMMANDS) await rcon.send(command)
        this.rcon = rcon
        return rcon
      })().finally(() => { this.connecting = null })
    }
    return this.connecting
  }
}

// MC_WORLDS="host:port:rconPort,..." names the servers; otherwise MC_WORLD_COUNT servers named by MC_WORLD_HOST
// with `{i}` replaced by 1..count, on the default ports, as compose names a scaled service's containers.
function buildWorlds (env) {
  const password = env.RCON_PASSWORD
  if (!password) throw new Error('RCON_PASSWORD is not set; it must match the servers\' RCON password')
  const slots = Number(env.BOTS_PER_WORLD || 1)
  if (slots > 1 && env.FREEZE_BETWEEN_ACTIONS !== 'false') {
    throw new Error('BOTS_PER_WORLD > 1 needs FREEZE_BETWEEN_ACTIONS=false: freezing a world between one bot\'s ' +
      'actions would stop every other bot in it')
  }
  let specs
  if (env.MC_WORLDS) {
    specs = env.MC_WORLDS.split(',').map(spec => spec.trim().split(':'))
  } else {
    const count = Number(env.MC_WORLD_COUNT || 1)
    const template = env.MC_WORLD_HOST || 'halo-mc-world-{i}'
    specs = Array.from({ length: count }, (_, i) => [template.replace('{i}', String(i + 1)), '25565', '25575'])
  }
  return specs.map(([host, port, rconPort], index) =>
    new World(index, host, Number(port || 25565), Number(rconPort || 25575), password, slots))
}

module.exports = { World, buildWorlds }
