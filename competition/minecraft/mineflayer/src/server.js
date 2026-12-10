'use strict'
// HTTP API between the Python adapter (mcgame/backends/mineflayer.py) and the bots.
//
//   GET    /health                    {ok, worlds: [{name, slots, used}], episodes}
//   POST   /episodes                  {episode_id, seed, task: {id}} -> observation
//   POST   /episodes/<id>/act         {action, args, timeout_s} -> observation
//   DELETE /episodes/<id>             {closed: bool}
//   GET    /                          the live overview page (viewer.js), polling GET /overview.json
//
// A model's mistake is a failed `result` in a 200 reply. 404 is an unknown episode, 503 no free bot slot, 500
// the sidecar's own fault (a lost bot or server), each with {error}.

const http = require('http')
const { Episode } = require('./episode')
const { attachViewer, detachViewer, overviewData, OVERVIEW_PAGE } = require('./viewer')
const { buildWorlds } = require('./worlds')

const PORT = Number(process.env.SIDECAR_PORT || 8780)
const HOST = process.env.SIDECAR_HOST || '0.0.0.0'

class HttpError extends Error {
  constructor (status, message) {
    super(message)
    this.status = status
  }
}

const worlds = buildWorlds(process.env)
const episodes = new Map()

async function startEpisode ({ episode_id: id, seed, task }) {
  if (!id || !task) throw new HttpError(400, 'need episode_id, seed and task')
  if (episodes.has(id)) throw new HttpError(400, `episode ${id} already exists`)
  const open = worlds.filter(w => w.used.size < w.slots)
  if (!open.length) throw new HttpError(503, `all ${worlds.length} worlds are full; close episodes or add worlds`)
  const world = open.filter(w => !clashes(w, Number(seed || 0)))
    .sort((a, b) => a.used.size - b.used.size)[0]
  if (!world) {
    throw new HttpError(503, `no free world can take seed ${seed}: a world holds one live episode per seed; ` +
      'close episodes or add worlds')
  }
  const slot = world.claimSlot()
  const episode = new Episode(id, world, slot, task, Number(seed || 0))
  episodes.set(id, episode)
  try {
    await episode.start()
  } catch (error) {
    closeEpisode(id)
    throw error
  }
  episode.viewerPort = attachViewer(episode)
  return episode.observe(true, `started task ${task.id}`)
}

// Episodes of one seed start on the same spot, so a world holds at most one live episode of a seed: a GRPO group
// spreads over worlds that share the world seed.
function clashes (world, seed) {
  for (const episode of episodes.values()) {
    if (episode.world === world && episode.seed === seed) return true
  }
  return false
}

function getEpisode (id) {
  const episode = episodes.get(id)
  if (!episode) throw new HttpError(404, `no episode ${id}`)
  return episode
}

function closeEpisode (id) {
  const episode = episodes.get(id)
  if (!episode) return false
  episodes.delete(id)
  detachViewer(episode)
  episode.close()
  episode.world.releaseSlot(episode.slot)
  return true
}

async function route (method, path, body) {
  if (method === 'GET' && path === '/health') {
    return {
      ok: true,
      episodes: episodes.size,
      worlds: worlds.map(w => ({ name: w.name, slots: w.slots, used: w.used.size }))
    }
  }
  if (method === 'GET' && path === '/overview.json') return overviewData(episodes)
  if (method === 'POST' && path === '/episodes') return startEpisode(body)
  const match = /^\/episodes\/([^/]+)(\/act)?$/.exec(path)
  if (match && method === 'POST' && match[2]) {
    const episode = getEpisode(match[1])
    // A line as each action starts and one with the heap after it, so a sidecar that runs out of memory mid-action
    // (seen in long into_the_nether episodes) shows which action grew the heap.
    const tag = `act ${match[1].slice(0, 8)}`
    const started = Date.now()
    console.log(`${tag} ${body.action} ${JSON.stringify(body.args || {})}`)
    try {
      return await episode.act(body.action, body.args || {}, Number(body.timeout_s || 120))
    } finally {
      const heap = Math.round(process.memoryUsage().heapUsed / 1e6)
      console.log(`${tag} done in ${((Date.now() - started) / 1000).toFixed(1)} s, heap ${heap} MB`)
    }
  }
  if (match && method === 'DELETE' && !match[2]) return { closed: closeEpisode(match[1]) }
  throw new HttpError(404, `no route ${method} ${path}`)
}

function readBody (request) {
  return new Promise((resolve, reject) => {
    const chunks = []
    request.on('data', chunk => chunks.push(chunk))
    request.on('end', () => {
      try {
        resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : {})
      } catch (error) {
        reject(new HttpError(400, `bad JSON: ${error.message}`))
      }
    })
    request.on('error', reject)
  })
}

const server = http.createServer(async (request, response) => {
  if (request.method === 'GET' && request.url === '/') {
    response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
    response.end(OVERVIEW_PAGE)
    return
  }
  let status = 200
  let payload
  try {
    payload = await route(request.method, request.url, await readBody(request))
  } catch (error) {
    status = error.status || 500
    payload = { error: error.message }
    if (status === 500) console.error(error)
  }
  const data = JSON.stringify(payload)
  response.writeHead(status, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) })
  response.end(data)
})
server.requestTimeout = 0 // an action may run for minutes; its own timeout bounds it
server.listen(PORT, HOST, () => console.log(`sidecar on http://${HOST}:${PORT} over ${worlds.map(w => w.name).join(', ')}`))
