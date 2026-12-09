'use strict'
// Live views of the bots in a browser: a prismarine-viewer per episode on a port from a fixed pool, and an overview
// page that frames every live view with its episode's task, seed and last action. Off unless VIEWER_PORT_BASE is set.

const PORT_BASE = Number(process.env.VIEWER_PORT_BASE || 0)
const PORT_COUNT = Number(process.env.VIEWER_PORTS || 8)
const FIRST_PERSON = process.env.VIEWER_FIRST_PERSON !== 'false'
const VIEW_DISTANCE = Number(process.env.VIEWER_VIEW_DISTANCE || 6)

const freePorts = PORT_BASE ? Array.from({ length: PORT_COUNT }, (_, i) => PORT_BASE + i) : []

let viewerModule = null
function viewerLibrary () {
  if (!viewerModule) viewerModule = require('prismarine-viewer') // loaded only when viewing is on
  return viewerModule
}

// Starts a viewer for the episode's bot when viewing is on and a port is free; returns the port or null. A viewer
// that fails to start costs the episode its view, never the episode itself.
function attachViewer (episode) {
  if (!PORT_BASE || !freePorts.length) return null
  const port = freePorts.shift()
  try {
    viewerLibrary().mineflayer(episode.bot, { port, firstPerson: FIRST_PERSON, viewDistance: VIEW_DISTANCE })
    return port
  } catch (error) {
    freePorts.push(port)
    console.error(`viewer for episode ${episode.id} did not start: ${error.message}`)
    return null
  }
}

function detachViewer (episode) {
  if (episode.viewerPort == null) return
  try {
    if (episode.bot && episode.bot.viewer) episode.bot.viewer.close()
  } finally {
    freePorts.push(episode.viewerPort)
    freePorts.sort((a, b) => a - b)
    episode.viewerPort = null
  }
}

// What the overview page polls: one entry per live episode.
function overviewData (episodes) {
  return [...episodes.values()].map(episode => ({
    id: episode.id,
    task: episode.task.id,
    seed: episode.seed,
    viewer_port: episode.viewerPort,
    last_action: episode.lastAction || 'starting'
  }))
}

// The overview page: a tile per live episode with its live view, rebuilt only when episodes start or end.
const OVERVIEW_PAGE = `<!doctype html><meta charset="utf-8"><title>Halo MC bots</title>
<style>
body{font:14px system-ui,sans-serif;margin:16px;background:#111;color:#eee}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:16px}
section{background:#1c1c1c;padding:8px;border-radius:8px}h2{font-size:15px;margin:4px 0 8px}
iframe,.none{width:100%;aspect-ratio:16/9;border:0;background:#000}.none{display:grid;place-items:center;color:#888}
p{margin:8px 0 0;font-family:ui-monospace,monospace;font-size:12px;white-space:pre-wrap}
</style>
<h1>Live bots <span id="count"></span></h1><main id="tiles"></main>
<script>
let shown = ''
async function refresh () {
  let episodes = []
  try { episodes = await (await fetch('/overview.json')).json() } catch (e) { return }
  document.getElementById('count').textContent = '(' + episodes.length + ')'
  const ids = episodes.map(e => e.id).join(',')
  const tiles = document.getElementById('tiles')
  if (ids !== shown) {
    shown = ids
    tiles.replaceChildren(...episodes.map(e => {
      const tile = document.createElement('section')
      const title = document.createElement('h2')
      title.textContent = e.task + ' \u00b7 seed ' + e.seed
      let view
      if (e.viewer_port == null) {
        view = document.createElement('div'); view.className = 'none'; view.textContent = 'no viewer (pool full or off)'
      } else {
        view = document.createElement('iframe')
        view.src = location.protocol + '//' + location.hostname + ':' + e.viewer_port
      }
      const action = document.createElement('p'); action.id = 'a-' + e.id
      tile.append(title, view, action)
      return tile
    }))
    if (!episodes.length) tiles.textContent = 'No live episodes.'
  }
  for (const e of episodes) {
    const action = document.getElementById('a-' + e.id)
    if (action) action.textContent = e.last_action
  }
}
refresh(); setInterval(refresh, 2000)
</script>`

module.exports = { attachViewer, detachViewer, overviewData, OVERVIEW_PAGE }
