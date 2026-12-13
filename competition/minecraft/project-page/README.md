---
title: Into the Nether
emoji: 🟪
colorFrom: purple
colorTo: indigo
sdk: static
app_file: index.html
---

# Into the Nether

Munich Logic Lab · White Circle Halo Competition · ft-gpt-oss

Team lead: @PanchoK50

This interactive research page compares GPT-OSS-20B BF16 with our Halo fine-tune in Minecraft. Both agents start with portal materials. Each recorded success ends with a server-confirmed dimension change.

Open `index.html` in a browser to view the site offline. All fonts, recordings, diagrams and data are local. A static Space uses the contents of this directory at its root. There is no build step.

- `results.json` contains the protocols, episode outcomes, and tool calls and server receipts for both replays.
- `evidence.js` embeds the interactive subset so the page works from a local file.
- `assets/` holds silent 2 fps gameplay recordings, baseline time lapses, stills from the runs, an illustrated cover and locally bundled fonts. Geist and Instrument Serif include their OFL licenses.

In the project checkout, run `bash competition/minecraft/deploy/reproduce_eval.sh --verify-local` to audit the original portal evaluation, four gameplay tasks and QA results. The live evaluation requires a model and a configured Modal workspace.
