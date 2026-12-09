# Strategy

The agent works in two layers. Baritone, the Minecraft bot, handles the low-level actions such as pathfinding, clicking and placing blocks.

Our fine-tuned agent, built on the open-source model we use, receives goals such as subgoals and chooses the high-level actions that reach them. It sends each one to Baritone, which turns it into the low-level actions that carry it out.
