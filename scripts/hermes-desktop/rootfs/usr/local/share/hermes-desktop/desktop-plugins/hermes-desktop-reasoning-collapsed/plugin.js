// Hermes Desktop: collapses reasoning by default. The setting lives in the app's localStorage, not in config.yaml.
// It is set on every load: switching it off by hand lasts until the next start. Matches Hermes b200f5bc60
// (sdk/settings.ts). Disable: Capabilities, Plugins, then switch off "Collapse thinking by default" (the value is stored).

import { host } from '@hermes/plugin-sdk'

export default {
  id: 'hermes-desktop-reasoning-collapsed',
  name: 'Reasoning collapsed',
  register() {
    host.settings.set('reasoning.collapsedByDefault', true)
  }
}
