// Hermes Desktop: hides microphone and voice conversation in the composer, Hermes has no switch for it.
// The selectors use slots and icons, not aria-label, so they hold for every UI language.
// Matches Hermes b200f5bc60 (composer/controls.tsx). Disable: Capabilities, Plugins.

const STYLE_ID = 'hermes-desktop-no-voice'

const CSS = `
[data-slot="composer-root"] [data-slot="fan-menu-anchor"],
[data-slot="composer-root"] span.flex.items-center:has(> button > svg.tabler-icon-wave-sine),
[data-slot="composer-root"] button[aria-haspopup="menu"]:has(> .codicon-mic) {
  display: none !important;
}
`

export default {
  id: 'hermes-desktop-no-voice',
  name: 'Hide voice controls',
  register(ctx) {
    const style = document.createElement('style')
    style.id = STYLE_ID
    style.textContent = CSS
    document.head.append(style)
    ctx.onDispose(() => style.remove())
  }
}
