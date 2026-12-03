// Caption style: one set of defaults and colors for the player and the settings
// preview, so what the preview shows is what plays.
(() => {
  const DEFAULTS = {
    cc_color: "#ffffff",
    cc_shadow: "0 0 4px black, 0 0 4px black",
    cc_bg: "#000000",
    cc_bg_opacity: "0.75",
    cc_size: "1em",
    cc_font: "inherit",
  };

  function rgba(hex, opacity) {
    if (hex === "transparent") return "transparent";
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${opacity})`;
  }

  // The viewer's choices over the defaults. 0 is a choice (an opacity), so only
  // a missing or empty one takes the default.
  function resolved(saved) {
    const style = { ...DEFAULTS };
    for (const [name, value] of Object.entries(saved || {})) {
      if (value !== null && value !== undefined && value !== "") style[name] = value;
    }
    return style;
  }

  function css(saved) {
    const s = resolved(saved);
    return {
      color: rgba(s.cc_color, 1),
      shadow: s.cc_shadow,
      background: rgba(s.cc_bg, Number(s.cc_bg_opacity)),
      size: s.cc_size,
      font: s.cc_font,
    };
  }

  window.NetvCaptionStyle = { resolved, css };
})();
