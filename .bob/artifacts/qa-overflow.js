() => {
  const out = [];
  const tabs = [...document.querySelectorAll('[role=tab]')];
  for (const mode of ['collapsed', 'expanded']) {
    for (const t of tabs) {
      t.click();
      document.querySelectorAll('details').forEach(d => { d.open = mode === 'expanded'; });
      const sw = document.documentElement.scrollWidth;
      const offenders = [];
      if (sw > innerWidth) {
        document.querySelectorAll('body *').forEach(e => {
          const r = e.getBoundingClientRect();
          if (r.width > 0 && r.right > innerWidth + 1 && e.offsetParent !== null && offenders.length < 6) {
            let p = e.parentElement, clipped = false;
            while (p && p !== document.body) {
              const o = getComputedStyle(p).overflowX;
              if (o === 'auto' || o === 'scroll' || o === 'hidden') { clipped = true; break; }
              p = p.parentElement;
            }
            if (!clipped) offenders.push(e.tagName + '.' + e.className + ' ' + Math.round(r.right));
          }
        });
      }
      out.push([mode, t.id, t.getAttribute('aria-selected'), sw, innerWidth, offenders]);
    }
  }
  return out;
}
