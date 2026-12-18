async () => {
  const res = {};
  const $ = s => document.querySelector(s);
  const tabs = [...document.querySelectorAll('[role=tab]')];
  const sel = () => tabs.filter(t => t.getAttribute('aria-selected') === 'true').map(t => t.id);
  const visiblePanels = () => [...document.querySelectorAll('[role=tabpanel]')].filter(p => !p.hidden && getComputedStyle(p).display !== 'none').map(p => p.id);
  res.deepLink = {hash: location.hash, sel: sel(), panels: visiblePanels()};
  // keyboard
  const key = (el, k) => el.dispatchEvent(new KeyboardEvent('keydown', {key: k, bubbles: true, cancelable: true}));
  tabs[0].click(); tabs[0].focus();
  key(tabs[0], 'ArrowRight'); res.right = sel();
  key(document.activeElement, 'End'); res.end = sel();
  key(document.activeElement, 'ArrowRight'); res.wrap = sel();
  key(document.activeElement, 'ArrowLeft'); res.left = sel();
  key(document.activeElement, 'Home'); res.home = sel();
  res.tabindex = tabs.map(t => t.tabIndex);
  // expand/collapse buttons
  const cuda = $('#panel-cuda'); tabs[5].click();
  const det = [...cuda.querySelectorAll('details')];
  cuda.querySelector('[data-open="true"]').click(); res.expanded = det.filter(d => d.open).length + '/' + det.length;
  cuda.querySelector('[data-open="false"]').click(); res.collapsed = det.filter(d => d.open).length + '/' + det.length;
  // copy buttons
  const copies = [...document.querySelectorAll('button.copy')];
  res.copyButtons = copies.length;
  tabs[2].click();
  const b = $('#panel-code button.copy'); b.click();
  await new Promise(r => setTimeout(r, 300));
  res.copyLabel = b.textContent;
  // structure checks
  const ids = [...document.querySelectorAll('[id]')].map(e => e.id);
  res.dupIds = ids.filter((x, i) => ids.indexOf(x) !== i);
  res.badRefs = [];
  document.querySelectorAll('[aria-controls],[aria-labelledby],[aria-describedby]').forEach(e => {
    ['aria-controls', 'aria-labelledby', 'aria-describedby'].forEach(a => { const v = e.getAttribute(a); if (v) v.split(/\s+/).forEach(i => { if (!document.getElementById(i)) res.badRefs.push(a + ':' + i); }); });
  });
  res.unlabeledInputs = [...document.querySelectorAll('input,select,textarea')].filter(i => !i.closest('label') && !i.getAttribute('aria-label') && !(i.id && document.querySelector('label[for="' + i.id + '"]'))).map(i => i.id);
  res.noAltImg = [...document.querySelectorAll('img:not([alt])')].length;
  res.svgNoTitle = [...document.querySelectorAll('svg')].filter(s => !s.querySelector('title') && !s.getAttribute('aria-label')).length;
  res.ext = [...document.querySelectorAll('[src],link[href]')].map(e => e.getAttribute('src') || e.getAttribute('href')).filter(u => /^(https?:)?\/\//.test(u));
  res.lang = document.documentElement.lang; res.h1 = document.querySelectorAll('h1').length;
  res.skip = !!$('a.skip, a[href="#main"]');
  const pre = $('#panel-code pre'); res.preFont = getComputedStyle(pre).fontSize; res.preScrollable = pre.scrollWidth >= pre.clientWidth;
  return res;
}
