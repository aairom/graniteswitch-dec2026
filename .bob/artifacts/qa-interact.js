() => {
  const res = {};
  const $ = s => document.querySelector(s);
  const fire = (el, type = 'input') => el.dispatchEvent(new Event(type, {bubbles: true}));
  // data
  try { const d = JSON.parse($('#gs-data').textContent); res.data = {profiles: Object.keys(d.profiles).length, tests: Object.values(d.tests).reduce((a, b) => a + b, 0)}; } catch (e) { res.data = 'PARSE ERROR ' + e; }
  res.bars = document.querySelectorAll('#test-bars > *').length;
  // hardware checker
  const hw = {};
  const profile = $('#hw-profile');
  hw.profileOptions = [...profile.options].map(o => o.value);
  const run = (vals) => {
    for (const [k, v] of Object.entries(vals)) { const el = $('#hw-' + k); el.value = v; fire(el); fire(el, 'change'); }
    const f = $('#hw-form'); f.dispatchEvent(new Event('submit', {bubbles: true, cancelable: true}));
    return $('#hw-result').textContent.trim().replace(/\s+/g, ' ').slice(0, 160);
  };
  hw.ok = run({profile: hw.profileOptions[0], count: 1, vram: 80, cc: 9.0, driver: 580});
  hw.small = run({profile: hw.profileOptions[0], count: 1, vram: 8, cc: 9.0, driver: 580});
  hw.oldcc = run({profile: hw.profileOptions[0], count: 1, vram: 80, cc: 6.0, driver: 580});
  hw.olddrv = run({profile: hw.profileOptions[0], count: 1, vram: 80, cc: 9.0, driver: 400});
  hw.invalid = run({profile: hw.profileOptions[0], count: '', vram: '', cc: '', driver: ''});
  res.hw = hw;
  // MAC calculator
  const mac = {};
  const preset = $('#mac-preset');
  mac.presets = [...preset.options].map(o => o.value);
  const read = () => ({out: $('#mac-out').textContent.trim().replace(/\s+/g, ' ').slice(0, 120), msg: $('#mac-msg').textContent.trim().slice(0, 100), u: $('#mac-val-useful').textContent.trim(), p: $('#mac-val-padded').textContent.trim()});
  mac.initial = read();
  $('#mac-ranks').value = '128, 512'; fire($('#mac-ranks')); $('#mac-tokens').value = 4; fire($('#mac-tokens'));
  mac.custom = read();
  $('#mac-ranks').value = 'abc'; fire($('#mac-ranks')); mac.bad = read();
  $('#mac-ranks').value = ''; fire($('#mac-ranks')); mac.empty = read();
  $('#mac-ranks').value = '0,-3'; fire($('#mac-ranks')); mac.neg = read();
  res.mac = mac;
  return res;
}
