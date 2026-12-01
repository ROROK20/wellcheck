/*! WellCheck outreach-list demo stage. Faux UI with made-up data; no libraries, no requests.

  Markup the host page provides (stage.css in <head>, this file anywhere with defer):

    <div class="wcs" data-wc-stage aria-hidden="true"></div>
    <p class="sr">Animated demo with made-up data: a health department filters WellCheck's private
      outreach list to likely-well homes inside public-water areas, adds 12 of them to a free testing
      event, and follows one home from a positive test to a clean retest.</p>

  Every [data-wc-stage] element mounts itself once the DOM is ready. To mount by hand instead,
  leave the attribute off and call window.WellCheckStage.mount(el), which is idempotent and
  returns { destroy() }. The element's CSS width picks the design: 600px or wider gets the
  720x340 desktop design, narrower gets the 358x400 compact one (each scales down, never up).
  The element gets data-wcs="ready|playing|done|still" so a page or a test can follow along.

  Plays once, starting when half of it is on screen; scrolled fully away (or the tab hidden)
  before the end, it resets unseen and plays again from the start on return. Once finished it
  holds the payoff. prefers-reduced-motion: reduce shows the payoff frame and never moves.
  Optional: a <button data-wc-ctl="ID"> for a stage with id="ID" becomes its Stop/Replay control
  (Stop jumps to the payoff; Replay plays again from the start); it is hidden under reduced motion.

  Beats, measured on the desktop design in seconds from start (compact runs about 0.3 s earlier,
  its cursor trips are shorter): 0.65 the cursor sets off; 1.28 the filter turns on, the list
  reflows, the count rolls 86 to 12 and EPA chips stagger in; 3.51 "Add to testing event" pressed,
  3.61 toast, "Kit sent" pills; 4.75 the cursor has left the frame; 5.21 Tested; 6.21 toast gone;
  6.51 Positive; 7.91 Disinfected; 8.39 the follow-up card rises; 9.71 Clean retest; 10.09 the
  meter fills 2 to 3 of 4; 11.19 done, the payoff holds. */
(() => {
  "use strict";
  const DATA = [
    ["A-0142", ["Manufactured home", "Flood zone"], 94, 1],
    ["B-0388", ["Likely well", "Built before 1980"], 91, 0],
    ["A-0517", ["Built before 1980"], 88, 1],
    ["C-0029", ["Manufactured home"], 86, 0],
    ["B-0761", ["Likely well", "Flood zone"], 83, 1],
    ["C-0410", ["Built before 1980", "Likely well"], 79, 1]
  ];
  const FILL = [[66, 112, 74, 20], [54, 96, 0, 20], [72, 84, 104, 20]];
  const LAY = { w: { W: 720, n: 4 }, c: { W: 358, n: 3 } };
  const svg = (d) => `<svg viewBox="0 0 16 16"><path fill-rule="evenodd" d="${d}"/></svg>`;
  const CAL = svg("M3.5 2h9A2 2 0 0 1 14.5 4v8.5a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2Zm-.5 4.5v6a.5.5 0 0 0 .5.5h9a.5.5 0 0 0 .5-.5v-6ZM4.2 7.6h1.6v1.6h-1.6ZM7.2 7.6h1.6v1.6h-1.6ZM10.2 7.6h1.6v1.6h-1.6ZM4.2 10.2h1.6v1.6h-1.6ZM7.2 10.2h1.6v1.6h-1.6ZM10.2 10.2h1.6v1.6h-1.6Z");
  const CHECK = svg("M8 1.25a6.75 6.75 0 1 1 0 13.5 6.75 6.75 0 0 1 0-13.5Zm3 4.3-.95-.8-3.3 3.95-1.85-1.8-.85.9 2.8 2.75Z");
  const PTR = '<svg width="24" height="24" viewBox="0 0 32 32"><g transform="translate(10 7)"><path fill="#fff" d="m6.148 18.473 1.863-1.003 1.615-.839-2.568-4.816h4.332l-11.379-11.408v16.015l3.316-3.221z"/><path d="m6.431 17 1.765-.941-2.775-5.202h3.604l-8.025-8.043v11.188l2.53-2.442z"/></g></svg>';
  const rl = (t) => `<span class="wcs-rl"><em data-s="o">${t}</em><em data-s="d"></em></span>`;
  const bar = (c, w) => `<i class="${c}" style="width:${w}px"></i>`;

  const html = (c) => {
    const add = `<span class="wcs-a">${CAL}Add to testing event</span>`;
    const rows = DATA.map((d) => `<div class="wcs-row"><div class="wcs-ri wcs-g"><b class="wcs-id">Home ${d[0]}</b><span class="wcs-tg">${(c ? d[1].slice(0, 1) : d[1]).map((t) => `<i>${t}</i>`).join("")}<i class="wcs-e">EPA map: public water</i></span><span class="wcs-st" data-on data-t="n"><em data-s="o">—</em><em data-s="d"></em></span><b class="wcs-pr">${d[2]}</b></div></div>`).join("")
      + FILL.map((f) => `<div class="wcs-row" data-on><div class="wcs-ri wcs-g">${bar("wcs-bx wcs-id", f[0])}<span class="wcs-tg">${bar("wcs-bc", f[1])}${f[2] ? bar("wcs-bc", f[2]) : ""}</span><span class="wcs-st"></span>${bar("wcs-bx wcs-pr", f[3])}</div></div>`).join("");
    return `<div class="wcs-w"><div class="wcs-t"><i></i><i></i><i></i><span>WellCheck · Outreach list</span></div>`
      + `<div class="wcs-h"><span class="wcs-h1">Homes likely on an untested well</span><span class="wcs-n">${rl(8)}${rl(6)} homes</span><span class="wcs-d">Demo · made-up data</span></div>`
      + `<div class="wcs-tb"><span class="wcs-c">Inside a public-water area</span>${c ? "" : add}</div>`
      + (c ? "" : '<div class="wcs-g wcs-cl"><span>Home</span><span>Risk signals</span><span>Status</span><span>Priority</span></div>')
      + `<div class="wcs-l">${rows}</div></div>${c ? add : ""}`
      + `<div class="wcs-to">${CHECK}<span>12 homes added to Saturday’s free testing event</span></div>`
      + `<div class="wcs-k"><div class="wcs-ke">Saturday’s free testing event</div><div class="wcs-kl">Reached safe water within 30 days</div><div class="wcs-kv"><span class="wcs-kb">${rl(2)} of 4</span><span class="wcs-ks">positive homes</span></div><div class="wcs-mt"><i></i></div></div>`
      + `<div class="wcs-cu"><div class="wcs-cp">${PTR}</div></div>`;
  };

  const tog = (el, v) => el.toggleAttribute("data-on", !!v);
  const slot = (el, y) => el.style.setProperty("--y", y);
  /* Change something with its transitions off (a hidden reset, a still frame) */
  const instant = (el, fn) => { el.setAttribute("data-i", ""); fn(); void el.offsetWidth; el.removeAttribute("data-i"); };
  /* A word or digit rolls: the old one leaves upward as the new one rises into its slot */
  const roll = (box, txt, now) => {
    const [a, b] = box.children, cur = a.dataset.s === "o" ? a : b, nx = cur === a ? b : a;
    if (now) { cur.textContent = txt; return; }
    instant(nx, () => { nx.dataset.s = "d"; nx.textContent = txt; });
    nx.dataset.s = "o";
    cur.dataset.s = "u";
  };
  const status = (r, txt, tone, now) => { roll(r.st, txt, now); tone ? r.st.setAttribute("data-t", tone) : r.st.removeAttribute("data-t"); };
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

  /* The clock. Every timer and frame belongs to one scene, so stopping it cancels them all. */
  const after = (S, ms, fn) => S.t.push(setTimeout(fn, ms));
  const sleep = (S, ms) => new Promise((res) => after(S, ms, res));
  const tween = (S, ms, f) => new Promise((res) => {
    let t0;
    const step = (now) => {
      if (S.dead) return;
      if (t0 === undefined) t0 = now;
      const t = Math.min(1, (now - t0) / ms);
      f(t);
      t < 1 ? (S.raf = requestAnimationFrame(step)) : res();
    };
    S.raf = requestAnimationFrame(step);
  });

  /* Stage coordinates: the design's own pixels, whatever the scale */
  const rect = (S, el) => {
    const a = el.getBoundingClientRect(), b = S.s.getBoundingClientRect(), k = S.k;
    return { x: (a.left - b.left) / k, y: (a.top - b.top) / k, w: a.width / k, h: a.height / k };
  };
  /* Aim inside the control, past its words, so the pointer never covers what it clicks */
  const aim = (S, el) => { const r = rect(S, el); return { x: r.x + r.w - 9, y: r.y + r.h * 0.62 }; };
  const place = (S, x, y) => { S.x = x; S.y = y; S.cur.style.transform = `translate(${x}px,${y}px)`; };
  const hover = (S, el) => {
    if (S.hov && S.hov !== el) S.hov.removeAttribute("data-hover");
    S.hov = el;
    if (el) el.setAttribute("data-hover", "");
  };
  /* A hand's move: a shallow arc, quicker over short hops (the kit's Act.move) */
  const move = async (S, to, el, ms) => {
    hover(S, null);
    const fx = S.x, fy = S.y, dx = to.x - fx, dy = to.y - fy, d = Math.hypot(dx, dy);
    if (d < 0.5) return hover(S, el);
    const bow = Math.min(d * 0.08, 24), nx = -dy / d, ny = dx / d;
    await tween(S, ms || Math.min(650, Math.max(300, 260 + d * 0.9)), (t) => {
      const e = ease(t), l = Math.sin(Math.PI * e) * bow;
      place(S, fx + dx * e + nx * l, fy + dy * e + ny * l);
    });
    hover(S, el);
  };
  const press = async (S, el) => {
    await sleep(S, 120);
    S.cur.setAttribute("data-p", "");
    el.setAttribute("data-p", "");
    await sleep(S, 100);
    S.cur.removeAttribute("data-p");
    el.removeAttribute("data-p");
  };

  const shown = (S, y) => y >= 0 && y < S.n;
  const visibleAfter = (S) => S.rows.filter((r) => shown(S, r.a)).sort((p, q) => p.a - q.a);

  /* Beat 2: the filter narrows the list to well homes that block-level maps call public water */
  const filter = (S) => {
    tog(S.chip, 1);
    let k = 0;
    S.rows.forEach((r) => {
      const was = shown(S, r.b), is = shown(S, r.a);
      r.el.style.zIndex = is ? (was ? 2 : 1) : 0;
      if (was && !is) tog(r.el, 0);
      else if (was) after(S, 60, () => slot(r.el, r.a));
      else if (is) { instant(r.el, () => slot(r.el, r.a)); after(S, 150 + 60 * k++, () => tog(r.el, 1)); }
    });
    after(S, 80, () => roll(S.num[1], 2));
    after(S, 140, () => roll(S.num[0], 1));
    visibleAfter(S).forEach((r, i) => after(S, 700 + 60 * i, () => tog(r.epa, 1)));
  };

  /* Beat 3: the narrowed list goes to Saturday's event */
  const addToEvent = (S) => {
    if (S.c) S.add.setAttribute("data-off", "");
    after(S, S.c ? 140 : 0, () => tog(S.toast, 1));
    after(S, 2600, () => tog(S.toast, 0));
    visibleAfter(S).forEach((r, i) => after(S, 120 + 70 * i, () => status(r, "Kit sent", "")));
  };

  /* The payoff, settled: the frame reduced motion shows and the end the story holds */
  const poster = (S) => {
    instant(S.s, () => {
      tog(S.chip, 1);
      S.rows.forEach((r) => {
        const a = shown(S, r.a);
        if (a) slot(r.el, r.a);
        tog(r.el, a); tog(r.epa, a);
        if (a) status(r, "Kit sent", "", 1);
      });
      status(S.lead, "Clean retest", "g", 1);
      S.list.setAttribute("data-f", "");
      roll(S.num[0], 1, 1); roll(S.num[1], 2, 1); roll(S.big, 3, 1);
      S.card.style.setProperty("--v", 0.75);
      tog(S.card, 1);
      if (S.c) S.add.setAttribute("data-off", "");
      S.cur.setAttribute("data-off", "");
    });
  };

  const play = async (S) => {
    const w = (ms) => sleep(S, ms);
    await w(650);
    await move(S, aim(S, S.chip), S.chip);
    await press(S, S.chip);
    filter(S);
    await w(1450);
    await move(S, aim(S, S.add), S.add);
    await press(S, S.add);
    addToEvent(S);
    await w(560);
    await move(S, S.exit, null, 560);
    S.cur.setAttribute("data-off", "");
    await w(450);
    S.list.setAttribute("data-f", "");
    status(S.lead, "Tested", "");
    await w(1300);
    status(S.lead, "Positive", "o");
    await w(1400);
    status(S.lead, "Disinfected", "b");
    await w(480);
    tog(S.card, 1);
    await w(1320);
    status(S.lead, "Clean retest", "g");
    await w(380);
    S.card.style.setProperty("--v", 0.75);
    roll(S.big, 3);
    await w(1100);
  };

  /* One mounted stage: a scene is built per layout and rebuilt to reset (always while unseen) */
  const build = (M) => {
    const c = M.L === "c", s = document.createElement("div");
    s.className = "wcs-s";
    s.dataset.l = M.L;
    s.setAttribute("inert", "");
    s.innerHTML = html(c);
    const q = (x) => s.querySelector(x), els = s.querySelectorAll(".wcs-row");
    let k = 0;
    const S = { s, c, n: LAY[M.L].n, t: [], x: 0, y: 0, k: 1, chip: q(".wcs-c"), add: q(".wcs-a"), toast: q(".wcs-to"), card: q(".wcs-k"), cur: q(".wcs-cu"), list: q(".wcs-l"), big: q(".wcs-kb .wcs-rl"), num: s.querySelectorAll(".wcs-n .wcs-rl") };
    S.rows = DATA.map((d, i) => ({ el: els[i], b: i, a: d[3] ? k++ : -1, epa: els[i].querySelector(".wcs-e"), st: els[i].querySelector(".wcs-st") }));
    S.lead = S.rows[0];
    S.lead.el.setAttribute("data-lead", "");
    instant(s, () => {
      S.rows.forEach((r) => { slot(r.el, r.b); tog(r.el, shown(S, r.b)); });
      for (let i = DATA.length; i < els.length; i++) slot(els[i], S.n + i - DATA.length);
    });
    if (M.S) M.S.s.remove();
    M.host.appendChild(s);
    M.S = S;
    scale(M);
    /* the follow-up card hangs from the lead row's bottom line: row 1 on desktop, row 2 on compact */
    S.card.style.top = `${rect(S, S.list).y + (c ? 113 : 38)}px`;
    const a = rect(S, S.chip), b = S.add && !c ? rect(S, S.add) : null;
    if (c) { place(S, a.x + a.w + 46, a.y + a.h * 0.6); S.exit = { x: 400, y: 450 }; }
    else { place(S, (a.x + a.w + b.x) / 2 + 12, a.y + a.h * 0.6); S.exit = { x: 770, y: b.y + 40 }; }
    if (M.still || M.done) poster(S);
    return S;
  };
  const scale = (M) => {
    const W = M.host.clientWidth;
    if (!W || !M.S) return;
    M.S.k = Math.min(1, W / LAY[M.L].W);
    M.S.s.style.transform = `translateX(-50%) scale(${M.S.k})`;
  };
  const kill = (M) => {
    const S = M.S;
    if (!S) return;
    S.dead = true;
    S.t.forEach(clearTimeout);
    cancelAnimationFrame(S.raf);
    M.run = false;
  };
  const state = (M) => {
    M.host.dataset.wcs = M.still ? "still" : M.done ? "done" : M.run ? "playing" : "ready";
    /* the page's own Stop/Replay button (WCAG 2.2.2); nothing moves under reduced motion, so it hides */
    if (M.ctl) { M.ctl.hidden = M.still; M.ctl.textContent = M.done ? "Replay animation" : "Stop animation"; }
  };
  const check = (M) => {
    if (M.still || M.done || !M.S) return;
    if (!M.run && !document.hidden && M.ratio >= 0.49) {
      const S = M.S;
      M.run = true;
      play(S).then(() => { if (!S.dead) { M.done = true; M.run = false; state(M); } });
    } else if (M.run && (document.hidden || M.ratio === 0)) {
      kill(M);
      build(M);
    }
    state(M);
  };
  const reset = (M) => { kill(M); build(M); check(M); state(M); };

  const live = new Set();
  document.addEventListener("visibilitychange", () => live.forEach(check));

  const mount = (host) => {
    if (!host) return null;
    if (host.wcs) return host.wcs;
    host.classList.add("wcs");
    host.setAttribute("aria-hidden", "true");
    const mq = matchMedia("(prefers-reduced-motion: reduce)");
    const M = { host, still: mq.matches, done: false, run: false, ratio: 0, L: "" };
    M.ctl = host.id ? document.querySelector(`[data-wc-ctl="${host.id}"]`) : null;
    const onCtl = () => {
      if (M.done) { M.done = false; reset(M); return; }
      kill(M); M.done = true; build(M); state(M);
    };
    const layout = () => (host.clientWidth < 600 ? "c" : "w");
    const onMotion = () => { M.still = mq.matches; M.done = false; reset(M); };
    const ro = new ResizeObserver(() => {
      const L = layout();
      if (L === M.L) return scale(M);
      M.L = L;
      reset(M);
    });
    const io = new IntersectionObserver((es) => {
      const e = es[es.length - 1];
      M.ratio = e.isIntersecting ? e.intersectionRatio : 0;
      check(M);
    }, { threshold: [0, 0.5] });
    M.L = layout();
    build(M);
    state(M);
    mq.addEventListener("change", onMotion);
    if (M.ctl) M.ctl.addEventListener("click", onCtl);
    ro.observe(host);
    io.observe(host);
    live.add(M);
    host.wcs = {
      destroy() {
        kill(M); ro.disconnect(); io.disconnect(); mq.removeEventListener("change", onMotion);
        if (M.ctl) M.ctl.removeEventListener("click", onCtl);
        live.delete(M); M.S && M.S.s.remove(); delete host.wcs; delete host.dataset.wcs;
      }
    };
    return host.wcs;
  };

  window.WellCheckStage = { mount };
  const auto = () => document.querySelectorAll("[data-wc-stage]").forEach(mount);
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", auto) : auto();
})();
