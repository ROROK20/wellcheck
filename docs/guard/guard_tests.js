// The same 15 cases as ../firmware/test/test_guard_logic.cpp, for the JS port.
// Runs in node (run_js_tests.js) and in the mockup page (self-check line).
(function (root) {
  'use strict';

  function runGuardTests(G) {
    var L = G.Light, E = G.Ev, HOLD = G.RESET_HOLD_MS, YEAR = G.TEST_EVERY_DAYS;
    var results = [];
    var fails;

    function check(cond, what) { if (!cond) fails.push(what); }
    function inp(day, cap, vent, held) {
      return { capClosed: cap !== false, ventOk: vent !== false, buttonHeldMs: held || 0, day: day };
    }
    function last(s) { var l = G.readLog(s); return l.length ? l[l.length - 1].type : E.None; }
    function count(s, t) { return G.readLog(s).filter(function (e) { return e.type === t; }).length; }

    var cases = [
      ['fresh install is green', function () {
        var s = G.init(inp(0));
        check(G.step(s, inp(0)).light === L.Green, 'green');
        check(s.logCount === 0, 'empty log');
      }],
      ['open then close stays red', function () {
        var s = G.init(inp(0));
        check(G.step(s, inp(10, false)).light === L.Red, 'red when open');
        check(last(s) === E.CapOpened, 'logged open');
        check(G.step(s, inp(10)).light === L.Red, 'red after close');
        check(last(s) === E.CapClosed, 'logged close');
        check(G.step(s, inp(40)).light === L.Red, 'still red later');
      }],
      ['reset refused while cap open', function () {
        var s = G.init(inp(0));
        G.step(s, inp(5, false));
        var o = G.step(s, inp(5, false, true, HOLD));
        check(o.resetRefused && !o.resetDone, 'refused');
        check(o.light === L.RedFlicker, 'flicker');
        check(last(s) === E.ResetRefused, 'logged');
        check(G.step(s, inp(5, false)).light === L.Red, 'still red');
      }],
      ['reset after clean test clears red', function () {
        var s = G.init(inp(0));
        G.step(s, inp(5, false)); G.step(s, inp(5));
        var o = G.step(s, inp(12, true, true, HOLD));
        check(o.resetDone && o.light === L.Green, 'reset to green');
        check(s.lastTestDay === 12, 'test day');
        check(last(s) === E.Reset, 'logged');
      }],
      ['short press does nothing', function () {
        var s = G.init(inp(0));
        G.step(s, inp(1, false)); G.step(s, inp(1));
        var o = G.step(s, inp(1, true, true, HOLD - 1));
        check(!o.resetDone && o.light === L.Red, 'no reset');
        G.step(s, inp(1));
        check(G.step(s, inp(1)).light === L.Red, 'still red');
      }],
      ['one reset per press', function () {
        var s = G.init(inp(0));
        G.step(s, inp(1, false)); G.step(s, inp(1));
        check(G.step(s, inp(2, true, true, HOLD)).resetDone, 'first reset');
        check(!G.step(s, inp(2, true, true, HOLD + 2000)).resetDone, 'no second');
        G.step(s, inp(2, false, true, HOLD + 3000));
        check(G.step(s, inp(2, true, true, HOLD + 4000)).light === L.Red, 'opening during hold stays red');
        check(count(s, E.Reset) === 1, 'one reset logged');
        G.step(s, inp(2));
        check(G.step(s, inp(3, true, true, HOLD)).resetDone, 'new press works');
      }],
      ['button held at power-on is ignored', function () {
        var s = G.init(inp(0, false, true, 7000));
        var o = G.step(s, inp(0, true, true, 9000));
        check(!o.resetDone && o.light === L.Red, 'ignored');
      }],
      ['vent break: double red until reset', function () {
        var s = G.init(inp(0));
        check(G.step(s, inp(3, true, false)).light === L.RedDouble, 'double red');
        check(last(s) === E.VentBroken, 'logged');
        check(G.step(s, inp(3, true, false, HOLD)).resetRefused, 'refused');
        G.step(s, inp(3, true, false));
        check(G.step(s, inp(4)).light === L.RedDouble, 'latched after rejoin');
        check(last(s) === E.VentRestored, 'restore logged');
        check(G.step(s, inp(6, true, true, HOLD)).resetDone, 'reset');
        check(G.step(s, inp(6)).light === L.Green, 'green');
      }],
      ['yearly reminder', function () {
        var s = G.init(inp(100));
        check(G.step(s, inp(100 + YEAR - 1)).light === L.Green, 'green before');
        check(G.step(s, inp(100 + YEAR)).light === L.Yellow, 'yellow at a year');
        check(last(s) === E.TestDue, 'logged');
        G.step(s, inp(100 + YEAR + 30));
        check(count(s, E.TestDue) === 1, 'logged once');
        check(G.step(s, inp(500, true, true, HOLD)).resetDone, 'reset');
        G.step(s, inp(500));
        check(G.step(s, inp(501)).light === L.Green, 'green after');
        check(G.step(s, inp(500 + YEAR)).light === L.Yellow, 'next year');
        check(count(s, E.TestDue) === 2, 'logged twice');
      }],
      ['priorities: red > yellow > green', function () {
        var s = G.init(inp(0));
        G.step(s, inp(YEAR));
        check(G.step(s, inp(YEAR)).light === L.Yellow, 'yellow');
        check(G.step(s, inp(YEAR, false)).light === L.Red, 'red beats yellow');
        var v = G.init(inp(0));
        check(G.step(v, inp(1, true, false)).light === L.RedDouble, 'vent');
        check(G.step(v, inp(1, false, false)).light === L.RedDouble, 'vent beats cap');
      }],
      ['lifting the cap snaps the loop: red, not double red', function () {
        var s = G.init(inp(0));
        check(G.step(s, inp(3, false, false)).light === L.Red, 'cap alert only');
        check(!s.ventAlert, 'no vent latch');
        check(count(s, E.VentBroken) === 1, 'still logged');
        check(G.step(s, inp(3, true, false)).light === L.RedDouble, 'cap back, loop open');
        check(G.step(s, inp(3, true, false, HOLD)).resetRefused, 'refused');
        G.step(s, inp(3, true, false));
        check(G.step(s, inp(4)).light === L.RedDouble, 'latched');
        check(G.step(s, inp(5, true, true, HOLD)).resetDone, 'reset');
        check(G.step(s, inp(5)).light === L.Green, 'green');
      }],
      ['loop open at power-on', function () {
        check(G.init(inp(0, true, false)).ventAlert, 'cap on: vent alert');
        var b = G.init(inp(0, false, false));
        check(b.openedAlert && !b.ventAlert, 'cap off: cap alert only');
      }],
      ['cap open at power-on is red', function () {
        var s = G.init(inp(0, false));
        check(s.openedAlert, 'alert');
        check(G.step(s, inp(0, false)).light === L.Red, 'red');
      }],
      ['log keeps the newest 16 events', function () {
        var s = G.init(inp(0));
        for (var d = 1; d <= 20; d++) { G.step(s, inp(d, false)); G.step(s, inp(d)); }
        var l = G.readLog(s);
        check(l.length === G.LOG_SIZE, 'full');
        check(l[l.length - 1].type === E.CapClosed && l[l.length - 1].day === 20, 'newest');
        check(l[0].type === E.CapOpened && l[0].day === 13, 'oldest kept');
      }],
      ['clock going backwards is safe', function () {
        var s = G.init(inp(400));
        check(G.step(s, inp(2)).light === L.Green, 'green');
        check(s.lastTestDay === 2, 're-anchored');
        check(G.step(s, inp(2 + YEAR)).light === L.Yellow, 'yellow a year on');
      }]
    ];

    cases.forEach(function (c) {
      fails = [];
      try { c[1](); } catch (e) { fails.push('threw: ' + e.message); }
      results.push({ name: c[0], ok: fails.length === 0, fails: fails });
    });
    return results;
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = runGuardTests;
  else root.runGuardTests = runGuardTests;
})(this);
