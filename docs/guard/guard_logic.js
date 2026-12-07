// WellCheck Guard decision logic: a line-for-line JavaScript port of
// ../firmware/guard/guard_logic.cpp, so the 3D mockup runs the same rules as
// the board. guard_tests.js runs the same cases as the C++ tests.
(function (root) {
  'use strict';

  var RESET_HOLD_MS = 5000;   // hold the button this long after a clean test
  var TEST_EVERY_DAYS = 365;  // yearly reminder
  var LOG_SIZE = 16;          // on-board event log

  var Light = { Green: 'green', Yellow: 'yellow', Red: 'red', RedDouble: 'redDouble', RedFlicker: 'redFlicker' };
  var Ev = {
    None: 'none', CapOpened: 'capOpened', CapClosed: 'capClosed', VentBroken: 'ventBroken',
    VentRestored: 'ventRestored', Reset: 'reset', ResetRefused: 'resetRefused', TestDue: 'testDue'
  };

  function blank() {
    var log = [];
    for (var i = 0; i < LOG_SIZE; i++) log.push({ type: Ev.None, day: 0 });
    return {
      openedAlert: false, ventAlert: false, lastCapClosed: true, lastVentOk: true,
      resetUsedThisPress: false, testDueLogged: false, lastTestDay: 0,
      logCount: 0, logNext: 0, log: log
    };
  }

  function push(s, type, day) {
    s.log[s.logNext] = { type: type, day: day };
    s.logNext = (s.logNext + 1) % LOG_SIZE;
    if (s.logCount < LOG_SIZE) s.logCount++;
  }

  function testDue(s, day) {
    return day >= s.lastTestDay && day - s.lastTestDay >= TEST_EVERY_DAYS;
  }

  // now = { capClosed, ventOk, buttonHeldMs, day }
  function init(now) {
    var s = blank();
    s.lastCapClosed = now.capClosed;
    s.lastVentOk = now.ventOk;
    s.lastTestDay = now.day;
    s.resetUsedThisPress = now.buttonHeldMs > 0;
    if (!now.capClosed) {
      s.openedAlert = true;
      push(s, Ev.CapOpened, now.day);
    }
    if (!now.ventOk) {
      push(s, Ev.VentBroken, now.day);
      if (now.capClosed) s.ventAlert = true;
    }
    return s;
  }

  function currentLight(s, day) {
    if (s.ventAlert) return Light.RedDouble;
    if (s.openedAlert) return Light.Red;
    if (testDue(s, day)) return Light.Yellow;
    return Light.Green;
  }

  function step(s, now) {
    var out = { light: Light.Green, resetDone: false, resetRefused: false };

    if (now.day < s.lastTestDay) s.lastTestDay = now.day;

    if (s.lastCapClosed && !now.capClosed) {
      s.openedAlert = true;
      push(s, Ev.CapOpened, now.day);
    } else if (!s.lastCapClosed && now.capClosed) {
      push(s, Ev.CapClosed, now.day);
    }
    s.lastCapClosed = now.capClosed;

    // The loop also snaps when the cap is lifted, so an open loop counts as a
    // broken vent only while the cap is on.
    if (s.lastVentOk && !now.ventOk) {
      push(s, Ev.VentBroken, now.day);
    } else if (!s.lastVentOk && now.ventOk) {
      push(s, Ev.VentRestored, now.day);
    }
    s.lastVentOk = now.ventOk;
    if (!now.ventOk && now.capClosed) s.ventAlert = true;

    if (!s.testDueLogged && testDue(s, now.day)) {
      s.testDueLogged = true;
      push(s, Ev.TestDue, now.day);
    }

    if (now.buttonHeldMs === 0) {
      s.resetUsedThisPress = false;
    } else if (now.buttonHeldMs >= RESET_HOLD_MS && !s.resetUsedThisPress) {
      s.resetUsedThisPress = true;
      if (now.capClosed && now.ventOk) {
        s.openedAlert = false;
        s.ventAlert = false;
        s.lastTestDay = now.day;
        s.testDueLogged = false;
        push(s, Ev.Reset, now.day);
        out.resetDone = true;
      } else {
        push(s, Ev.ResetRefused, now.day);
        out.resetRefused = true;
      }
    }

    out.light = out.resetRefused ? Light.RedFlicker : currentLight(s, now.day);
    return out;
  }

  // Oldest first.
  function readLog(s) {
    var out = [];
    var start = (s.logNext + LOG_SIZE - s.logCount) % LOG_SIZE;
    for (var i = 0; i < s.logCount; i++) out.push(s.log[(start + i) % LOG_SIZE]);
    return out;
  }

  var api = {
    RESET_HOLD_MS: RESET_HOLD_MS, TEST_EVERY_DAYS: TEST_EVERY_DAYS, LOG_SIZE: LOG_SIZE,
    Light: Light, Ev: Ev, init: init, step: step, currentLight: currentLight, readLog: readLog
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.GuardLogic = api;
})(this);
