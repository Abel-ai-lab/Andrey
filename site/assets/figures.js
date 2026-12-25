// The speedup panels of the posts and the release cards, and the homepage's agent session.
// Enhancements only; every figure is complete without this script.
(() => {
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  // A panel shown again restarts its bars instead of showing them done.
  const restart = (race) => {
    if (motion.matches) return;
    for (const animation of race.getAnimations({ subtree: true })) {
      animation.cancel();
      animation.play();
    }
  };
  // Switching a figure's method eases its panels' height from the shown panel's to the next one's
  // instead of jumping: the last settled height is kept, and the switch animates from it, clipped
  // while it runs. Reduced motion keeps the jump.
  const settled = new WeakMap();
  const sizes = new ResizeObserver((entries) => {
    for (const { target } of entries) {
      if (target.getAnimations().length) continue;
      settled.set(target, target.getBoundingClientRect().height);
    }
  });
  const ease = (race) => {
    const panels = race.querySelector(".race-panels");
    const from = panels && settled.get(panels);
    if (motion.matches || from === undefined) return;
    for (const animation of panels.getAnimations()) animation.cancel();
    const to = panels.getBoundingClientRect().height;
    if (Math.abs(to - from) < 1) return;
    panels.style.overflow = "hidden";
    const growth = panels.animate(
      [{ height: `${from}px` }, { height: `${to}px` }],
      { duration: 420, easing: "cubic-bezier(0.22, 1, 0.36, 1)" },
    );
    growth.onfinish = growth.oncancel = () => {
      panels.style.overflow = "";
      settled.set(panels, panels.getBoundingClientRect().height);
    };
  };
  for (const panels of document.querySelectorAll(".race .race-panels")) sizes.observe(panels);
  // The speedup panel plays through its methods every few seconds, from the moment it first comes
  // into view. It holds under the pointer or focus, and stops for good once a reader picks one.
  // Reduced motion keeps the first method.
  for (const race of document.querySelectorAll(".race--speedup")) {
    const choices = [...race.querySelectorAll(".race-choice")];
    if (motion.matches || choices.length < 2) continue;
    let paused = false;
    let stopped = false;
    let timer;
    const step = () => {
      if (paused || document.hidden) return;
      const at = choices.findIndex((choice) => choice.checked);
      choices[(at + 1) % choices.length].checked = true;
      restart(race);
      ease(race);
    };
    const seen = new IntersectionObserver((entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      seen.disconnect();
      if (stopped) return;
      restart(race);
      timer = setInterval(step, 4500);
    }, { threshold: 0.5 });
    seen.observe(race);
    // A reader's pick stops it: a change from the keyboard, or a click, which also covers
    // clicking the method already shown. Setting .checked from here fires neither.
    const stop = () => {
      stopped = true;
      clearInterval(timer);
    };
    race.addEventListener("change", stop);
    race.addEventListener("click", (event) => {
      if (event.target.closest(".race-choice, .race-choice + label")) stop();
    });
    race.addEventListener("pointerenter", () => { paused = true; });
    race.addEventListener("pointerleave", () => { paused = false; });
    race.addEventListener("focusin", () => { paused = true; });
    race.addEventListener("focusout", () => { paused = false; });
  }
  for (const race of document.querySelectorAll(".race")) {
    race.addEventListener("change", () => {
      restart(race);
      ease(race);
    });
  }
  // The agent session types each command, then shows its answer and lights its step; the graph
  // comes last. It plays once when it scrolls into view, and again from Replay.
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  for (const demo of document.querySelectorAll(".agent-demo")) {
    if (motion.matches) continue;
    const frames = [...demo.querySelectorAll(".frame")];
    const steps = [...demo.querySelectorAll(".agent-step")];
    const graph = demo.querySelector(".agent-graph");
    const replay = demo.querySelector(".term-replay");
    let run = 0;
    const reset = () => {
      demo.classList.add("is-playing");
      for (const item of [...frames, graph]) item.classList.add("is-later");
      for (const step of steps) step.classList.remove("is-on");
    };
    // The untyped rest keeps its place, so a command that wraps holds its lines while it types.
    const type = async (command, mine) => {
      const text = (command.dataset.text ??= command.textContent);
      const typed = document.createElement("span");
      const rest = document.createElement("span");
      rest.className = "untyped";
      command.replaceChildren(typed, rest);
      for (let at = 0; at <= text.length; at++) {
        typed.textContent = text.slice(0, at);
        rest.textContent = text.slice(at);
        await wait(24);
        if (mine !== run) return false;
      }
      return true;
    };
    const play = async () => {
      const mine = ++run;
      reset();
      for (const [i, frame] of frames.entries()) {
        frame.classList.remove("is-later");
        frame.classList.add("is-typing");
        steps.forEach((step, k) => step.classList.toggle("is-on", k === i));
        if (!(await type(frame.querySelector(".cmd-text"), mine))) return;
        await wait(350);
        if (mine !== run) return;
        frame.classList.remove("is-typing");
        await wait(frame.querySelectorAll(".ln").length * 45 + 1100);
        if (mine !== run) return;
      }
      graph.classList.remove("is-later");
      for (const step of steps) step.classList.add("is-on");
    };
    replay.hidden = false;
    replay.addEventListener("click", play);
    reset();
    new IntersectionObserver((entries, observer) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        observer.disconnect();
        play();
      }
    }, { threshold: 0.35 }).observe(demo);
  }
})();
