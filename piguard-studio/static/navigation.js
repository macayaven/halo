const STUDIO_ROUTE_ALIASES = new Map([
  ["product", "workbench"],
  ["build", "workbench"],
  ["research", "benchmarks"],
  ["replays", "replay"],
]);
const STUDIO_GUIDE_ROUTES = new Set(["guides", "hardware", "credits"]);

function setupStudioNavigation(onViewChange, resolveWorkbench) {
  const views = Array.from(document.querySelectorAll("[data-studio-view]"));
  const hosts = new Set(views.map((view) => view.parentElement.parentElement));
  const links = document.querySelectorAll(".primary-nav a, .route-contents a");
  const main = document.getElementById("main-content");
  const benchmarkView = document.getElementById("panel-res-writeup");
  const benchmarkContents = benchmarkView.querySelector(".route-contents");
  const guideTopics = document.getElementById("guide-topics");
  const setupInstructions = document.getElementById("setup-instructions");

  // Each browser history entry points to a page or a section we reveal on demand.
  history.scrollRestoration = "manual";

  let benchmarkScroll;
  let benchmarkLoadFinished = false;

  function focusSection(element) {
    if (!element.hasAttribute("tabindex")) element.tabIndex = -1;
    element.focus({ preventScroll: true });
  }

  function scrollToSection(element) {
    if (benchmarkView.contains(element)) {
      const height = benchmarkContents.getBoundingClientRect().height;
      benchmarkView.style.setProperty("--benchmark-contents-height", `${height}px`);
    }
    element.scrollIntoView();
  }

  function takeBenchmarkScroll() {
    benchmarkLoadFinished = true;
    const pending = benchmarkScroll;
    benchmarkScroll = undefined;
    if (!pending) return;
    const { controller, hash, target, scrollY, focusOrigin } = pending;
    const canAlign = !controller.signal.aborted && hash === location.hash && scrollY === window.scrollY;
    controller.abort();
    if (canAlign) return () => {
      if (target.closest("[hidden]") || (focusOrigin && document.activeElement !== focusOrigin)) return;
      if (focusOrigin) focusSection(target);
      scrollToSection(target);
    };
  }

  function showCurrentView({ focus = false, scroll = false, initial = false } = {}) {
    benchmarkScroll?.controller.abort();
    benchmarkScroll = undefined;
    const hash = location.hash.slice(1).split("?")[0];
    const [page, anchor] = hash.split("/");
    const route = STUDIO_ROUTE_ALIASES.get(page) || page;
    const target = document.getElementById(anchor || page);
    const anchorView = target?.closest("[data-studio-view]");
    const view = views.find((panel) => panel.dataset.studioView === route) || anchorView || views[0];
    const active = view.dataset.studioView;
    const heading = document.getElementById(view.getAttribute("aria-labelledby"));
    const isGuide = STUDIO_GUIDE_ROUTES.has(active);
    let locationTarget = anchorView === view && target !== view ? target : null;

    for (const panel of views) {
      if (!panel.hidden && panel !== view) {
        panel.querySelectorAll("dialog[open]").forEach((dialog) => dialog.close());
      }
      panel.hidden = panel !== view;
    }
    for (const host of hosts) host.hidden = !host.contains(view);
    if (locationTarget) {
      for (let group = locationTarget.closest("details"); group; group = group.parentElement?.closest("details")) {
        group.open = true;
      }
    }
    if (locationTarget === setupInstructions) {
      setupInstructions.querySelector("details[open]")?.removeAttribute("open");
    }
    guideTopics.hidden = !isGuide;
    if (isGuide) heading.closest("header").after(guideTopics);
    const workbench = active === "workbench" ? resolveWorkbench(anchor, locationTarget) : null;
    if (workbench) locationTarget = workbench.target;

    const currentSection = locationTarget?.id ?? (active === "guides" ? "how-it-works" : null);
    for (const link of links) {
      const href = link.hash.slice(1);
      const isCurrentSection = currentSection && href === `${active}/${currentSection}`;
      if (href === active || isCurrentSection) link.setAttribute("aria-current", isCurrentSection ? "location" : "page");
      else if (isGuide && link.dataset.studioGroup === "guides") link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }

    document.title = `${heading.innerText.trim()} | PiGuard Studio`;
    const waitingForSection = active === "benchmarks" && Boolean(locationTarget?.closest("[hidden]"));
    if (focus) {
      focusSection(waitingForSection ? heading : workbench?.focus || locationTarget || heading);
    }
    if (scroll && active === "benchmarks" && locationTarget && !benchmarkLoadFinished) {
      // The first results render adds content above the requested section.
      const controller = new AbortController();
      const pending = {
        controller, hash: location.hash, target: locationTarget,
        focusOrigin: focus && waitingForSection ? heading : null,
      };
      benchmarkScroll = pending;
      for (const type of ["pointerdown", "touchstart", "wheel", "keydown"]) {
        window.addEventListener(type, () => controller.abort(), {
          capture: true, passive: true, signal: controller.signal,
        });
      }
      const align = () => {
        if (controller.signal.aborted || pending.hash !== location.hash) return;
        scrollToSection(waitingForSection ? heading : locationTarget);
        pending.scrollY = window.scrollY;
      };
      if (initial) {
        requestAnimationFrame(() => {
          align();
          onViewChange();
        });
      } else {
        align();
        requestAnimationFrame(onViewChange);
      }
      return;
    }
    if (scroll) {
      if (locationTarget && !waitingForSection) scrollToSection(locationTarget);
      else window.scrollTo(0, 0);
    }
    requestAnimationFrame(onViewChange);
  }

  function navigate(hash, { replace = false } = {}) {
    if (location.hash !== hash) {
      if (replace) history.replaceState(null, "", hash);
      else history.pushState(null, "", hash);
    }
    showCurrentView({ focus: true, scroll: true });
  }

  setupInstructions.addEventListener("click", (event) => {
    const summary = event.target.closest("summary");
    if (!summary || event.defaultPrevented) return;
    event.preventDefault();
    const step = summary.parentElement;
    step.open = !step.open;
    const hash = `#guides/${step.open ? summary.id : setupInstructions.id}`;
    if (location.hash !== hash) history.pushState(null, "", hash);
    focusSection(summary);
    summary.scrollIntoView({ block: "nearest" });
  });

  document.addEventListener("click", (event) => {
    const link = event.target.closest("a[data-studio-link]");
    if (!link || event.defaultPrevented || event.button !== 0 ||
        event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(link.hash);
  });

  document.getElementById("skip-to-main").addEventListener("click", (event) => {
    event.preventDefault();
    main.focus();
    main.scrollIntoView();
  });
  window.addEventListener("hashchange", () => showCurrentView({ focus: true, scroll: true }));
  showCurrentView({ initial: true, scroll: Boolean(location.hash), focus: /^#(?:workbench|guides)\/.+/.test(location.hash) });
  return { navigate, takeBenchmarkScroll };
}
