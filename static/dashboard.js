(function () {
  "use strict";

  /* -----------------------------------------------------------
     Colors (kept in sync with style.css tokens)
  ----------------------------------------------------------- */
  const COLOR_RED = "#D6524A";
  const COLOR_GREEN = "#4CA277";
  const COLOR_SLATE = "#948A7B";
  const COLOR_LINE = "#352E26";
  const COLOR_PAPER = "#EDE6D6";

  /* -----------------------------------------------------------
     Scroll-triggered reveal (cards, stat/chart blocks, sidebar boxes)
  ----------------------------------------------------------- */
  let revealObserver = null;

  function initScrollReveal(scope) {
    const root = scope || document;
    const targets = root.querySelectorAll(".reveal:not(.is-visible), .wire-card:not(.is-visible)");

    if (!("IntersectionObserver" in window)) {
      targets.forEach((el) => el.classList.add("is-visible"));
      return;
    }

    if (!revealObserver) {
      revealObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("is-visible");
              revealObserver.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.12, rootMargin: "0px 0px -60px 0px" }
      );
    }

    targets.forEach((el) => revealObserver.observe(el));
  }

  /* -----------------------------------------------------------
     Animation helpers
  ----------------------------------------------------------- */
  function animateConfidenceBars(scope) {
    const fills = (scope || document).querySelectorAll(".confidence-fill[data-width]");
    fills.forEach((fill) => {
      const target = fill.dataset.width;
      fill.style.width = "0%";
      // Force a reflow so the browser registers the 0% state before we
      // transition to the target width -- otherwise it jumps straight there.
      void fill.offsetWidth;
      requestAnimationFrame(() => {
        fill.style.width = target + "%";
      });
    });
  }

  function animateStatNumbers() {
    document.querySelectorAll(".stat-number[id]").forEach((el) => {
      const raw = el.textContent.trim();
      const isPercent = raw.endsWith("%");
      const target = parseFloat(raw);
      if (isNaN(target)) return;

      const duration = 700;
      const start = performance.now();

      function tick(now) {
        const progress = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
        const current = Math.round(target * eased);
        el.textContent = isPercent ? current + "%" : current;
        if (progress < 1) requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
  }

  /* -----------------------------------------------------------
     Live filtering / search (AJAX, no page reload)
  ----------------------------------------------------------- */
  const feedContainer = document.getElementById("feed-container");
  const searchInput = document.getElementById("search-input");
  const labelInput = document.getElementById("label-input");
  const tabsWrap = document.getElementById("filter-tabs");
  const filterForm = document.getElementById("filter-form");

  let debounceTimer = null;

  function currentFilters() {
    return {
      label: labelInput.value || "",
      q: searchInput.value.trim(),
    };
  }

  async function loadFeed(pushState) {
    const { label, q } = currentFilters();
    const params = new URLSearchParams();
    if (label) params.set("label", label);
    if (q) params.set("q", q);

    const res = await fetch("/api/feed?" + params.toString());
    if (!res.ok) return;
    const html = await res.text();

    feedContainer.style.opacity = "0";
    setTimeout(() => {
      feedContainer.innerHTML = html;
      feedContainer.style.opacity = "1";
      bindExplainButtons();
      animateConfidenceBars(feedContainer);
      initScrollReveal(feedContainer);
    }, 150);

    if (pushState) {
      const url = "/?" + params.toString();
      window.history.replaceState({}, "", url);
    }
  }

  if (tabsWrap) {
    tabsWrap.addEventListener("click", (e) => {
      const link = e.target.closest("a[data-label]");
      if (!link) return;
      e.preventDefault();
      labelInput.value = link.dataset.label;
      [...tabsWrap.querySelectorAll(".tab")].forEach((t) => t.classList.remove("active"));
      link.classList.add("active");
      loadFeed(true);
    });
  }

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => loadFeed(true), 300);
    });
  }

  if (filterForm) {
    // Fallback for no-JS / Enter key: still works as a normal GET form,
    // but if JS is running we intercept it so it doesn't reload the page.
    filterForm.addEventListener("submit", (e) => {
      e.preventDefault();
      loadFeed(true);
    });
  }

  /* -----------------------------------------------------------
     "Why flagged?" explain panels
  ----------------------------------------------------------- */
  function renderExplainPanel(panel, data) {
    if (data.error) {
      panel.innerHTML = `<p class="explain-error">${data.error}</p>`;
      return;
    }
    const maxAbs = Math.max(...data.words.map((w) => Math.abs(w.weight)), 0.0001);
    const chips = data.words
      .map((w, i) => {
        const pushesReal = w.weight > 0;
        const pct = Math.round((Math.abs(w.weight) / maxAbs) * 100);
        return `
          <div class="explain-row ${pushesReal ? "explain-real" : "explain-fake"}" style="--row-i: ${i}">
            <span class="explain-word">${w.word}</span>
            <div class="explain-bar-track">
              <div class="explain-bar-fill" style="width:0%" data-width="${pct}"></div>
            </div>
          </div>`;
      })
      .join("");

    panel.innerHTML = `
      <div class="explain-header">
        <span>Words driving this call &mdash;
          <span class="legend-fake">red = fake</span> /
          <span class="legend-real">green = real</span>
        </span>
      </div>
      ${chips || '<p class="explain-error">No strong signal words found for this text.</p>'}
    `;

    // Animate the little bar-fills once they're in the DOM.
    requestAnimationFrame(() => {
      panel.querySelectorAll(".explain-bar-fill[data-width]").forEach((fill) => {
        requestAnimationFrame(() => {
          fill.style.width = fill.dataset.width + "%";
        });
      });
    });
  }

  function bindExplainButtons() {
    document.querySelectorAll(".why-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.articleId;
        const panel = document.getElementById("explain-" + id);
        if (!panel) return;

        if (panel.classList.contains("explain-open")) {
          panel.classList.remove("explain-open");
          return;
        }

        if (!panel.dataset.loaded) {
          panel.innerHTML = '<p class="explain-loading">Loading&hellip;</p>';
          panel.classList.add("explain-open");
          try {
            const res = await fetch("/explain/" + id);
            const data = await res.json();
            renderExplainPanel(panel, data);
            panel.dataset.loaded = "1";
          } catch (err) {
            panel.innerHTML = '<p class="explain-error">Could not load explanation.</p>';
          }
        } else {
          panel.classList.add("explain-open");
        }
      });
    });
  }

  bindExplainButtons();

  /* -----------------------------------------------------------
     AJAX "test a headline" classifier
  ----------------------------------------------------------- */
  const classifyForm = document.getElementById("classify-form");
  const classifyText = document.getElementById("classify-text");
  const classifyResult = document.getElementById("classify-result");
  const classifyBtn = document.getElementById("classify-btn");

  if (classifyForm) {
    classifyForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = classifyText.value.trim();
      if (!text) return;

      classifyBtn.disabled = true;
      classifyBtn.textContent = "Classifying\u2026";

      try {
        const res = await fetch("/api/classify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        const data = await res.json();

        if (data.error) {
          classifyResult.innerHTML = `<p class="explain-error">${data.error}</p>`;
        } else {
          const cls = data.label === "fake" ? "result-fake" : "result-real";
          classifyResult.innerHTML = `
            <div class="teletype-result ${cls}">
              <span class="result-label">${data.label.toUpperCase()}</span>
              <span class="result-confidence">${(data.confidence * 100).toFixed(1)}% confidence</span>
            </div>`;
        }
      } catch (err) {
        classifyResult.innerHTML = '<p class="explain-error">Classification failed.</p>';
      } finally {
        classifyBtn.disabled = false;
        classifyBtn.textContent = "Run classification";
      }
    });
  }

  /* -----------------------------------------------------------
     Charts
  ----------------------------------------------------------- */
  function initSplitChart() {
    const canvas = document.getElementById("splitChart");
    if (!canvas || typeof Chart === "undefined") return;
    const stats = window.DASHBOARD_STATS || { fake: 0, real: 0 };

    new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: ["Flagged fake", "Verified real"],
        datasets: [{
          data: [stats.fake, stats.real],
          backgroundColor: [COLOR_RED, COLOR_GREEN],
          borderColor: "#1C1815",
          borderWidth: 2,
        }],
      },
      options: {
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: COLOR_PAPER, font: { family: "IBM Plex Mono", size: 11 }, boxWidth: 12 },
          },
        },
        cutout: "65%",
      },
    });
  }

  async function initTrendChart() {
    const canvas = document.getElementById("trendChart");
    if (!canvas || typeof Chart === "undefined") return;

    let data = [];
    try {
      const res = await fetch("/api/trend");
      data = await res.json();
    } catch (err) {
      return;
    }

    if (!data.length) return;

    new Chart(canvas, {
      type: "bar",
      data: {
        labels: data.map((d) => d.date),
        datasets: [
          { label: "Fake", data: data.map((d) => d.fake), backgroundColor: COLOR_RED },
          { label: "Real", data: data.map((d) => d.real), backgroundColor: COLOR_GREEN },
        ],
      },
      options: {
        responsive: true,
        scales: {
          x: { stacked: true, ticks: { color: COLOR_SLATE, font: { family: "IBM Plex Mono", size: 10 } }, grid: { color: COLOR_LINE } },
          y: { stacked: true, ticks: { color: COLOR_SLATE, font: { family: "IBM Plex Mono", size: 10 } }, grid: { color: COLOR_LINE } },
        },
        plugins: {
          legend: { labels: { color: COLOR_PAPER, font: { family: "IBM Plex Mono", size: 11 }, boxWidth: 12 } },
        },
      },
    });
  }

  initSplitChart();
  initTrendChart();
  animateConfidenceBars();
  animateStatNumbers();
  initScrollReveal();
})();
